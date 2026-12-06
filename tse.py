"""
Target Speaker Extraction (TSE) для ComfyUI-SpeakerSplit.

Бэкенды (регистрация / токены не нужны):
  sepformer : SpeechBrain SepFormer разделяет смесь на источники, затем выбирается
              источник, максимально похожий по тембру на образец (cos-сходство эмбеддингов).
  wesep     : нативный TSE (BSRNN + ECAPA, проект WeSep): образец голоса подаётся в модель.
              pip install git+https://github.com/wenet-e2e/wesep.git

Режимы вывода:
  mask_on_original : мягкая маска (target / сумма источников) накладывается на ОРИГИНАЛЬНЫЙ
                     полнополосный сигнал -> качество и частота дискретизации сохраняются.
  separated        : берётся сигнал, который вернула модель (полоса ограничена моделью, 8/16 кГц).
"""
import os
import tempfile
from math import gcd

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
from scipy.signal import stft, istft, resample_poly

try:
    import folder_paths
except ImportError:  # для автономных тестов
    folder_paths = None

HOP_S = 0.01
SEPFORMER_MODELS = ["sepformer-whamr", "sepformer-wham", "sepformer-wsj02mix", "sepformer-libri2mix"]
_models = {}


# ----------------------------------------------------------------- утилиты
def _device(pref):
    if pref in ("cpu", "cuda"):
        return pref
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _resample(x, sr_from, sr_to):
    if int(sr_from) == int(sr_to):
        return x.astype(np.float32)
    g = gcd(int(sr_from), int(sr_to))
    return resample_poly(x, int(sr_to) // g, int(sr_from) // g, axis=-1).astype(np.float32)


def _norm(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8)


def _runs(mask):
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def _dilate(m, frames):
    if frames <= 0:
        return m.copy()
    return uniform_filter1d(m.astype(np.float32), size=2 * frames + 1, mode="constant") > 1e-6


def _closing(m, frames):
    if frames <= 1:
        return m
    d = uniform_filter1d(m.astype(np.float32), size=frames, mode="constant") > 1e-6
    return uniform_filter1d(d.astype(np.float32), size=frames, mode="constant") > 0.999


def _frame_db(x, sr, n):
    hop = max(1, int(HOP_S * sr))
    nb = len(x) // hop
    if nb == 0:
        return np.full(n, -120.0)
    blocks = x[: nb * hop].reshape(nb, hop)
    db = 10 * np.log10((blocks ** 2).mean(1) + 1e-12)
    out = np.full(n, -120.0)
    out[: min(n, nb)] = db[: min(n, nb)]
    return out


def _mean_embed(x16, embed, win_s=1.2, hop_s=0.6):
    """Средний (нормированный) эмбеддинг сигнала 16 кГц; тихие окна пропускаются."""
    win, hop = int(win_s * 16000), int(hop_s * 16000)
    if len(x16) < int(0.3 * 16000):
        return None
    if len(x16) <= win:
        chunks = [x16]
    else:
        chunks = [x16[s:s + win] for s in range(0, len(x16) - win + 1, hop)]
    rms = np.array([np.sqrt((c ** 2).mean()) for c in chunks])
    if rms.max() < 1e-5:
        return None
    keep = [c for c, r in zip(chunks, rms) if r > 0.1 * rms.max()]
    vecs = [embed((c / (np.abs(c).max() + 1e-8) * 0.9).astype(np.float32)) for c in keep]
    return _norm(np.mean(_norm(np.array(vecs)), axis=0))


# --------------------------------------------------- мягкая маска на оригинале
def _interp_matrix(x_new, x_old):
    idx = np.clip(np.searchsorted(x_old, x_new), 1, len(x_old) - 1)
    x0, x1 = x_old[idx - 1], x_old[idx]
    w = np.clip((x_new - x0) / (x1 - x0 + 1e-12), 0, 1)
    W = np.zeros((len(x_new), len(x_old)), np.float32)
    r = np.arange(len(x_new))
    W[r, idx - 1] = 1 - w
    W[r, idx] = w
    return W


def ratio_mask_apply(src, sr, target, others, msr, power, floor_db):
    """src [C,T] (частота sr); target/others — 1D сигналы на частоте msr.
    Маска = |target|^p / (|target|^p + sum|others|^p), переносится на спектр оригинала."""
    T = src.shape[1]
    nm = 256 if msr <= 8000 else 512
    kw = dict(nperseg=nm, noverlap=nm * 3 // 4)
    _, tm, Zt = stft(target, msr, **kw)
    At = np.abs(Zt) ** power
    Ao = sum(np.abs(stft(o, msr, **kw)[2]) ** power for o in others) if others else 0.0
    M = At / (At + Ao + 1e-8)
    fm = np.fft.rfftfreq(nm, 1 / msr)

    no = int(2 ** np.round(np.log2(0.032 * sr)))
    ko = dict(nperseg=no, noverlap=no * 3 // 4)
    f_o, t_o, Zs = stft(src, sr, **ko)           # [C, Fo, To]
    Wf, Wt = _interp_matrix(f_o, fm), _interp_matrix(t_o, tm)
    Mo = Wf @ M @ Wt.T
    hi = f_o > fm[-1] * 0.98                      # выше полосы модели: берём маску верхнего края
    if hi.any():
        band = M[int(len(fm) * 0.9):].mean(0)
        Mo[hi] = (Wt @ band)[None, :]
    Mo = np.maximum(Mo, 10 ** (floor_db / 20))
    _, y = istft(Zs * Mo[None], sr, **ko)
    y = y[:, :T]
    if y.shape[1] < T:
        y = np.pad(y, ((0, 0), (0, T - y.shape[1])))
    return y.astype(np.float32)


# ------------------------------------------------------------------ бэкенды
def _get_sepformer(name, dev):
    key = ("sep", name, dev)
    if key not in _models:
        try:
            try:
                from speechbrain.inference.separation import SepformerSeparation as S
            except ImportError:
                from speechbrain.pretrained import SepformerSeparation as S
        except ImportError as e:
            raise ImportError("Для TSE-бэкенда sepformer нужен speechbrain: pip install speechbrain "
                              f"({e})")
        base = folder_paths.models_dir if folder_paths else "."
        _models[key] = S.from_hparams(source=f"speechbrain/{name}",
                                      savedir=os.path.join(base, "speaker_embed", name),
                                      run_opts={"device": dev})
    return _models[key]


def _bk_sepformer(cfg, mono, sr, cent, enroll16, embed, dev):
    import torch
    model = _get_sepformer(cfg["sepformer_model"], dev)
    msr = int(getattr(getattr(model, "hparams", None), "sample_rate", 8000) or 8000)
    x = _resample(mono, sr, msr)
    if len(x) < int(0.4 * msr):
        return None
    peak = float(np.abs(x).max()) + 1e-8
    with torch.no_grad():
        est = model.separate_batch(torch.from_numpy(x / peak)[None].to(dev))
    est = est[0].detach().cpu().numpy().T            # [N, T]
    est = np.pad(est, ((0, 0), (0, max(0, len(x) - est.shape[1]))))[:, :len(x)] * peak
    sims = []
    for s in est:
        v = _mean_embed(_resample(s, msr, 16000), embed)
        sims.append(-1.0 if v is None else float(v @ cent))
    b = int(np.argmax(sims))
    return dict(target=est[b], others=[est[i] for i in range(len(est)) if i != b],
                msr=msr, sim=sims[b])


def _get_wesep(name, dev):
    key = ("wesep", name, dev)
    if key not in _models:
        try:
            try:
                from wesep.cli.extractor import load_model, load_model_local
            except Exception:
                import wesep as _w
                load_model, load_model_local = _w.load_model, _w.load_model_local
        except Exception as e:
            raise ImportError("WeSep не установлен: pip install git+https://github.com/wenet-e2e/wesep.git "
                              f"({e})")
        m = load_model_local(name) if os.path.isdir(name) else load_model(name)
        if hasattr(m, "set_device"):
            m.set_device(dev)
        _models[key] = m
    return _models[key]


def _bk_wesep(cfg, mono, sr, cent, enroll16, embed, dev):
    if enroll16 is None or len(enroll16) < 16000:
        return None
    model = _get_wesep(cfg["wesep_model"], dev)
    mix = _resample(mono, sr, 16000)
    if len(mix) < 8000:
        return None
    with tempfile.TemporaryDirectory() as d:
        pm, pe = os.path.join(d, "mix.wav"), os.path.join(d, "enroll.wav")
        wavfile.write(pm, 16000, mix.astype(np.float32))
        wavfile.write(pe, 16000, enroll16.astype(np.float32))
        try:
            out = model.extract_speech(pm, pe)
        except Exception as e:
            raise RuntimeError("Вызов WeSep не удался (API зависит от версии). Используйте бэкенд "
                               f"sepformer или проверьте версию wesep: {e}")
    if isinstance(out, (tuple, list)):
        out = out[0]
    if hasattr(out, "detach"):
        out = out.detach().cpu().numpy()
    tgt = np.asarray(out, dtype=np.float32).reshape(-1)
    tgt = np.pad(tgt, (0, max(0, len(mix) - len(tgt))))[:len(mix)]
    v = _mean_embed(tgt, embed)
    return dict(target=tgt, others=[mix - tgt], msr=16000,
                sim=-1.0 if v is None else float(v @ cent))


_BACKENDS = {"sepformer": _bk_sepformer, "wesep": _bk_wesep}


# ------------------------------------------------------------------ планировщик
def _plan_chunks(region, sr, T, chunk_s, overlap_s, min_len_s=0.6, merge_gap_s=0.4):
    runs = _runs(region)
    merged = []
    for s, e in runs:
        if merged and (s - merged[-1][1]) * HOP_S < merge_gap_s:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    L, ov, ml = int(chunk_s * sr), int(overlap_s * sr), int(min_len_s * sr)
    chunks = []
    for s, e in merged:
        a, b = int(s * HOP_S * sr), min(T, int(e * HOP_S * sr))
        pos = a
        while True:
            end = min(b, pos + L)
            if b - pos <= L:                       # последний (или единственный) кусок
                pos2 = pos if end - pos >= ml else max(0, end - ml)
                chunks.append((pos2, end, pos2 > a, False))
                break
            chunks.append((pos, end, pos > a, True))
            pos += max(1, L - ov)
    return chunks


def _weights(n, ov, fade_in, fade_out):
    w = np.ones(n, np.float32)
    ov = min(ov, n // 2)
    if ov > 0:
        ramp = np.linspace(0, 1, ov + 2, dtype=np.float32)[1:-1]
        if fade_in:
            w[:ov] = ramp
        if fade_out:
            w[-ov:] = ramp[::-1]
    return w


# ---------------------------------------------------------------------- запуск
def run_tse(cfg, src, sr, masks, speech, cents, enrolls, x16, sim_frames, embed):
    """
    src [C,T] float32 (sr), masks [2,n] bool, speech [n] bool, cents[2] (или None),
    enrolls[2] — аудио-образцы 16 кГц (или None), x16 — моно 16 кГц для авто-образца.
    Возвращает (outs[2] -> [C,T] | None, active[2] -> bool[n] | None).
    """
    C, T = src.shape
    n = masks.shape[1]
    backend = _BACKENDS[cfg["backend"]]
    dev = _device(cfg.get("device", "auto"))
    ctx = int(cfg["context_s"] / HOP_S)

    todo = []
    for k in (0, 1):
        if cfg["apply_to"] == "speaker1" and k == 1:
            continue
        if cfg["apply_to"] == "speaker2" and k == 0:
            continue
        if cents[k] is None:
            continue
        base = speech if cfg["region"] == "all_speech" else masks[k]
        region = _dilate(base, ctx)
        if sim_frames[k].any() and cfg["trigger_similarity"] < 1.0:
            region &= _dilate(base & (sim_frames[k] < cfg["trigger_similarity"]), ctx)
        todo.append((k, region, _plan_chunks(region, sr, T, cfg["chunk_s"], cfg["overlap_s"])))

    total = sum(len(c) for _, _, c in todo)
    pbar = None
    try:
        import comfy.utils
        pbar = comfy.utils.ProgressBar(max(1, total))
    except Exception:
        pass

    outs, active = [None, None], [None, None]
    ov = int(cfg["overlap_s"] * sr)
    for k, region, chunks in todo:
        # образец для wesep: из референса или из лучших сегментов самого спикера
        enroll = enrolls[k]
        if enroll is None and cfg["backend"] == "wesep":
            segs = sorted(_runs(masks[k]), key=lambda r: r[0] - r[1])
            parts, tot = [], 0.0
            for s, e in segs:
                parts.append(x16[int(s * HOP_S * 16000):int(e * HOP_S * 16000)])
                tot += (e - s) * HOP_S
                if tot >= cfg["enroll_s"]:
                    break
            enroll = np.concatenate(parts) if parts else None
        if enroll is not None:
            enroll = enroll[: int(cfg["enroll_s"] * 16000)]

        acc = np.zeros((C, T), np.float32)
        wsum = np.zeros(T, np.float32)
        for a, b, fin, fout in chunks:
            seg = src[:, a:b]
            w = _weights(b - a, ov, fin, fout)
            r = backend(cfg, seg.mean(0), sr, cents[k], enroll, embed, dev)
            if r is None or r["sim"] < cfg["min_similarity"]:
                y = seg if (r is None or cfg["low_similarity_action"] == "passthrough") else np.zeros_like(seg)
            else:
                if cfg["output_mode"] == "mask_on_original":
                    y = ratio_mask_apply(seg, sr, r["target"], r["others"], r["msr"],
                                         cfg["mask_power"], cfg["mask_floor_db"])
                else:
                    t = _resample(r["target"], r["msr"], sr)[: b - a]
                    t = np.pad(t, (0, (b - a) - len(t)))
                    m = seg.mean(0)
                    g = float(np.clip((m @ t) / (t @ t + 1e-9), 0.1, 10.0))  # МНК-подгонка уровня
                    y = np.tile(g * t, (C, 1))
                y = cfg["strength"] * y + (1 - cfg["strength"]) * seg
            acc[:, a:b] += y * w
            wsum[a:b] += w
            if pbar:
                pbar.update(1)
        out = src.copy()
        m = wsum > 1e-6
        out[:, m] = acc[:, m] / wsum[m]
        outs[k] = out

        if cfg["region"] == "all_speech":      # где TSE «нашёл» спикера, там и звук
            db = _frame_db(out.mean(0), sr, n)
            db_in = _frame_db(src.mean(0), sr, n)
            if region.any():
                ref = np.percentile(db[region], 95)
                # спикер «присутствует», если он не тише порога И занимает достаточную долю энергии микса
                act = region & (db > ref + cfg["gate_db"]) & ((db - db_in) > cfg["presence_db"])
                active[k] = _closing(act, int(0.2 / HOP_S))
    return outs, active
