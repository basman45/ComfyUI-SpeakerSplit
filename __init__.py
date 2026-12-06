"""
ComfyUI-SpeakerSplit v1.0
Выделение голоса спикера(ов) по тембру из аудио, в том числе из шумного зала.
 - без регистрации и токенов
 - образцы голоса (референсы) для поиска нужного спикера
 - шумоподавление
Выходы имеют ту же длину, что и вход (таймлайн не сдвигается).
"""
import os
import json
import numpy as np
import torch
from scipy.ndimage import uniform_filter1d
from scipy.io import wavfile

import folder_paths

try:
    from .tse import run_tse, SEPFORMER_MODELS
except ImportError:  # автономный запуск / тесты
    from tse import run_tse, SEPFORMER_MODELS

SR = 16000
HOP_S = 0.01
AUDIO_EXT = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac")

_cache = {}


# ------------------------------------------------------------------ утилиты
def _mono16(waveform, sr):
    w = waveform[0].float().mean(dim=0)
    if sr != SR:
        import torchaudio
        w = torchaudio.functional.resample(w, sr, SR)
    return w.cpu().numpy().astype(np.float32)


def _runs(mask):
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def _energy_vad(x, thr_db, min_speech_s=0.15, max_gap_s=0.25):
    fl, hop = int(0.025 * SR), int(HOP_S * SR)
    if len(x) < fl:
        x = np.pad(x, (0, fl - len(x)))
    n = 1 + (len(x) - fl) // hop
    idx = np.arange(fl)[None, :] + hop * np.arange(n)[:, None]
    db = 20 * np.log10(np.sqrt((x[idx] ** 2).mean(1) + 1e-10) + 1e-10)
    speech = db > (np.percentile(db, 95) + thr_db)
    for s, e in _runs(~speech):
        if s > 0 and e < n and (e - s) * HOP_S < max_gap_s:
            speech[s:e] = True
    for s, e in _runs(speech):
        if (e - s) * HOP_S < min_speech_s:
            speech[s:e] = False
    return speech


def _fill_nearest(labels, valid):
    known = np.where(valid)[0]
    if len(known) == 0:
        return np.zeros_like(labels)
    ar = np.arange(len(labels))
    pos = np.searchsorted(known, ar)
    left = known[np.clip(pos - 1, 0, len(known) - 1)]
    right = known[np.clip(pos, 0, len(known) - 1)]
    pick = np.where(np.abs(ar - left) <= np.abs(right - ar), left, right)
    return labels[pick]


def _merge_short_runs(labels, min_frames):
    labels = labels.copy()
    for _ in range(5):
        runs, start = [], 0
        for i in range(1, len(labels) + 1):
            if i == len(labels) or labels[i] != labels[start]:
                runs.append((start, i))
                start = i
        changed = False
        for k, (s, e) in enumerate(runs):
            if e - s < min_frames and len(runs) > 1:
                labels[s:e] = labels[runs[k - 1][0]] if k > 0 else labels[runs[k + 1][0]]
                changed = True
        if not changed:
            break
    return labels


# ------------------------------------------------------------ шумоподавление
def _denoise(wf, sr, mode, strength):
    """wf: [1, C, T]. Возвращает тензор той же формы."""
    if mode == "off" or strength <= 0:
        return wf
    if mode == "noisereduce":
        import noisereduce as nr
        arr = wf[0].cpu().numpy()
        out = nr.reduce_noise(y=arr, sr=sr, prop_decrease=float(strength), stationary=False)
        return torch.from_numpy(np.asarray(out, dtype=np.float32))[None]
    if mode == "dns64":
        import torchaudio
        from denoiser import pretrained
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        if "dns64" not in _cache:
            _cache["dns64"] = pretrained.dns64().to(dev).eval()
        model = _cache["dns64"]
        mono = wf[0].mean(0)
        x16 = torchaudio.functional.resample(mono, sr, SR) if sr != SR else mono
        step = 20 * SR
        outs = []
        with torch.no_grad():
            for i in range(0, len(x16), step):
                c = x16[i:i + step][None, None].to(dev)
                outs.append(model(c)[0, 0].cpu())
        den = torch.cat(outs)[: len(x16)]
        den = strength * den + (1 - strength) * x16
        if sr != SR:
            den = torchaudio.functional.resample(den, SR, sr)
        T = wf.shape[-1]
        den = torch.nn.functional.pad(den, (0, max(0, T - len(den))))[:T]
        return den[None, None, :].repeat(1, wf.shape[1], 1)
    return wf


# ----------------------------------------------------------------- эмбеддинги
def _get_embedder(backend):
    if backend in _cache:
        return _cache[backend]
    if backend == "resemblyzer":
        from resemblyzer import VoiceEncoder
        enc = VoiceEncoder(device="cpu")
        fn = lambda w: enc.embed_utterance(w)
    elif backend == "ecapa":
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:
            from speechbrain.pretrained import EncoderClassifier
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        save = os.path.join(folder_paths.models_dir, "speaker_embed", "ecapa")
        clf = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb", savedir=save, run_opts={"device": dev})

        def fn(w):
            with torch.no_grad():
                return clf.encode_batch(torch.from_numpy(w)[None].to(dev)).squeeze().cpu().numpy()
    else:
        raise ValueError(backend)
    _cache[backend] = fn
    return fn


def _norm(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8)


def _window_embeddings(x, speech, embed, win_s, hop_s, min_ratio=0.5):
    win, hop = int(win_s * SR), int(hop_s * SR)
    centers, embs = [], []
    last = max(1, len(x) - win + 1)
    for start in range(0, last, hop):
        f0 = int(start / SR / HOP_S)
        f1 = int(min(len(x), start + win) / SR / HOP_S)
        seg = speech[f0:f1]
        if len(seg) == 0 or seg.mean() < min_ratio:
            continue
        embs.append(embed(x[start:start + win]))
        centers.append((f0 + f1) // 2)
    if not embs:
        return np.array([], dtype=int), np.zeros((0, 1))
    return np.array(centers), _norm(np.array(embs))


# ------------------------------------------------------------------ референсы
def _load_file(path):
    import librosa
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y.astype(np.float32)


def _collect_ref(audio, folder, embed, vad_db):
    """Возвращает центроид голоса из AUDIO и/или папки (файл или каталог) либо None."""
    clips = []
    if audio is not None:
        clips.append(_mono16(audio["waveform"], int(audio["sample_rate"])))
    folder = (folder or "").strip().strip('"')
    if folder:
        if os.path.isdir(folder):
            for f in sorted(os.listdir(folder)):
                if f.lower().endswith(AUDIO_EXT):
                    clips.append(_load_file(os.path.join(folder, f)))
        elif os.path.isfile(folder):
            clips.append(_load_file(folder))
        else:
            raise FileNotFoundError(f"Не найден путь с образцами голоса: {folder}")
    vecs, waves = [], []
    for c in clips:
        sp = _energy_vad(c, vad_db)
        if not sp.any():
            sp = np.ones(int(len(c) / SR / HOP_S) + 1, dtype=bool)
        for a, b in _runs(sp):  # только речь, для образца TSE
            waves.append(c[int(a * HOP_S * SR):int(b * HOP_S * SR)])
        centers, e = _window_embeddings(c, sp, embed, 1.2, 0.6)
        if len(e) == 0 and len(c) > 0.3 * SR:  # образец короче окна
            e = _norm(np.array([embed(c)]))
        if len(e):
            vecs.append(e)
    if not vecs:
        return None, None
    return _norm(np.concatenate(vecs).mean(0)), (np.concatenate(waves) if waves else None)


# -------------------------------------------------------------------- анализ
def _analyze(x, speech, embed, cents, thr, win_s, hop_s, smooth_ms, min_seg_s):
    """Возвращает masks [2, n] и покадровое сходство с референсами [2, n] (или нули)."""
    n = len(speech)
    centers, embs = _window_embeddings(x, speech, embed, win_s, hop_s)
    sim_frames = np.zeros((2, n), dtype=np.float32)
    if len(embs) == 0:
        return np.zeros((2, n), dtype=bool), sim_frames, [None, None]

    have = [c is not None for c in cents]
    if any(have):
        sims = np.stack([embs @ c if c is not None else np.full(len(embs), -1.0) for c in cents])
        if all(have):
            cls = sims.argmax(0)
            cls[sims.max(0) < thr] = 2          # неизвестный голос -> глушим везде
        else:
            t = have.index(True)                 # единственный референс
            cls = np.where(sims[t] >= thr, t, 1 - t)  # остальные голоса = «остальное»
    else:
        from sklearn.cluster import KMeans
        if len(embs) < 2:
            cls = np.zeros(len(embs), dtype=int)
        else:
            cls = KMeans(2, n_init=10, random_state=0).fit_predict(embs)
        sims = None
    auto = [_norm(embs[cls == k].mean(0)) if (cls == k).any() else None for k in (0, 1)]

    votes = np.zeros((3, n), dtype=np.float32)
    wsum = np.zeros(n, dtype=np.float32)
    simsum = np.zeros((2, n), dtype=np.float32)
    hw, hh = int(win_s / HOP_S / 2), max(1, int(hop_s / HOP_S / 2))
    for i, (c, lab) in enumerate(zip(centers, cls)):
        votes[lab, max(0, c - hw):c + hw] += 0.3
        votes[lab, max(0, c - hh):c + hh] += 1.0
        if sims is not None:
            wsum[max(0, c - hh):c + hh] += 1
            for k in range(2):
                simsum[k, max(0, c - hh):c + hh] += sims[k, i]
    if sims is not None:
        sim_frames = simsum / np.maximum(wsum, 1)

    k = max(1, int(smooth_ms / 1000 / HOP_S))
    votes = uniform_filter1d(votes, size=k, axis=1, mode="nearest")
    valid = votes.sum(0) > 1e-6
    labels = _fill_nearest(votes.argmax(0), valid)
    labels = _merge_short_runs(labels, int(min_seg_s / HOP_S))
    return np.stack([speech & (labels == 0), speech & (labels == 1)]), sim_frames, auto


# ------------------------------------------------------------ применение маски
def _apply_mask(wf, sr, frame_mask, pad_ms, fade_ms, mute_db):
    T = wf.shape[-1]
    m = frame_mask.copy()
    pad = int(pad_ms / 1000 / HOP_S)
    if pad > 0:
        m = np.convolve(m.astype(np.float32), np.ones(2 * pad + 1), mode="same") > 0
    idx = np.minimum((np.arange(T) / sr / HOP_S).astype(int), len(m) - 1)
    g = m[idx].astype(np.float32)
    fl = int(fade_ms / 1000 * sr)
    if fl > 1:
        g = uniform_filter1d(g, size=fl, mode="nearest")
    floor = 10 ** (mute_db / 20) if mute_db > -89 else 0.0
    g = floor + (1 - floor) * g
    return wf * torch.from_numpy(g).to(wf.dtype)[None, None, :]


def _segments(masks, sim):
    out = []
    for k in range(2):
        for s, e in _runs(masks[k]):
            seg = {"speaker": k + 1, "start": round(float(s) * HOP_S, 3), "end": round(float(e) * HOP_S, 3)}
            if sim[k].any():
                seg["similarity"] = round(float(sim[k][s:e].mean()), 3)
            out.append(seg)
    return sorted(out, key=lambda d: d["start"])


def _write_wav(path, audio):
    w = audio["waveform"][0].cpu().numpy()
    wavfile.write(path, int(audio["sample_rate"]), (np.clip(w, -1, 1).T * 32767).astype(np.int16))


# ------------------------------------------------------------------------ ноды
class SpeakerSplitMute:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "backend": (["resemblyzer", "ecapa"], {"default": "resemblyzer"}),
                "denoise": (["noisereduce", "dns64", "off"], {"default": "noisereduce"}),
                "denoise_strength": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.05}),
                "output_source": (["denoised", "original"], {"default": "denoised"}),
                "match_threshold": ("FLOAT", {"default": 0.70, "min": 0.1, "max": 0.99, "step": 0.01}),
                "vad_threshold_db": ("FLOAT", {"default": -35.0, "min": -60.0, "max": -10.0, "step": 1.0}),
                "window_s": ("FLOAT", {"default": 1.2, "min": 0.4, "max": 3.0, "step": 0.1}),
                "hop_s": ("FLOAT", {"default": 0.3, "min": 0.1, "max": 1.0, "step": 0.05}),
                "smooth_ms": ("INT", {"default": 300, "min": 0, "max": 2000, "step": 50}),
                "min_segment_s": ("FLOAT", {"default": 0.4, "min": 0.1, "max": 3.0, "step": 0.05}),
                "pad_ms": ("INT", {"default": 80, "min": 0, "max": 500, "step": 10}),
                "fade_ms": ("INT", {"default": 15, "min": 0, "max": 100, "step": 5}),
                "mute_db": ("FLOAT", {"default": -90.0, "min": -90.0, "max": 0.0, "step": 1.0}),
                "swap_speakers": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "ref1_audio": ("AUDIO",),
                "ref2_audio": ("AUDIO",),
                "ref1_folder": ("STRING", {"default": ""}),
                "ref2_folder": ("STRING", {"default": ""}),
                "tse": ("TSE_CONFIG",),
                "save_wav": ("BOOLEAN", {"default": False}),
                "filename_prefix": ("STRING", {"default": "speaker_split/clip"}),
            },
        }

    RETURN_TYPES = ("AUDIO", "AUDIO", "STRING")
    RETURN_NAMES = ("audio_speaker1", "audio_speaker2", "segments_json")
    FUNCTION = "run"
    CATEGORY = "audio/speaker"

    def run(self, audio, backend, denoise, denoise_strength, output_source, match_threshold,
            vad_threshold_db, window_s, hop_s, smooth_ms, min_segment_s, pad_ms, fade_ms,
            mute_db, swap_speakers, ref1_audio=None, ref2_audio=None, ref1_folder="",
            ref2_folder="", tse=None, save_wav=False, filename_prefix="speaker_split/clip"):
        wf, sr = audio["waveform"], int(audio["sample_rate"])
        den = _denoise(wf, sr, denoise, denoise_strength)

        x = _mono16(den, sr)
        n = int(len(x) / SR / HOP_S) + 1
        speech = _energy_vad(x, vad_threshold_db)
        speech = np.pad(speech, (0, max(0, n - len(speech))))[:n]

        embed = _get_embedder(backend)
        r1 = _collect_ref(ref1_audio, ref1_folder, embed, vad_threshold_db)
        r2 = _collect_ref(ref2_audio, ref2_folder, embed, vad_threshold_db)
        cents, enrolls = [r1[0], r2[0]], [r1[1], r2[1]]
        refs_given = any(c is not None for c in cents)
        masks, sim, auto = _analyze(x, speech, embed, cents, match_threshold,
                                    window_s, hop_s, smooth_ms, min_segment_s)

        perm = [0, 1]
        if not refs_given:  # без образцов: спикер 1 = тот, кто заговорил первым
            first = [np.argmax(m) if m.any() else 10 ** 9 for m in masks]
            if first[1] < first[0]:
                perm = [1, 0]
        if swap_speakers:
            perm = perm[::-1]
        masks, sim = masks[perm], sim[perm]
        tcents = [(cents if refs_given else auto)[i] for i in perm]
        enrolls = [enrolls[i] for i in perm] if refs_given else [None, None]
        src = den if output_source == "denoised" else wf

        gates, outs = [masks[0], masks[1]], [None, None]
        if tse is not None and tse.get("enabled", True):
            outs, act = run_tse(tse, src[0].cpu().numpy().astype(np.float32), sr, masks, speech,
                                tcents, enrolls, x, sim, embed)
            for k in range(2):
                if act[k] is not None:
                    gates[k] = masks[k] | act[k]

        audios = []
        for k in range(2):
            base = src if outs[k] is None else torch.from_numpy(outs[k])[None].to(src.dtype)
            audios.append({"waveform": _apply_mask(base, sr, gates[k], pad_ms, fade_ms, mute_db),
                           "sample_rate": sr})
        info = json.dumps(_segments(np.stack(gates), sim), ensure_ascii=False, indent=1)

        if save_wav:
            base_path = os.path.join(folder_paths.get_output_directory(), filename_prefix)
            os.makedirs(os.path.dirname(base_path), exist_ok=True)
            _write_wav(base_path + "_speaker1.wav", audios[0])
            _write_wav(base_path + "_speaker2.wav", audios[1])
        return (audios[0], audios[1], info)


class SpeakerTSESettings:
    """Настройки Target Speaker Extraction; подключается ко входу `tse` основной ноды."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "enabled": ("BOOLEAN", {"default": True}),
            "backend": (["sepformer", "wesep"], {"default": "sepformer"}),
            "sepformer_model": (SEPFORMER_MODELS, {"default": "sepformer-whamr"}),
            "wesep_model": ("STRING", {"default": "english"}),
            "region": (["own_segments", "all_speech"], {"default": "own_segments"}),
            "apply_to": (["both", "speaker1", "speaker2"], {"default": "both"}),
            "output_mode": (["mask_on_original", "separated"], {"default": "mask_on_original"}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            "trigger_similarity": ("FLOAT", {"default": 1.0, "min": 0.2, "max": 1.0, "step": 0.01}),
            "min_similarity": ("FLOAT", {"default": 0.45, "min": 0.0, "max": 0.95, "step": 0.01}),
            "low_similarity_action": (["mute", "passthrough"], {"default": "mute"}),
            "mask_power": ("FLOAT", {"default": 2.0, "min": 0.5, "max": 4.0, "step": 0.1}),
            "mask_floor_db": ("FLOAT", {"default": -40.0, "min": -80.0, "max": -10.0, "step": 1.0}),
            "gate_db": ("FLOAT", {"default": -30.0, "min": -50.0, "max": -5.0, "step": 1.0}),
            "presence_db": ("FLOAT", {"default": -15.0, "min": -40.0, "max": 0.0, "step": 1.0}),
            "context_s": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 2.0, "step": 0.1}),
            "chunk_s": ("FLOAT", {"default": 10.0, "min": 3.0, "max": 30.0, "step": 1.0}),
            "overlap_s": ("FLOAT", {"default": 1.0, "min": 0.2, "max": 3.0, "step": 0.1}),
            "enroll_s": ("FLOAT", {"default": 10.0, "min": 3.0, "max": 30.0, "step": 1.0}),
            "device": (["auto", "cpu", "cuda"], {"default": "auto"}),
        }}

    RETURN_TYPES = ("TSE_CONFIG",)
    RETURN_NAMES = ("tse",)
    FUNCTION = "make"
    CATEGORY = "audio/speaker"

    def make(self, **kw):
        return (dict(kw),)


class SaveAudioWAV:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"audio": ("AUDIO",),
                             "filename_prefix": ("STRING", {"default": "audio/speaker"})}}

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "audio/speaker"

    def save(self, audio, filename_prefix):
        out_dir = folder_paths.get_output_directory()
        full, name, counter, sub, _ = folder_paths.get_save_image_path(filename_prefix, out_dir)
        os.makedirs(full, exist_ok=True)
        fname = f"{name}_{counter:05}_.wav"
        _write_wav(os.path.join(full, fname), audio)
        return {"ui": {"audio": [{"filename": fname, "subfolder": sub, "type": "output"}]}}


NODE_CLASS_MAPPINGS = {
    "SpeakerSplit_Mute": SpeakerSplitMute,
    "SpeakerSplit_TSESettings": SpeakerTSESettings,
    "SpeakerSplit_SaveWAV": SaveAudioWAV,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SpeakerSplit_Mute": "Speaker Split (mute other)",
    "SpeakerSplit_TSESettings": "Speaker TSE Settings",
    "SpeakerSplit_SaveWAV": "Save Audio (WAV) [SpeakerSplit]",
}
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
