# ComfyUI-SpeakerSplit

Split an audio file between **two speakers by voice timbre** and get two WAV-ready tracks of the
**same length as the input**: in each track only one speaker is audible, the other is muted.
Built for lip-sync / talking-head pipelines that need one clean track per character.

* **No tokens, no registration** – embeddings come from `resemblyzer` (weights ship inside the pip
  package) or `speechbrain/ecapa` (public model). No Hugging Face gated models.
* **Reference voice samples** – give 1–2 voice samples (AUDIO input or a file/folder path); every
  window of the recording is matched to them, unknown voices are muted.
  One sample = "extract this person, rest goes to the other output".
* **Noisy rooms** – optional denoising (`noisereduce`, or `dns64` from `denoiser`).
* **Target Speaker Extraction (optional)** – `Speaker TSE Settings` node: removes a *second voice
  that talks at the same time* using SpeechBrain SepFormer (+ reference matching) or WeSep.
  A soft mask is applied to the original full-band signal, so quality / sample rate are preserved.
* **Save Audio (WAV)** node (the stock SaveAudio cannot write WAV).

## Nodes (category `audio/speaker`)

| Node | Purpose |
|---|---|
| Speaker Split (mute other) | diarization + muting, outputs `audio_speaker1`, `audio_speaker2`, `segments_json` |
| Speaker TSE Settings | optional TSE config, connect to the `tse` input |
| Save Audio (WAV) [SpeakerSplit] | write any AUDIO to a 16-bit WAV |

## Install

ComfyUI-Manager / `comfy node install speaker-split-tse`, or:

```
cd ComfyUI/custom_nodes
git clone https://github.com/<YOUR_GITHUB_USER>/ComfyUI-SpeakerSplit
pip install -r ComfyUI-SpeakerSplit/requirements.txt
```
Windows: if `resemblyzer` fails to build `webrtcvad`, run `pip install webrtcvad-wheels` first.
Optional: `speechbrain` (TSE `sepformer`, `ecapa` embeddings), `denoiser` (`dns64`),
`wesep` (TSE `wesep`).

## Tips

* `match_threshold`: ~0.70 for `resemblyzer`, ~0.45 for `ecapa`. Check `similarity` in `segments_json`.
* Noisy hall: `denoise=noisereduce|dns64`, one reference sample, TSE `sepformer-whamr`,
  `output_mode=mask_on_original`.
* TSE `region=all_speech` finds the target even where diarization gave the segment to someone else.

## Limits

Without the TSE node this is diarization + muting: where two people talk at once, both are audible
inside that interval. SepFormer separates at most 2/3 voices. TSE models are downloaded at first
use and keep their own licenses. Speaker embeddings are for matching, **not** for identity verification.

## Русский

Нода делит аудио на двух спикеров по тембру и отдаёт две дорожки той же длины: в каждой слышен
один спикер, другой заглушён. Без токенов и регистрации; поддерживает образцы голоса, шумоподавление
и опциональное вычитание перекрывающегося голоса (TSE). Подробности параметров — в подсказках нод.

## License
MIT (see `LICENSE`). Third-party models/packages keep their own licenses.
