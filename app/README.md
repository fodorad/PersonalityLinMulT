---
title: PersonalityLinMulT Big Five
emoji: 🎭
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 6.22.0
app_file: app.py
pinned: false
license: mit
short_description: Big Five apparent-personality prediction from audio or video
python_version: "3.12"
---

# PersonalityLinMulT — Big Five apparent-personality demo

Predict the Big Five personality traits (openness, conscientiousness,
extraversion, agreeableness, emotional stability) from a short clip, using
any of the six models trained in
[**PersonalityLinMulT**](https://github.com/fodorad/PersonalityLinMulT) on
the ChaLearn First Impressions V2 dataset (test metrics, including the
low/mid/high tail metrics, are in its README's *Pretrained models* table):

| model | input | architecture |
| --- | --- | --- |
| `avt_best-ccc` | video: audio + frames + faces + text | LinMulT, all 7 features |
| `wavlm_best-ccc` | audio or video | LinT, WavLM, CCC loss |
| `wavlm_best-l1` | audio or video | LinT, WavLM, L1 loss |
| `wavlm-egemaps_ccc` | audio or video | LinMulT, WavLM + eGeMAPS |
| `egemaps_ccc` | audio or video | LinT, eGeMAPS, CCC loss |
| `egemaps_l1` | audio or video | LinT, eGeMAPS, L1 loss |

Pick a **model** and a **backend** from the two dropdowns, then upload a
clip. A video's audio track is extracted automatically (mono 44.1 kHz,
matching training).

- The audio-only models support both `pytorch` (`torch`/`lightning`, manual
  feature extraction) and `onnx` (`onnxruntime`, the full decode → WavLM /
  eGeMAPS (openSMILE) → model pipeline in one call).
- `avt_best-ccc` is **ONNX only**: its full pipeline
  (`predict_from_media`) runs face detection/tracking, six ONNX feature
  extractors, and the trained LinMulT head, with an optional transcript
  field — leave it blank to transcribe with Whisper automatically, or check
  "skip text" to predict from audio/video alone.

Every model downloads from the same public
[HF Hub model repo](https://huggingface.co/fodorad/personalitylinmult-fi-models),
so this Space and `pip install personalitylinmult[onnx]` share one loading
mechanism. The progress log below the upload box reports each stage's
wall-clock time.

> These are apparent-personality *perception* models: they predict how a panel of
> annotators rated a person from a short clip, not any ground truth about the
> person. Use accordingly.
