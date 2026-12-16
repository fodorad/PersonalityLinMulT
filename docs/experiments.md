# Baselines, eGeMAPS and a WavLM probe

Small experiments around the `wavlm_best-ccc` model. All Big Five, seed 42, one run per
row, test split. Every trained row uses the same recipe (AdamW 5e-3, weight decay 0.05,
cosine schedule with 15% warmup, gradient clip 1.0, early stopping on `valid/mean_ccc`,
batch 256 effective). Only the loss or the input differs, as stated per row;
`wavlm_best-l1` also early-stops and selects its checkpoint on `valid/mean_one_minus_mae`.

Every trained row is a published, ready-to-use model (its id in the first column): the
weights, ONNX graphs and `egemaps_zscore.json` are in the HF model repo, and the eGeMAPS
models extract their features from raw audio with openSMILE at inference time. The
eGeMAPS rows train on `fi_audio-only.h5` (WavLM + eGeMAPS), published beside `fi.h5`
in the HF dataset repo: `make pull-fi-audio-only-h5`.

## Results

| Row | Input | Loss | 1-MAE | CCC | Pearson r | std_ratio |
| --- | --- | --- | --- | --- | --- | --- |
| `avt_best-ccc` | all 7 features | ccc+l1 | 0.9074 | 0.6901 | 0.7086 | 0.9924 |
| `wavlm_best-ccc` | WavLM layer 9 | ccc | 0.8918 | 0.5604 | 0.5609 | 1.0013 |
| `wavlm_best-l1` | WavLM layer 9 | l1 | 0.9026 | 0.4908 | 0.5551 | 0.6106 |
| `wavlm-egemaps_ccc` | WavLM + eGeMAPS LLD | ccc | 0.8856 | 0.5543 | 0.5600 | 1.0929 |
| `egemaps_ccc` | eGeMAPS LLD | ccc | 0.8710 | 0.4908 | 0.5062 | 1.1519 |
| `egemaps_l1` | eGeMAPS LLD | l1 | 0.8973 | 0.4461 | 0.4932 | 0.6378 |
| random input | N(0, 1) noise, resampled every access | l1 | 0.8810 | 0.0005 | 0.0039 | 0.0657 |
| train mean | constant | none | 0.8814 | 0.0000 | n/a | 0.0000 |

* **Train-mean.** The constant prediction has zero variance, so Pearson r is
  0/0 (undefined) and CCC is exactly 0. Its 1-MAE of 0.8814 is the number any
  model has to beat, and it is why 1-MAE alone is a weak metric here.
* **Random input.** With an input unrelated to the target the network converges to
  the mean: 1-MAE 0.8810, CCC about 0, predictions with 6.6% of the target spread.
* **eGeMAPS, loss comparison.** The same input and model, trained with `l1` or `ccc`,
  lands in different places: `l1` gives the best 1-MAE (0.8973, above WavLM) but
  under-spread predictions (std_ratio 0.64), while `ccc` gives higher correlation
  (0.4908) but over-spread predictions (std_ratio 1.15, negative R2). The loss decides
  which part of the target distribution the model reproduces.
* **WavLM, loss comparison.** The same pattern on WavLM: `l1` (`wavlm_best-l1`) reaches
  the best audio-only 1-MAE (0.9026) but shrinks predictions toward the mean
  (std_ratio 0.61), and on the extreme L/H classes it recalls only 17% / 16% of
  clips, against 44% / 44% for `ccc` (see the README's Tail metrics).
* **eGeMAPS vs WavLM.** Low-level prosodic and spectral descriptors carry
  signal (CCC 0.49) but clearly less than WavLM (0.56).
* **Fusion.** Adding eGeMAPS to WavLM (`LinMulT`, two streams) does not help: CCC 0.5543
  vs 0.5604 for WavLM alone, and 1-MAE 0.8856 vs 0.8918. With one seed per row the small
  drop is within run-to-run noise, so the safe reading is "no gain". Together with the probe
  below, this says the eGeMAPS information is largely contained in WavLM rather than
  complementary to it.

## Linear probe: can WavLM reconstruct eGeMAPS?

Ridge regression (closed form, penalty chosen on validation) from the 768-d WavLM
layer-9 frame to the 25 z-scored eGeMAPS LLDs. eGeMAPS (100 Hz) is average-pooled
2:1 to WavLM's 50 Hz; padding is masked, unvoiced frames are kept. Test split.

| Probe | Train clips | Mean R2 | Mean r |
| --- | --- | --- | --- |
| train mean (control) | all | -0.0001 | 0.000 |
| WavLM layer 9 → eGeMAPS | all | 0.380 | 0.586 |
| WavLM layer 9 → eGeMAPS | 1000 | 0.376 | 0.582 |
| random-init WavLM → eGeMAPS | 1000 | 0.278 | 0.487 |
| eGeMAPS → WavLM layer 9 (reverse) | all | 0.036 | 0.176 |

* WavLM linearly recovers a substantial part of eGeMAPS (R2 0.38), and the
  1000-clip subset gives the same number as the full train set.
* An untrained, randomly initialised WavLM already reaches 0.28, so the
  trained model's own contribution is the gap above that (about +0.10).
* The reverse direction is weak (R2 0.04): 25 hand-designed descriptors explain
  almost none of WavLM's 768 dimensions. WavLM contains much of eGeMAPS and a lot more.

### Per-LLD test R2

| LLD | WavLM (all train) | WavLM (1000 clips) | random-init (1000 clips) |
| --- | --- | --- | --- |
| `mfcc1_sma3` | 0.698 | 0.695 | 0.482 |
| `mfcc2_sma3` | 0.666 | 0.661 | 0.423 |
| `mfcc3_sma3` | 0.630 | 0.626 | 0.236 |
| `Loudness_sma3` | 0.561 | 0.556 | 0.558 |
| `mfcc4_sma3` | 0.557 | 0.554 | 0.333 |
| `alphaRatio_sma3` | 0.555 | 0.550 | 0.559 |
| `hammarbergIndex_sma3` | 0.543 | 0.538 | 0.460 |
| `F1amplitudeLogRelF0_sma3nz` | 0.520 | 0.518 | 0.413 |
| `F2amplitudeLogRelF0_sma3nz` | 0.514 | 0.513 | 0.406 |
| `F3amplitudeLogRelF0_sma3nz` | 0.506 | 0.504 | 0.398 |
| `HNRdBACF_sma3nz` | 0.498 | 0.495 | 0.362 |
| `slope500-1500_sma3` | 0.494 | 0.490 | 0.276 |
| `F0semitoneFrom27.5Hz_sma3nz` | 0.494 | 0.491 | 0.396 |
| `spectralFlux_sma3` | 0.360 | 0.355 | 0.345 |
| `logRelF0-H1-A3_sma3nz` | 0.360 | 0.357 | 0.251 |
| `slope0-500_sma3` | 0.317 | 0.307 | 0.475 |
| `F1bandwidth_sma3nz` | 0.275 | 0.270 | 0.175 |
| `shimmerLocaldB_sma3nz` | 0.206 | 0.203 | 0.126 |
| `F2bandwidth_sma3nz` | 0.201 | 0.198 | 0.069 |
| `F2frequency_sma3nz` | 0.118 | 0.110 | 0.049 |
| `F3frequency_sma3nz` | 0.109 | 0.101 | 0.034 |
| `F3bandwidth_sma3nz` | 0.099 | 0.096 | 0.020 |
| `F1frequency_sma3nz` | 0.077 | 0.072 | 0.043 |
| `logRelF0-H1-H2_sma3nz` | 0.076 | 0.074 | 0.041 |
| `jitterLocal_sma3nz` | 0.056 | 0.054 | 0.025 |

## Clip length: masking the input window

FI clips are ~15 s. How much accuracy is left when a model only sees a shorter clip? Models are **not retrained**: the test split is scored once per window size N = 15 ... 1 s with the rest of the input masked (features zeroed, mask `False`).

- **E1 `head`**: keep the first N s, mask the end.
- **E2 `center`**: keep the middle N s, mask start and end.
- Frame features keep `round(rate_hz * N)` frames. Text (AVT) is token-level with no timestamps, so it keeps the fraction N/15 of each clip's real tokens (head or middle): approximate.
- Metrics: mean over the 5 traits of 1-MAE, CCC, Pearson r and std ratio (prediction / target spread, ideal 1.0; per-trait values in `results/FI/bigfive/window_sweep.json`). Train-mean baseline 1-MAE = 0.8814.
- N = 15 reproduces the pretrained-model tables (sanity check).

Reproduce: `make window-report`.

![CCC vs window](assets/window_sweep_ccc.png)
![1-MAE vs window](assets/window_sweep_one_minus_mae.png)
![Pearson r vs window](assets/window_sweep_pearson_r.png)
![std ratio vs window](assets/window_sweep_std_ratio.png)

Per-model figures: `assets/window_sweep_<model>_{E1,E2}.png`.

### wavlm_best-ccc

| Window (s) | 1-MAE E1 | 1-MAE E2 | CCC E1 | CCC E2 |
| ---: | ---: | ---: | ---: | ---: |
| 15 | 0.8918 | 0.8918 | 0.5604 | 0.5604 |
| 14 | 0.8912 | 0.8909 | 0.5586 | 0.5555 |
| 13 | 0.8905 | 0.8901 | 0.5579 | 0.5513 |
| 12 | 0.8891 | 0.8888 | 0.5502 | 0.5468 |
| 11 | 0.8872 | 0.8876 | 0.5443 | 0.5401 |
| 10 | 0.8853 | 0.8857 | 0.5367 | 0.5320 |
| 9 | 0.8829 | 0.8834 | 0.5303 | 0.5162 |
| 8 | 0.8805 | 0.8806 | 0.5214 | 0.5020 |
| 7 | 0.8771 | 0.8780 | 0.5117 | 0.4914 |
| 6 | 0.8717 | 0.8741 | 0.4905 | 0.4704 |
| 5 | 0.8640 | 0.8697 | 0.4704 | 0.4532 |
| 4 | 0.8531 | 0.8632 | 0.4385 | 0.4364 |
| 3 | 0.8380 | 0.8539 | 0.3975 | 0.4076 |
| 2 | 0.8167 | 0.8418 | 0.3408 | 0.3742 |
| 1 | 0.7735 | 0.8083 | 0.2398 | 0.2718 |

### egemaps_ccc

| Window (s) | 1-MAE E1 | 1-MAE E2 | CCC E1 | CCC E2 |
| ---: | ---: | ---: | ---: | ---: |
| 15 | 0.8710 | 0.8710 | 0.4908 | 0.4908 |
| 14 | 0.8704 | 0.8699 | 0.4886 | 0.4848 |
| 13 | 0.8702 | 0.8692 | 0.4870 | 0.4817 |
| 12 | 0.8691 | 0.8677 | 0.4793 | 0.4775 |
| 11 | 0.8682 | 0.8661 | 0.4742 | 0.4700 |
| 10 | 0.8683 | 0.8639 | 0.4733 | 0.4571 |
| 9 | 0.8668 | 0.8613 | 0.4674 | 0.4373 |
| 8 | 0.8641 | 0.8589 | 0.4623 | 0.4237 |
| 7 | 0.8627 | 0.8575 | 0.4634 | 0.4155 |
| 6 | 0.8612 | 0.8558 | 0.4589 | 0.4013 |
| 5 | 0.8585 | 0.8531 | 0.4518 | 0.3826 |
| 4 | 0.8539 | 0.8483 | 0.4314 | 0.3626 |
| 3 | 0.8483 | 0.8391 | 0.4081 | 0.3228 |
| 2 | 0.8368 | 0.8222 | 0.3416 | 0.2646 |
| 1 | 0.7991 | 0.7898 | 0.2446 | 0.1749 |

### avt_best-ccc

| Window (s) | 1-MAE E1 | 1-MAE E2 | CCC E1 | CCC E2 |
| ---: | ---: | ---: | ---: | ---: |
| 15 | 0.9074 | 0.9074 | 0.6901 | 0.6901 |
| 14 | 0.9056 | 0.9062 | 0.6830 | 0.6861 |
| 13 | 0.9031 | 0.9056 | 0.6745 | 0.6842 |
| 12 | 0.8984 | 0.9050 | 0.6561 | 0.6838 |
| 11 | 0.8918 | 0.9039 | 0.6319 | 0.6812 |
| 10 | 0.8832 | 0.9023 | 0.6030 | 0.6768 |
| 9 | 0.8725 | 0.9009 | 0.5737 | 0.6720 |
| 8 | 0.8655 | 0.8988 | 0.5734 | 0.6645 |
| 7 | 0.8351 | 0.8967 | 0.5305 | 0.6574 |
| 6 | 0.8322 | 0.8941 | 0.5228 | 0.6486 |
| 5 | 0.8267 | 0.8907 | 0.5124 | 0.6365 |
| 4 | 0.8219 | 0.8881 | 0.5030 | 0.6321 |
| 3 | 0.8144 | 0.8834 | 0.4835 | 0.6173 |
| 2 | 0.8050 | 0.8734 | 0.4576 | 0.5894 |
| 1 | 0.7721 | 0.8500 | 0.3969 | 0.5333 |

### Findings

- Accuracy falls smoothly, no cliff. 15 s to 8 s costs CCC 0.04 (wavlm, 0.560 to 0.521), 0.03 (egemaps, 0.491 to 0.462) and 0.03 (AVT center, 0.690 to 0.665).
- Below ~5 s CCC drops fast; at 1 s it is ~0.24 (wavlm, egemaps) and 0.40 / 0.53 (AVT head / center).
- 1-MAE hides the loss: wavlm falls under the train-mean baseline (0.8814) at <= 7 s, and egemaps is under it even at 15 s (0.871, an L1-style metric rewards shrinking to the mean). Read CCC.
- AVT is the most robust, mainly with a centered window: CCC 0.66 at 7 s, 0.53 at 1 s, 1-MAE above the baseline down to 3 s. Head-only AVT loses much more (0.57 at 8 s); part of that is the crude token-fraction text cut (E1 has a step at 7-8 s).
- Audio models (wavlm, egemaps): head and center are close for wavlm; egemaps is worse with a centered window (the head carries more for it).
- Pearson r drops much less than CCC (AVT: 0.71 at 15 s, 0.62 at 1 s): ranking stays good, what breaks is scale and calibration. The std ratio shows it: it rises from ~1.0 at 15 s to ~1.6-1.8 at 1 s, so short clips make predictions too spread out, not collapsed (AVT head: step at 7-8 s from the token cut).
- **Recommendation:** >= 8 s keeps the loss small for every model (AVT: center-like input; head-only AVT already loses 0.12 CCC at 8 s). 5 s is a floor (CCC loss 0.04-0.09); below 3 s predictions are unreliable. Prefer `avt_best-ccc` for short clips.

