# Visual Ensemble Deepfake

Video deepfake detection with an ensemble of three CNNs (XceptionNet, MesoNet, CapsNet), a Flask
demo app, and cross-dataset tests on DFDC and FaceForensics++.

For each video the app takes the largest face in 100 evenly spaced frames (InsightFace `buffalo_l`),
scores every face crop with the three CNNs, averages the frame scores per model, and combines the
three video scores with fixed weights. Every score is **P(fake)**: real = 0, fake = 1.

![Test AUC](reports/fig/fig1_auc.png)

## Contents

1. [Results](#results)
2. [Training and testing curves](#training-and-testing-curves)
3. [Model versions](#model-versions)
4. [Datasets](#datasets)
5. [Kaggle notebooks](#kaggle-notebooks)
6. [Repository layout](#repository-layout)
7. [Run the demo](#run-the-demo)
8. [Reproduce training and tests](#reproduce-training-and-tests)
9. [Limitations and next steps](#limitations-and-next-steps)

## Results

### Ensemble, video level

| Test set | Videos (real / fake) | Version | AUC [95% CI] | Accuracy | Fakes caught | Reals passed |
|---|---|---|---|---|---|---|
| Celeb-DF v2 test (identity split) | 80 / 200 | v2 | 0.984 [0.971, 0.994] | 92.5% | 184 / 200 | 75 / 80 |
| Celeb-DF v2 test (identity split) | 80 / 200 | **v3** | **0.986** [0.964, 0.998] | **94.6%** | 187 / 200 | 78 / 80 |
| DFDC part 5 (never trained on) | 328 / 328 | v2 | 0.681 [0.652, 0.710] | 50.0% | 0 / 328 | 328 / 328 |
| DFDC part 5 (never trained on) | 328 / 328 | **v3** | **0.876** [0.853, 0.899] | **79.0%** | 236 / 328 | 282 / 328 |
| FaceForensics++ C23 (never trained on) | 200 / 200 | v2 | 0.612 | 52.2% | 11 / 200 | 198 / 200 |
| FaceForensics++ C23 (never trained on) | 200 / 200 | v3 | 0.580 [0.547, 0.614] | 57.0% | 51 / 200 | 177 / 200 |

* Thresholds: v2 = 0.50, v3 = 0.65. Both were fixed on validation data before any test was run.
* 95% CIs are bootstraps of the AUC (2,000 resamples). On DFDC and FF++ each real video is resampled together with its fakes (cluster bootstrap by source video); on Celeb-DF videos are resampled one by one.
* DFDC part 5 is **paired**: every real clip comes with one fake made from it. FF++ uses 200 real videos and 200 fakes, 40 from each of its 5 methods.
* v3 lifts DFDC AUC from 0.681 to 0.876, and Celeb-DF stays as good or better. FF++ does not improve (the CIs overlap), so it is the main target for v4.

### Per model, video AUC

| Model | Input | Celeb-DF test v2 → v3 | DFDC part 8 (val) v2 → v3 | DFDC part 5 v2 → v3 | FF++ C23 v2 → v3 |
|---|---|---|---|---|---|
| XceptionNet | 224 px, [-1, 1] | 0.985 → 0.984 | 0.759 → 0.917 | 0.673 → 0.870 | 0.596 → 0.575 |
| MesoNet (Meso-4) | 224 px, [0, 1] | 0.912 → 0.936 | 0.782 → 0.882 | 0.664 → 0.738 | 0.579 → 0.560 |
| CapsNet | 128 px, [0, 1] | 0.945 → 0.938 | 0.791 → 0.806 | 0.665 → 0.716 | 0.585 → 0.576 |

### v2 per model on Celeb-DF test (frames and videos, threshold 0.5)

| Model | Frame AUC | Frame accuracy | Video AUC | Video accuracy | Fakes caught | Reals passed |
|---|---|---|---|---|---|---|
| XceptionNet | 0.962 | 89.9% | 0.985 | 95.4% | 194 / 200 | 73 / 80 |
| CapsNet | 0.920 | 82.0% | 0.945 | 83.2% | 162 / 200 | 71 / 80 |
| MesoNet | 0.888 | 75.7% | 0.912 | 73.9% | 132 / 200 | 75 / 80 |

### v3 per model on validation and Celeb-DF test (videos, threshold 0.5)

| Model | Epochs run | Celeb-DF test AUC / acc | DFDC part 8 val AUC / acc |
|---|---|---|---|
| XceptionNet | 3 | 0.984 / 95.7% | 0.917 / 69.4% |
| MesoNet | 6 | 0.936 / 86.8% | 0.882 / 79.1% |
| CapsNet | 5 | 0.938 / 89.3% | 0.806 / 68.4% |

The v3 ensemble weights (XceptionNet 0.5, MesoNet 0.5, CapsNet 0) and its threshold of 0.65 were
chosen on validation only (balanced accuracy 0.884, AUC 0.960); the search gave CapsNet a weight of 0.
The weights for each version live in
[`ensemble_config.py`](ensemble_config.py).

### Demo check

18 random test videos (6 each from Celeb-DF, DFDC and FF++) were sent through the running web app:
16 were classified correctly (DFDC 6/6, Celeb-DF 6/6, FF++ 4/6). App scores were within 0.06 of the
Kaggle scores, and each video took 6–15 s on an Apple-silicon laptop.

## Training and testing curves

**v3 fine-tuning, per epoch.** Early stopping on validation AUC restores the best epoch.

![v3 training curves](reports/fig/fig5_v3_training_curves.png)

**v2 training, per model** (Celeb-DF identity split; saved by the v2 notebooks):

| XceptionNet | MesoNet | CapsNet |
|---|---|---|
| ![](kaggle_v2/xception/xception_training.png) | ![](kaggle_v2/mesonet/mesonet_training.png) | ![](kaggle_v2/capsnet/capsnet_training.png) |

**ROC curves on the three test sets (ensemble, v2 vs v3):**

![ROC curves](reports/fig/fig2_roc.png)

**DFDC part 5 score distributions.** v2 scores every DFDC fake below 0.5, which is why it caught 0 / 328 at that threshold:

![DFDC score distributions](reports/fig/fig3_dfdc_scores.png)

**FF++ C23 by manipulation method:**

![FF++ by method](reports/fig/fig4_ffpp_methods.png)

**v2 ensemble settings on Celeb-DF test:**

![v2 ensemble test](kaggle_v2/ensemble/ensemble_test.png)

## Model versions

| | v2 | v3 (default in the app) |
|---|---|---|
| Training data | Celeb-DF v2, re-split by person (65 / 15 / 20) | v2 weights fine-tuned on Celeb-DF + DFDC parts 4, 6, 7 |
| Validation | Celeb-DF val people | Celeb-DF val people + DFDC part 8 |
| Frames used to train | Celeb-DF frames of train people | 32,604 Celeb-DF + 51,014 DFDC face frames (2,349 DFDC train videos) |
| Ensemble weights (X / M / C) | 0.55 / 0.10 / 0.35 | 0.50 / 0.50 / 0.00 |
| Threshold | 0.50 | 0.65 |
| Optimiser | Adam, early stopping on val AUC, LR reduced on plateau | Same; LR 3e-5 (X), 2e-4 (M), 1e-4 (C) |

**What keeps the tests honest:**

* **Identity split.** No person, and no video of a person, is in more than one of train, val and test. The split is saved in [`kaggle_v2/split_identity.json`](kaggle_v2/split_identity.json) and checked again by v3.
* **People check for DFDC.** DFDC actors can appear in several parts. Any train or val clip whose ArcFace embedding matched a part-5 real clip (cosine > 0.4) was dropped together with its fakes. None matched; the median best match was 0.14.
* **No test-time tuning.** Weights and thresholds were chosen on validation only.
* **Same pipeline everywhere.** The Kaggle tests run the same `ml_pipeline.py` as the app: same face detector, frame count, crop and JPEG round-trip.

## Datasets

| Dataset | Used for | Link |
|---|---|---|
| Celeb-DF v2 | v2 training, val and test; v3 training and val (identity split) | [Official repo](https://github.com/yuezunli/celeb-deepfakeforensics) · Kaggle frame copy used here: [redspidy/celeb-df-balanced](https://www.kaggle.com/datasets/redspidy/celeb-df-balanced) |
| DFDC (Deepfake Detection Challenge) | v3 training (parts 4, 6, 7), validation (part 8), test (part 5) | [Competition](https://www.kaggle.com/competitions/deepfake-detection-challenge) · Parts used here: [anlthms/dfdc-video-faces](https://www.kaggle.com/datasets/anlthms/dfdc-video-faces) · [Meta AI page](https://ai.meta.com/datasets/dfdc/) |
| FaceForensics++ (C23) | Test only, never trained on | [Official repo](https://github.com/ondyari/FaceForensics) · Kaggle copy used here: [xdxd003/ff-c23](https://www.kaggle.com/datasets/xdxd003/ff-c23) |
| 140K Real and Fake Faces | Short warm-up before Celeb-DF in v2 | [xhlulu/140k-real-and-fake-faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces) |

The datasets are not in this repository; accept each dataset's own licence before downloading it.

## Kaggle notebooks

All training and testing ran on Kaggle GPUs. The notebook sources are in this repository, and each folder's
`kernel-metadata.json` lists the inputs that notebook needs.

| Step | Kaggle notebook | Source in this repo |
|---|---|---|
| v2 XceptionNet training | [redspidy/deepfake-v2-xceptionnet-identity-split](https://www.kaggle.com/code/redspidy/deepfake-v2-xceptionnet-identity-split) | [`kaggle_v2/xception/`](kaggle_v2/xception) |
| v2 MesoNet training | [redspidy/deepfake-v2-mesonet-identity-split](https://www.kaggle.com/code/redspidy/deepfake-v2-mesonet-identity-split) | [`kaggle_v2/mesonet/`](kaggle_v2/mesonet) |
| v2 CapsNet training | [redspidy/deepfake-v2-capsnet-identity-split](https://www.kaggle.com/code/redspidy/deepfake-v2-capsnet-identity-split) | [`kaggle_v2/capsnet/`](kaggle_v2/capsnet) |
| v2 ensemble | [redspidy/deepfake-v2-ensemble-results-identity-split](https://www.kaggle.com/code/redspidy/deepfake-v2-ensemble-results-identity-split) | [`kaggle_v2/ensemble/`](kaggle_v2/ensemble) |
| v3-01 DFDC face frames | [redspidy/deepfake-v3-01-dfdc-face-frames](https://www.kaggle.com/code/redspidy/deepfake-v3-01-dfdc-face-frames) | [`kaggle_p1v3/build_full/dfdc_faces/`](kaggle_p1v3/build_full/dfdc_faces) |
| v3-02 XceptionNet fine-tune | [redspidy/deepfake-v3-02-xceptionnet-celeb-df-dfdc](https://www.kaggle.com/code/redspidy/deepfake-v3-02-xceptionnet-celeb-df-dfdc) | [`kaggle_p1v3/build_full/train_xception/`](kaggle_p1v3/build_full/train_xception) |
| v3-02 MesoNet fine-tune | [redspidy/deepfake-v3-02-mesonet-celeb-df-dfdc](https://www.kaggle.com/code/redspidy/deepfake-v3-02-mesonet-celeb-df-dfdc) | [`kaggle_p1v3/build_full/train_mesonet/`](kaggle_p1v3/build_full/train_mesonet) |
| v3-02 CapsNet fine-tune | [redspidy/deepfake-v3-02-capsnet-celeb-df-dfdc](https://www.kaggle.com/code/redspidy/deepfake-v3-02-capsnet-celeb-df-dfdc) | [`kaggle_p1v3/build_full/train_capsnet/`](kaggle_p1v3/build_full/train_capsnet) |
| DFDC part 5 test, v2 | [devanshgupta21/deepfake-v2-dfdc-part5-cross-dataset-test](https://www.kaggle.com/code/devanshgupta21/deepfake-v2-dfdc-part5-cross-dataset-test) | [`kaggle_dfdc/`](kaggle_dfdc) |
| DFDC part 5 test, v3 | [devanshgupta21/deepfake-v3-dfdc-part5-cross-dataset-test](https://www.kaggle.com/code/devanshgupta21/deepfake-v3-dfdc-part5-cross-dataset-test) | [`kaggle_dfdc_v3/`](kaggle_dfdc_v3) |
| FF++ C23 test, v2 + v3 | [devanshgupta21/deepfake-ff-c23-cross-dataset-test](https://www.kaggle.com/code/devanshgupta21/deepfake-ff-c23-cross-dataset-test) | [`kaggle_ffpp/`](kaggle_ffpp) |

The Kaggle notebooks are private for now; the code in this repository is the same code they run.

## Repository layout

```
app.py                  Flask demo: upload a video or image → Real / Fake, per-model scores, frame plot, Results page
ml_pipeline.py          Face detection (InsightFace), frame sampling, the three CNNs, ensemble
ensemble_config.py      Ensemble weights and thresholds for v2 and v3 (one source for app, tests and figures)
results_data.py         Loads the saved test results for the app's Results page
templates/, static/     Web pages and CSS

kaggle_v2/              v2 training (identity split)
  src/                    generator: common.py + one file per model; build.py writes the notebooks
  xception/ mesonet/ capsnet/   notebooks, metrics, val/test video scores, training curves
  ensemble/               ensemble selection on validation, test results
  split_identity.json     the person split
kaggle_p1v3/            v3 fine-tuning on Celeb-DF + DFDC
  src/                    dfdc_faces.py (face frames), train.py (fine-tune), build.py
  build_full/             the generated Kaggle notebooks that were run
  results/                metrics (with per-epoch history), val/test video scores, training logs
kaggle_dfdc/, kaggle_dfdc_v3/, kaggle_ffpp/   cross-dataset test notebooks
evaluation/             eval_dfdc.py, eval_ffpp.py and the saved per-video results and summaries
reports/                make_figures.py (figures 1–4, checks every number against the summaries),
                        plot_training_curves.py (figure 5), fig/
kaggle_v3/, av_pipeline.py   Phase 2, in progress: audio-visual branch (face + voice + fusion)
models/                 put the .keras weights here (see Releases)
```

## Run the demo

```bash
git clone https://github.com/Red-Spidy/Visual-Ensemble-Deepfake.git
cd Visual-Ensemble-Deepfake
pip install -r requirements.txt
```

Download the weights from the [v3.0 release](https://github.com/Red-Spidy/Visual-Ensemble-Deepfake/releases/tag/v3.0)
into `models/`:

```
models/xception_v3.keras   models/mesonet_v3.keras   models/capsnet_v3.keras
```

```bash
python app.py          # open http://127.0.0.1:5050
```

* Port 5050 is used because the macOS AirPlay Receiver already takes 5000.
* Set `DEEPFAKE_MODEL_VERSION=v2` to run the v2 weights (`*_v2.keras`, also in the release).
* Keep `onnxruntime==1.22.1`: version 1.24.4 leaks memory on macOS.
* On first start InsightFace downloads `buffalo_l` (~280 MB).

## Reproduce training and tests

1. **v2:** run `python kaggle_v2/src/build.py` to write the notebooks, then run them on Kaggle with the inputs in each `kernel-metadata.json`. Run XceptionNet, MesoNet and CapsNet first, then the ensemble.
2. **v3:** run `python kaggle_p1v3/src/build.py` to write `build_full/`. Run `dfdc_faces` first (it extracts the DFDC face frames), then the three `train_*` notebooks, which read the v2 weights and the face frames.
3. **Tests:** the `kaggle_dfdc*`, `kaggle_ffpp` notebooks run `evaluation/eval_dfdc.py` / `eval_ffpp.py` with `ml_pipeline.py`. Set `DEEPFAKE_MODEL_VERSION` to choose the weights.
4. **Figures:** run `python reports/make_figures.py` and `python reports/plot_training_curves.py`.

## Limitations and next steps

* **FF++ is the weak point** (AUC 0.58). Its manipulations, and its C23 compression, are not in the training data.
* DFDC accuracy depends on the threshold: at 0.65, v3 passes 282 / 328 real clips.
* Only the largest face in each frame is checked, so a fake second face can be missed.

Planned for v4, in priority order:

1. Self-blended training images (Shiohara & Yamasaki, CVPR 2022).
2. Add the FF++ training split (720 / 140 / 140 videos).
3. A stronger backbone: EfficientNet family, or CLIP ViT features (Ojha et al., CVPR 2023).
4. Better frame-to-video pooling (top-k or a small GRU).
5. Compression augmentation.
6. A threshold set for a fixed false-alarm rate.
7. Score every face in a video.

Phase 2 adds a voice branch and audio-visual fusion (`kaggle_v3/`).
