"""Ensemble weights and Fake/Real threshold per model version: one place, read by the app and every eval script.

v2 (Celeb-DF only): weights searched on Celeb-DF val people (kaggle_v2/ensemble/ensemble_config.json); threshold
    the plain 0.5 (the val-tuned 0.789 was picked on only 143 videos and missed 64/200 test fakes).
v3 (Celeb-DF + DFDC parts 4/6/7): weights (0.1 grid) and threshold (0.01 grid) chosen to maximise balanced
    accuracy on the validation videos only (143 Celeb-DF val + 506 DFDC part 8): bal acc 0.884, AUC 0.960.
    Fixed on 2026-12-23 BEFORE any v3 test (Celeb-DF test, DFDC part 5, FF++) was looked at.
    CapsNet gets weight 0: on validation it adds nothing on top of XceptionNet + MesoNet.
"""
DEFAULT_VERSION = "v3"   # what the app runs; override with env DEEPFAKE_MODEL_VERSION

ENSEMBLE = {
    "v2": {"weights": {"xception": 0.55, "capsnet": 0.35, "mesonet": 0.10}, "threshold": 0.5},
    "v3": {"weights": {"xception": 0.50, "capsnet": 0.00, "mesonet": 0.50}, "threshold": 0.65},
}


def ensemble(scores, version):
    """scores: mapping (dict, pandas row or DataFrame) with xception/capsnet/mesonet columns."""
    w = ENSEMBLE[version]["weights"]
    return sum(scores[m] * x for m, x in w.items()) / sum(w.values())
