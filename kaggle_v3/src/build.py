"""Build the Phase 2 (audio-visual) Kaggle notebooks: ipynb + kernel-metadata.json + runnable .py.

    python3 build.py <out_dir> [--smoke]

--smoke sets SMOKE = True in the shared block (3 videos per class and split, 1-2 epochs), so every
notebook can first be checked cheaply on Kaggle under the same slug before the full run.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
SMOKE = "--smoke" in sys.argv
OWNER = "redspidy"
LAVDF = "elin75/localized-audio-visual-deepfake-dataset-lav-df"
FAV = "shreyaty08/fakeavceleb"
V2_XCEPTION = f"{OWNER}/deepfake-v2-xceptionnet-identity-split"


def slug(title):
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", title.lower())).strip("-")


TITLES = {
    "face": "Deepfake AV-02 - Face features (LAV-DF trial)",
    "voice": "Deepfake AV-03 - Voice features (LAV-DF trial)",
    "finetune": "Deepfake AV-04 - Xception fine-tune (LAV-DF trial)",
    "fusion": "Deepfake AV-05 - Fusion train and eval (LAV-DF trial)",
    "reliability": "Deepfake AV-06 - Reliability tests (LAV-DF trial)",
    "fakeavceleb": "Deepfake AV-07 - FakeAVCeleb external test",
}
K = {n: f"{OWNER}/{slug(t)}" for n, t in TITLES.items()}
NOTEBOOKS = {
    "face": dict(gpu=True, internet=True, datasets=[LAVDF], kernels=[V2_XCEPTION]),
    "voice": dict(gpu=True, internet=True, datasets=[LAVDF], kernels=[]),
    "finetune": dict(gpu=True, internet=False, datasets=[LAVDF], kernels=[K["face"], V2_XCEPTION]),
    "fusion": dict(gpu=True, internet=False, datasets=[], kernels=[K["face"], K["voice"], K["finetune"]]),
    "reliability": dict(gpu=True, internet=True, datasets=[LAVDF],
                        kernels=[K["face"], K["voice"], K["finetune"], K["fusion"]]),
    "fakeavceleb": dict(gpu=True, internet=True, datasets=[FAV, LAVDF], kernels=[K["face"], K["finetune"], K["fusion"]]),
}


def cells_from_py(text):
    """Split a '# %%' / '# %% [markdown]' script into notebook cells."""
    cells = []
    for chunk in re.split(r"^# %%", text, flags=re.M):
        if not chunk.strip():
            continue
        head, _, body = chunk.partition("\n")
        body = body.strip("\n")
        if "[markdown]" in head:
            body = "\n".join(re.sub(r"^# ?", "", l) for l in body.splitlines())
            cells.append({"cell_type": "markdown", "metadata": {}, "source": body})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": body})
    return cells


def notebook(cells):
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                          "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


common = open(f"{HERE}/common_av.py", encoding="utf-8").read()
if SMOKE:
    common = common.replace("SMOKE = False   #", "SMOKE = True   #", 1)
    assert "SMOKE = True" in common
for name, cfg in NOTEBOOKS.items():
    body = open(f"{HERE}/{name}.py", encoding="utf-8").read()
    first, rest = re.split(r"(?=^# %%)", body, maxsplit=2, flags=re.M)[1:3]   # shared block after the title cell
    script = first + common + "\n" + rest
    d = f"{OUT}/{name}"
    os.makedirs(d, exist_ok=True)
    open(f"{d}/{name}.py", "w", encoding="utf-8").write(script)
    json.dump(notebook(cells_from_py(script)), open(f"{d}/{name}.ipynb", "w", encoding="utf-8"), indent=1)
    json.dump({"id": K[name], "title": TITLES[name], "code_file": f"{name}.ipynb",
               "language": "python", "kernel_type": "notebook", "is_private": True,
               "enable_gpu": cfg["gpu"], "enable_tpu": False, "enable_internet": cfg["internet"],
               "dataset_sources": cfg["datasets"], "competition_sources": [], "kernel_sources": cfg["kernels"],
               "model_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
    print(f"{name}: {len(cells_from_py(script))} cells -> {d}  ({K[name]}{', SMOKE' if SMOKE else ''})")
