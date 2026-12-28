"""Build the four Kaggle notebooks (ipynb + kernel-metadata.json) and matching runnable .py files.

    python3 build.py <out_dir>
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
OWNER = "redspidy"
DATASETS = ["xhlulu/140k-real-and-fake-faces", "redspidy/celeb-df-balanced"]

# Kaggle derives the notebook slug from the title, so each id below is exactly the slug of its title.
NOTEBOOKS = {
    "mesonet": dict(slug="deepfake-v2-mesonet-identity-split", title="Deepfake v2 - MesoNet (identity split)",
                    gpu=True, internet=False, datasets=DATASETS, kernels=[]),
    "xception": dict(slug="deepfake-v2-xceptionnet-identity-split", title="Deepfake v2 - XceptionNet (identity split)",
                     gpu=True, internet=True, datasets=DATASETS, kernels=[]),
    "capsnet": dict(slug="deepfake-v2-capsnet-identity-split", title="Deepfake v2 - CapsNet (identity split)",
                    gpu=True, internet=False, datasets=DATASETS, kernels=[]),
    "ensemble": dict(slug="deepfake-v2-ensemble-results-identity-split", title="Deepfake v2 - Ensemble results (identity split)",
                     gpu=False, internet=False, datasets=[],
                     kernels=[f"{OWNER}/deepfake-v2-mesonet-identity-split", f"{OWNER}/deepfake-v2-xceptionnet-identity-split",
                              f"{OWNER}/deepfake-v2-capsnet-identity-split"]),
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


common = open(f"{HERE}/common.py", encoding="utf-8").read()
for name, cfg in NOTEBOOKS.items():
    body = open(f"{HERE}/{name}.py", encoding="utf-8").read()
    if name != "ensemble":
        # the shared block goes right after the title cell
        first, rest = re.split(r"(?=^# %%)", body, maxsplit=2, flags=re.M)[1:3]
        script = first + common + "\n" + rest
    else:
        script = body
    d = f"{OUT}/{name}"
    os.makedirs(d, exist_ok=True)
    open(f"{d}/{name}.py", "w", encoding="utf-8").write(script)
    json.dump(notebook(cells_from_py(script)), open(f"{d}/{name}.ipynb", "w", encoding="utf-8"), indent=1)
    json.dump({"id": f"{OWNER}/{cfg['slug']}", "title": cfg["title"], "code_file": f"{name}.ipynb",
               "language": "python", "kernel_type": "notebook", "is_private": True,
               "enable_gpu": cfg["gpu"], "enable_tpu": False, "enable_internet": cfg["internet"],
               "dataset_sources": cfg["datasets"], "competition_sources": [], "kernel_sources": cfg["kernels"],
               "model_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
    print(f"{name}: {len(cells_from_py(script))} cells -> {d}")
