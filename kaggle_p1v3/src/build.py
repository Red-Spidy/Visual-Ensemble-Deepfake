"""Build the Phase 1 v3 Kaggle notebooks (multi-dataset Celeb-DF + DFDC): ipynb + kernel-metadata.json + .py.

    python3 build.py <out_dir> [--smoke]

--smoke sets SMOKE = True (3 real clips per DFDC part; a few hundred training frames, 1 epoch) so each
notebook can be checked cheaply on Kaggle under the same slug before the full run.
All notebooks run on the redspidy account (training). Testing on DFDC part 5 / FF++ runs on devanshgupta21.
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
SMOKE = "--smoke" in sys.argv
OWNER = "redspidy"


def slug(title):
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", title.lower())).strip("-")


FACES_TITLE = "Deepfake v3-01 - DFDC face frames"
V2 = {"xception": "deepfake-v2-xceptionnet-identity-split", "capsnet": "deepfake-v2-capsnet-identity-split",
      "mesonet": "deepfake-v2-mesonet-identity-split"}
TITLE = {"xception": "XceptionNet", "capsnet": "CapsNet", "mesonet": "MesoNet"}
NOTEBOOKS = {"dfdc_faces": dict(src="dfdc_faces.py", title=FACES_TITLE, internet=True,
                                datasets=["anlthms/dfdc-video-faces"], kernels=[], subs={})}
for m in ("xception", "capsnet", "mesonet"):
    NOTEBOOKS[f"train_{m}"] = dict(src="train.py", title=f"Deepfake v3-02 - {TITLE[m]} Celeb-DF + DFDC", internet=False,
                                   datasets=["redspidy/celeb-df-balanced"],
                                   kernels=[f"{OWNER}/{slug(FACES_TITLE)}", f"{OWNER}/{V2[m]}"],
                                   subs={'MODEL_NAME = "xception"': f'MODEL_NAME = "{m}"', "MODEL_TITLE": TITLE[m]})


def cells_from_py(text):
    cells = []
    for chunk in re.split(r"^# %%", text, flags=re.M):
        if not chunk.strip():
            continue
        head, _, body = chunk.partition("\n")
        body = body.strip("\n")
        if "[markdown]" in head:
            cells.append({"cell_type": "markdown", "metadata": {}, "source": "\n".join(re.sub(r"^# ?", "", l) for l in body.splitlines())})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": body})
    return cells


for name, cfg in NOTEBOOKS.items():
    script = open(f"{HERE}/{cfg['src']}", encoding="utf-8").read()
    for a, b in cfg["subs"].items():
        assert a in script, (name, a)
        script = script.replace(a, b)
    if SMOKE:
        assert script.count("SMOKE = False") == 1, name
        script = script.replace("SMOKE = False", "SMOKE = True")
    d = f"{OUT}/{name}"
    os.makedirs(d, exist_ok=True)
    open(f"{d}/{name}.py", "w", encoding="utf-8").write(script)
    nb = {"cells": cells_from_py(script), "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(f"{d}/{name}.ipynb", "w", encoding="utf-8"), indent=1)
    json.dump({"id": f"{OWNER}/{slug(cfg['title'])}", "title": cfg["title"], "code_file": f"{name}.ipynb", "language": "python",
               "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
               "enable_internet": cfg["internet"], "dataset_sources": cfg["datasets"], "competition_sources": [],
               "kernel_sources": cfg["kernels"], "model_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
    print(f"{name}: {len(nb['cells'])} cells -> {d}  ({OWNER}/{slug(cfg['title'])}{', SMOKE' if SMOKE else ''})")
