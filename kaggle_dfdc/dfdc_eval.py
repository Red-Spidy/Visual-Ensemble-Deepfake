# %% [markdown]
# # Deepfake v2 – Cross-dataset test on DFDC part 5 (app pipeline, unchanged)
#
# Runs `evaluation/eval_dfdc.py` from the project on Kaggle instead of the laptop.
# - **Data:** `anlthms/dfdc-video-faces` → `part5/dfdc_train_part_5`. It is the same 1,928 face-cropped
#   clips and `newmeta.json` as the local `dfdc_train_part_5/` folder.
# - **Test set:** paired. Every one of the 328 real videos plus one fake made from it (fixed seed), so 656 videos.
# - **Pipeline:** the app's own `ml_pipeline.py` (InsightFace crop, 100 frames, MesoNet / Xception / CapsNet).
#   Ensemble weights and threshold of this model version: `ensemble_config.py` (fixed on validation videos only).
# - **Models:** the v2 `.keras` files, from the private dataset `devanshgupta21/deepfake-v2-models-app-code`.
#   v2 = Celeb-DF only; v3 = fine-tuned on Celeb-DF + DFDC parts 4/6/7 (part 5 never used, no shared people).
#
# InsightFace runs on `onnxruntime-gpu` 1.22. onnxruntime 1.24.4 leaked memory on every new frame on macOS.
# **Live results:** one line per video (score, verdict, right/WRONG, running accuracy and AUC) appears in the log as it runs.
# The log also prints the RAM every 10 videos, and the script stops above 8 GB and is restarted
# (it resumes where it stopped).

# %%
import glob, os, subprocess, sys, time

VERSION = "v2"

subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "onnxruntime"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime-gpu==1.22.0", "insightface"], check=False)
import onnxruntime
print("onnxruntime", onnxruntime.__version__, "| providers:", onnxruntime.get_available_providers())


def find_one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    assert hits, f"not found: {pattern}"
    return hits[0]


SRC = os.path.dirname(find_one("/kaggle/input/**/ml_pipeline.py"))   # dataset is flat: code + 3 .keras files
CODE_DIR = "/kaggle/temp/code"                                         # ml_pipeline.py expects models/ next to it
os.makedirs(f"{CODE_DIR}/models", exist_ok=True)
for f in ("ml_pipeline.py", "ensemble_config.py", "eval_dfdc.py"):
    subprocess.run(["cp", f"{SRC}/{f}", f"{CODE_DIR}/{f}"], check=True)
for m in (f"mesonet_{VERSION}.keras", f"xception_{VERSION}.keras", f"capsnet_{VERSION}.keras"):
    if not os.path.exists(f"{CODE_DIR}/models/{m}"):
        os.symlink(f"{SRC}/{m}", f"{CODE_DIR}/models/{m}")
DFDC_DIR = os.path.dirname(find_one("/kaggle/input/**/part5/dfdc_train_part_5/newmeta.json"))
OUT = "/kaggle/working"
env = dict(os.environ, PROJ_DIR=CODE_DIR, DFDC_DIR=DFDC_DIR, EVAL_OUT=OUT, DEEPFAKE_MODEL_VERSION=VERSION, TF_CPP_MIN_LOG_LEVEL="2")
print("code:", CODE_DIR, sorted(os.listdir(CODE_DIR)))
print("models:", sorted(os.listdir(f"{CODE_DIR}/models")))
print("DFDC:", DFDC_DIR, len(glob.glob(f"{DFDC_DIR}/*.mp4")), "clips")

# %%
# ----------------------------------------------------------------------------- run (restarts if the RAM guard stops it)
EVAL = f"{CODE_DIR}/eval_dfdc.py"
NOISE = ("WARNING", "I0000", "E0000", "W0000", "Applied providers", "find model", "model ignore", "set det-size",
         "cuda_", "absl::", "oneDNN", "TF-TRT", "computation placer", "cpu_feature_guard", "UserWarning", "warnings.warn")


def run_live(args):
    """Runs eval_dfdc.py and prints its lines as they come (live in the Kaggle log). Returns the exit code."""
    p = subprocess.Popen([sys.executable, "-u", "-W", "ignore", *args], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail = []
    for line in p.stdout:
        line = line.rstrip()
        tail = (tail + [line])[-60:]
        if line and not any(k in line for k in NOISE):
            print(line, flush=True)
    p.wait()
    if p.returncode not in (0, 3):
        print("\n".join(tail))
    return p.returncode


t0 = time.time()
for attempt in range(1, 9):
    print(f"--- attempt {attempt}", flush=True)
    rc = run_live([EVAL])
    if rc == 0:
        break
    if rc != 3:                    # 3 = stopped by the RAM guard (resumes); anything else is a real error
        raise SystemExit(f"eval_dfdc.py failed with exit code {rc}")
print(f"total {(time.time() - t0) / 60:.1f} min")

# %%
# ----------------------------------------------------------------------------- metrics
run_live([EVAL, "--summary"])
print("Saved:", sorted(os.listdir(OUT)))
