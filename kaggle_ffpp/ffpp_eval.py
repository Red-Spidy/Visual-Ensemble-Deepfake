# %% [markdown]
# # Deepfake – Cross-dataset test on FaceForensics++ C23 (app pipeline, never used for training)
#
# Runs `evaluation/eval_ffpp.py` from the project.
# - **Data:** `xdxd003/ff-c23`.
# - **Test set:** paired. 200 seeded original videos plus, for each, the fake made on the same target
#   video by one of 5 methods (40 each: Deepfakes, Face2Face, FaceSwap, NeuralTextures, FaceShifter), so 400 videos.
# - **Pipeline:** the app's own `ml_pipeline.py`. Faces are found once per video and scored by every
#   model version in the attached dataset (v2 = Celeb-DF only; v3 = Celeb-DF + DFDC, once it exists).
# - **Live results:** one line per video, with the running accuracy and AUC for each version.

# %%
import glob, os, subprocess, sys, time

subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "onnxruntime", "onnxruntime-gpu"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime-gpu==1.22.0", "insightface"], check=False)
import onnxruntime
print("onnxruntime", onnxruntime.__version__, "| providers:", onnxruntime.get_available_providers())


def find_one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    assert hits, f"not found: {pattern}"
    return hits[0]


SRC = os.path.dirname(find_one("/kaggle/input/**/ml_pipeline.py"))
CODE_DIR = "/kaggle/temp/code"
os.makedirs(f"{CODE_DIR}/models", exist_ok=True)
for f in ("ml_pipeline.py", "ensemble_config.py", "eval_dfdc.py", "eval_ffpp.py"):
    subprocess.run(["cp", f"{SRC}/{f}", f"{CODE_DIR}/{f}"], check=True)
for p in glob.glob(f"{SRC}/*.keras"):
    dst = f"{CODE_DIR}/models/{os.path.basename(p)}"
    if not os.path.exists(dst):
        os.symlink(p, dst)
versions = [v for v in ("v2", "v3") if all(os.path.exists(f"{CODE_DIR}/models/{m}_{v}.keras") for m in ("mesonet", "xception", "capsnet"))]
FFPP_DIR = os.path.dirname(os.path.dirname(find_one("/kaggle/input/**/FaceForensics++_C23/original/000.mp4")))
OUT = "/kaggle/working"
env = dict(os.environ, PROJ_DIR=CODE_DIR, FFPP_DIR=FFPP_DIR, EVAL_OUT=OUT, MODEL_VERSIONS=",".join(versions), TF_CPP_MIN_LOG_LEVEL="2")
print("models:", sorted(os.listdir(f"{CODE_DIR}/models")), "| versions scored:", versions)
print("FF++:", FFPP_DIR, {d: len(glob.glob(f"{FFPP_DIR}/{d}/*.mp4")) for d in ("original", "Deepfakes", "FaceShifter")})

# %%
EVAL = f"{CODE_DIR}/eval_ffpp.py"
NOISE = ("WARNING", "I0000", "E0000", "W0000", "Applied providers", "find model", "model ignore", "set det-size",
         "cuda_", "absl::", "oneDNN", "TF-TRT", "computation placer", "cpu_feature_guard", "UserWarning", "warnings.warn")


def run_live(args):
    p = subprocess.Popen([sys.executable, "-u", "-W", "ignore", *args], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail = []
    for line in p.stdout:
        line = line.rstrip(); tail = (tail + [line])[-60:]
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
    if rc != 3:
        raise SystemExit(f"eval_ffpp.py failed with exit code {rc}")
print(f"total {(time.time() - t0) / 60:.1f} min")

# %%
run_live([EVAL, "--summary"])
print("Saved:", sorted(os.listdir(OUT)))
