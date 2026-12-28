# %% [markdown]
# # Deepfake AV-03 – Voice features for the LAV-DF trial (frozen Wav2Vec2-base)
#
# For every 0.32 s window of the same 2,000 trial videos (same seeded selection as AV-02), this
# notebook stores the window mean of **all 13 hidden layers** of the frozen `facebook/wav2vec2-base`
# (768 values each). The layer used by the detector is chosen later on the dev set (AV-05).
# Wav2Vec2 makes one vector every 20 ms, so a window is 16 steps.

# %%
import torch
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available())

meta = load_metadata()
trial = select_trial(meta)
windows = build_windows(trial)
print(trial.groupby(["split", "cls"]).size().unstack())
N = len(windows)
voice = np.zeros((N, 13, 768), np.float16)
row0 = 0; t_start = time.time(); short = []
for i, v in enumerate(trial.itertuples()):
    t0 = windows.t0.values[row0:row0 + len(window_starts(v.length))]
    audio = load_audio(f"{LAVDF_DIR}/{v.file}")
    if len(audio) < int(v.length * SR) - SR // 25:
        short.append((v.file, len(audio), int(v.length * SR)))
    h = wav2vec2_hidden(audio)
    voice[row0:row0 + len(t0)] = voice_window_means(h, t0)
    if i < 3:
        print(f"{v.file}: {len(audio)} samples = {len(audio) / SR:.2f} s -> {h.shape[1]} steps; windows {len(t0)}")
    row0 += len(t0)
    if (i + 1) % 200 == 0 or i + 1 == len(trial):
        el = time.time() - t_start
        print(f"{i + 1}/{len(trial)} videos | {el / (i + 1):.2f} s/video", flush=True)
assert row0 == N, (row0, N)
print(f"clips with less audio than expected: {len(short)} {short[:5]}")
np.save(f"{OUT_DIR}/voice_windows.npy", voice)
windows.to_csv(f"{OUT_DIR}/windows_voice.csv", index=False)     # must equal AV-02's windows.csv

# %%
# ----------------------------------------------------------------------------- first look (dev only)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
tr = (windows.split.values == "train") & (windows.y_voice.values >= 0)
dv = (windows.split.values == "dev") & (windows.y_voice.values >= 0)
if len(np.unique(windows.y_voice.values[tr])) == 2:
    for L in (3, 6, 9, 12):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, class_weight="balanced"))
        clf.fit(voice[tr, L].astype(np.float32), windows.y_voice.values[tr])
        print(f"layer {L:2d}: voice-fake window AUC on dev (logistic regression) "
              f"{safe_auc(windows.y_voice.values[dv], clf.predict_proba(voice[dv, L].astype(np.float32))[:, 1]):.3f}")
print("Saved:", sorted(os.listdir(OUT_DIR)))
