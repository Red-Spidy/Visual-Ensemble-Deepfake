# %% [markdown]
# # Deepfake AV-05 – Face + voice fusion: training and evaluation (LAV-DF trial)
#
# Trains every system on the same 0.32 s windows of the trial **train** people. The Wav2Vec2 layer
# and all thresholds are chosen on **dev** people (smoothing is fixed: median over 3 windows). Results are reported once on **test**
# people.
#
# | System | Face score | Voice score |
# |---|---|---|
# | Phase 1 (v2 Xception, Celeb-DF only) | P(fake) of v2 Xception | – |
# | Xception fine-tuned on LAV-DF | its P(fake) | – |
# | Face-only MLP | MLP on face features | – |
# | Voice-only MLP | – | MLP on Wav2Vec2 features |
# | Late fusion | face-only MLP | voice-only MLP |
# | **Feature fusion (ours)** | one MLP on [face ‖ voice] with two heads | same MLP |
# | Feature fusion, v2 face features (ablation) | as above with frozen v2 features | |
#
# Metrics:
# - window AUC per head
# - video AUC per modality
# - 4-class verdict (real / face / voice / both)
# - fake-segment localization: AP@0.5/0.75/0.95 and AR@10/20/50/100, LAV-DF protocol
# - detection rate by fake length
# - check that test people never appear in train (ArcFace)

# %%
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
for g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(g, True)
tf.keras.utils.set_random_seed(SEED)

trial = pd.read_csv(find_input("trial_videos.csv"))
trial["fake_periods"] = trial.fake_periods.apply(lambda s: json.loads(s) if isinstance(s, str) else s)
win = pd.read_csv(find_input("windows.csv"))
assert win.equals(pd.read_csv(find_input("windows_voice.csv"))), "face and voice windows differ"
X_ft = np.load(find_input("face_ft_windows.npy")).astype(np.float32)
X_v2 = np.load(find_input("face_v2_windows.npy")).astype(np.float32)
P_ft = np.load(find_input("face_ft_window_pfake.npy"))
P_v2 = np.load(find_input("face_v2_window_pfake.npy"))
VOICE = np.load(find_input("voice_windows.npy"), mmap_mode="r")
ARC = np.load(find_input("arcface.npy"))
split = win.split.values
y_face, y_voice = win.y_face.values, win.y_voice.values
print("windows:", len(win), "| videos:", len(trial), "| smoke:", SMOKE)

# %%
# ----------------------------------------------------------------------------- choose the Wav2Vec2 layer on dev
rng = np.random.default_rng(SEED)
tr_idx = np.where((split == "train") & (y_voice >= 0))[0]
pos, neg = tr_idx[y_voice[tr_idx] == 1], tr_idx[y_voice[tr_idx] == 0]
sub = np.concatenate([pos, rng.choice(neg, min(len(neg), 30000), replace=False)])
dv_idx = np.where((split == "dev") & (y_voice >= 0))[0]
layer_auc = {}
for L in range(13):
    if len(np.unique(y_voice[sub])) < 2:
        layer_auc[L] = float("nan"); continue
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, class_weight="balanced"))
    clf.fit(np.asarray(VOICE[sub, L], np.float32), y_voice[sub])
    layer_auc[L] = safe_auc(y_voice[dv_idx], clf.predict_proba(np.asarray(VOICE[dv_idx, L], np.float32))[:, 1])
    print(f"Wav2Vec2 layer {L:2d}: dev voice-fake window AUC {layer_auc[L]:.3f}", flush=True)
LAYER = int(np.nanargmax([layer_auc[L] for L in range(13)])) if not all(np.isnan(list(layer_auc.values()))) else 9
X_vo = np.asarray(VOICE[:, LAYER], np.float32)
print("chosen layer:", LAYER)

# %%
# ----------------------------------------------------------------------------- models
EPOCHS = 2 if SMOKE else 60


def masked_bce(y_true, y_pred):
    """y_true = [label, weight]; weight 0 drops ignored windows; weights balance the classes."""
    y, w = y_true[:, 0:1], y_true[:, 1:2]
    p = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
    l = -(y * tf.math.log(p) + (1 - y) * tf.math.log(1 - p))
    return tf.reduce_sum(w * l) / tf.maximum(tf.reduce_sum(w), 1.0)


def packed(y, mask):
    """[label, balanced weight] for the windows in mask; ignored windows (-1) get weight 0."""
    y = y[mask]; w = np.zeros(len(y), np.float32)
    n_pos, n_neg = max((y == 1).sum(), 1), max((y == 0).sum(), 1)
    w[y == 1] = len(y) / (2 * n_pos); w[y == 0] = len(y) / (2 * n_neg)
    return np.stack([np.clip(y, 0, 1).astype(np.float32), w], 1)


def build_mlp(X_train, heads, name):
    norm = tf.keras.layers.Normalization(axis=-1, name="standardise")
    norm.adapt(X_train)
    inp = tf.keras.Input((X_train.shape[1],))
    x = norm(inp)
    x = tf.keras.layers.Dense(256, activation="relu")(x); x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x); x = tf.keras.layers.Dropout(0.3)(x)
    outs = [tf.keras.layers.Dense(1, activation="sigmoid", name=h)(x) for h in heads]
    return tf.keras.Model(inp, outs if len(outs) > 1 else outs[0], name=name)


def train(X, heads, name):
    tr, dv = split == "train", split == "dev"
    Y = {"face": y_face, "voice": y_voice}
    m = build_mlp(X[tr], heads, name)
    ytr = [packed(Y[h], tr) for h in heads]; ydv = [packed(Y[h], dv) for h in heads]
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=[masked_bce] * len(heads) if len(heads) > 1 else masked_bce)
    m.fit(X[tr], ytr if len(heads) > 1 else ytr[0], validation_data=(X[dv], ydv if len(heads) > 1 else ydv[0]),
          epochs=EPOCHS, batch_size=512, verbose=0,
          callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)])
    p = m.predict(X, batch_size=4096, verbose=0)
    p = [np.asarray(q).ravel() for q in (p if len(heads) > 1 else [p])]
    n_params = m.count_params()
    print(f"{name}: {n_params:,} parameters (incl. {2 * X.shape[1]:,} fixed standardisation values)")
    return m, dict(zip(heads, p)), n_params


X_fus = np.concatenate([X_ft, X_vo], 1)
m_face, o_face, n_face = train(X_ft, ["face"], "face_only")
m_voice, o_voice, n_voice = train(X_vo, ["voice"], "voice_only")
m_fus, o_fus, n_fus = train(X_fus, ["face", "voice"], "av_fusion")
m_fus2, o_fus2, _ = train(np.concatenate([X_v2, X_vo], 1), ["face", "voice"], "av_fusion_v2features")
for m, n in ((m_fus, "av_fusion_trial"), (m_face, "face_only_trial"), (m_voice, "voice_only_trial")):
    m.save(f"{OUT_DIR}/{n}.keras")

SYSTEMS = {
    "phase1_v2_xception": (P_v2, None),
    "xception_lavdf_ft_score": (P_ft, None),
    "face_only_mlp": (o_face["face"], None),
    "voice_only_mlp": (None, o_voice["voice"]),
    "late_fusion": (o_face["face"], o_voice["voice"]),
    "feature_fusion_ours": (o_fus["face"], o_fus["voice"]),
    "feature_fusion_v2_face_features": (o_fus2["face"], o_fus2["voice"]),
}

# %%
# ----------------------------------------------------------------------------- evaluation
SMOOTH = 3
vid_rows = {f: np.where(win.file.values == f)[0] for f in trial.file}
t0_all = win.t0.values
gt_any = {v.file: (v.fake_periods if v.cls != "real" else []) for v in trial.itertuples()}
gt_face = {v.file: (v.fake_periods if FACE_FAKE[v.cls] else []) for v in trial.itertuples()}
gt_voice = {v.file: (v.fake_periods if VOICE_FAKE[v.cls] else []) for v in trial.itertuples()}


def per_video(p):
    """Smoothed window scores per video and the video score (max)."""
    if p is None:
        return None, None
    sm = {f: smooth(p[r], SMOOTH) for f, r in vid_rows.items()}
    return sm, pd.Series({f: (s.max() if len(s) else 0.0) for f, s in sm.items()})


def loc_metrics(sm, files, gts):
    props = [(f, s, e, sc) for f in files for s, e, sc in proposals(t0_all[vid_rows[f]], sm[f])]
    g = {f: gts[f] for f in files}
    return {**{f"AP@{t}": average_precision(props, g, t) for t in (0.5, 0.75, 0.95)},
            **{f"AR@{n}": average_recall(props, g, n) for n in (100, 50, 20, 10)}}


def evaluate(face_p, voice_p):
    r = {}
    sm_f, vf = per_video(face_p); sm_v, vv = per_video(voice_p)
    t = trial.set_index("file")
    dev_files, test_files = t.index[t.split == "dev"], t.index[t.split == "test"]
    yfv, yvv = t.cls.map(FACE_FAKE), t.cls.map(VOICE_FAKE)
    te_w = split == "test"
    # window AUC
    if face_p is not None:
        m = te_w & (y_face >= 0); r["window_auc_face"] = safe_auc(y_face[m], face_p[m])
    if voice_p is not None:
        m = te_w & (y_voice >= 0); r["window_auc_voice"] = safe_auc(y_voice[m], voice_p[m])
    # video level
    thr = {}
    for head, vs, yv in (("face", vf, yfv), ("voice", vv, yvv)):
        if vs is None:
            continue
        thr[head] = best_threshold(yv[dev_files].values, vs[dev_files].values)
        r[f"video_auc_{head}"] = safe_auc(yv[test_files].values, vs[test_files].values)
    any_s = pd.concat([s for s in (vf, vv) if s is not None], axis=1).max(axis=1)
    r["video_auc_any"] = safe_auc((t.cls[test_files] != "real").astype(int).values, any_s[test_files].values)
    pf = (vf[test_files] >= thr["face"]).astype(int) if vf is not None else pd.Series(0, test_files)
    pv = (vv[test_files] >= thr["voice"]).astype(int) if vv is not None else pd.Series(0, test_files)
    pred = [video_class(a, b) for a, b in zip(pf, pv)]
    true = t.cls[test_files].values
    r["four_class_accuracy"] = float(np.mean(np.array(pred) == true))
    r["four_class_macro_f1"] = float(f1_score(true, pred, labels=CLASSES, average="macro", zero_division=0))
    r["confusion_rows_true_cols_pred"] = confusion_matrix(true, pred, labels=CLASSES).tolist()
    r["video_thresholds"] = thr
    # localization (any modality = LAV-DF protocol; then per modality)
    sm_any = {f: np.max(np.stack([s[f] for s in (sm_f, sm_v) if s is not None]), 0) for f in vid_rows}
    r["localization_any"] = loc_metrics(sm_any, test_files, gt_any)
    if sm_f is not None:
        r["localization_face"] = loc_metrics(sm_f, test_files, gt_face)
    if sm_v is not None:
        r["localization_voice"] = loc_metrics(sm_v, test_files, gt_voice)
    # detection rate of test fake segments by length (window threshold per head chosen on dev windows)
    wthr = {}
    for head, p, y in (("face", face_p, y_face), ("voice", voice_p, y_voice)):
        if p is not None:
            m = (split == "dev") & (y >= 0); wthr[head] = best_threshold(y[m], p[m])
    bins = {"<0.4 s": (0, 0.4), "0.4-0.8 s": (0.4, 0.8), ">=0.8 s": (0.8, 99)}
    hits = {b: [0, 0] for b in bins}
    for f in test_files:
        cls = t.cls[f]
        if cls == "real":
            continue
        heads = [h for h in ("face", "voice") if {"face": FACE_FAKE, "voice": VOICE_FAKE}[h][cls] and h in wthr]
        for a, b in t.fake_periods[f]:
            k = next(n for n, (lo, hi) in bins.items() if lo <= b - a < hi)
            rows = vid_rows[f]; tt = t0_all[rows]
            ov = np.clip(np.minimum(tt + WIN, b) - np.maximum(tt, a), 0, None) >= 0.5 * min(WIN, b - a) - 1e-9
            sm = {"face": sm_f, "voice": sm_v}
            det = any((sm[h][f][ov] >= wthr[h]).any() for h in heads) if heads and ov.any() else False
            hits[k][0] += int(det); hits[k][1] += 1
    r["segment_detection_rate_by_length"] = {k: (h / n if n else float("nan"), n) for k, (h, n) in hits.items()}
    r["window_thresholds"] = wthr
    return r


results = {name: evaluate(*fp) for name, fp in SYSTEMS.items()}
# Phase 1 exactly as the app scores a whole video (mean frame score of v2 Xception)
t = trial.set_index("file"); te = t.split == "test"
results["phase1_v2_xception"]["video_auc_face_mean_frame_score"] = safe_auc(
    t.cls[te].map(FACE_FAKE).values, t.video_pfake_v2[te].values)

# %%
# ----------------------------------------------------------------------------- does the face head use the voice?
te_f = (split == "test") & (y_face >= 0)
key = {"face_only_window_auc": safe_auc(y_face[te_f], o_face["face"][te_f]),
       "fusion_face_head_window_auc": safe_auc(y_face[te_f], o_fus["face"][te_f])}
# same check with the audio replaced by audio from a random other test window (breaks lip-voice agreement)
perm = np.arange(len(win)); te_rows = np.where(split == "test")[0]; perm[te_rows] = rng.permutation(te_rows)
p_shuf = np.asarray(m_fus.predict(np.concatenate([X_ft, X_vo[perm]], 1)[te_rows], batch_size=4096, verbose=0)[0]).ravel()
p_full = np.full(len(win), np.nan); p_full[te_rows] = p_shuf
key["fusion_face_head_window_auc_audio_shuffled"] = safe_auc(y_face[te_f], p_full[te_f])
print("Does the face head use the voice?", json.dumps(key, indent=1))

# %%
# ----------------------------------------------------------------------------- are test people unseen? (ArcFace)
ok = trial.arcface_ok.values.astype(bool)
E = ARC / np.maximum(np.linalg.norm(ARC, axis=1, keepdims=True), 1e-9)
tr_v, te_v = np.where(ok & (trial.split.values == "train"))[0], np.where(ok & (trial.split.values == "test"))[0]
S_tt = E[te_v] @ E[tr_v].T
orig = trial.original.fillna(trial.file).values
S_te = E[te_v] @ E[te_v].T
same_src = orig[te_v][:, None] == orig[te_v][None, :]
S_te[same_src] = -1                                   # other test videos made from a different source clip
identity = {"test_to_train_max_cosine_median": float(np.median(S_tt.max(1))) if S_tt.size else float("nan"),
            "test_to_train_max_cosine_max": float(S_tt.max()) if S_tt.size else float("nan"),
            "test_to_train_pairs_above_0.5": int((S_tt > 0.5).sum()),
            "test_to_other_test_max_cosine_median (reference, same people exist in test)":
                float(np.median(S_te.max(1))) if S_te.size else float("nan")}
print("Identity check:", json.dumps(identity, indent=1))

# %%
# ----------------------------------------------------------------------------- tables, files, plots
def fmt(x):
    return "  –  " if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


print(f"\nLAV-DF trial TEST (people never seen in training): {int((trial.split == 'test').sum())} videos\n")
print(f"{'system':34s} {'winAUC f':>8s} {'winAUC v':>8s} {'vidAUC f':>8s} {'vidAUC v':>8s} {'vidAUC any':>10s} "
      f"{'4-cls acc':>9s} {'AP@0.5':>7s} {'AP@0.75':>7s} {'AR@20':>6s}")
for n, r in results.items():
    la = r["localization_any"]
    print(f"{n:34s} {fmt(r.get('window_auc_face')):>8s} {fmt(r.get('window_auc_voice')):>8s} {fmt(r.get('video_auc_face')):>8s} "
          f"{fmt(r.get('video_auc_voice')):>8s} {fmt(r.get('video_auc_any')):>10s} {fmt(r['four_class_accuracy']):>9s} "
          f"{fmt(la['AP@0.5']):>7s} {fmt(la['AP@0.75']):>7s} {fmt(la['AR@20']):>6s}")
print("\nFeature fusion (ours), detection rate of test fake segments by length:",
      results["feature_fusion_ours"]["segment_detection_rate_by_length"])
print("Reference (published, full LAV-DF test, not our subset): BA-TFD+ AP@0.5 = 0.963")

cfg = {"window": WIN, "step": STEP, "fps": FPS, "sample_rate": SR, "detect_every": DETECT_EVERY,
       "fallback_pad": FALLBACK_PAD, "stored_size": STORED_SIZE, "jpeg_quality": JPEG_QUALITY,
       "face_model": "xception_lavdf_trial.keras", "face_feature": "GlobalAveragePooling (2048), window mean",
       "wav2vec2": "facebook/wav2vec2-base", "wav2vec2_layer": LAYER, "fusion_model": "av_fusion_trial.keras",
       "fusion_input": "[face 2048 | voice 768], standardised inside the model", "smoothing_windows": SMOOTH,
       "window_threshold": results["feature_fusion_ours"]["window_thresholds"],
       "video_threshold": results["feature_fusion_ours"]["video_thresholds"],
       "video_score": "max over windows of the smoothed probability", "parameters_fusion_mlp": n_fus}
json.dump(cfg, open(f"{OUT_DIR}/av_config.json", "w"), indent=1)
json.dump({"results_test": results, "face_head_uses_voice": key, "identity_check": identity,
           "wav2vec2_layer_dev_auc": layer_auc, "parameters": {"face_only": n_face, "voice_only": n_voice, "fusion": n_fus},
           "n_videos": trial.groupby("split").size().to_dict()},
          open(f"{OUT_DIR}/av_results.json", "w"), indent=1, default=float)
te_rows_df = win[split == "test"][["file", "w", "t0", "y_face", "y_voice"]].copy()
te_rows_df["p_face"], te_rows_df["p_voice"] = o_fus["face"][split == "test"], o_fus["voice"][split == "test"]
te_rows_df.to_csv(f"{OUT_DIR}/test_window_predictions.csv", index=False)

fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=False)
for ax, c in zip(axes, CLASSES):
    f = trial[(trial.split == "test") & (trial.cls == c)].file.iloc[0]
    r = vid_rows[f]; tt = t0_all[r] + WIN / 2
    ax.plot(tt, smooth(o_fus["face"][r], SMOOTH), label="face P(fake)")
    ax.plot(tt, smooth(o_fus["voice"][r], SMOOTH), label="voice P(fake)")
    for a, b in trial.set_index("file").fake_periods[f]:
        ax.axvspan(a, b, color="red", alpha=0.15)
    ax.set_ylim(0, 1); ax.set_title(f"{f} ({c}); red = true fake period", fontsize=9); ax.legend(fontsize=7, loc="upper right")
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/timeline_examples.png", dpi=110)
print("Saved:", sorted(os.listdir(OUT_DIR)))
