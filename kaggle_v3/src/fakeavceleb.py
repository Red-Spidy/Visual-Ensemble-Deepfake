# %% [markdown]
# # Deepfake AV-07 – External test on FakeAVCeleb (never used for training or tuning)
#
# 400 FakeAVCeleb videos, seeded: 100 each of
# - real video + real audio
# - real video + fake audio
# - fake video + real audio
# - fake video + fake audio
#
# These four classes map directly onto the two heads (face fake, voice fake). The AV-05 models and
# LAV-DF dev thresholds are applied unchanged.
# - **Leading silence:** FakeAVCeleb fakes tend to start with silence, a known shortcut
#   (Smeu et al., CVPR 2025). Each clip is scored as it is and with the leading silence cut from both
#   audio and video.
# - **People overlap:** FakeAVCeleb and LAV-DF both come from VoxCeleb2, so ArcFace embeddings are
#   compared with the LAV-DF trial-train people, and the results are also reported without any
#   matching people.

# %%
setup_insightface()
import cv2
import tensorflow as tf
for g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(g, True)
import torch
print("TensorFlow", tf.__version__, "| torch", torch.__version__, "| CUDA:", torch.cuda.is_available())

cfg = json.load(open(find_input("av_config.json")))
LAYER, SMOOTH_K = cfg["wav2vec2_layer"], cfg["smoothing_windows"]
THR = cfg["video_threshold"]
m_fus = tf.keras.models.load_model(find_input("av_fusion_trial.keras"), compile=False)
xcep = xception_feature_model(find_input("xception_lavdf_trial.keras"))
lav = pd.read_csv(find_input("trial_videos.csv"))
lav_arc = np.load(find_input("arcface.npy"))[(lav.split == "train").values & lav.arcface_ok.values.astype(bool)]

FAV_CLASSES = {"RealVideo-RealAudio": "real", "RealVideo-FakeAudio": "voice",
               "FakeVideo-RealAudio": "face", "FakeVideo-FakeAudio": "both"}
rng = random.Random(SEED); rows = []
for folder, cls in FAV_CLASSES.items():
    files = sorted(glob.glob(f"{FAV_DIR}/{folder}/**/*.mp4", recursive=True))
    pick = rng.sample(files, min(3 if SMOKE else 100, len(files)))
    print(f"{folder}: {len(files)} videos, using {len(pick)}")
    rows += [dict(path=p, cls=cls, person=re.search(r"(id\d+)", p).group(1) if re.search(r"(id\d+)", p) else "") for p in pick]
fav = pd.DataFrame(rows)

# %%
def score(frames_f, fps, audio):
    """Video scores (face, voice) of one clip from per-frame face features and its audio."""
    length = min(len(frames_f) / fps, len(audio) / SR)
    t0 = window_starts(length)
    if len(t0) == 0:
        return np.nan, np.nan
    Xf = window_means(frames_f, t0, fps)
    Xv = voice_window_means(wav2vec2_hidden(audio), t0)[:, LAYER]
    pf, pv = [np.asarray(q).ravel() for q in m_fus.predict(np.concatenate([Xf, Xv], 1), verbose=0)]
    return float(smooth(pf, SMOOTH_K).max()), float(smooth(pv, SMOOTH_K).max())


out = []; t_start = time.time()
for i, v in enumerate(fav.itertuples()):
    frames, fps = load_frames(v.path); audio = load_audio(v.path)
    if not frames or len(audio) == 0:
        out.append(dict(face=np.nan, voice=np.nan, face_trim=np.nan, voice_trim=np.nan, onset=np.nan, max_cos=np.nan)); continue
    _, f, _ = face_frame_features(xcep, frames)
    onset = speech_onset(audio)
    a, b = score(f, fps, audio)
    k = int(round(onset * fps))
    c, d = score(f[k:], fps, audio[int(onset * SR):]) if k < len(f) - 8 else (a, b)
    e = arcface_embedding(frames[len(frames) // 2])
    mc = float((lav_arc @ e).max()) if (e is not None and len(lav_arc)) else np.nan
    out.append(dict(face=a, voice=b, face_trim=c, voice_trim=d, onset=onset, max_cos=mc, fps=fps))
    if (i + 1) % 50 == 0 or i + 1 == len(fav):
        print(f"{i + 1}/{len(fav)} | {(time.time() - t_start) / (i + 1):.2f} s/video", flush=True)
fav = pd.concat([fav, pd.DataFrame(out)], axis=1)
fav.to_csv(f"{OUT_DIR}/fakeavceleb_scores.csv", index=False)

# %%
def report(df, tag):
    r = {"videos": int(len(df))}
    for sfx, name in (("", "as_is"), ("_trim", "leading_silence_trimmed")):
        ok = df[f"face{sfx}"].notna() & df[f"voice{sfx}"].notna()
        d = df[ok]
        yf, yv = d.cls.map(FACE_FAKE).values, d.cls.map(VOICE_FAKE).values
        pred = [video_class(x >= THR["face"], y >= THR["voice"]) for x, y in zip(d[f"face{sfx}"], d[f"voice{sfx}"])]
        r[name] = {"video_auc_face": safe_auc(yf, d[f"face{sfx}"].values),
                   "video_auc_voice": safe_auc(yv, d[f"voice{sfx}"].values),
                   "video_auc_any": safe_auc((d.cls != "real").astype(int).values, d[[f"face{sfx}", f"voice{sfx}"]].max(1).values),
                   "four_class_accuracy": float(np.mean(np.array(pred) == d.cls.values)),
                   "confusion_rows_true_cols_pred": confusion_matrix(d.cls.values, pred, labels=CLASSES).tolist()}
    print(f"\n== FakeAVCeleb ({tag}): {len(df)} videos")
    for k in ("as_is", "leading_silence_trimmed"):
        x = r[k]
        print(f"{k:24s} AUC face {x['video_auc_face']:.3f} | voice {x['video_auc_voice']:.3f} | any {x['video_auc_any']:.3f} "
              f"| 4-class acc {x['four_class_accuracy']:.3f}")
    return r


res = {"all": report(fav, "all")}
SAME = 0.5
fav["same_person_as_lavdf_train"] = fav.max_cos > SAME
res["no_overlapping_people"] = report(fav[~fav.same_person_as_lavdf_train], f"without the {int(fav.same_person_as_lavdf_train.sum())} clips "
                                      f"whose face matches a LAV-DF train person (ArcFace cosine > {SAME})")
res["leading_silence_seconds_by_class"] = fav.groupby("cls").onset.mean().round(3).to_dict()
res["arcface_max_cosine_to_lavdf_train"] = {"median": float(fav.max_cos.median()), "max": float(fav.max_cos.max()),
                                            "clips_above_0.5": int(fav.same_person_as_lavdf_train.sum())}
print("\nMean leading silence (s) by class:", res["leading_silence_seconds_by_class"])
print("ArcFace overlap with LAV-DF train people:", res["arcface_max_cosine_to_lavdf_train"])
json.dump(res, open(f"{OUT_DIR}/fakeavceleb_results.json", "w"), indent=1, default=float)
