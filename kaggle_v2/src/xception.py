# %% [markdown]
# # Deepfake v2 – XceptionNet on an identity-independent Celeb-DF split
#
# Fixed version of the minor-project XceptionNet notebook. ImageNet weights, a new sigmoid head,
# a short 140K warm-up, then two stages on Celeb-DF (head only, then the whole network at a low
# learning rate) using only people that never appear in validation or test. Output:
# `xception_v2.keras` plus per-frame and per-video score CSVs for the ensemble notebook.

# %%
MODEL_NAME = "xception"
IMG_SIZE = 224
BATCH = 32
SMOKE_RUN = os.environ.get("SMOKE") == "1"
WARMUP_140K_STEPS = 0 if SMOKE_RUN else 600
HEAD_EPOCHS = 1 if SMOKE_RUN else 2
FINE_EPOCHS = 1 if SMOKE_RUN else 6

# %%
def build_xception():
    base = tf.keras.applications.Xception(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(base.input, out, name="xception"), base


model, base = build_xception()
base.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(3e-4), loss="binary_crossentropy", metrics=METRICS)
print("Parameters:", f"{model.count_params():,}")

# %%
train_ds = make_dataset(train_df.path, train_df.label, IMG_SIZE, preprocess_xception, training=True, batch=BATCH)
val_ds = make_dataset(val_df.path, val_df.label, IMG_SIZE, preprocess_xception, training=False, batch=64)
histories = []

if WARMUP_140K_STEPS:
    warm = k140_dataset(IMG_SIZE, preprocess_xception, batch=BATCH)
    if warm is not None:
        print(f"Warm-up of the head on 140K Real and Fake Faces: {WARMUP_140K_STEPS} steps")
        histories.append(model.fit(warm.take(WARMUP_140K_STEPS), epochs=1, verbose=1))

# %%
print("Stage 1: head only, Celeb-DF train split")
histories.append(model.fit(train_ds, validation_data=val_ds, epochs=HEAD_EPOCHS,
                           class_weight=class_weights(train_df), verbose=1))

# %%
print("Stage 2: whole network, low learning rate")
base.trainable = True
model.compile(optimizer=tf.keras.optimizers.Adam(3e-5), loss="binary_crossentropy", metrics=METRICS)
histories.append(model.fit(train_ds, validation_data=val_ds, epochs=FINE_EPOCHS,
                           class_weight=class_weights(train_df), callbacks=callbacks(MODEL_NAME), verbose=1))
plot_history(histories, MODEL_NAME)

# %%
model.save(f"{OUT_DIR}/{MODEL_NAME}_v2.keras")
results = evaluate_and_save(model, MODEL_NAME, IMG_SIZE, preprocess_xception)
print("\nSaved:", sorted(f for f in os.listdir(OUT_DIR) if f.startswith(MODEL_NAME)))
