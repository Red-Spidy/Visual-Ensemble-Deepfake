# %% [markdown]
# # Deepfake v2 – MesoNet on an identity-independent Celeb-DF split
#
# Fixed version of the minor-project MesoNet notebook. Same Meso-4 architecture (four small
# convolution blocks), trained from scratch with a short 140K warm-up, then on Celeb-DF frames of
# people that never appear in validation or test. Output: `mesonet_v2.keras` plus per-frame and
# per-video score CSVs for the ensemble notebook.

# %%
MODEL_NAME = "mesonet"
IMG_SIZE = 224
BATCH = 32
WARMUP_140K_STEPS = 0 if os.environ.get("SMOKE") == "1" else 800   # 0 skips the 140K warm-up
EPOCHS = 1 if os.environ.get("SMOKE") == "1" else 15

# %%
def build_mesonet():
    """Meso-4 (Afchar et al., 2018) as used in the minor project."""
    inp = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = inp
    for filters, k in ((8, 3), (8, 5), (16, 5), (16, 5)):
        x = tf.keras.layers.Conv2D(filters, k, padding="same")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    x = tf.keras.layers.Dense(16)(x)
    x = tf.keras.layers.LeakyReLU(negative_slope=0.1)(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inp, out, name="mesonet")


model = build_mesonet()
model.compile(optimizer=tf.keras.optimizers.Adam(5e-4), loss="binary_crossentropy", metrics=METRICS)
model.summary()

# %%
train_ds = make_dataset(train_df.path, train_df.label, IMG_SIZE, preprocess_01, training=True, batch=BATCH)
val_ds = make_dataset(val_df.path, val_df.label, IMG_SIZE, preprocess_01, training=False, batch=64)
histories = []

if WARMUP_140K_STEPS:
    warm = k140_dataset(IMG_SIZE, preprocess_01, batch=BATCH)
    if warm is not None:
        print(f"Warm-up on 140K Real and Fake Faces: {WARMUP_140K_STEPS} steps")
        histories.append(model.fit(warm.take(WARMUP_140K_STEPS), epochs=1, verbose=1))

# %%
print("Training on Celeb-DF (identity-independent split)")
histories.append(model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS,
                           class_weight=class_weights(train_df), callbacks=callbacks(MODEL_NAME), verbose=1))
plot_history(histories, MODEL_NAME)

# %%
model.save(f"{OUT_DIR}/{MODEL_NAME}_v2.keras")
results = evaluate_and_save(model, MODEL_NAME, IMG_SIZE, preprocess_01)
print("\nSaved:", sorted(f for f in os.listdir(OUT_DIR) if f.startswith(MODEL_NAME)))
