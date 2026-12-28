# %% [markdown]
# # Deepfake v2 – Capsule Network on an identity-independent Celeb-DF split
#
# Fixed version of the minor-project CapsuleNet notebook. Same architecture (three convolution
# blocks, a capsule layer with squash, dense head) at 128×128, trained from scratch with a short
# 140K warm-up, then on Celeb-DF frames of people that never appear in validation or test. Output:
# `capsnet_v2.keras` plus per-frame and per-video score CSVs for the ensemble notebook.

# %%
MODEL_NAME = "capsnet"
IMG_SIZE = 128
BATCH = 32
WARMUP_140K_STEPS = 0 if os.environ.get("SMOKE") == "1" else 800
EPOCHS = 1 if os.environ.get("SMOKE") == "1" else 12

# %%
@tf.keras.utils.register_keras_serializable(package="deepfake")
def squash(vectors, axis=-1):
    s2 = tf.reduce_sum(tf.square(vectors), axis, keepdims=True)
    return (s2 / (1 + s2)) * vectors / tf.sqrt(s2 + 1e-7)


@tf.keras.utils.register_keras_serializable(package="deepfake")
class CapsuleLayer(tf.keras.layers.Layer):
    """Projects every input vector to num_capsules capsules of dim_capsules and squashes them."""

    def __init__(self, num_capsules, dim_capsules, **kwargs):
        super().__init__(**kwargs)
        self.num_capsules, self.dim_capsules = num_capsules, dim_capsules

    def build(self, input_shape):
        self.W = self.add_weight(shape=(input_shape[-1], self.num_capsules * self.dim_capsules),
                                 initializer="glorot_uniform", trainable=True, name="W")

    def call(self, inputs):
        u_hat = tf.matmul(inputs, self.W)
        u_hat = tf.reshape(u_hat, (-1, tf.shape(inputs)[1], self.num_capsules, self.dim_capsules))
        return squash(u_hat)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[1], self.num_capsules, self.dim_capsules)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(num_capsules=self.num_capsules, dim_capsules=self.dim_capsules)
        return cfg


def build_capsnet():
    inp = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = tf.keras.layers.Conv2D(64, 3, activation="relu")(inp)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(128, 3, activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(256, 3, activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Reshape((-1, 256))(x)
    x = CapsuleLayer(4, 8)(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inp, out, name="capsnet")


model = build_capsnet()
model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss="binary_crossentropy", metrics=METRICS)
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
reloaded = tf.keras.models.load_model(f"{OUT_DIR}/{MODEL_NAME}_v2.keras")   # custom layer is registered, no custom_objects needed
results = evaluate_and_save(reloaded, MODEL_NAME, IMG_SIZE, preprocess_01)
print("\nSaved:", sorted(f for f in os.listdir(OUT_DIR) if f.startswith(MODEL_NAME)))
