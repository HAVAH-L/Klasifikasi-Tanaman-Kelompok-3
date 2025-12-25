# train_cnn.py
import os
import json
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, MobileNetV2

# =====================
# CONFIG
# =====================
DATASET_DIR = "dataset"
BATCH_SIZE = 32
IMG_SIZE = (224, 224)
INITIAL_EPOCHS = 6
FINE_TUNE_EPOCHS = 10
TOTAL_EPOCHS = INITIAL_EPOCHS + FINE_TUNE_EPOCHS
LEARNING_RATE = 1e-3
FINE_TUNE_LR = 1e-4
FINE_TUNE_AT = 100
MODEL_SAVE = "plant_model.h5"
CLASS_JSON = "class_indices.json"

# =====================
# DATA GENERATOR
# =====================
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=40,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.15,
    zoom_range=0.25,
    brightness_range=(0.6, 1.4),
    horizontal_flip=True,
    fill_mode="nearest"
)

val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_gen = train_datagen.flow_from_directory(
    os.path.join(DATASET_DIR, "train"),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True
)

val_gen = val_datagen.flow_from_directory(
    os.path.join(DATASET_DIR, "val"),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

# =====================
# SIMPAN CLASS INDICES
# =====================
with open(CLASS_JSON, "w") as f:
    json.dump(train_gen.class_indices, f)
print("class_indices.json saved:", train_gen.class_indices)

num_classes = len(train_gen.class_indices)

# =====================
# BUILD MODEL (TRANSFER LEARNING)
# =====================
base_model = MobileNetV2(
    input_shape=(*IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False

inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
x = base_model(inputs, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dense(256, activation="relu")(x)
x = tf.keras.layers.Dropout(0.4)(x)
outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
    ModelCheckpoint(MODEL_SAVE, monitor="val_loss", save_best_only=True)
]

# =====================
# TRAINING STAGE 1 (FREEZE)
# =====================
history1 = model.fit(
    train_gen,
    epochs=INITIAL_EPOCHS,
    validation_data=val_gen,
    callbacks=callbacks
)

# =====================
# FINE TUNING
# =====================
base_model.trainable = True
for layer in base_model.layers[:FINE_TUNE_AT]:
    layer.trainable = False
for layer in base_model.layers[FINE_TUNE_AT:]:
    layer.trainable = True

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=FINE_TUNE_LR),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

history2 = model.fit(
    train_gen,
    epochs=TOTAL_EPOCHS,
    initial_epoch=history1.epoch[-1] + 1,
    validation_data=val_gen,
    callbacks=callbacks
)

# =====================
# SIMPAN MODEL
# =====================
model.save(MODEL_SAVE)
print("Training selesai. Model saved to", MODEL_SAVE)

# =====================
# PLOT AKURASI & LOSS
# =====================
acc = history1.history['accuracy'] + history2.history['accuracy']
val_acc = history1.history['val_accuracy'] + history2.history['val_accuracy']
loss = history1.history['loss'] + history2.history['loss']
val_loss = history1.history['val_loss'] + history2.history['val_loss']

epochs = range(1, len(acc) + 1)

# Akurasi Plot
plt.figure()
plt.plot(epochs, acc, label='Training Accuracy')
plt.plot(epochs, val_acc, label='Validation Accuracy')
plt.axvline(x=INITIAL_EPOCHS, linestyle='--', label='Mulai Fine-Tuning')
plt.title('Grafik Akurasi Model MobileNetV2')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.savefig('grafik_akurasi.png', dpi=300, bbox_inches='tight')
plt.show()

# Loss Plot
plt.figure()
plt.plot(epochs, loss, label='Training Loss')
plt.plot(epochs, val_loss, label='Validation Loss')
plt.axvline(x=INITIAL_EPOCHS, linestyle='--', label='Mulai Fine-Tuning')
plt.title('Grafik Loss Model MobileNetV2')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.savefig('grafik_loss.png', dpi=300, bbox_inches='tight')
plt.show()