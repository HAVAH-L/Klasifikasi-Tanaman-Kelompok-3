# predict_gui.py
import tensorflow as tf
import numpy as np
import json
import os
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tkinter import Tk, Label, Button, filedialog
from PIL import Image, ImageTk

MODEL_PATH = "plant_model.h5"
CLASS_JSON = "class_indices.json"

if not os.path.exists(MODEL_PATH) or not os.path.exists(CLASS_JSON):
    raise FileNotFoundError("Model atau class_indices.json tidak ditemukan. Jalankan train_cnn.py dulu.")

model = tf.keras.models.load_model(MODEL_PATH)
with open(CLASS_JSON, "r") as f:
    class_indices = json.load(f)
labels = {v: k for k, v in class_indices.items()}

root = Tk()
root.title("Plant Classifier (MobileNetV2)")
root.geometry("420x560")

label_result = Label(root, text="Upload gambar untuk memulai", font=("Arial", 14))
label_result.pack(pady=10)

label_img = Label(root)
label_img.pack(pady=10)

def predict_image(path):
    img = image.load_img(path, target_size=(224,224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    pred = model.predict(img_array)
    idx = int(np.argmax(pred))
    conf = float(np.max(pred))
    return labels[idx], conf

def upload_image():
    file_path = filedialog.askopenfilename(
        filetypes=[("Image files", "*.jpg;*.jpeg;*.png")]
    )
    if not file_path:
        return
    img = Image.open(file_path)
    img = img.resize((320, 320))
    img_tk = ImageTk.PhotoImage(img)
    label_img.config(image=img_tk)
    label_img.image = img_tk

    label, conf = predict_image(file_path)
    label_result.config(text=f"Hasil: {label.upper()}  ({conf:.2f})")

Button(root, text="Upload Gambar", command=upload_image, font=("Arial", 12), width=20).pack(pady=8)

root.mainloop()