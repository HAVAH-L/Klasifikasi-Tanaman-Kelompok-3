# prepare_dataset.py
import os
import random
import shutil

RAW_DIR = "PlantVillage"
TARGET_DIR = "dataset"

CLASS_ROOTS = {
    "cabai": "Pepper__",   
    "jagung": "Corn__",
    "tomat": "Tomato__"
}

LIMIT = None     
TRAIN_SPLIT = 0.8


if os.path.exists(TARGET_DIR):
    shutil.rmtree(TARGET_DIR)

os.makedirs(os.path.join(TARGET_DIR, "train"), exist_ok=True)
os.makedirs(os.path.join(TARGET_DIR, "val"), exist_ok=True)

def gather_files_for_root(root_prefix):
    all_files = []
    for entry in os.listdir(RAW_DIR):
        if entry.startswith(root_prefix):
            folder = os.path.join(RAW_DIR, entry)
            if os.path.isdir(folder):
                files = [os.path.join(folder, f) for f in os.listdir(folder)
                         if f.lower().endswith(('.jpg','.jpeg','.png'))]
                all_files.extend(files)
    return all_files

for label, prefix in CLASS_ROOTS.items():
    files = gather_files_for_root(prefix)
    if not files:
        print(f"❌ Tidak ditemukan file untuk prefix '{prefix}'. Cek RAW_DIR: {RAW_DIR}")
        continue

    random.shuffle(files)
    if LIMIT is not None:
        files = files[:LIMIT]

    split = int(len(files) * TRAIN_SPLIT)
    train_files = files[:split]
    val_files = files[split:]

    os.makedirs(os.path.join(TARGET_DIR, "train", label), exist_ok=True)
    os.makedirs(os.path.join(TARGET_DIR, "val", label), exist_ok=True)

    for src in train_files:
        dst = os.path.join(TARGET_DIR, "train", label, os.path.basename(src))
        shutil.copy(src, dst)

    for src in val_files:
        dst = os.path.join(TARGET_DIR, "val", label, os.path.basename(src))
        shutil.copy(src, dst)

    print(f"✔ {label}: {len(train_files)} train, {len(val_files)} val (total {len(files)})")

print("Selesai mempersiapkan dataset.")