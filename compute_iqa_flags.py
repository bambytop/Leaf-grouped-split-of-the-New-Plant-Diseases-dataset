# -*- coding: utf-8 -*-
"""
compute_iqa_flags.py — recompute the leaf-aware quality filter of P1 (Section 3.2) from the images and
compare the decisions with the released iqa_flags.csv.

Accompanies "A Data-Centric Pipeline for Hard Classes in Leaf Disease Classification: A Multi-Seed Audit
of Performance and Grad-CAM Attention" (Priambodo, Fadlil & Sunardi).

Definition (as used in the article)
  leaf pixels : HSV saturation S > 30 and value V > 50 (OpenCV HSV, 0-255 scale)
  LV_leaf     : variance of V over the leaf pixels
  removed     : LV_leaf <= 400; for Tomato___Bacterial_spot (C29) LV_leaf <= 150
  Potato___healthy (C23) is never filtered.
  An image without leaf pixels is removed (except in C23); none occurred in the article's data.

Output: iqa_flags_recomputed.csv (class, filename, LV_leaf, no_leaf, is_kept) and a comparison with
REFERENCE_CSV: number of kept images (article: 17,993 of 18,594) and decisions that differ.
LV_leaf can differ slightly between platforms (OpenCV builds, operating systems); images whose LV_leaf
lies very close to the threshold may then change side. build_p1.py therefore reads the released
iqa_flags.csv, not this script's output.

Assumed versions: Python >= 3.9, opencv-python >= 4.5, NumPy >= 1.17, pandas >= 1.5.
"""

# ============================ CONFIGURATION ============================
TRAIN_DIR = "npd_leaf_grouped/train"
REFERENCE_CSV = "iqa_flags.csv"           # released decisions; set to None to skip the comparison
OUT_CSV = "iqa_flags_recomputed.csv"
HARD_CLASSES = [
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Northern_Leaf_Blight',
    'Grape___Black_rot', 'Potato___Late_blight', 'Potato___healthy', 'Tomato___Bacterial_spot',
    'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot']
NO_FILTER_CLASSES = ['Potato___healthy']
S_THRESHOLD, V_THRESHOLD = 30, 50
EXTS = (".jpg", ".jpeg", ".png")
# ======================================================================

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def lv_threshold(cls):
    return 150 if cls == "Tomato___Bacterial_spot" else 400


def lv_leaf(path):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1].astype(np.float32)
    v = hsv[:, :, 2].astype(np.float32)
    m = (s > S_THRESHOLD) & (v > V_THRESHOLD)
    return float(np.var(v[m])) if m.any() else None


def main():
    rows = []
    for cls in HARD_CLASSES:
        d = Path(TRAIN_DIR) / cls
        if not d.is_dir():
            sys.exit(f"STOP: {d.resolve()} not found")
        for f in sorted(x for x in d.iterdir() if x.suffix.lower() in EXTS):
            lv = lv_leaf(f)
            if cls in NO_FILTER_CLASSES:
                keep = True
            else:
                keep = lv is not None and lv > lv_threshold(cls)
            rows.append({"class": cls, "filename": f.name, "LV_leaf": lv, "no_leaf": lv is None,
                         "is_kept": keep})
        print(f"  {cls}: done", flush=True)
    new = pd.DataFrame(rows)
    new.to_csv(OUT_CSV, index=False)
    print(f"Recomputed: {int(new.is_kept.sum())} of {len(new)} hard-class images kept "
          f"(article: 17,993 of 18,594); images without leaf pixels: {int(new.no_leaf.sum())}")
    if REFERENCE_CSV and Path(REFERENCE_CSV).is_file():
        ref = pd.read_csv(REFERENCE_CSV)
        j = new.merge(ref[["class", "filename", "is_kept"]], on=["class", "filename"], how="outer",
                      suffixes=("", "_ref"), indicator=True)
        unmatched = int((j._merge != "both").sum())
        diff = j[(j._merge == "both") & (j.is_kept != j.is_kept_ref)]
        print(f"Compared with {REFERENCE_CSV}: {len(diff)} decisions differ; {unmatched} images in only one file")
        if len(diff) or unmatched:
            j[(j._merge != "both") | (j.is_kept != j.is_kept_ref)].to_csv("iqa_flags_differences.csv", index=False)
            print("See iqa_flags_differences.csv; differences near the threshold reflect platform effects.")


if __name__ == "__main__":
    main()
