# -*- coding: utf-8 -*-
"""
build_p1.py — build the pipeline training set (P1) from the training subset of the leaf-grouped split.

Accompanies "A Data-Centric Pipeline for Hard Classes in Leaf Disease Classification: A Multi-Seed Audit
of Performance and Grad-CAM Attention" (Priambodo, Fadlil & Sunardi), Section 3.2.

Input
  TRAIN_DIR  the train/ folder produced by rebuild_split.py (59,750 images, 38 class folders).
             This folder, unchanged, is the baseline training set B0.
  FLAGS_CSV  iqa_flags.csv: one row per hard-class training image (class, filename, LV_leaf, no_leaf,
             is_kept), i.e. the quality-filter decisions used in the article. Using this file reproduces
             P1 exactly; compute_iqa_flags.py recomputes the decisions from the images.

What it does (P1 = leaf-aware quality filter + targeted offline augmentation, hard classes only)
  * 26 other classes: every image byte-copied.
  * 12 hard classes: images with is_kept = False are dropped; each kept image is byte-copied and
    complemented by five copies saved as PNG:
      flip left-right; rotation by an angle from U(-25, 25) degrees (PIL default: corners left black,
      no expansion); brightness factor from U(0.7, 1.3); contrast factor from U(0.7, 1.3);
      Gaussian blur with a radius from U(0.5, 1.5).
    Random draws come from a generator seeded by (SEED, class, file name), so results do not depend
    on file order.
  * Writes OUT_DIR/build_manifest.csv (source, output, operation, parameters) and checks the totals.

Expected totals: 17,993 of 18,594 hard-class images kept; P1 = 149,114 images
(107,958 from the hard classes, 41,156 from the others).

Augmented pixels can differ at byte level with other Pillow/NumPy versions; file counts and the
manifest parameters do not. The article's build used the versions recorded in the repository README.
Assumed versions: Python >= 3.9, Pillow >= 9.1, NumPy >= 1.17, pandas >= 1.5.
"""

# ============================ CONFIGURATION ============================
TRAIN_DIR = "rebuild/npd_local_grouped/train"
FLAGS_CSV = "iqa_flags.csv"
OUT_DIR = "train_P1"                       # new or empty folder
SEED = 42
HARD_CLASSES = [                           # C8, C10, C12, C22, C23, C29-C35 (alphabetical class codes)
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Northern_Leaf_Blight',
    'Grape___Black_rot', 'Potato___Late_blight', 'Potato___healthy', 'Tomato___Bacterial_spot',
    'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot']
EXPECTED = {"hard_in": 18594, "hard_kept": 17993, "other": 41156, "total": 149114}
EXTS = (".jpg", ".jpeg", ".png", ".bmp")
# ======================================================================

import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter


def rng_for(cls, fname):
    h = int(hashlib.sha256(f"{SEED}|{cls}|{fname}".encode()).hexdigest()[:16], 16)
    return np.random.default_rng(h)


def augment(img, rng):
    """Five copies, one transform each (Section 3.2). Draw order is fixed: rotation, brightness,
    contrast, blur."""
    out = [("flipLR", {}, img.transpose(Image.FLIP_LEFT_RIGHT))]
    a = float(rng.uniform(-25, 25)); out.append(("rotate", {"angle": a}, img.rotate(a)))
    b = float(rng.uniform(0.7, 1.3)); out.append(("brightness", {"factor": b}, ImageEnhance.Brightness(img).enhance(b)))
    c = float(rng.uniform(0.7, 1.3)); out.append(("contrast", {"factor": c}, ImageEnhance.Contrast(img).enhance(c)))
    r = float(rng.uniform(0.5, 1.5)); out.append(("gaussian_blur", {"radius": r}, img.filter(ImageFilter.GaussianBlur(radius=r))))
    return out


def main():
    src, out = Path(TRAIN_DIR), Path(OUT_DIR)
    if not src.is_dir():
        sys.exit(f"STOP: {src.resolve()} not found; run rebuild_split.py first and set TRAIN_DIR.")
    if not Path(FLAGS_CSV).is_file():
        sys.exit(f"STOP: {Path(FLAGS_CSV).resolve()} not found.")
    if out.exists() and any(out.iterdir()):
        sys.exit(f"STOP: {out.resolve()} is not empty.")
    q = pd.read_csv(FLAGS_CSV)
    flags = {(c, f): bool(k) for c, f, k in zip(q["class"], q.filename, q.is_kept)}

    classes = sorted(d.name for d in src.iterdir() if d.is_dir())
    if len(classes) != 38 or not set(HARD_CLASSES) <= set(classes):
        sys.exit(f"STOP: expected 38 class folders including the 12 hard classes in {src}")
    log, n = [], {"hard_in": 0, "hard_kept": 0, "other": 0}
    for cls in classes:
        dst = out / cls
        dst.mkdir(parents=True, exist_ok=True)
        files = sorted(f for f in (src / cls).iterdir() if f.suffix.lower() in EXTS)
        hard = cls in HARD_CLASSES
        if hard:
            unflagged = [f.name for f in files if (cls, f.name) not in flags]
            if unflagged:
                sys.exit(f"STOP: {len(unflagged)} images of {cls} are not in {FLAGS_CSV} (e.g. {unflagged[:3]})")
            n["hard_in"] += len(files)
            files = [f for f in files if flags[(cls, f.name)]]
            n["hard_kept"] += len(files)
        else:
            n["other"] += len(files)
        for f in files:
            shutil.copy2(f, dst / f.name)                     # original, byte copy
            log.append(dict(cls=cls, source=f.name, output=f.name, op="original", params=""))
            if hard:
                img = Image.open(f).convert("RGB")
                for i, (name, p, im) in enumerate(augment(img, rng_for(cls, f.name))):
                    oname = f"{f.stem}_aug{i}.png"
                    im.save(dst / oname, format="PNG")
                    log.append(dict(cls=cls, source=f.name, output=oname, op=name,
                                    params=";".join(f"{k}={v:.4f}" for k, v in p.items())))
        print(f"  {cls}: {len(files)} source images", flush=True)
    pd.DataFrame(log).to_csv(out / "build_manifest.csv", index=False)
    n["total"] = len(log)
    print("Totals:", n)
    diff = {k: (n[k], v) for k, v in EXPECTED.items() if n[k] != v}
    if diff:
        sys.exit(f"WARNING: differs from the article's totals {diff}")
    print("OK: P1 matches the article's totals.")


if __name__ == "__main__":
    main()
