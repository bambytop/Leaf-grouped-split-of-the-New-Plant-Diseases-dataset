# Leaf-grouped split of the New Plant Diseases dataset

This repository accompanies the manuscript

> Priambodo, B., Fadlil, A., & Sunardi. *A Data-Centric Pipeline for Hard Classes in Leaf Disease Classification: A Multi-Seed Audit of Performance and Grad-CAM Attention.* Submitted to the Journal of Soft Computing and Data Mining.

It contains the information needed to rebuild the leaf-grouped train / validation / test split used in the study from the publicly available New Plant Diseases (NPD) dataset. **No images are redistributed.** You download NPD yourself; the script copies the files byte for byte into the three subsets and checks every file against its SHA-256.

## Why a leaf-grouped split

NPD is an offline-augmented version of PlantVillage: each source leaf appears several times (flips, rotations, colour variants). Splitting such data by file places copies of one leaf in both training and test data. In this split, every copy of a source leaf is in exactly one subset.

## Contents

| File | Description |
|---|---|
| `rebuild_split.py` | Rebuilds the split from a fresh NPD download and verifies it |
| `split_assignment.csv` | One row per image: source folder, source-leaf key, subset and SHA-256 |
| `split_assignment.sha256` | Checksum of the assignment |
| `build_p1.py` | Builds the pipeline training set P1 (quality filter and targeted augmentation, Section 3.2) |
| `iqa_flags.csv` | Quality-filter decision for each hard-class training image, as used in the article |
| `compute_iqa_flags.py` | Recomputes the filter decisions from the images and compares them with `iqa_flags.csv` |

<!-- Add the other materials released with the article here (protocol and deviation log, training and analysis scripts, cohort definitions, per-image metric files), with one line each. -->

## Requirements

- Python ≥ 3.9
- pandas ≥ 1.5
- Pillow ≥ 9.1 and NumPy (for `build_p1.py`); opencv-python (for `compute_iqa_flags.py`)

## How to rebuild the split

1. Download NPD from Kaggle: <https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset> (Bhattarai, 2018). Unzip it without modifying any file.
2. Open `rebuild_split.py` and set, in the configuration block:
   ```python
   MODE = "rebuild"
   ASSIGNMENT = "split_assignment.csv"
   NPD_ROOT = "<folder that contains the NPD train/ and valid/ folders>"
   OUT_ROOT = "npd_leaf_grouped"          # a new or empty folder
   ```
   After unzipping, `NPD_ROOT` is usually `New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)`.
3. Run
   ```bash
   python rebuild_split.py
   ```

The script copies every image to `OUT_ROOT/{train,valid,test}/<class>/<file>` and ends with

```
OK: rebuilt split is byte-identical to the one used in the article.
```

If any file is missing or differs, it stops and lists the files in `missing_files.txt` or `hash_mismatch.txt` inside `OUT_ROOT`.

Copying and hashing all 87,867 images takes several minutes and needs free disk space of about the size of the NPD download.

## Expected result of the split

| | Images |
|---|---|
| Training | 59,750 |
| Validation | 17,566 |
| Test | 10,551 |
| **Total** | **87,867** |

The split contains 45,840 source leaves. Every class contributes 11.8–12.1% of its images to the test subset.

Assignment checksum (SHA-256):

```
621ae923f2654c370ab16c524d5796e6a6d6d70f4b5fde11c37fc53d6074a830
```

The checksum is computed from the text of one line per image, `class_folder|file|npd_subset|split|forced_test`, with rows sorted by `class_folder`, `file` and `npd_subset`. It therefore does not depend on CSV formatting. The script recomputes it and stops if it differs.

## `split_assignment.csv` columns

| Column | Meaning |
|---|---|
| `class_folder` | NPD class folder name |
| `file` | File name inside the NPD folder |
| `npd_subset` | NPD folder the file comes from: `train` or `valid` (the NPD `test` folder, 33 images, is not used) |
| `base` | Source-leaf key: the file stem with augmentation suffixes removed; all copies of a leaf share it |
| `split` | Subset in this study: `train`, `valid` or `test` |
| `forced_test` | `True` for the 153 source leaves (449 images) assigned to test before the random allocation, for use in a related study; the article also reports performance without them |
| `dst_name` | File name in the rebuilt folder |
| `sha256` | SHA-256 of the image file |

## How the split was made

All images of the NPD `train` and `valid` folders were pooled. Within each class, source-leaf groups were shuffled with seed 1337 and allocated whole to the test, validation and training subsets until each held about 12%, 20% and 68% of the class's images. The 153 forced leaves were placed in test before the allocation. Section 3.1 of the article gives the details.

## Training sets B0 and P1

The rebuilt `train/` folder, unchanged, is the baseline training set **B0** (59,750 images).

The pipeline training set **P1** is built from it:

```bash
python build_p1.py        # set TRAIN_DIR to <OUT_ROOT>/train and FLAGS_CSV to iqa_flags.csv
```

For the 12 hard classes, images with `is_kept = False` in `iqa_flags.csv` are dropped, and each remaining image is kept and complemented by five PNG copies: a horizontal flip, a rotation drawn from U(−25°, 25°) (corners left black), brightness and contrast factors drawn from U(0.7, 1.3), and a Gaussian blur with a radius drawn from U(0.5, 1.5). The random draws are seeded per image. The other 26 classes are copied unchanged. The script writes `build_manifest.csv` with the parameters of every copy.

Expected totals: 17,993 of 18,594 hard-class images kept; P1 holds 149,114 images (107,958 from the hard classes and 41,156 from the others).

The filter scores each hard-class image by the variance of the HSV value channel over leaf pixels (S > 30 and V > 50) and removes images with a variance of at most 400 (at most 150 for Tomato bacterial spot); Potato healthy is not filtered. `compute_iqa_flags.py` recomputes these decisions. Because the variance can differ slightly between platforms, images very close to the threshold may change side; `build_p1.py` therefore reads the released decisions.

Augmented images can differ at byte level with other Pillow or NumPy versions; the file counts and the parameters in `build_manifest.csv` do not. The article's build used:
<!-- paste the content of build_env.txt (Python, Pillow, NumPy, pandas versions) -->

## Verification

On 3 December 2026 the release was tested from a fresh NPD download:

- `rebuild_split.py`: 0 missing files, 0 hash mismatches, and the same assignment checksum.
- `build_p1.py` (Pillow 12.3.0, NumPy 2.5.1): the same 149,114 file names as the P1 training folder used in the article. All 59,149 original images and 89,964 of the 89,965 augmented copies were byte-identical; one contrast-adjusted copy differed in 12 pixels by one intensity level, a rounding difference between library versions, with identical parameters.

## Citation

If you use this split, please cite the article (details will be added on publication) and the dataset:

- Bhattarai, S. (2018). *New Plant Diseases Dataset* [Data set]. Kaggle. <https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset>
- Hughes, D. P., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* arXiv. <https://doi.org/10.48550/arXiv.1511.08060>

## Licence

<!-- Choose a licence for the code and the assignment file (for example MIT for the code). The NPD images remain under the terms of their original source. -->

## Contact

Bambang Priambodo, Doctoral Program in Informatics, Universitas Ahmad Dahlan, Yogyakarta, Indonesia. <!-- add e-mail -->
