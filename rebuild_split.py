# -*- coding: utf-8 -*-
"""
rebuild_split.py — rebuild the leaf-grouped split of the New Plant Diseases dataset (NPD) used in
"A Data-Centric Pipeline for Hard Classes in Leaf Disease Classification: A Multi-Seed Audit of Performance
and Grad-CAM Attention" (Priambodo, Fadlil & Sunardi). No image is redistributed: this script only reads the
NPD files that you download yourself and copies them byte for byte into train / valid / test.

Two modes (set MODE):
  "release"  (authors, once): reads the authors' split_definition.csv and their local copy of the data,
             writes split_assignment.csv (one row per image, with its SHA-256) and split_assignment.sha256.
  "rebuild"  (readers): reads split_assignment.csv and the downloaded NPD folders, verifies the assignment
             checksum, copies every image to OUT_ROOT/{train,valid,test}/<class>/<dst_name>, and verifies the
             SHA-256 of every copied file.

split_assignment.csv columns
  class_folder  NPD class folder name
  file          file name inside the NPD folder
  npd_subset    NPD folder the file comes from: "train" or "valid" (the 33-image NPD "test" folder is not used)
  base          source-leaf key (file stem with augmentation suffixes removed; all copies of a leaf share it)
  split         train / valid / test in this study (68 / 20 / 12% of images per class, grouped by leaf, seed 1337)
  forced_test   True for the 153 source leaves (449 images) assigned to test before the random allocation,
                because they are used in a related study (Section 3.1 of the article)
  dst_name      file name in the rebuilt folder (a prefix is added where the same class/file name occurs in
                both NPD folders, so nothing is overwritten)
  sha256        SHA-256 of the image file

Assignment checksum: SHA-256 of the UTF-8 text made of one line per image,
  class_folder|file|npd_subset|split|forced_test   (rows sorted by class_folder, file, npd_subset; '\\n' separated)
It identifies the split independently of CSV formatting.

Expected totals: 87,867 images; 59,750 train, 17,566 valid, 10,551 test; 45,840 source leaves.

Assumed versions: Python >= 3.9, pandas >= 1.5 (standard library otherwise).
[BELUM DIUJI] on the real data; tested on a synthetic tree only.
"""

# ============================ CONFIGURATION ============================
MODE = "rebuild"                                   # "release" (authors) | "rebuild" (readers)

# --- release mode (authors) ---
SPLIT_DEFINITION = "npd_local_grouped/split_definition.csv"   # from 01_grouped_split.py
LOCAL_ROOT = "npd_local"                        # folders named in split_definition.old_split
# old_split -> NPD folder the file originally came from: new_pv_local/train and /test were made from NPD train,
# new_pv_local/valid is NPD valid  [ASUMSI: matches how new_pv_local was built]
OLD_TO_NPD = {"train": "train", "test": "train", "valid": "valid"}
# Which copy to hash: "grouped" = the leaf-grouped folder the models were trained and tested on (recommended:
# readers then verify against exactly what the models saw); "local" = LOCAL_ROOT/<old_split>/...
HASH_FROM = "grouped"
GROUPED_ROOT = "npd_local_grouped"                 # <split>/<class_folder>/<dst_name>

# --- rebuild mode (readers) ---
ASSIGNMENT = "split_assignment.csv"
EXPECTED_SHA256 = None                             # paste the published assignment checksum here
NPD_ROOT = "rebuild/npd"  # has train/ and valid/
OUT_ROOT = "rebuild/npd_local_grouped"
VERIFY_FILES = True                                # SHA-256 of every copied file (slower, recommended)

EXPECTED = {"images": 87867, "train": 59750, "valid": 17566, "test": 10551, "leaves": 45840,
            "forced_leaves": 153, "forced_images": 449}
# ======================================================================

import hashlib
import shutil
import sys
from pathlib import Path

import pandas as pd

COLS = ["class_folder", "file", "npd_subset", "base", "split", "forced_test", "dst_name", "sha256"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assignment_checksum(df: pd.DataFrame) -> str:
    d = df.sort_values(["class_folder", "file", "npd_subset"])
    lines = [f"{c}|{f}|{n}|{s}|{bool(t)}" for c, f, n, s, t in
             zip(d.class_folder, d.file, d.npd_subset, d.split, d.forced_test)]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def summary(df: pd.DataFrame) -> dict:
    forced = df[df.forced_test.astype(bool)]
    return {"images": len(df), **df.split.value_counts().to_dict(),
            "leaves": int(df.groupby(["class_folder", "base"]).ngroups),
            "forced_leaves": int(forced.groupby(["class_folder", "base"]).ngroups),
            "forced_images": len(forced)}


def check_integrity(df: pd.DataFrame):
    if df.groupby(["class_folder", "base"]).split.nunique().gt(1).any():
        sys.exit("STOP: a source leaf spans more than one subset.")
    if df.forced_test.astype(bool).any() and (df.loc[df.forced_test.astype(bool), "split"] != "test").any():
        sys.exit("STOP: a forced leaf is not in test.")
    if df.duplicated(["class_folder", "dst_name"]).any():
        sys.exit("STOP: duplicate destination names.")
    s = summary(df)
    diff = {k: (s.get(k), v) for k, v in EXPECTED.items() if s.get(k) != v}
    print("Totals:", s)
    if diff:
        print(f"WARNING: differs from the article's totals: {diff}")
    return s


def release():
    sd = pd.read_csv(SPLIT_DEFINITION)
    need = {"class_folder", "file", "old_split", "base", "dst_name", "split", "forced_test"}
    if not need.issubset(sd.columns):
        sys.exit(f"STOP: {SPLIT_DEFINITION} lacks {need - set(sd.columns)}")
    sd["npd_subset"] = sd.old_split.map(OLD_TO_NPD)
    if sd.npd_subset.isna().any():
        sys.exit(f"STOP: unknown old_split values {set(sd.old_split[sd.npd_subset.isna()])}")
    if sd.duplicated(["class_folder", "file", "npd_subset"]).any():
        sys.exit("STOP: the same class/file appears twice in one NPD folder after mapping; check OLD_TO_NPD.")
    def src_path(r):
        return (Path(GROUPED_ROOT) / r.split / r.class_folder / r.dst_name) if HASH_FROM == "grouped" \
            else (Path(LOCAL_ROOT) / r.old_split / r.class_folder / r.file)
    probe = [src_path(r) for r in sd.head(200).itertuples(index=False)]
    if not any(p.exists() for p in probe):         # fail fast instead of hashing for minutes
        sys.exit(f"STOP: none of the first 200 listed files exists. Example expected path:\n  "
                 f"{probe[0].resolve()}\nCheck GROUPED_ROOT / LOCAL_ROOT and the folder layout.")
    root = Path(GROUPED_ROOT if HASH_FROM == "grouped" else LOCAL_ROOT)
    if not root.is_dir():
        sys.exit(f"STOP: {root.resolve()} does not exist; set "
                 f"{'GROUPED_ROOT' if HASH_FROM == 'grouped' else 'LOCAL_ROOT'} to the folder that holds "
                 f"{'train/ valid/ test/' if HASH_FROM == 'grouped' else 'the old_split folders'}.")
    r0 = sd.iloc[0]
    p0 = (root / r0.split / r0.class_folder / r0.dst_name) if HASH_FROM == "grouped" \
        else (root / r0.old_split / r0.class_folder / r0.file)
    if not p0.exists():
        sys.exit(f"STOP: first listed file not found: {p0.resolve()}\n"
                 f"Subfolders of {root.resolve()}: {sorted(d.name for d in root.iterdir() if d.is_dir())[:10]}")
    cache = Path("release_hash_cache.csv")      # avoids re-hashing 87,867 files when a later check stops
    if cache.exists():
        c = pd.read_csv(cache)
        if len(c) == len(sd) and (c.dst_name.values == sd.dst_name.values).all():
            print(f"Using cached hashes from {cache} (delete it to re-hash)")
            sd["sha256"] = c.sha256.values
    hashes, missing = [], 0
    for i, r in enumerate(sd.itertuples(index=False), 1):
        if "sha256" in sd.columns:
            hashes = list(sd.sha256)
            break
        p = (Path(GROUPED_ROOT) / r.split / r.class_folder / r.dst_name) if HASH_FROM == "grouped" \
            else (Path(LOCAL_ROOT) / r.old_split / r.class_folder / r.file)
        if not p.exists():
            missing += 1
            hashes.append(None)
        else:
            hashes.append(sha256_file(p))
        if i % 10000 == 0:
            print(f"  hashed {i}/{len(sd)}", flush=True)
    if not missing and not cache.exists():
        pd.DataFrame({"dst_name": sd.dst_name.values, "sha256": hashes}).to_csv(cache, index=False)
    if missing:
        sys.exit(f"STOP: {missing} files listed in split_definition.csv not found "
                 f"under {GROUPED_ROOT if HASH_FROM == 'grouped' else LOCAL_ROOT}")
    if HASH_FROM == "grouped":       # train/ valid/ test/ must hold exactly the listed files, nothing more
        img = (".jpg", ".jpeg", ".png", ".bmp")
        listed = set(zip(sd.split, sd.class_folder, sd.dst_name))
        extra = []
        for s in ("train", "valid", "test"):
            for p in (Path(GROUPED_ROOT) / s).rglob("*"):
                if p.is_file() and p.suffix.lower() in img:
                    rel = p.relative_to(Path(GROUPED_ROOT) / s).parts
                    if len(rel) != 2 or (s, rel[0], rel[1]) not in listed:
                        extra.append(str(p))
        others = sorted(d.name for d in Path(GROUPED_ROOT).iterdir()
                        if d.is_dir() and d.name not in ("train", "valid", "test"))
        if others:
            print(f"NOTE: other folders in {GROUPED_ROOT} were ignored: {others}")
        if extra:
            pd.Series(extra, dtype=str).to_csv("unlisted_files.txt", index=False, header=False)
            sys.exit(f"STOP: {len(extra)} images in train/valid/test are not in split_definition.csv "
                     f"(listed in unlisted_files.txt)")
    sd["sha256"] = hashes
    out = sd[COLS].sort_values(["class_folder", "file", "npd_subset"]).reset_index(drop=True)
    check_integrity(out)
    out.to_csv("split_assignment.csv", index=False)
    cs = assignment_checksum(out)
    Path("split_assignment.sha256").write_text(cs + "  split_assignment (see rebuild_split.py)\n")
    print(f"Wrote split_assignment.csv ({len(out)} rows)\nAssignment checksum (publish this): {cs}")


def rebuild():
    if not Path(ASSIGNMENT).is_file():
        sys.exit(f"STOP: {Path(ASSIGNMENT).resolve()} not found. It is produced by MODE = 'release' "
                 "(authors) and published with this script; set ASSIGNMENT to its path.")
    if not (Path(NPD_ROOT) / "train").is_dir() or not (Path(NPD_ROOT) / "valid").is_dir():
        sys.exit(f"STOP: {Path(NPD_ROOT).resolve()} must contain the NPD train/ and valid/ folders.")
    df = pd.read_csv(ASSIGNMENT)
    if set(COLS) - set(df.columns):
        sys.exit(f"STOP: {ASSIGNMENT} lacks {set(COLS) - set(df.columns)}")
    cs = assignment_checksum(df)
    print(f"Assignment checksum: {cs}")
    if EXPECTED_SHA256 and cs != EXPECTED_SHA256:
        sys.exit("STOP: assignment checksum differs from the published value; the CSV was changed.")
    if not EXPECTED_SHA256:
        print("NOTE: EXPECTED_SHA256 not set; compare the value above with the published checksum.")
    check_integrity(df)
    root, out = Path(NPD_ROOT), Path(OUT_ROOT)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"STOP: {out} is not empty.")
    out.mkdir(parents=True, exist_ok=True)
    missing, bad = [], []
    for i, r in enumerate(df.itertuples(index=False), 1):
        src = root / r.npd_subset / r.class_folder / r.file
        if not src.exists():
            missing.append(str(src))
            continue
        dst = out / r.split / r.class_folder / r.dst_name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)                                # byte copy, no re-encoding
        if VERIFY_FILES and sha256_file(dst) != r.sha256:
            bad.append(str(src))
        if i % 10000 == 0:
            print(f"  copied {i}/{len(df)}", flush=True)
    pd.Series(missing, dtype=str).to_csv(out / "missing_files.txt", index=False, header=False)
    pd.Series(bad, dtype=str).to_csv(out / "hash_mismatch.txt", index=False, header=False)
    n = {s: sum(1 for p in (out / s).rglob("*") if p.is_file()) for s in ("train", "valid", "test")
         if (out / s).exists()}
    print(f"Copied per subset: {n}; missing source files: {len(missing)}; hash mismatches: {len(bad)}")
    if missing or bad:
        sys.exit("The rebuilt split is NOT identical to the article's split (see missing_files.txt / "
                 "hash_mismatch.txt). Check that NPD_ROOT points to the unmodified download.")
    print("OK: rebuilt split is byte-identical to the one used in the article.")


if __name__ == "__main__":
    assert MODE in ("release", "rebuild"), MODE
    release() if MODE == "release" else rebuild()
