"""
build_cache.py
Turn rejection_labels.csv + PURL_data into one training-ready array on disk.

Each sample is 3 channels x 128 x 128 (float16):
  ch0 = the 01_Unrung image itself
  ch1 = median of all averages for the same slice/direction
  ch2 = median of all images with the same b-value in the slice -- this is the
        reference shot_rejection actually compares against (b=0 vs all b=0;
        b>0 vs all b>0 across every direction)
All channels are scaled by the 99th percentile of ch1, so relative intensity
(e.g. signal dropout vs. reference) is preserved.

Ambiguous rows are dropped here. Split is by PARTICIPANT (both blips of a
participant always go in the same split) with a fixed seed.

Heart crop (--boxes auto): instead of the center 128x128 fit, each slice is cut
to its YOLO heart box (auto_crop_box), squared and enlarged by --margin, then
resized to 128x128 (ML_Rejection.heart_window, the same function used at inference).
Boxes are saved to <out>/crop_boxes.json and reused on reruns.

Usage:
    python ml_rejection/build_cache.py PURL_data rejection_labels.csv
    python ml_rejection/build_cache.py PURL_data rejection_labels.csv --boxes auto --out ml_rejection/cache_heart
Outputs (in ml_rejection/cache/, gitignored):
    X.npy       float16 [N, 3, 128, 128]  (memory-mapped)
    meta.csv    one row per sample, aligned with X: participant, split, y, ...
    info.json   how the cache was built (box_margin is null for the center fit)
"""
import json
import argparse
import glob
import os
import re

import nibabel as nib
import numpy as np
import pandas as pd
from cardpy.Data_Processing.ML_Rejection import heart_window

SIZE = 128


def fit(img, size=SIZE):
    """Center-crop or zero-pad a 2D image to size x size."""
    out = np.zeros((size, size), dtype=np.float32)
    h, w = img.shape
    ys, xs = max(0, (h - size) // 2), max(0, (w - size) // 2)
    crop = img[ys:ys + size, xs:xs + size]
    oy, ox = (size - crop.shape[0]) // 2, (size - crop.shape[1]) // 2
    out[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    return out

def load_boxes(root, datasets, path, weights=None):
    """YOLO heart box per dataset {dataset: [x_start, x_end, y_start, y_end] per-slice lists},
    detected on 01_Unrung and cached in path (only missing datasets are run)."""
    from cardpy.Data_Processing.Auto_Segmentation import auto_crop_box
    boxes = json.load(open(path)) if os.path.exists(path) else {}
    for i, ds in enumerate(datasets):
        if ds in boxes:
            continue
        folder = os.path.join(root, ds, "01_Unrung")
        U = np.asarray(nib.load(glob.glob(os.path.join(folder, "*.nii*"))[0]).dataobj, dtype=np.float32)
        bvals = np.atleast_1d(np.loadtxt(glob.glob(os.path.join(folder, "*.bval*"))[0]))
        coords, detected = auto_crop_box(U, bvals, weights_dir=weights)
        boxes[ds] = coords
        print(f"[box {i + 1}/{len(datasets)}] {ds}: detected {sum(detected)}/{len(detected)} slices")
        with open(path, "w") as f:
            json.dump(boxes, f)
    return boxes

def participant_of(dataset):
    m = re.search(r"Healthy_Volunteer_\d+", dataset)
    return m.group(0) if m else dataset.split(os.sep)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("labels")
    ap.add_argument("--out", default=os.path.join("ml_rejection", "cache"))
    ap.add_argument("--val", type=int, default=5, help="participants in validation")
    ap.add_argument("--test", type=int, default=5, help="participants in test")
    ap.add_argument("--seed", type=int, default=51)
    ap.add_argument("--test-ids", default="", help="comma-separated participants forced into test")
    ap.add_argument("--boxes", default=None, help="'auto' = YOLO heart crop per slice (default: center fit)")
    ap.add_argument("--margin", type=float, default=1.25, help="heart window = box side x margin")
    ap.add_argument("--weights", default=None, help="auto-segmentation weights folder (for --boxes auto)")
    args = ap.parse_args()

    df = pd.read_csv(args.labels)
    full_by_ds = {k: v for k, v in df.groupby("dataset")}   # all volumes, incl. ambiguous
    n_all = len(df)
    df = df[~df["ambiguous"].astype(bool)].reset_index(drop=True)
    df["y"] = (df["label"] == "rejected").astype(np.int8)
    df["participant"] = df["dataset"].map(participant_of)

    # participant-level split
    people = sorted(df["participant"].unique())
    forced = [p for p in args.test_ids.split(",") if p]
    rng = np.random.default_rng(args.seed)
    rest = [p for p in people if p not in forced]
    rng.shuffle(rest)
    if forced:
        test = set(forced)
        val = set(rest[:args.val])
    else:
        rng.shuffle(people)
        test = set(people[:args.test])
        val = set(people[args.test:args.test + args.val])
    df["split"] = ["test" if p in test else "val" if p in val else "train"
                   for p in df["participant"]]

    os.makedirs(args.out, exist_ok=True)
    boxes = None
    if args.boxes == "auto":
        boxes = load_boxes(args.root, list(df["dataset"].unique()),
                           os.path.join(args.out, "crop_boxes.json"), args.weights)
    elif args.boxes is not None:
        raise SystemExit("--boxes must be 'auto' (or omitted for the center fit)")
    X = np.lib.format.open_memmap(os.path.join(args.out, "X.npy"), mode="w+",
                                  dtype=np.float16, shape=(len(df), 3, SIZE, SIZE))
    shapes = set()
    for d_i, (ds, g) in enumerate(df.groupby("dataset", sort=False)):
        nii = glob.glob(os.path.join(args.root, ds, "01_Unrung", "*.nii*"))[0]
        U = np.asarray(nib.load(nii).dataobj, dtype=np.float32)
        shapes.add(U.shape[:2])
        full = full_by_ds[ds]
        shell_med = {}
        for (s, d), gg in g.groupby(["slice", "direction"]):
            if boxes is not None:
                box = [c[s] for c in boxes[ds]]
                fit_s = lambda image: heart_window(image, box, SIZE, args.margin)
            else:
                fit_s = fit
            vols = full[(full.slice == s) & (full.direction == d)]["volume"].unique()
            b = float(gg["bval"].iloc[0])
            if (s, b) not in shell_med:
                shell_vols = full[(full.slice == s) & (np.isclose(full.bval, b))]["volume"].unique()
                shell_med[(s, b)] = np.median(U[:, :, s, shell_vols], axis=2)
            med = np.median(U[:, :, s, vols], axis=2)
            scale = max(float(np.percentile(med, 99)), 1e-6)
            med_f = fit_s(med / scale)
            shell_f = fit_s(shell_med[(s, b)] / scale)
            for idx, v in zip(gg.index, gg["volume"]):
                X[idx, 0] = fit_s(U[:, :, s, v] / scale)
                X[idx, 1] = med_f
                X[idx, 2] = shell_f
        print(f"[{d_i + 1}] {ds}: {len(g)} samples")
    X.flush()

    df.drop(columns=["label"]).to_csv(os.path.join(args.out, "meta.csv"), index=False)
    with open(os.path.join(args.out, "info.json"), "w") as f:
        json.dump(dict(size=SIZE, boxes=args.boxes,
                       box_margin=args.margin if boxes is not None else None), f, indent=2)
        
    with open(os.path.join(args.out, "info.json"), "w") as f:
        json.dump(dict(size=SIZE, boxes=args.boxes,
                       box_margin=args.margin if boxes is not None else None), f, indent=2)

    print("\n=== CACHE ===")
    print(f"samples: {len(df)} (dropped {n_all - len(df)} ambiguous)")
    print(f"in-plane shapes seen: {sorted(shapes)}  (all fit to {SIZE}x{SIZE})")
    for sp in ["train", "val", "test"]:
        part = df[df.split == sp]
        print(f"{sp:5s}: {part.participant.nunique():2d} participants | {len(part):6d} imgs | "
              f"{int(part.y.sum()):5d} rejected ({100 * part.y.mean():.2f}%)")
    tr = df[df.split == "train"]
    print(f"pos_weight (train neg/pos): {(len(tr) - tr.y.sum()) / tr.y.sum():.1f}")
    print(f"wrote {args.out}/X.npy and meta.csv")


if __name__ == "__main__":
    main()