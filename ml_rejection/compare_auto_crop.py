"""
compare_auto_crop.py
Check Sascha's YOLO heart crop against the IntERACT boxes from earlier CarDpy runs.

For each CarDpy_Output folder it loads the Unrung stage (*_Unrung/Unrung.nii + .bvals)
and the user's crop (13_Diagnostics/Rejection_Configuration.json, or Crop_Coordinates.txt),
runs auto_crop_box on the same images, and reports per slice:
  iou             overlap of the two boxes
  manual_covered  fraction of the IntERACT box inside the YOLO box (1.0 = heart fully kept)
  area_ratio      YOLO area / IntERACT area

Usage:
    python ml_rejection/compare_auto_crop.py OUT_DIR [OUT_DIR ...] [--weights DIR] [--csv out.csv]
"""
import argparse
import glob
import json
import os
import re

import nibabel as nib
import numpy as np
import pandas as pd

from cardpy.Data_Processing.Auto_Segmentation import auto_crop_box, crop_image

def load_unrung(out_dir):
    hits = glob.glob(os.path.join(out_dir, '*_Unrung', 'Unrung.nii*'))
    if not hits:
        raise FileNotFoundError(f'no *_Unrung/Unrung.nii in {out_dir}')
    image = np.asarray(nib.load(hits[0]).dataobj, dtype=np.float32)
    bvals = np.loadtxt(os.path.join(os.path.dirname(hits[0]), 'Unrung.bvals'))
    return image, np.atleast_1d(bvals)


def load_manual_crop(out_dir):
    diag = os.path.join(out_dir, '13_Diagnostics')
    config = os.path.join(diag, 'Rejection_Configuration.json')
    if os.path.exists(config):
        with open(config) as f:
            return [list(map(int, c)) for c in json.load(f)['crop_coordinates']]
    with open(os.path.join(diag, 'Crop_Coordinates.txt')) as f:
        rows = re.findall(r'x_start=(\d+), x_end=(\d+), y_start=(\d+), y_end=(\d+)', f.read())
    return [list(map(int, col)) for col in zip(*rows)]


def box_stats(manual, auto):
    """Boxes as (x_start, x_end, y_start, y_end), exclusive ends."""
    area = lambda b: max(0, b[1] - b[0]) * max(0, b[3] - b[2])
    inter = (max(manual[0], auto[0]), min(manual[1], auto[1]),
             max(manual[2], auto[2]), min(manual[3], auto[3]))
    i, m, a = area(inter), area(manual), area(auto)
    return dict(iou=i / max(m + a - i, 1), manual_covered=i / max(m, 1), area_ratio=a / max(m, 1))

def save_overlay(img2d, manual, auto, path):
    """Average DWI with the IntERACT box (green) and YOLO box (magenta)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(img2d, cmap='gray', vmax=np.percentile(img2d, 99.5))
    for (x0, x1, y0, y1), color, label in ((manual, 'lime', 'IntERACT'), (auto, 'magenta', 'YOLO')):
        ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0,
                               fill=False, edgecolor=color, lw=2, label=label))
    ax.legend(loc='lower right')
    ax.axis('off')
    ax.set_title(os.path.splitext(os.path.basename(path))[0])
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out_dirs', nargs='+', help='CarDpy_Output folders with a saved heart crop')
    ap.add_argument('--weights', default=None)
    ap.add_argument('--csv', default='auto_crop_comparison.csv')
    args = ap.parse_args()

    rows = []
    for out_dir in args.out_dirs:
        image, bvals = load_unrung(out_dir)
        manual = load_manual_crop(out_dir)
        if len(manual[0]) != image.shape[2]:
            print(f'skip {out_dir}: crop has {len(manual[0])} slices, image has {image.shape[2]}')
            continue
        full = [0, image.shape[1], 0, image.shape[0]]
        auto, detected = auto_crop_box(image, bvals, weights_dir=args.weights)
        avg = crop_image(image, bvals)
        name = os.path.basename(os.path.dirname(os.path.normpath(out_dir)))   # e.g. V000
        fig_dir = os.path.splitext(args.csv)[0] + '_overlays'
        os.makedirs(fig_dir, exist_ok=True)
        for s in range(image.shape[2]):
            m = [c[s] for c in manual]
            a = [c[s] for c in auto]
            if m == full:          # ML/manual-mode runs saved the full image, not a user crop
                continue
            save_overlay(avg[:, :, s], m, a, os.path.join(fig_dir, f'{name}_slice{s}.png'))
            rows.append(dict(dataset=out_dir, slice=s, detected=detected[s],
                             manual=m, auto=a, **box_stats(m, a)))

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit('no user-drawn crops found')
    df.to_csv(args.csv, index=False)
    print(df[['dataset', 'slice', 'detected', 'iou', 'manual_covered', 'area_ratio']].to_string(index=False))
    print(f'\n{len(df)} slices | detected {df.detected.mean():.0%} | median IoU {df.iou.median():.2f} | '
          f'IntERACT box fully inside YOLO box: {(df.manual_covered > 0.99).mean():.0%} | '
          f'median area ratio {df.area_ratio.median():.2f}')
    print(f'wrote {args.csv}')


if __name__ == '__main__':
    main()