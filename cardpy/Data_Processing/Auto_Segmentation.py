"""
Auto_Segmentation.py -- segmentation mode = 'auto'

Runs Sascha Stocker's nnUNet_cDTI pipeline (YOLO heart crop -> nnUNet LV
5-fold ensemble -> YOLO RV insertion points), bundled in nnunet_cdti/, on
CarDpy's average DWI and MD maps, then converts the result into CarDpy's
contour format:
  endo/epi : 200-point closed curves, x = column, y = row (same as New_GUI)
  RVIPs    : one (x, y) point each, or None if not detected

Weights (~4 GB, gated Hugging Face repo sash99666/cdti-lv-baseline):
request access on the model page, run `hf auth login` once; the first run
downloads them into ~/.cache/cardpy/cdti-lv-baseline (or CARDPY_AUTOSEG_WEIGHTS).
"""
import os
import sys
import shutil
import tempfile
import subprocess

import numpy as np

N_CONTOUR_POINTS = 200
DEFAULT_WEIGHTS = os.path.join(os.path.expanduser('~'), '.cache', 'cardpy', 'cdti-lv-baseline')


def _clean_ring(lv):
    """Largest LV component with exactly one cavity; None if the ring is open."""
    from scipy import ndimage
    labels, n = ndimage.label(lv)
    if n == 0:
        return None
    sizes = ndimage.sum(lv, labels, range(1, n + 1))
    lv = labels == (np.argmax(sizes) + 1)
    filled = ndimage.binary_fill_holes(lv)
    holes, n_holes = ndimage.label(filled & ~lv)
    if n_holes == 0:
        return None
    hole_sizes = ndimage.sum(holes > 0, holes, range(1, n_holes + 1))
    cavity = holes == (np.argmax(hole_sizes) + 1)
    return filled & ~cavity, filled, cavity


def _boundary_curve(region):
    """Closed 200-point periodic spline around a binary region, as (x=col, y=row)."""
    from skimage.measure import find_contours
    from scipy.interpolate import splprep, splev
    padded = np.pad(region.astype(float), 1)
    curves = find_contours(padded, 0.5)
    curve = max(curves, key=len) - 1.0
    xy = curve[:, ::-1]
    if np.allclose(xy[0], xy[-1]):
        xy = xy[:-1]
    step = max(1, len(xy) // 40)
    xy = xy[::step]
    closed = np.vstack((xy, xy[:1]))
    tck, _ = splprep(closed.T, s=len(xy) * 0.25, per=1)
    out = np.column_stack(splev(np.linspace(0, 1, N_CONTOUR_POINTS), tck))
    out[-1] = out[0]
    return out


def _point(layer):
    from scipy import ndimage
    if not np.any(layer):
        return None
    row, col = ndimage.center_of_mass(layer)
    return [float(col), float(row)]


def auto_segment(avg_dwi, md, weights_dir=None, work_dir=None, case='CarDpy'):
    """
    avg_dwi, md : [rows, cols, slices] on the contouring grid (MD in um^2/ms, not normalized).
    Returns a list (one entry per slice) of dicts with keys
      mask (bool, model LV after ring cleanup), endo, epi (N x 2), antRVIP, infRVIP ([x, y] or None),
    or None for a slice where no usable closed LV ring was found.
    """
    import nibabel as nib
    from cardpy.Data_Processing.nnunet_cdti import deployable as deploy

    weights = weights_dir or os.environ.get('CARDPY_AUTOSEG_WEIGHTS') or DEFAULT_WEIGHTS
    weights = os.path.abspath(os.path.expanduser(os.fspath(weights)))
    if not deploy._weights_present(weights):
        print('Downloading auto segmentation weights (~4 GB) into %s' % weights)
        try:
            deploy.download_weights(weights)
        except Exception as error:
            raise RuntimeError('Could not download weights from huggingface.co/%s. Request access on '
                               'that page, then run `hf auth login`.' % deploy.HF_REPO) from error

    temporary = tempfile.TemporaryDirectory() if work_dir is None else None
    root = temporary.name if temporary is not None else work_dir
    in_dir, out_dir = os.path.join(root, 'input'), os.path.join(root, 'output')
    for folder in (in_dir, out_dir):
        shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder)

    try:
        n_slices = avg_dwi.shape[2]
        for slc in range(n_slices):
            for channel, image in ((0, avg_dwi), (1, md)):
                array = np.nan_to_num(np.real(image[:, :, slc]), nan=0.0, posinf=0.0, neginf=0.0)
                nib.save(nib.Nifti1Image(array.astype(np.float32), np.eye(4)),
                         os.path.join(in_dir, '%s_slice%02d_%04d.nii.gz' % (case, slc + 1, channel)))

        # Run the model in a separate Python process. torch, dipy and scikit-learn each ship
        # their own OpenMP runtime on macOS; loading them in one process can segfault.
        command = [sys.executable, '-m', 'cardpy.Data_Processing.nnunet_cdti.deployable',
                   '--input', in_dir, '--output', out_dir, '--weights', weights]
        if subprocess.run(command).returncode != 0:
            raise RuntimeError('Auto segmentation subprocess failed (see output above).')

        results = []
        for slc in range(n_slices):
            path = os.path.join(out_dir, '%s_slice%02d.nii.gz' % (case, slc + 1))
            if not os.path.isfile(path):
                print('Auto segmentation: no output for slice %d.' % (slc + 1))
                results.append(None)
                continue
            layers = np.asarray(nib.load(path).get_fdata()) > 0
            ring = _clean_ring(layers[..., 0])
            if ring is None:
                print('Auto segmentation: slice %d has no closed LV ring.' % (slc + 1))
                results.append(None)
                continue
            mask, filled, cavity = ring
            results.append({
                'mask':    mask,
                'epi':     _boundary_curve(filled),
                'endo':    _boundary_curve(cavity),
                'antRVIP': _point(layers[..., 1]),
                'infRVIP': _point(layers[..., 2]),
            })
        return results
    finally:
        if temporary is not None:
            temporary.cleanup()

def _repo_box_to_cardpy(box, shape):
    """YOLO/repo box (row_min, row_max, col_min, col_max) -> CarDpy (x_start, x_end, y_start, y_end),
    x = column, y = row, exclusive ends, clipped to the image (squaring can run past the edge)."""
    rows, cols = shape
    r0, r1, c0, c1 = (int(v) for v in box[:4])
    return (max(0, c0), min(cols, c1), max(0, r0), min(rows, r1))


def crop_image(stacked, bvals):
    """Image the crop detector sees for each slice: mean |signal| over the diffusion-weighted
    volumes (b > min b), [rows, cols, slices]. Mirrors the averaged DWI auto_segment uses."""
    stacked = np.abs(np.asarray(stacked))
    bvals = np.asarray(bvals, dtype=float).ravel()
    diffusion = bvals > bvals.min()
    if not diffusion.any():           # b0-only input: fall back to all volumes
        diffusion[:] = True
    return np.nanmean(stacked[..., diffusion], axis=3)


def auto_crop_box(stacked, bvals, weights_dir=None, work_dir=None, conf=0.25, case='CarDpy'):
    """
    YOLO heart crop (stage 1 of Sascha's pipeline) on stacked data [rows, cols, slices, vols].

    Returns (coordinates, detected):
      coordinates : [x_start, x_end, y_start, y_end], each a per-slice list -- the same format
                    IntERACT returns (x = column, y = row, exclusive ends)
      detected    : per-slice bool; slices with no detection get the full image
    Only yolo/crop.pt is downloaded if the weights folder is missing it.
    """
    import json
    import nibabel as nib
    from cardpy.Data_Processing.nnunet_cdti import deployable as deploy

    weights = weights_dir or os.environ.get('CARDPY_AUTOSEG_WEIGHTS') or DEFAULT_WEIGHTS
    weights = os.path.abspath(os.path.expanduser(os.fspath(weights)))
    if not deploy._crop_weights_present(weights):
        print('Downloading the heart-crop model into %s' % weights)
        try:
            deploy.download_crop_weights(weights)
        except Exception as error:
            raise RuntimeError('Could not download weights from huggingface.co/%s. Request access on '
                               'that page, then run `hf auth login`.' % deploy.HF_REPO) from error

    image = crop_image(stacked, bvals)
    rows, cols, n_slices = image.shape
    temporary = tempfile.TemporaryDirectory() if work_dir is None else None
    root = temporary.name if temporary is not None else work_dir
    in_dir, out_dir = os.path.join(root, 'crop_input'), os.path.join(root, 'crop_output')
    for folder in (in_dir, out_dir):
        shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder)
    try:
        for slc in range(n_slices):
            array = np.nan_to_num(image[:, :, slc], nan=0.0, posinf=0.0, neginf=0.0)
            nib.save(nib.Nifti1Image(array.astype(np.float32), np.eye(4)),
                     os.path.join(in_dir, '%s_slice%02d_0000.nii.gz' % (case, slc + 1)))
        # separate process for the same OpenMP reason as auto_segment
        command = [sys.executable, '-m', 'cardpy.Data_Processing.nnunet_cdti.deployable', '--crop-only',
                   '--input', in_dir, '--output', out_dir, '--weights', weights, '--conf', str(conf)]
        if subprocess.run(command).returncode != 0:
            raise RuntimeError('Auto crop subprocess failed (see output above).')
        with open(os.path.join(out_dir, 'crop_boxes.json')) as f:
            boxes = json.load(f)
    finally:
        if temporary is not None:
            temporary.cleanup()

    coordinates, detected = [[], [], [], []], []
    for slc in range(n_slices):
        box = boxes.get('%s_slice%02d' % (case, slc + 1))
        detected.append(box is not None)
        if box is None:
            print('Auto crop: no heart detected on slice %d; using the full image.' % (slc + 1))
            values = (0, cols, 0, rows)
        else:
            values = _repo_box_to_cardpy(box, (rows, cols))
        for i, v in enumerate(values):
            coordinates[i].append(int(v))
    return coordinates, detected