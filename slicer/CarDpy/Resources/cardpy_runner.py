"""
cardpy_runner.py -- run CarDpy with no windows, for the Slicer module.

    PythonSlicer cardpy_runner.py STUDY_ROOT SETTINGS.json

SETTINGS.json holds only the config values to change; everything else comes
from cardpy.config.DEFAULT_CONFIG. After the normal CarDpy outputs, it writes
14_Slicer_Maps/ (Avg_DWI, MD, FA, HA as NIfTI, NaN outside the LV, plus
LV_Mask) on the same grid and orientation as the other CarDpy NIfTIs.

Manual steps: when CarDpy would open one of its windows, the runner instead saves
the images, prints one "CARDPY_REQUEST {json}" line, and waits. The Slicer module
shows the images and sends the user's answer back as one JSON line on stdin.
"""
import copy
import json
import os
import sys
import tempfile
import types

import matplotlib
matplotlib.use('Agg')            # figures are saved to disk; no window backend in Slicer

import nibabel as nib
import numpy as np
from scipy.interpolate import splev, splprep

from cardpy.config import DEFAULT_CONFIG
from cardpy.Data_Processing import Rejection
from cardpy.GUI_Tools._geometry import crop_bounds as box_in_image
from cardpy.pipeline import process

MAPS_FOLDER = '14_Slicer_Maps'
REQUEST = 'CARDPY_REQUEST '


def ask_slicer(request):
    """Send a request to the Slicer module and wait for its answer."""
    print('\n' + REQUEST + json.dumps(request), flush=True)
    line = sys.stdin.readline()
    answer = json.loads(line) if line.strip() else {'cancelled': True}   # empty = Slicer closed
    if answer.get('cancelled'):
        sys.exit('Cancelled in Slicer.')
    return answer


def slicer_crop(images, organ, gui_version='v2', initial_coordinates=None):
    """Same inputs and output as IntERACT's INTERACT_GUI, with the box drawn in Slicer."""
    magnitude = np.abs(np.asarray(images))
    projection = np.max(np.where(np.isfinite(magnitude), magnitude, 0), axis=3)   # as in IntERACT_v2
    n_slices = projection.shape[2]
    boxes = [None] * n_slices if initial_coordinates is None else np.asarray(initial_coordinates).T
    boxes = [box_in_image(box, projection.shape) for box in boxes]
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, 'Crop.nii.gz')
        # 1 mm voxels, so Slicer positions are pixel indices: column = -R, row = -A, slice = S
        orientation = np.array([[0, -1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
        nib.save(nib.Nifti1Image(projection.astype(np.float32), orientation), path)
        answer = ask_slicer({'type': 'crop', 'organ': organ, 'image': path, 'boxes': boxes})
    if len(answer['boxes']) != n_slices:
        raise ValueError('Slicer returned %d crop boxes for %d slices.' % (len(answer['boxes']), n_slices))
    boxes = [box_in_image(box, projection.shape) for box in answer['boxes']]
    return [list(values) for values in zip(*boxes)]


heart_boxes = None        # last heart crop, only used to centre the review thumbnails
_heart_crop = Rejection._heart_crop


def remember_heart_crop(*args, **kwargs):
    global heart_boxes
    coordinates = _heart_crop(*args, **kwargs)
    heart_boxes = np.asarray(coordinates).T.tolist()
    return coordinates


def slicer_review(images, keep, diagnostics_path=None, bvals=None, bvecs=None,
                  save_decisions=True, initial_keep=None):
    """Same inputs, output and Rejection_Decisions.json as Rejection._manual_rejection_review."""
    automatic = np.asarray(keep, dtype=np.uint8)
    start = automatic if initial_keep is None else np.asarray(initial_keep, dtype=np.uint8)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, 'Review.npy')
        np.save(path, np.abs(images).astype(np.float32))
        answer = ask_slicer({'type': 'review', 'images': path, 'automatic': automatic.tolist(),
                             'keep': start.tolist(), 'bvals': np.asarray(bvals, dtype=float).tolist(),
                             'boxes': heart_boxes})
    final = np.asarray(answer['keep'], dtype=np.uint8)
    if final.shape != automatic.shape or not np.isin(final, (0, 1)).all():
        raise ValueError('Slicer returned rejection decisions that do not match the images.')
    if save_decisions and diagnostics_path:
        name = ('reject', 'keep')
        decisions = [{'slice_index': slc, 'stacked_image_index': i, 'b_value': float(bvals[i]),
                      'b_vector': [float(v) for v in bvecs[i]],
                      'automatic_decision': name[automatic[slc, i]], 'manual_decision': name[final[slc, i]],
                      'manually_changed': bool(automatic[slc, i] != final[slc, i])}
                     for slc in range(final.shape[0]) for i in range(final.shape[1])]
        folder = os.path.join(diagnostics_path, '13_Diagnostics')
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, 'Rejection_Decisions.json'), 'w', encoding='utf-8') as f:
            json.dump({'automatic_keep': automatic.tolist(), 'final_keep': final.tolist(),
                       'decisions': decisions}, f, indent=2)
    return final


contour_windows = 0


def fit_contour(points):
    """200-point closed contour through the points: same spline as CarDpy's contouring window."""
    closed = np.asarray(points + [points[0]], dtype=float)
    tck, _ = splprep(closed.T, s=0)
    return np.column_stack(splev(np.linspace(0, 1, 200), tck))


def slicer_contour(avg_diff_image, ADC_image, E1_image, gui_version='v2', crop_bounds=None, md_max=3.0,
                   point_size=8.0, scan_name=None, initial_contours=None, return_crop=False):
    """Same inputs and output as IntERCOMS_Spline.New_GUI, with the contours drawn in Slicer."""
    global contour_windows
    contour_windows += 1
    magnitude = np.abs(np.asarray(avg_diff_image))
    crop = box_in_image(crop_bounds, magnitude.shape)
    points = {'epi': [], 'endo': [], 'antRVIP': [], 'infRVIP': []}
    for stage, contour in (initial_contours or {}).items():
        contour = np.asarray(contour, dtype=float)
        if stage in ('epi', 'endo'):               # 20 edit points, as in CarDpy
            if np.allclose(contour[0], contour[-1]):
                contour = contour[:-1]
            contour = contour[np.linspace(0, len(contour), min(20, len(contour)), endpoint=False, dtype=int)]
        points[stage] = contour.tolist()
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, 'Contour.npz')
        np.savez(path, magnitude=magnitude.astype(np.float32), MD=np.real(ADC_image).astype(np.float32),
                 E1=np.abs(E1_image).astype(np.float32))
        answer = ask_slicer({'type': 'contour', 'images': path, 'crop': crop, 'md_max': md_max,
                             'points': points, 'number': contour_windows})['points']
    contours = {}
    for stage in points:                           # None = not edited: keep the exact original
        if answer[stage] is None:
            contours[stage] = np.asarray(initial_contours[stage], dtype=float)
        else:
            contours[stage] = fit_contour(answer[stage]) if stage in ('epi', 'endo') else np.asarray(answer[stage])
    result = [contours['endo'][:, 0].tolist(), contours['endo'][:, 1].tolist(),
              contours['epi'][:, 0].tolist(), contours['epi'][:, 1].tolist(),
              tuple(contours['antRVIP'][-1].tolist()), tuple(contours['infRVIP'][-1].tolist())]
    return (result, crop) if return_crop else result


def use_slicer_windows():
    """CarDpy imports its windows only when it opens one, so it picks up this replacement."""
    Rejection._heart_crop = remember_heart_crop
    Rejection._manual_rejection_review = slicer_review
    for name, function, replacement in (('IntERACT', 'INTERACT_GUI', slicer_crop),
                                        ('IntERCOMS_Spline', 'New_GUI', slicer_contour)):
        module = types.ModuleType('cardpy.GUI_Tools.' + name)
        setattr(module, function, replacement)
        sys.modules[module.__name__] = module


def merge(base, changes):
    """Recursively overwrite base with the values in changes."""
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge(base[key], value)
        else:
            base[key] = value
    return base


def affine(header):
    """Same voxel-to-world matrix as Data_Saving.Save_Diffusion_Image_Data."""
    matrix = np.array([[0, -1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
    matrix[:3, :3] = matrix[:3, :3] @ np.diag([float(header[axis + ' Resolution']) for axis in 'XYZ'])
    return matrix


def save_maps(results, folder):
    os.makedirs(folder, exist_ok=True)
    A = affine(results['header'])
    mask = np.asarray(results['mask']) > 0
    save = lambda array, name: nib.save(nib.Nifti1Image(array, A), os.path.join(folder, name + '.nii.gz'))

    matrix, bvals = np.real(results['matrix']), np.asarray(results['bvals'])
    save(np.nanmean(matrix[:, :, :, bvals > bvals.min(), :], axis=(3, 4)).astype(np.float32), 'Avg_DWI')
    maps = {'MD': results['dti_metrics']['MD'], 'FA': results['dti_metrics']['FA'],
            'HA': results['cardiac_metrics']['HASF']}
    for name, data in maps.items():
        save(np.where(mask, np.real(np.asarray(data, dtype=float)), np.nan).astype(np.float32), name)
    save(mask.astype(np.uint8), 'LV_Mask')
    return folder


def main():
    study_root, settings_path = sys.argv[1], sys.argv[2]
    with open(settings_path) as f:
        config = merge(copy.deepcopy(DEFAULT_CONFIG), json.load(f))
    out = config['output']['directory'] or os.path.join(study_root, 'CarDpy_Output')
    config['output']['directory'] = out
    use_slicer_windows()
    results = process(study_root, config)
    folder = save_maps(results, os.path.join(out, MAPS_FOLDER))
    print('CARDPY_SLICER_MAPS=' + folder, flush=True)


if __name__ == '__main__':
    main()