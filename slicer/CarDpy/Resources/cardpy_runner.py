"""
cardpy_runner.py -- run CarDpy with no windows, for the Slicer module.

    PythonSlicer cardpy_runner.py STUDY_ROOT SETTINGS.json

SETTINGS.json holds only the config values to change; everything else comes
from cardpy.config.DEFAULT_CONFIG. After the normal CarDpy outputs, it writes
14_Slicer_Maps/ (Avg_DWI, MD, FA, HA as NIfTI, NaN outside the LV, plus
LV_Mask) on the same grid and orientation as the other CarDpy NIfTIs.
"""
import copy
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')            # figures are saved to disk; no window backend in Slicer

import nibabel as nib
import numpy as np

from cardpy.config import DEFAULT_CONFIG
from cardpy.pipeline import process

MAPS_FOLDER = '14_Slicer_Maps'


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
    try:
        results = process(study_root, config)
    except ModuleNotFoundError as error:
        if 'tkinter' in str(error):
            sys.exit('CarDpy needed one of its windows (for example, auto segmentation found no LV on a '
                     'slice and fell back to manual contouring). Windows are not available inside Slicer yet.')
        raise
    folder = save_maps(results, os.path.join(out, MAPS_FOLDER))
    print('CARDPY_SLICER_MAPS=' + folder, flush=True)


if __name__ == '__main__':
    main()
