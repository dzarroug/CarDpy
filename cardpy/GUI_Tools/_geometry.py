"""Crop-box helpers with no GUI dependency (usable without tkinter)."""
import numpy as np


def crop_bounds(bounds, shape):
    rows, columns = shape[:2]
    if bounds is None:
        return [0, columns, 0, rows]
    values = np.asarray(bounds, dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError('Crop bounds must be [x_start, x_end, y_start, y_end].')
    x0, x1 = sorted(values[:2])
    y0, y1 = sorted(values[2:])
    x0 = min(columns - 1, max(0, int(np.floor(x0))))
    y0 = min(rows - 1, max(0, int(np.floor(y0))))
    x1 = min(columns, max(x0 + 1, int(np.ceil(x1))))
    y1 = min(rows, max(y0 + 1, int(np.ceil(y1))))
    return [x0, x1, y0, y1]


def scale_crop(bounds, source_shape, target_shape):
    x_scale = target_shape[1] / source_shape[1]
    y_scale = target_shape[0] / source_shape[0]
    return crop_bounds(np.asarray(bounds) * [x_scale, x_scale, y_scale, y_scale], target_shape)