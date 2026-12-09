# CarDpy for 3D Slicer

First version: fully automatic. Auto heart crop, shot rejection (algorithm or CNN-Reject),
no respiratory sorting, and auto LV segmentation. When the run finishes, Slicer loads the
MD, FA and HA maps over the average DWI, with the LV mask as an outline.

## Requirements
- 3D Slicer with Python 3.12 or newer. On Apple Silicon Macs, use the Apple Silicon (arm64)
  build; it is a Preview release as of Dec 2026.
- CarDpy installed in Slicer's Python. Run this in the Slicer Python console, then restart Slicer:
  ```python
  slicer.util.pip_install("-e /path/to/CarDpy")
  ```
- Access to the auto-segmentation weights (Hugging Face `sash99666/cdti-lv-baseline`).
  They download on the first run.

## Load the module
Go to Edit → Application Settings → Modules → Additional module paths, add `slicer/CarDpy`,
and restart Slicer. The module is under Modules → Diffusion → CarDpy.

## Outputs
The normal CarDpy_Output folders, plus `14_Slicer_Maps/`: Avg_DWI, MD, FA and HA
(NaN outside the LV) and LV_Mask, as NIfTI.

## Not yet supported in Slicer
CarDpy's own windows (manual crop, rejection review, manual contouring, the respiratory
stomach crop). If auto segmentation can't find the LV on a slice, the run stops with a
message instead of opening manual contouring.