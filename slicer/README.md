# CarDpy for 3D Slicer

Runs the CarDpy pipeline from a Slicer panel. Every step can run automatically, or pause so you
can do it by hand in Slicer. When the run finishes, Slicer loads the MD, FA and HA maps over the
average DWI, with the LV mask as an outline.

## Install
1. Install 3D Slicer. It needs Python 3.12 or newer. On Apple Silicon Macs, use the Apple Silicon
   (arm64) build. It is a Preview release as of Dec 2026. On Windows and Linux, use the Stable release (5.12 or newer) from https://download.slicer.org. CarDpy has not been tested there yet. Intel Macs are not supported.
2. On the CarDpy GitHub page, switch to the `dev` branch, then Code → Download ZIP. Unzip it and put
   the folder somewhere permanent, because Slicer runs CarDpy from there.
3. Open Slicer and drag the `slicer/CarDpy` folder (the one that contains `CarDpy.py`) onto its
   window. Choose **Add Python scripted modules to the application**, click OK, then Yes.
4. Open Modules → Diffusion → CarDpy, choose your study folder, and click **Run**. The first time,
   it offers to install CarDpy. Accept, and restart Slicer when it asks.
5. For the automatic heart crop and segmentation, request access to the model weights at
   https://huggingface.co/sash99666/cdti-lv-baseline and create an access token in your Hugging Face
   settings. Then run this once in the Slicer Python console:
   ```python
   from huggingface_hub import login
   login("your token")
   ```
   Without access to weights, use Manual for the heart crop and segmentation.

To update, download the ZIP again, replace the folder with the new one in the same place, and
restart Slicer.

## Run
1. Choose the study folder, the DICOM subfolder, and the slices (numbered from 0; empty = all).
2. Choose the processing options and click **Run**. The log shows the progress of the run.
3. If a step needs you, the run pauses. Do the step, then click **Continue** (or **Finish** in the
   rejection review).

**Load results** opens the maps of an earlier run without running it again.

## Manual steps
| Step | Option | What to do |
|---|---|---|
| Heart crop | Heart crop: Auto + review, or Manual | Drag the box handles to fit the heart. |
| Rejection review | Review rejection: ON, or Shot rejection: Manual | Click an image to switch keep (green) / reject (red). |
| Stomach crop | Respiratory sorting: ON (stomach crop) | Drag the box handles to fit the stomach. |
| Contouring | Segmentation: Auto + review, or Manual | Edit or draw the epicardium and endocardium, and place the two RV insertion points. |

If auto segmentation cannot find the LV on a slice, that slice opens for manual contouring.

Contouring:
- Draw: click a contour button, click around the border, right-click to stop.
- Move a point: drag it.
- Delete a point: hold the mouse over it and press Delete.
- Add a point: Cmd-click (Ctrl on Windows/Linux) on the contour.
- **Move / resize whole contour** shows handles for the whole contour; **Restore original** brings
  back the automatic contours.

## Outputs
The normal CarDpy_Output folders, plus `14_Slicer_Maps/`: Avg_DWI, MD, FA and HA
(NaN outside the LV) and LV_Mask, as NIfTI.

## Files
- `CarDpy/CarDpy.py`: the panel.
- `CarDpy/CarDpyLib/`: the rejection review window and the contouring panel.
- `CarDpy/Resources/cardpy_runner.py`: runs `cardpy.process()` in a separate process. When CarDpy
  would open one of its windows, the runner sends the images to Slicer and waits for the answer.