"""
CarDpy Slicer module (first version: fully automatic).

Runs the CarDpy pipeline on a study folder with no CarDpy windows:
auto heart crop (YOLO), algorithm or CNN-Reject rejection, no respiratory
sorting, and auto segmentation (nnU-Net). CarDpy runs in a separate
PythonSlicer process (Resources/cardpy_runner.py) so Slicer stays responsive
and its log streams into the panel. When it finishes, the MD, FA and HA maps
are loaded over the average DWI, with the LV mask as an outline.

Needs CarDpy installed in Slicer's Python, e.g. in the Python console:
    slicer.util.pip_install("-e /path/to/CarDpy")
"""
import json
import os
import shutil

import ctk
import qt
import slicer
from slicer.ScriptedLoadableModule import ScriptedLoadableModule, ScriptedLoadableModuleWidget

RUNNER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Resources', 'cardpy_runner.py')
DEFAULT_DICOM_SUBPATH = '02_cDTI/SAX/cDTI_SF_b350_RL_71'   # same default as cardpy.config

# name in Slicer, color table, display range
MAPS = (('MD', 'Viridis', 0.0, 3.0),
        ('FA', 'Viridis', 0.0, 1.0),
        ('HA', 'ColdToHotRainbow', -90.0, 90.0))


class CarDpy(ScriptedLoadableModule):
    def __init__(self, parent):
        super().__init__(parent)
        parent.title = 'CarDpy'
        parent.categories = ['Diffusion']
        parent.contributors = ['Stanford Cardiac Magnetic Resonance Group']
        parent.helpText = ('Cardiac diffusion tensor imaging (cDTI) processing with CarDpy. '
                           'This version runs fully automatically: auto heart crop, shot rejection, '
                           'and auto LV segmentation, then loads the MD, FA and HA maps.')
        parent.acknowledgementText = 'CarDpy: Cardiac Diffusion in Python (cardpy-cmr).'


class CarDpyWidget(ScriptedLoadableModuleWidget):
    def setup(self):
        super().setup()
        self.process = None
        self.output_dir = None

        box = ctk.ctkCollapsibleButton()
        box.text = 'Run CarDpy (automatic)'
        self.layout.addWidget(box)
        form = qt.QFormLayout(box)

        self.studyEdit = ctk.ctkPathLineEdit()
        self.studyEdit.filters = ctk.ctkPathLineEdit.Dirs
        self.studyEdit.settingKey = 'CarDpy/StudyFolder'
        form.addRow('Study folder:', self.studyEdit)

        self.dicomEdit = qt.QLineEdit(DEFAULT_DICOM_SUBPATH)
        self.dicomEdit.toolTip = 'DICOM series folder, relative to the study folder.'
        form.addRow('DICOM subfolder:', self.dicomEdit)

        self.slicesEdit = qt.QLineEdit()
        self.slicesEdit.placeholderText = 'all  (or slice indices, e.g. 3, 5, 7)'
        self.slicesEdit.toolTip = 'Zero-based slice indices, as in config["slice_index"]. Empty = all slices.'
        form.addRow('Slices:', self.slicesEdit)

        self.rejectionCombo = qt.QComboBox()
        self.rejectionCombo.addItem('Algorithm', 'algorithm')
        self.rejectionCombo.addItem('CNN-Reject (ML)', 'ml')
        form.addRow('Shot rejection:', self.rejectionCombo)

        self.outputEdit = ctk.ctkPathLineEdit()
        self.outputEdit.filters = ctk.ctkPathLineEdit.Dirs
        self.outputEdit.toolTip = 'Leave empty to use <study folder>/CarDpy_Output.'
        form.addRow('Output folder:', self.outputEdit)

        self.runButton = qt.QPushButton('Run')
        self.runButton.toolTip = 'Run CarDpy. Progress appears in the log below.'
        self.runButton.connect('clicked(bool)', self.onRun)
        form.addRow(self.runButton)

        self.log = qt.QPlainTextEdit()
        self.log.readOnly = True
        self.log.minimumHeight = 250
        self.layout.addWidget(self.log)

    def cleanup(self):
        if self.process is not None and self.process.state() != qt.QProcess.NotRunning:
            self.process.kill()

    # ---------------------------------------------------------------- run
    def settings(self, study):
        text = self.slicesEdit.text.strip()
        slices = None if text.lower() in ('', 'all') else [int(s) for s in text.replace(',', ' ').split()]
        self.output_dir = self.outputEdit.currentPath.strip() or os.path.join(study, 'CarDpy_Output')
        return {
            'data_type': 'DICOM',
            'dicom_subpath': self.dicomEdit.text.strip(),
            'slice_index': slices,
            'gui': {'saved_configuration_mode': 'off', 'segmentation_review': False},
            'rejection': {'mode': self.rejectionCombo.currentData, 'crop': 'auto', 'manual_review': False},
            'respiratory': {'enabled': False},     # its stomach crop needs a window
            'segmentation': {'mode': 'auto', 'review': False},
            'output': {'directory': self.output_dir},
        }

    def onRun(self):
        study = self.studyEdit.currentPath.strip()
        if not os.path.isdir(study):
            slicer.util.errorDisplay('Choose a study folder first.')
            return
        try:
            settings = self.settings(study)
        except ValueError:
            slicer.util.errorDisplay('Slices must be numbers, e.g. "3, 5, 7", or empty for all slices.')
            return
        os.makedirs(self.output_dir, exist_ok=True)
        settings_path = os.path.join(self.output_dir, 'slicer_settings.json')
        with open(settings_path, 'w') as f:
            json.dump(settings, f, indent=2)

        python = shutil.which('PythonSlicer') or os.path.join(slicer.app.slicerHome, 'bin', 'PythonSlicer')
        self.log.clear()
        self.append('Running CarDpy on %s\nOutput: %s\n' % (study, self.output_dir))
        self.process = qt.QProcess()
        self.process.setProcessChannelMode(qt.QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.onOutput)
        self.process.finished.connect(self.onFinished)
        self.process.start(python, ['-u', RUNNER, study, settings_path])
        self.runButton.enabled = False

    def append(self, text):
        self.log.moveCursor(qt.QTextCursor.End)
        self.log.insertPlainText(text)
        self.log.moveCursor(qt.QTextCursor.End)

    def onOutput(self):
        self.append(self.process.readAllStandardOutput().data().decode('utf-8', 'replace'))

    def onFinished(self, exit_code, exit_status=None):
        self.runButton.enabled = True
        if exit_code != 0:
            self.append('\nCarDpy stopped with an error (see above).\n')
            slicer.util.errorDisplay('CarDpy stopped with an error. See the log in the CarDpy panel.')
            return
        self.append('\nDone. Loading maps...\n')
        load_maps(os.path.join(self.output_dir, '14_Slicer_Maps'))


# -------------------------------------------------------------------- display
def color_id(name):
    node = slicer.mrmlScene.GetFirstNodeByName(name)
    return node.GetID() if node is not None else 'vtkMRMLColorTableNodeRainbow'


def load_maps(folder):
    import numpy as np
    background = slicer.util.loadVolume(os.path.join(folder, 'Avg_DWI.nii.gz'), {'name': 'CarDpy Avg DWI'})
    label = slicer.util.loadLabelVolume(os.path.join(folder, 'LV_Mask.nii.gz'), {'name': 'CarDpy LV mask'})
    outside = slicer.util.arrayFromVolume(label) == 0

    first = None
    for name, colors, low, high in MAPS:
        node = slicer.util.loadVolume(os.path.join(folder, name + '.nii.gz'), {'name': 'CarDpy ' + name})
        # Outside the LV: a value below the display range, which the threshold then hides.
        values = slicer.util.arrayFromVolume(node)
        values[outside | ~np.isfinite(values)] = low - 1
        slicer.util.arrayFromVolumeModified(node)
        display = node.GetDisplayNode()
        display.SetAndObserveColorNodeID(color_id(colors))
        display.AutoWindowLevelOff()
        display.SetWindowLevelMinMax(low, high)
        display.AutoThresholdOff()
        display.SetLowerThreshold(low)
        display.SetUpperThreshold(high)
        display.SetApplyThreshold(1)
        first = first or node

    segmentation = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLSegmentationNode', 'CarDpy LV')
    slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(label, segmentation)
    slicer.mrmlScene.RemoveNode(label)

    slicer.app.layoutManager().setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutOneUpRedSliceView)
    slicer.util.setSliceViewerLayers(background=background, foreground=first, foregroundOpacity=1.0, fit=True)