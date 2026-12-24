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

# map name, display range (same ranges and CarDpy colormaps as the 12_Quantitative_Results figures)
MAPS = (('MD', 0.0, 3.0),
        ('FA', 0.0, 1.0),
        ('HA', -90.0, 90.0))

NEEDS_WINDOW = ' (needs a CarDpy window: not in Slicer yet)'

def on_off(section):
    return [('OFF', {section: {'enabled': False}}), ('ON', {section: {'enabled': True}})]

# Processing options, in pipeline order, following cardpy/config.py.
# (label, [(choice, config changes, available in Slicer)], default choice)
OPTIONS = (
    ('Data type', [('DICOM', {'data_type': 'DICOM'}),
                   ('NIfTI (study/NifTis/data.nii)', {'data_type': 'NifTis'})], 'DICOM'),
    ('Operation type', [('Magnitude', {'operation_type': 'Magnitude'}),
                        ('Complex', {'operation_type': 'Complex'})], 'Magnitude'),
    ('Gibbs ringing removal', on_off('gibbs'), 'ON'),
    ('Shot rejection', [('OFF', {'rejection': {'enabled': False}}),
                        ('Algorithm', {'rejection': {'enabled': True, 'mode': 'algorithm'}}),
                        ('CNN-Reject (ML)', {'rejection': {'enabled': True, 'mode': 'ml'}}),
                        ('Manual' + NEEDS_WINDOW, {'rejection': {'enabled': True, 'mode': 'manual'}}, False)],
     'Algorithm'),
    ('Heart crop', [('Auto (YOLO)', {'rejection': {'crop': 'auto'}}),
                    ('Auto + review' + NEEDS_WINDOW, {'rejection': {'crop': 'auto_review'}}, False),
                    ('Manual' + NEEDS_WINDOW, {'rejection': {'crop': 'manual'}}, False)], 'Auto (YOLO)'),
    ('Respiratory sorting', [('OFF', {'respiratory': {'enabled': False}}),
                             ('ON (full image, no stomach crop)', {'respiratory': {'enabled': True, 'zoom': 'OFF'}}),
                             ('ON (stomach crop)' + NEEDS_WINDOW, {'respiratory': {'enabled': True, 'zoom': 'ON'}}, False)],
     'ON (full image, no stomach crop)'),
    ('Registration', [('OFF', {'registration': {'enabled': False}})] +
                     [(a, {'registration': {'enabled': True, 'algorithm': a}}) for a in ('Affine', 'Rigid', 'Translation', 'Elastic')],
     'Affine'),
    ('Registration mode', [('2D', {'registration': {'mode': '2D'}}),
                           ('3D (Rigid only)', {'registration': {'mode': '3D'}})], '2D'),
    ('Temporary denoising for registration', [('OFF', {'registration': {'temporary_denoising': 'OFF'}}),
                                              ('ON', {'registration': {'temporary_denoising': 'ON'}})], 'OFF'),
    ('ADC filter', on_off('adc_filter'), 'ON'),
    ('Averaging', on_off('averaging'), 'ON'),
    ('Denoising', [('OFF', {'denoising': {'enabled': False}}),
                   ('Local PCA', {'denoising': {'enabled': True, 'algorithm': 'LocalPCA'}}),
                   ('Non-Local Means', {'denoising': {'enabled': True, 'algorithm': 'NLMeans'}}),
                   ('Patch2Self', {'denoising': {'enabled': True, 'algorithm': 'Patch2Self'}})], 'Local PCA'),
    ('Interpolation', on_off('interpolation'), 'ON'),
    ('Extended matrix', on_off('extended_matrix'), 'ON'),
    ('Primary eigenvector (E1)', on_off('e1'), 'ON'),
    ('Tensor fit', [(f, {'dti': {'tensor_fit': f}}) for f in ('NLLS', 'WLS', 'OLS')], 'NLLS'),
    ('Segmentation', [('Auto (nnU-Net)', {'segmentation': {'mode': 'auto', 'review': False}}),
                      ('Auto + review' + NEEDS_WINDOW, {'segmentation': {'mode': 'auto', 'review': True}}, False),
                      ('Manual' + NEEDS_WINDOW, {'segmentation': {'mode': 'manual'}}, False)], 'Auto (nnU-Net)'),
    ('Contour smoothness', [(l, {'cdti': {'smoothness_level': l}}) for l in ('Native', 'Low', 'Medium', 'High', 'Extreme')], 'Low'),
    ('HAP coordinate', [('Cubic', {'cdti': {'hap_coordinate': 'cubic'}}),
                        ('Centroid radial', {'cdti': {'hap_coordinate': 'centroid_radial'}})], 'Cubic'),
    ('Missing shots', [(p.capitalize(), {'missing_shots': {'policy': p}}) for p in ('error', 'reject', 'replace')], 'Error'),
    ('Shot replacement', [(m.replace('_', ' ').capitalize(), {'shot_replacement': {'method': m}})
                          for m in ('none', 'random_valid', 'first_valid', 'mean_valid')], 'None'),
    ('Uncertainty (bootstrap)', on_off('uncertainty'), 'OFF'),
)

# (label, config section, key, default, minimum, maximum, step, decimals)
NUMBERS = (
    ('NRMSE threshold', 'rejection', 'nrmse_threshold', 0.75, 0.0, 5.0, 0.05, 2),
    ('NSSIM threshold', 'rejection', 'nssim_threshold', 0.75, 0.0, 5.0, 0.05, 2),
    ('Number of coils (denoising)', 'denoising', 'number_of_coils', 20, 1, 128, 1, 0),
    ('Uncertainty iterations', 'uncertainty', 'iterations', 400, 10, 5000, 10, 0),
)


def merge(base, changes):
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge(base[key], value)
        else:
            base[key] = value
    return base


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

        self.outputEdit = ctk.ctkPathLineEdit()
        self.outputEdit.filters = ctk.ctkPathLineEdit.Dirs
        self.outputEdit.toolTip = 'Leave empty to use <study folder>/CarDpy_Output.'
        form.addRow('Output folder:', self.outputEdit)

        steps = ctk.ctkCollapsibleButton()
        steps.text = 'Processing options'
        self.layout.addWidget(steps)
        stepsForm = qt.QFormLayout(steps)
        self.combos = []
        for label, choices, default in OPTIONS:
            combo = qt.QComboBox()
            for i, choice in enumerate(choices):
                combo.addItem(choice[0])
                if len(choice) > 2 and not choice[2]:
                    combo.model().item(i).setEnabled(False)
            combo.setCurrentIndex([c[0] for c in choices].index(default))
            stepsForm.addRow(label + ':', combo)
            self.combos.append((combo, choices))

        advanced = ctk.ctkCollapsibleButton()
        advanced.text = 'Advanced'
        advanced.collapsed = True
        self.layout.addWidget(advanced)
        advancedForm = qt.QFormLayout(advanced)
        self.numbers = []
        for label, section, key, default, low, high, step, decimals in NUMBERS:
            spin = qt.QDoubleSpinBox()
            spin.decimals, spin.minimum, spin.maximum, spin.singleStep = decimals, low, high, step
            spin.value = default
            advancedForm.addRow(label + ':', spin)
            self.numbers.append((spin, section, key, decimals))

        run = ctk.ctkCollapsibleButton()
        run.text = 'Run and view'
        self.layout.addWidget(run)
        form = qt.QFormLayout(run)

        self.runButton = qt.QPushButton('Run')
        self.runButton.toolTip = 'Run CarDpy. Progress appears in the log below.'
        self.runButton.connect('clicked(bool)', self.onRun)
        form.addRow(self.runButton)

        self.loadButton = qt.QPushButton('Load results')
        self.loadButton.toolTip = 'Load the maps from an earlier run in the output folder (14_Slicer_Maps).'
        self.loadButton.connect('clicked(bool)', self.onLoad)
        form.addRow(self.loadButton)

        self.maps = {}
        row = qt.QHBoxLayout()
        self.mapButtons = []
        for name, _, _ in MAPS:
            button = qt.QPushButton(name)
            button.enabled = False
            button.connect('clicked(bool)', lambda checked, name=name: self.showMap(name))
            row.addWidget(button)
            self.mapButtons.append(button)
        form.addRow('Show map:', row)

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
        settings = {
            'dicom_subpath': self.dicomEdit.text.strip(),
            'slice_index': slices,
            'gui': {'saved_configuration_mode': 'off', 'segmentation_review': False},
            'rejection': {'manual_review': False},
            'output': {'directory': self.output_dir},
        }
        for combo, choices in self.combos:
            choice = choices[combo.currentIndex]
            if len(choice) > 2 and not choice[2]:
                raise RuntimeError('"%s" is not available in Slicer yet.' % choice[0].replace(NEEDS_WINDOW, ''))
            merge(settings, choice[1])
        for spin, section, key, decimals in self.numbers:
            settings.setdefault(section, {})[key] = int(spin.value) if decimals == 0 else float(spin.value)
        return settings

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
        except RuntimeError as error:
            slicer.util.errorDisplay(str(error))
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
        self.loadMaps(os.path.join(self.output_dir, '14_Slicer_Maps'))

    def onLoad(self):
        study = self.studyEdit.currentPath.strip()
        output = self.outputEdit.currentPath.strip() or os.path.join(study, 'CarDpy_Output')
        folder = os.path.join(output, '14_Slicer_Maps')
        if not os.path.isfile(os.path.join(folder, 'MD.nii.gz')):
            slicer.util.errorDisplay('No CarDpy maps found in %s' % folder)
            return
        self.loadMaps(folder)

    def loadMaps(self, folder):
        self.maps = load_maps(folder)
        for button in self.mapButtons:
            button.enabled = True

    def showMap(self, name):
        slicer.util.setSliceViewerLayers(foreground=self.maps[name], foregroundOpacity=1.0)


# -------------------------------------------------------------------- display
def color_id(key):
    """Slicer color table from CarDpy's own colormap (cardpy.Colormaps), loaded once per scene.
    Written as a Slicer color table file (index name R G B A, 0-255) and loaded like a built-in table."""
    name = 'CarDpy_' + key
    node = slicer.mrmlScene.GetFirstNodeByName(name)
    if node is None:
        from cardpy.Colormaps import cDTI_Colormaps_Generator
        cmap = cDTI_Colormaps_Generator()[key]
        path = os.path.join(slicer.app.temporaryPath, name + '.txt')
        with open(path, 'w') as f:
            for i in range(256):
                r, g, b, _ = (int(round(255 * c)) for c in cmap(i / 255))
                f.write('%d %d %d %d %d 255\n' % (i, i, r, g, b))
        node = slicer.util.loadColorTable(path)
    return node.GetID()


def load_maps(folder):
    import numpy as np
    background = slicer.util.loadVolume(os.path.join(folder, 'Avg_DWI.nii.gz'), {'name': 'CarDpy Avg DWI'})
    label = slicer.util.loadLabelVolume(os.path.join(folder, 'LV_Mask.nii.gz'), {'name': 'CarDpy LV mask'})
    outside = slicer.util.arrayFromVolume(label) == 0

    nodes = {}
    for name, low, high in MAPS:
        node = slicer.util.loadVolume(os.path.join(folder, name + '.nii.gz'), {'name': 'CarDpy ' + name})
        # Outside the LV: a value below the display range, which the threshold then hides.
        values = slicer.util.arrayFromVolume(node)
        values[outside | ~np.isfinite(values)] = low - 1
        slicer.util.arrayFromVolumeModified(node)
        display = node.GetDisplayNode()
        display.SetAndObserveColorNodeID(color_id(name))
        display.AutoWindowLevelOff()
        display.SetWindowLevelMinMax(low, high)
        display.AutoThresholdOff()
        display.SetLowerThreshold(low)
        display.SetUpperThreshold(high)
        display.SetApplyThreshold(1)
        nodes[name] = node

    segmentation = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLSegmentationNode', 'CarDpy LV')
    slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(label, segmentation)
    slicer.mrmlScene.RemoveNode(label)
    segmentation.CreateDefaultDisplayNodes()
    outline = segmentation.GetDisplayNode()
    outline.SetVisibility2DFill(False)        # outline only, so the maps stay visible
    outline.SetSliceIntersectionThickness(2)

    slicer.app.layoutManager().setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutOneUpRedSliceView)
    slicer.util.setSliceViewerLayers(background=background, foreground=nodes['MD'], foregroundOpacity=1.0, fit=True)
    return nodes