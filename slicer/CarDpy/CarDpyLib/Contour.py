"""Contouring in Slicer: epicardium, endocardium, and the two RV insertion points of one slice.

The images are shown with 1 mm voxels, so pixel positions are column = -R, row = -A.
The user edits points; the runner fits the contours from them with CarDpy's own spline.
"""
import ctk
import numpy as np
import qt
import slicer

CURVE, POINT = 'vtkMRMLMarkupsClosedCurveNode', 'vtkMRMLMarkupsFiducialNode'
# key, name, node class, colour (as in CarDpy's contouring window)
STAGES = (('epi', 'Epicardium', CURVE, (0.38, 0.73, 0.53)),
          ('endo', 'Endocardium', CURVE, (0.94, 0.44, 0.44)),
          ('antRVIP', 'Anterior RV insertion', POINT, (0.33, 0.84, 0.94)),
          ('infRVIP', 'Inferior RV insertion', POINT, (0.82, 0.49, 0.94)))
IJK_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])
HELP = ('<b>Contour the LV%s.</b><br>'
        'Draw: click a button below, then click around the border. Right-click to stop.<br>'
        'Move a point: drag it; the contour follows.<br>'
        'Delete a point: hold the mouse over it and press Delete, or right-click it and choose '
        'Delete control point.<br>'
        'Add a point: Cmd-click (Ctrl on Windows/Linux) on the contour.')


def clean(points, closed):
    """Drop repeated points (e.g. from a double-click), which would break the spline."""
    kept = []
    for point in points:
        if not kept or np.hypot(*np.subtract(point, kept[-1])) > 0.01:
            kept.append([float(v) for v in point])
    if closed and len(kept) > 1 and np.hypot(*np.subtract(kept[0], kept[-1])) <= 0.01:
        kept.pop()
    return kept


class ContourPanel:
    def __init__(self, layout):
        self.box = ctk.ctkCollapsibleButton()
        self.box.text = 'Your input is needed'
        layout.addWidget(self.box)
        form = qt.QFormLayout(self.box)
        self.help = qt.QLabel()
        self.help.wordWrap = True
        form.addRow(self.help)

        row = qt.QHBoxLayout()
        self.button(row, 'Magnitude', lambda checked=False: self.show('magnitude'))
        self.button(row, 'MD', lambda checked=False: self.show('MD'))
        self.button(row, '|E1|', lambda checked=False: self.show('E1'))
        self.button(row, 'Zoom to heart', self.zoom)
        form.addRow('Show:', row)
        row = qt.QHBoxLayout()
        for stage in STAGES[:2]:
            self.button(row, stage[1], lambda checked=False, key=stage[0]: self.draw(key))
        form.addRow('Draw:', row)
        row = qt.QHBoxLayout()
        for stage in STAGES[2:]:
            self.button(row, stage[1], lambda checked=False, key=stage[0]: self.draw(key))
        form.addRow('Place:', row)
        row = qt.QHBoxLayout()
        self.handles = qt.QPushButton('Move / resize whole contour')
        self.handles.checkable = True
        self.handles.connect('toggled(bool)', self.showHandles)
        row.addWidget(self.handles)
        self.restoreButton = self.button(row, 'Restore original', self.onRestore)
        form.addRow('Edit:', row)
        row = qt.QHBoxLayout()
        self.button(row, 'Cancel run', self.onCancel)
        self.button(row, 'Continue', self.onContinue)
        form.addRow(row)

        self.volumes, self.nodes, self.start_points = {}, {}, {}
        self.box.hide()

    def button(self, row, text, action):
        button = qt.QPushButton(text)
        button.connect('clicked(bool)', action)
        row.addWidget(button)
        return button

    # --------------------------------------------------------------- start
    def start(self, request, color_id, done):
        """Show one slice. done(answer) is called with the points, or {'cancelled': True}."""
        self.done, self.crop = done, request['crop']
        self.help.text = HELP % (' (window %d of this run)' % request['number'] if request['number'] > 1 else '')
        self.box.show()
        with np.load(request['images']) as images:
            magnitude, MD, E1 = images['magnitude'], images['MD'], images['E1']
        self.shape = magnitude.shape
        self.volumes = {
            'magnitude': self.volume('CarDpy contour DWI', magnitude, None, float(np.nanpercentile(magnitude, 99.5))),
            'MD': self.volume('CarDpy contour MD', MD, color_id('MD'), request['md_max']),
            'E1': self.volume('CarDpy contour E1', np.round(255 * np.clip(np.nan_to_num(E1), 0, 1)).astype(np.uint8), None, 255.0)}
        for key, name, kind, color in STAGES:
            node = slicer.mrmlScene.AddNewNodeByClass(kind, name)
            node.CreateDefaultDisplayNodes()
            display = node.GetDisplayNode()
            display.SetSelectedColor(*color)
            display.SetColor(*color)
            display.SetPropertiesLabelVisibility(False)
            display.SetPointLabelsVisibility(False)
            self.nodes[key] = node
            self.start_points[key] = request['points'][key]
            self.restore(key)
        self.restoreButton.visible = any(self.start_points.values())
        self.handles.checked = False
        self.showHandles(False)

        layout = slicer.app.layoutManager()
        layout.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutOneUpRedSliceView)
        layout.sliceWidget('Red').mrmlSliceNode().SetOrientationToAxial()
        self.show('magnitude')
        self.zoom()

    def volume(self, name, array, color, high):
        node = slicer.util.addVolumeFromArray(np.nan_to_num(array)[np.newaxis], IJK_TO_RAS, name,
                                              'vtkMRMLVectorVolumeNode' if array.ndim == 3 else None)
        display = node.GetDisplayNode()
        if color:
            display.SetAndObserveColorNodeID(color)
        display.AutoWindowLevelOff()
        display.SetWindowLevelMinMax(0.0, high if high > 0 else 1.0)
        return node

    # ------------------------------------------------------------- actions
    def show(self, name):
        slicer.util.setSliceViewerLayers(background=self.volumes[name], foreground=None, label=None)

    def zoom(self, checked=False):
        x0, x1, y0, y1 = self.crop
        red = slicer.app.layoutManager().sliceWidget('Red')
        red.sliceLogic().FitSliceToBackground()
        view = red.mrmlSliceNode()
        width, height, depth = view.GetFieldOfView()
        scale = max((x1 - x0) / width, (y1 - y0) / height)
        view.SetFieldOfView(width * scale, height * scale, depth)
        view.JumpSliceByCentering(0.5 - (x0 + x1) / 2, 0.5 - (y0 + y1) / 2, 0.0)

    def showHandles(self, on):
        for key in ('epi', 'endo'):
            if key in self.nodes:
                display = self.nodes[key].GetDisplayNode()
                display.SetTranslationHandleVisibility(True)
                display.SetRotationHandleVisibility(False)
                display.SetScaleHandleVisibility(True)
                display.SetHandlesInteractive(bool(on))

    def restore(self, key):
        node = self.nodes[key]
        node.RemoveAllControlPoints()
        for x, y in self.start_points[key]:
            node.AddControlPoint(-x, -y, 0.0)

    def onRestore(self, checked=False):
        if slicer.util.confirmYesNoDisplay('Undo all edits on this slice and go back to the original contours?'):
            self.stopDrawing()
            for key in self.nodes:
                self.bringBack(key)
                self.restore(key)

    def bringBack(self, key):
        """Slicer's right-click menu can delete a whole contour; put its (emptied) node back."""
        node = self.nodes[key]
        if not slicer.mrmlScene.IsNodePresent(node):
            node.RemoveAllControlPoints()
            slicer.mrmlScene.AddNode(node)
            node.CreateDefaultDisplayNodes()

    def draw(self, key):
        self.stopDrawing()
        self.handles.checked = False
        self.bringBack(key)
        node = self.nodes[key]
        if self.points(key) and not slicer.util.confirmYesNoDisplay(
                'Clear the current %s and draw it again?' % node.GetName().lower()):
            return
        node.RemoveAllControlPoints()
        # Not logic.StartPlaceMode: it always places separate points, never a contour.
        slicer.modules.markups.logic().SetActiveList(node)
        interaction = slicer.mrmlScene.GetNodeByID('vtkMRMLInteractionNodeSingleton')
        if key in ('epi', 'endo'):
            interaction.SwitchToPersistentPlaceMode()     # keep adding points until right-click
        else:
            interaction.SwitchToSinglePlaceMode()

    def stopDrawing(self):
        interaction = slicer.mrmlScene.GetNodeByID('vtkMRMLInteractionNodeSingleton')
        interaction.SwitchToViewTransformMode()
        interaction.SetPlaceModePersistence(0)

    def points(self, key):
        """Placed points as [[x, y], ...] in pixels, kept inside the image as in CarDpy."""
        node, points = self.nodes[key], []
        if not slicer.mrmlScene.IsNodePresent(node):
            return points
        for i in range(node.GetNumberOfControlPoints()):
            if node.GetNthControlPointPositionStatus(i) == slicer.vtkMRMLMarkupsNode.PositionDefined:
                position = [0.0] * 3
                node.GetNthControlPointPositionWorld(i, position)
                points.append([min(self.shape[1] - 1, max(0, -position[0])),
                               min(self.shape[0] - 1, max(0, -position[1]))])
        return points

    def onContinue(self, checked=False):
        self.stopDrawing()
        points = {stage[0]: self.points(stage[0]) for stage in STAGES}
        answer, missing = {}, []
        for key, name, kind, _ in STAGES:
            before = self.start_points[key]
            if before and np.shape(before) == np.shape(points[key]) and np.allclose(before, points[key], atol=1e-6):
                answer[key] = None                        # not edited: keep the original contour
                continue
            answer[key] = clean(points[key], True) if kind == CURVE else points[key][-1:]
            if len(answer[key]) < (4 if kind == CURVE else 1):
                missing.append(name)
        if missing:
            slicer.util.errorDisplay('Still needed: %s.\nContours need at least 4 points.' % ', '.join(missing))
            return
        self.finish({'points': answer})

    def onCancel(self, checked=False):
        if slicer.util.confirmYesNoDisplay('Stop the CarDpy run? Your contours will be lost.'):
            self.stopDrawing()
            self.finish({'cancelled': True})

    def finish(self, answer):
        self.clear()
        self.done(answer)

    def clear(self):
        self.box.hide()
        for node in list(self.nodes.values()) + list(self.volumes.values()):
            slicer.mrmlScene.RemoveNode(node)
        self.volumes, self.nodes, self.start_points = {}, {}, {}