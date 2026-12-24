"""Shot rejection review in Slicer: the same decisions as CarDpy's own review window.

One slice at a time. Click an image to switch it between keep (green) and reject (red).
"""
import numpy as np
import qt
import slicer

TILE, BORDER = 160, 6                       # pixels
KEEP, REJECT = (35, 139, 69), (215, 25, 28)


def zoom_window(shape, box, zoom):
    """[y0:y1, x0:x1] shown in every tile: 1/zoom of the image, centred on the heart crop if there is one."""
    x_start, x_end, y_start, y_end = box or (0, shape[1], 0, shape[0])
    window = []
    for length, center in ((shape[0], (y_start + y_end) / 2), (shape[1], (x_start + x_end) / 2)):
        size = max(1, int(round(length / zoom)))
        start = min(max(0, int(round(center - size / 2))), length - size)
        window += [start, start + size]
    return window


def tile_ppm(image, vmax, color):
    """The image fitted into a square tile with a coloured border, as PPM bytes (a format Qt reads)."""
    inner = TILE - 2 * BORDER
    fit = inner / max(image.shape)
    rows, cols = (max(1, int(round(n * fit))) for n in image.shape)
    ys = np.linspace(0, image.shape[0] - 1, rows).astype(int)
    xs = np.linspace(0, image.shape[1] - 1, cols).astype(int)
    gray = np.round(255 * np.clip(np.nan_to_num(image[np.ix_(ys, xs)]) / vmax, 0, 1)).astype(np.uint8)
    tile = np.empty((TILE, TILE, 3), dtype=np.uint8)
    tile[:] = color
    tile[BORDER:-BORDER, BORDER:-BORDER] = 0
    y, x = (TILE - rows) // 2, (TILE - cols) // 2
    tile[y:y + rows, x:x + cols] = gray[:, :, None]
    return b'P6 %d %d 255\n' % (TILE, TILE) + tile.tobytes()


class Review:
    """images: magnitude [rows, cols, slices, shots]; automatic, keep: 0/1 per [slice][shot];
    boxes: heart crop per slice as [x_start, x_end, y_start, y_end], or None."""

    def __init__(self, images, automatic, keep, bvals, boxes=None):
        self.images, self.bvals, self.boxes = images, bvals, boxes
        self.automatic = np.array(automatic, dtype=int)
        self.keep = np.array(keep, dtype=int)
        self.slc = 0

        self.dialog = qt.QDialog(slicer.util.mainWindow())
        self.dialog.setWindowTitle('CarDpy: shot rejection review')
        self.dialog.resize(1120, 820)
        layout = qt.QVBoxLayout(self.dialog)
        self.title = qt.QLabel()
        layout.addWidget(self.title)

        row = qt.QHBoxLayout()
        self.zoom = self.slider(row, 'Zoom', 100, 400)              # percent
        self.vmax = self.slider(row, 'Brightness', 10, 400)         # percent of the default
        self.vmax.setValue(100)
        if boxes:                                                   # start with the heart filling the tiles
            fits = [min(images.shape[1] / (x1 - x0), images.shape[0] / (y1 - y0)) for x0, x1, y0, y1 in boxes]
            self.zoom.setValue(int(100 * min(fits)))
        layout.addLayout(row)

        self.list = qt.QListWidget()
        self.list.setViewMode(qt.QListView.IconMode)
        self.list.setResizeMode(qt.QListView.Adjust)
        self.list.setMovement(qt.QListView.Static)
        self.list.setSelectionMode(qt.QAbstractItemView.NoSelection)
        self.list.setIconSize(qt.QSize(TILE, TILE))
        self.list.setSpacing(6)
        for i in range(self.keep.shape[1]):
            self.list.addItem('')
        self.list.connect('clicked(QModelIndex)', self.onClick)
        layout.addWidget(self.list)

        row = qt.QHBoxLayout()
        self.backButton = self.button(row, 'Back', self.onBack)
        row.addStretch(1)
        self.nextButton = self.button(row, 'Next slice', self.onNext)
        self.nextButton.setDefault(True)
        layout.addLayout(row)

        self.zoom.connect('valueChanged(int)', self.drawAll)
        self.vmax.connect('valueChanged(int)', self.drawAll)
        self.loadSlice()

    def slider(self, row, label, low, high):
        row.addWidget(qt.QLabel(label))
        slider = qt.QSlider(qt.Qt.Horizontal)
        slider.setRange(low, high)
        row.addWidget(slider)
        return slider

    def button(self, row, text, action):
        button = qt.QPushButton(text)
        button.connect('clicked(bool)', action)
        row.addWidget(button)
        return button

    # ------------------------------------------------------------- display
    def loadSlice(self):
        stack = self.images[:, :, self.slc]
        finite = stack[np.isfinite(stack)]
        self.default_vmax = float(np.percentile(finite, 99.5)) if finite.size else 1.0
        if self.default_vmax <= 0:
            self.default_vmax = 1.0
        self.backButton.setEnabled(self.slc > 0)
        self.nextButton.setText('Finish' if self.slc == len(self.keep) - 1 else 'Next slice')
        self.drawAll()
        self.list.scrollToTop()

    def drawAll(self, value=None):
        for i in range(self.keep.shape[1]):
            self.draw(i)
        self.drawTitle()

    def drawTitle(self):
        self.title.setText('Slice %d of %d: click an image to switch keep (green) / reject (red). %d of %d rejected.'
                           % (self.slc + 1, len(self.keep), np.sum(self.keep[self.slc] == 0), self.keep.shape[1]))

    def draw(self, i):
        kept = self.keep[self.slc, i] == 1
        image = self.images[:, :, self.slc, i]
        y0, y1, x0, x1 = zoom_window(image.shape, self.boxes[self.slc] if self.boxes else None,
                                     self.zoom.value / 100)
        pixmap = qt.QPixmap()
        pixmap.loadFromData(tile_ppm(image[y0:y1, x0:x1], self.default_vmax * self.vmax_factor(),
                                     KEEP if kept else REJECT))
        item = self.list.item(i)
        item.setIcon(qt.QIcon(pixmap))
        item.setText('%d: %s (%s)\nb = %g' % (
            i + 1, 'KEEP' if kept else 'REJECT',
            'auto' if self.keep[self.slc, i] == self.automatic[self.slc, i] else 'manual', self.bvals[i]))

    def vmax_factor(self):
        return 100 / self.vmax.value                                # brighter = lower display maximum

    # ------------------------------------------------------------- actions
    def onClick(self, index):
        i = index.row()
        self.keep[self.slc, i] = 1 - self.keep[self.slc, i]
        self.draw(i)
        self.drawTitle()

    def onBack(self, checked=False):
        self.slc -= 1
        self.loadSlice()

    def onNext(self, checked=False):
        if self.slc == len(self.keep) - 1:
            self.dialog.accept()
        else:
            self.slc += 1
            self.loadSlice()

    def run(self):
        """Show the window. Returns the decisions, or None if the user cancels the run."""
        while not self.dialog.exec_():
            if slicer.util.confirmYesNoDisplay('Stop the CarDpy run? Your review will be lost.'):
                return None
        return self.keep.tolist()