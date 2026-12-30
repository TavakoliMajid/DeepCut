# main.py
from __future__ import annotations
import sys, re, json
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QRect, pyqtSignal, QSettings
from PyQt6.QtGui import QPixmap, QPainter, QPen, QImage, QColor, QFont
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QFileDialog,
    QVBoxLayout, QHBoxLayout, QComboBox, QCheckBox, QPlainTextEdit,
    QTableWidget, QTableWidgetItem, QGroupBox, QMessageBox, QSpinBox,
    QDoubleSpinBox, QLineEdit, QListWidget, QListWidgetItem, QTextBrowser,
    QAbstractSpinBox, QScrollArea, QSplitter, QDialog, QDialogButtonBox,
    QFormLayout, QToolButton, QSizePolicy
)

from core.model_manager import ModelRegistry, build_adapter
from core.inference_worker import InferenceWorker
from core.roi import ROI


# ------------------ helpers ------------------
def cv_to_qimage(cv_bgr: np.ndarray) -> QImage:
    if cv_bgr is None:
        return QImage()
    cv_bgr = np.ascontiguousarray(cv_bgr, dtype=np.uint8)
    rgb = cv2.cvtColor(cv_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    return QImage(bytes(rgb.data), w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()


class PlusMinusSpin(QWidget):
    """Composite − [spin] + control. We hide spin's built-in buttons to avoid theme dots."""
    def __init__(self, spin: QSpinBox | QDoubleSpinBox, step: float | int = 1):
        super().__init__()
        self.spin = spin
        self.step = step
        # hide native arrows entirely to avoid the two 'dots'
        self.spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.btn_minus = QToolButton(text="−")
        self.btn_plus  = QToolButton(text="+")
        for b in (self.btn_minus, self.btn_plus):
            b.setAutoRaise(False)
            b.setMinimumWidth(22)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
        lay.addWidget(self.btn_minus)
        lay.addWidget(self.spin, 1)
        lay.addWidget(self.btn_plus)
        self.btn_minus.clicked.connect(self._dec)
        self.btn_plus.clicked.connect(self._inc)

    def _dec(self):
        if isinstance(self.spin, QDoubleSpinBox):
            self.spin.setValue(max(self.spin.minimum(), self.spin.value() - float(self.step)))
        else:
            self.spin.setValue(max(self.spin.minimum(), self.spin.value() - int(self.step)))

    def _inc(self):
        if isinstance(self.spin, QDoubleSpinBox):
            self.spin.setValue(min(self.spin.maximum(), self.spin.value() + float(self.step)))
        else:
            self.spin.setValue(min(self.spin.maximum(), self.spin.value() + int(self.step)))

    def value(self): return self.spin.value()
    def widget(self): return self.spin


# ------------------ video view (draw + show ROIs) ------------------
class VideoView(QLabel):
    roi_changed = pyqtSignal(object)   # ROI or None

    def __init__(self):
        super().__init__()
        self.setMinimumSize(720, 405)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setObjectName("videoView")
        self._pix = None

        self._drawing = False
        self._start = None
        self._rect = None
        self._enable_roi = False
        self._roi_mode = "class"  # "class" or "trigger"

        self._class_roi: ROI | None = None
        self._trigger_roi: ROI | None = None

    def set_mode(self, mode: str): self._roi_mode = mode
    def enable_roi(self, en: bool):
        self._enable_roi = en
        if not en:
            self._rect = None
            self.update()

    def set_saved_rois(self, class_roi: ROI | None, trigger_roi: ROI | None):
        self._class_roi = class_roi
        self._trigger_roi = trigger_roi
        self.update()

    def setImage(self, qimg):
        self._pix = QPixmap.fromImage(qimg)
        self.update()

    def get_drawn_roi_in_frame_coords(self) -> ROI | None:
        if not self._pix or not self._rect:
            return None
        scaled = self._pix.scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        x0 = (self.width()-scaled.width())//2
        y0 = (self.height()-scaled.height())//2
        rx = self._rect.translated(-x0, -y0)
        sx = self._pix.width()/scaled.width()
        sy = self._pix.height()/scaled.height()
        x = max(0, int(rx.x()*sx))
        y = max(0, int(rx.y()*sy))
        w = max(1, int(rx.width()*sx))
        h = max(1, int(rx.height()*sy))
        return ROI(x, y, w, h)

    def paintEvent(self, e):
        super().paintEvent(e)
        if not self._pix:
            return
        p = QPainter(self)
        scaled = self._pix.scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        x0 = (self.width()-scaled.width())//2
        y0 = (self.height()-scaled.height())//2
        p.drawPixmap(x0, y0, scaled)

        def draw_saved_roi(roi: ROI, color: QColor):
            pen = QPen(color); pen.setWidth(2)
            p.setPen(pen)
            sx = scaled.width()/self._pix.width()
            sy = scaled.height()/self._pix.height()
            rx = QRect(int(roi.x*sx)+x0, int(roi.y*sy)+y0, int(roi.w*sx), int(roi.h*sy))
            p.drawRect(rx)

        if self._class_roi:
            draw_saved_roi(self._class_roi, QColor(0, 255, 0))
        if self._trigger_roi:
            draw_saved_roi(self._trigger_roi, QColor(255, 0, 0))
        if self._rect:
            pen = QPen(QColor(255, 255, 0)); pen.setWidth(2)
            p.setPen(pen)
            p.drawRect(self._rect)

    def mousePressEvent(self, ev):
        if not self._enable_roi or not self._pix:
            return
        if ev.button() == Qt.MouseButton.LeftButton:
            self._drawing = True
            self._start = ev.position().toPoint()
            self._rect = QRect(self._start, self._start)
            self.update()

    def mouseMoveEvent(self, ev):
        if self._drawing and self._enable_roi:
            cur = ev.position().toPoint()
            self._rect = QRect(self._start, cur).normalized()
            self.update()

    def mouseReleaseEvent(self, ev):
        if not self._enable_roi:
            return
        if ev.button() == Qt.MouseButton.LeftButton and self._drawing:
            self._drawing = False
            self.update()


# ------------------ popups ------------------
class MetadataDialog(QDialog):
    """Popup that renders metadata schema into editable widgets (free text for 'tissue')."""
    def __init__(self, parent: QWidget | None, schema: list[dict], initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle("HyperNetwork Metadata")
        self.setModal(True)
        self.schema = schema or []
        self.widgets: list[tuple[str, QWidget]] = []

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        for field in self.schema:
            key = field.get("key", "")
            typ = field.get("type", "text")
            # force tissue to be free text
            if key.lower() == "tissue":
                typ = "text"
            if typ == "float":
                spin = QDoubleSpinBox()
                spin.setRange(-1e9, 1e9)
                spin.setDecimals(3)
                spin.setSingleStep(0.1)
                if initial and key in initial:
                    try: spin.setValue(float(initial[key]))
                    except Exception: pass
                else:
                    try: spin.setValue(float(field.get("default", 0)))
                    except Exception: pass
                w = PlusMinusSpin(spin, step=0.1)  # explicit −/+
            elif typ == "categorical":
                cb = QComboBox()
                for c in field.get("choices", []): cb.addItem(str(c))
                if initial and key in initial: cb.setCurrentText(str(initial[key]))
                else: cb.setCurrentText(str(field.get("default","")))
                w = cb
            else:
                le = QLineEdit()
                if initial and key in initial: le.setText(str(initial[key]))
                else: le.setText(str(field.get("default","")))
                w = le

            self.widgets.append((key, w))
            form.addRow(QLabel(key+":"), w)

        layout.addLayout(form)

        self.err_label = QLabel("")
        self.err_label.setObjectName("errorText")
        layout.addWidget(self.err_label)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self._on_accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

        # live validation
        for _, w in self.widgets:
            if isinstance(w, QLineEdit): w.textChanged.connect(self._update_error)
            elif isinstance(w, QComboBox): w.currentIndexChanged.connect(self._update_error)
            elif isinstance(w, PlusMinusSpin): w.spin.valueChanged.connect(self._update_error)
        self._update_error()

    def _values(self) -> dict:
        out = {}
        for key, w in self.widgets:
            if isinstance(w, PlusMinusSpin): out[key] = w.value()
            elif isinstance(w, QDoubleSpinBox): out[key] = w.value()
            elif isinstance(w, QComboBox):    out[key] = w.currentText()
            elif isinstance(w, QLineEdit):    out[key] = w.text().strip()
        return out

    def _is_valid(self) -> bool:
        for key, w in self.widgets:
            if isinstance(w, QLineEdit) and w.text().strip() == "":
                return False
            if isinstance(w, QComboBox) and w.currentText().strip() == "":
                return False
            # numeric always considered valid
        return True

    def _update_error(self):
        self.err_label.setText("" if self._is_valid() else "Please fill all fields to continue.")

    def _on_accept(self):
        if not self._is_valid():
            self._update_error()
            return
        self.accept()

    @property
    def values(self) -> dict:
        return self._values()


class SourceDialog(QDialog):
    """Pick File/Webcam/Desktop (+ monitor)."""
    def __init__(self, parent: QWidget | None):
        super().__init__(parent)
        self.setWindowTitle("Select Source")
        self.mode = None
        self.path = None
        self.monitor_idx = 1

        v = QVBoxLayout(self)
        v.addWidget(QLabel("Choose a video source:"))

        btn_file = QPushButton("Open Video…")
        btn_cam  = QPushButton("Webcam")
        btn_desktop = QPushButton("Desktop Capture")
        v.addWidget(btn_file); v.addWidget(btn_cam); v.addWidget(btn_desktop)

        row_mon = QHBoxLayout()
        row_mon.addWidget(QLabel("Desktop monitor:"))
        self.cmb_mon = QComboBox(); self.cmb_mon.addItem("Monitor 1")
        try:
            import mss
            with mss.mss() as sct:
                for i in range(2, len(sct.monitors)):
                    self.cmb_mon.addItem(f"Monitor {i}")
        except Exception:
            pass
        row_mon.addWidget(self.cmb_mon)
        v.addLayout(row_mon)

        info = QTextBrowser()
        info.setReadOnly(True)
        info.setMaximumHeight(90)
        info.setLineWrapMode(QTextBrowser.LineWrapMode.WidgetWidth)
        info.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        info.setHtml(
            "• <b>Video</b>: load an .mp4/.avi/.mov file.<br>"
            "• <b>Webcam</b>: live camera (index 0).<br>"
            "• <b>Desktop</b>: capture your screen; pick a monitor if you have more than one."
        )
        v.addWidget(info)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        v.addWidget(btns)
        btns.rejected.connect(self.reject)

        def pick_file():
            p, _ = QFileDialog.getOpenFileName(self, "Open Video", "", "Video Files (*.mp4 *.avi *.mkv *.mov)")
            if p:
                self.mode = "file"; self.path = p; self.accept()
        def pick_cam():
            self.mode = "webcam"; self.accept()
        def pick_desktop():
            self.mode = "desktop"; self.monitor_idx = self.cmb_mon.currentIndex()+1; self.accept()

        btn_file.clicked.connect(pick_file)
        btn_cam.clicked.connect(pick_cam)
        btn_desktop.clicked.connect(pick_desktop)


class RoiIntroDialog(QDialog):
    """Explain the ROI then enter draw mode."""
    def __init__(self, parent: QWidget | None, roi_type: str):
        super().__init__(parent)
        self.setWindowTitle("Draw ROI")
        v = QVBoxLayout(self)
        txt = QTextBrowser()
        txt.setReadOnly(True)
        txt.setMaximumHeight(140)
        txt.setLineWrapMode(QTextBrowser.LineWrapMode.WidgetWidth)
        txt.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        if roi_type == "class":
            txt.setHtml("<b>Class ROI (green):</b> The model classifies <i>only</i> this area.<br>"
                        "Drag on the video to draw the box, then press <b>OK</b> to confirm.")
        else:
            txt.setHtml("<b>Trigger ROI (red):</b> We look for RED pixels here.<br>"
                        "When red disappears (edge) or is absent (gate), the model runs.<br>"
                        "Drag on the video to draw the box, then press <b>OK</b> to confirm.")
        v.addWidget(txt)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        v.addWidget(btns)


# ------------------ main window ------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DeepCutQC-UI")
        self.resize(1220, 780)

        # compact font
        f = self.font()
        f.setPointSizeF(10.8)
        self.setFont(f)

        self.settings = QSettings("DeepCutLab", "DeepCutQCUI")
        start_mode = self.settings.value("theme_mode", "dark")  # dark/light

        self.registry = ModelRegistry()
        self.adapter = None
        self.worker: InferenceWorker | None = None
        self.current_src = None      # str path, int (webcam index), or "desktop"
        self.class_roi: ROI | None = None
        self.trigger_roi: ROI | None = None
        self.out_dir = Path(self.settings.value("out_dir", "outputs"))

        # HN metadata gating
        self.require_metadata = False
        self.metadata_values: dict = {}

        # -------- center: video + log ----------
        self.video = VideoView()
        self.log = QPlainTextEdit(); self.log.setReadOnly(True)
        log_font = QFont("Consolas, Menlo, JetBrains Mono")
        log_font.setPointSizeF(10.0)
        self.log.setFont(log_font)

        # -------- left sidebar (grouped) ----------
        left = QVBoxLayout(); left.setSpacing(8)

        # Session + Model
        g_top = QGroupBox("Session & Model")
        v_top = QVBoxLayout()
        row_top = QHBoxLayout()
        self.theme_btn = QPushButton("Light Theme" if start_mode == "dark" else "Dark Theme")
        self.theme_btn.clicked.connect(self.toggle_theme)
        self.theme_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        row_top.addWidget(self.theme_btn, alignment=Qt.AlignmentFlag.AlignLeft)
        row_top.addStretch(1)
        v_top.addLayout(row_top)

        # Model combo (fixed to width of "MobileNet-V3 Large (HN-last)")
        self.model_combo = QComboBox()
        names = self.registry.get_names()
        self.model_combo.addItems(names)
        fm = self.model_combo.fontMetrics()
        ref_text = "MobileNet-V3 Large (HN-last)"
        wref = fm.horizontalAdvance(ref_text) + 48
        self.model_combo.setFixedWidth(wref)
        self.model_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        v_top.addWidget(QLabel("Model:"))
        v_top.addWidget(self.model_combo)

        g_top.setLayout(v_top)
        left.addWidget(g_top)

        # Checklist-driven workflow
        g_steps = QGroupBox("Pipeline")
        v_steps = QVBoxLayout()
        self.pipeline_list = QListWidget()
        v_steps.addWidget(self.pipeline_list)
        g_steps.setLayout(v_steps)
        left.addWidget(g_steps)

        # Trigger
        g_trig = QGroupBox("Trigger")
        v_trig = QVBoxLayout()

        self.edge_chk = QCheckBox("Edge trigger (run when red disappears)")
        self.edge_chk.setChecked(self.settings.value("edge", "1") == "1")
        v_trig.addWidget(self.edge_chk)

        # Burst under Edge trigger
        row_burst = QHBoxLayout()
        row_burst.addWidget(QLabel("Burst (frames):"))
        self.burst_spin = QSpinBox(); self.burst_spin.setRange(1, 30)
        self.burst_spin.setValue(int(self.settings.value("burst", 2)))
        self.burst = PlusMinusSpin(self.burst_spin, step=1)
        row_burst.addWidget(self.burst)
        row_burst.addStretch(1)
        v_trig.addLayout(row_burst)

        # Red threshold row + Show red mask below it
        row_thr = QHBoxLayout()
        row_thr.addWidget(QLabel("Red threshold:"))
        self.red_thr = QDoubleSpinBox(); self.red_thr.setRange(0.0, 0.5); self.red_thr.setDecimals(3); self.red_thr.setSingleStep(0.005)
        self.red_thr.setValue(float(self.settings.value("red_threshold", 0.02)))
        self.red = PlusMinusSpin(self.red_thr, step=0.005)
        row_thr.addWidget(self.red)
        row_thr.addStretch(1)
        v_trig.addLayout(row_thr)

        self.show_mask_chk = QCheckBox("Show red mask")
        self.show_mask_chk.setChecked(self.settings.value("show_mask", "0") == "1")
        v_trig.addWidget(self.show_mask_chk)

        g_trig.setLayout(v_trig)
        left.addWidget(g_trig)

        # Grad-CAM (separate group + hover help)
        g_cam = QGroupBox("Grad-CAM")
        v_cam = QVBoxLayout()
        self.gradcam_live_chk = QCheckBox("Grad-CAM live overlay")
        self.gradcam_save_chk = QCheckBox("Save Grad-CAM with frames")
        self.gradcam_live_chk.setChecked(self.settings.value("gradcam_live", "0") == "1")
        self.gradcam_save_chk.setChecked(self.settings.value("gradcam_save", "0") == "1")
        help_text = (
            "Grad-CAM highlights the image regions that influenced the classification.\n"
            "• Live overlay: shows heatmap on the preview in real time.\n"
            "• Save with frames: stores a heatmap image next to each saved frame.\n"
            "Note: works best for non-HN models unless your HN exposes gradients."
        )
        g_cam.setToolTip(help_text)
        self.gradcam_live_chk.setToolTip(help_text)
        self.gradcam_save_chk.setToolTip(help_text)
        v_cam.addWidget(self.gradcam_live_chk); v_cam.addWidget(self.gradcam_save_chk)
        g_cam.setLayout(v_cam)
        left.addWidget(g_cam)

        # Output (buttons on the LEFT and short)
        g_out = QGroupBox("Output"); v_out = QVBoxLayout()
        self.save_chk = QCheckBox("Save classified frames")
        self.save_chk.setChecked(self.settings.value("save_frames", "0") == "1")
        v_out.addWidget(self.save_chk)
        row_out = QHBoxLayout()
        self.btn_out = QPushButton("Choose Output Folder…")
        self.btn_out.setFixedWidth(200)
        row_out.addWidget(self.btn_out, alignment=Qt.AlignmentFlag.AlignLeft)
        row_out.addStretch(1)
        v_out.addLayout(row_out)
        g_out.setLayout(v_out)
        left.addWidget(g_out)

        # Run (left + short buttons)
        g_run = QGroupBox("Run"); v_run = QHBoxLayout()
        self.btn_start = QPushButton("Start"); self.btn_start.setObjectName("primary")
        self.btn_stop = QPushButton("Stop"); self.btn_stop.setObjectName("danger")
        self.btn_start.setFixedWidth(120); self.btn_stop.setFixedWidth(120)
        v_run.addWidget(self.btn_start, alignment=Qt.AlignmentFlag.AlignLeft)
        v_run.addWidget(self.btn_stop, alignment=Qt.AlignmentFlag.AlignLeft)
        v_run.addStretch(1)
        g_run.setLayout(v_run)
        left.addWidget(g_run)
        left.addStretch(1)

        # -------- right panel --------
        right = QVBoxLayout()
        right.addWidget(self.video, stretch=5)
        right.addWidget(QLabel("Status / Log"))
        right.addWidget(self.log, stretch=2)
        right_widget = QWidget(); right_widget.setLayout(right)

        # -------- scrollable sidebar + splitter root --------
        side_widget = QWidget(); side_widget.setLayout(left)
        side_scroll = QScrollArea()
        side_scroll.setWidget(side_widget)
        side_scroll.setWidgetResizable(True)
        side_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side_scroll.setMinimumWidth(360)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(side_scroll)
        split.addWidget(right_widget)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        self.setCentralWidget(split)

        # Status pill
        from PyQt6.QtWidgets import QLabel as _QLabel
        self.status_pill = _QLabel("IDLE")
        self.status_pill.setObjectName("statusPill")
        self.statusBar().addPermanentWidget(self.status_pill)

        # signals
        self.btn_start.clicked.connect(self.on_start)
        self.btn_stop.clicked.connect(self.on_stop)
        self.btn_out.clicked.connect(self.on_choose_out)
        self.model_combo.currentTextChanged.connect(self.on_model_changed)
        self.pipeline_list.itemClicked.connect(self.on_pipeline_clicked)

        # persist
        self.burst_spin.valueChanged.connect(lambda v: self.settings.setValue("burst", int(v)))
        self.edge_chk.toggled.connect(lambda b: self.settings.setValue("edge", "1" if b else "0"))
        self.red_thr.valueChanged.connect(lambda v: self.settings.setValue("red_threshold", float(v)))
        self.show_mask_chk.toggled.connect(lambda b: self.settings.setValue("show_mask", "1" if b else "0"))
        self.save_chk.toggled.connect(lambda b: self.settings.setValue("save_frames", "1" if b else "0"))
        self.gradcam_live_chk.toggled.connect(lambda b: self.settings.setValue("gradcam_live", "1" if b else "0"))
        self.gradcam_save_chk.toggled.connect(lambda b: self.settings.setValue("gradcam_save", "1" if b else "0"))

        # Guardrails + checklist
        self.prereq = {"src": False, "class_roi": False, "trigger_roi": False, "metadata": True}
        self.require_metadata = False
        self._rebuild_checklist()

        # init model + theme
        if self.model_combo.count() == 0:
            QMessageBox.warning(self, "No Models", "No model YAMLs found in configs/models.")
        else:
            last_model = self.settings.value("model")
            if last_model and last_model in names:
                self.model_combo.setCurrentText(last_model)
            else:
                self.on_model_changed(self.model_combo.currentText())
        self.apply_theme(start_mode)

    # ------------------ theme switching ------------------
    def apply_theme(self, mode: str):
        qss = Path("assets/styles.qss").read_text(encoding="utf-8") if Path("assets/styles.qss").exists() else ""
        if mode == "dark":
            sel = self._extract_block(qss, "DARK")
            self.theme_btn.setText("Light Theme")
        else:
            sel = self._extract_block(qss, "LIGHT")
            self.theme_btn.setText("Dark Theme")
        QApplication.instance().setStyleSheet(sel or qss)
        self.settings.setValue("theme_mode", mode)

    @staticmethod
    def _extract_block(qss: str, tag: str) -> str:
        import re
        m = re.search(rf"/\*=={tag}==\*/(.*?)/\*==END==\*/", qss, re.S)
        return m.group(1) if m else ""

    def toggle_theme(self):
        cur = self.settings.value("theme_mode", "dark")
        self.apply_theme("light" if cur == "dark" else "dark")

    # ------------------ checklist ------------------
    def _resize_pipeline_height(self):
        rows = self.pipeline_list.count()
        if rows == 0:
            self.pipeline_list.setFixedHeight(40)
            return
        h = self.pipeline_list.sizeHintForRow(0) * rows + 8
        self.pipeline_list.setFixedHeight(h)

    def _rebuild_checklist(self):
        self.pipeline_list.clear()
        items = [
            ("src",        "Select Source"),
            ("class_roi",  "Draw Class ROI"),
            ("trigger_roi","Draw Trigger ROI"),
        ]
        if self.require_metadata:
            label = "Edit metadata…" if self.prereq["metadata"] else "Fill Metadata"
            items.append(("metadata", label))

        for key, label in items:
            mark = "✅" if self.prereq.get(key, False) else "⬜"
            it = QListWidgetItem(f"{mark} {label}")
            it.setData(Qt.ItemDataRole.UserRole, key)
            self.pipeline_list.addItem(it)

        # fit height exactly to last item
        self._resize_pipeline_height()

        can_start = all([
            self.prereq["src"],
            self.prereq["class_roi"],
            self.prereq["trigger_roi"],
            (self.prereq["metadata"] if self.require_metadata else True)
        ])
        self.btn_start.setEnabled(can_start)

    def on_pipeline_clicked(self, item: QListWidgetItem):
        key = item.data(Qt.ItemDataRole.UserRole)
        if key == "src":
            self._choose_source()
        elif key == "class_roi":
            self._begin_roi("class")
        elif key == "trigger_roi":
            self._begin_roi("trigger")
        elif key == "metadata":
            self._edit_metadata()

    # ------------------ model config & metadata ------------------
    def on_model_changed(self, name: str):
        self.settings.setValue("model", name)
        try:
            cfg = self.registry.get_cfg(name)
        except Exception as e:
            self.require_metadata = False
            self.prereq["metadata"] = True
            self._rebuild_checklist()
            self.log.appendPlainText(f"[ERROR] Cannot load config for model '{name}': {e}")
            return

        use_hn = bool(cfg.get("use_hypernetwork", False))
        self.require_metadata = use_hn
        if use_hn and not self.prereq["metadata"]:
            self._edit_metadata(auto_schema=cfg.get("metadata", {}).get("schema", []))
        else:
            self._rebuild_checklist()

    def _edit_metadata(self, auto_schema: list[dict] | None = None):
        try:
            cfg = self.registry.get_cfg(self.model_combo.currentText())
        except Exception:
            return
        schema = auto_schema or cfg.get("metadata", {}).get("schema", [])
        # Autofill based on file name / first frame
        prefill = dict(self.metadata_values)
        if isinstance(self.current_src, str) and self.current_src not in (None, "desktop"):
            md = self._parse_from_filename(self.current_src)
            if md: prefill.update(md)
            md2 = self._ocr_from_first_frame()
            for k, v in md2.items():
                prefill.setdefault(k, v)

        dlg = MetadataDialog(self, schema, prefill)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.metadata_values = dlg.values
            self.prereq["metadata"] = True
        else:
            self.prereq["metadata"] = False
        self._rebuild_checklist()

    # ------------------ source ------------------
    def _choose_source(self):
        dlg = SourceDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        if dlg.mode == "file":
            self.current_src = dlg.path
            self._preview_path(dlg.path)
            self.log.appendPlainText(f"[INFO] Selected file: {dlg.path}")
        elif dlg.mode == "webcam":
            self.current_src = 0
            self._preview_webcam(0)
            self.log.appendPlainText("[INFO] Using webcam (index 0)")
        else:
            self.current_src = "desktop"
            self._preview_desktop(dlg.monitor_idx)
            self.log.appendPlainText(f"[INFO] Using Desktop Capture (monitor {dlg.monitor_idx})")
        self.prereq["src"] = True
        self._rebuild_checklist()

    # ------------------ ROI ------------------
    def _begin_roi(self, which: str):
        d = RoiIntroDialog(self, which)
        if d.exec() != QDialog.DialogCode.Accepted:
            return
        self.video.set_mode(which)
        self.video.enable_roi(True)
        QMessageBox.information(self, "Draw ROI", "Drag on the video to draw the box, then click OK to confirm.")
        m = QMessageBox(self)
        m.setWindowTitle("Confirm ROI")
        m.setText("After drawing the rectangle, click OK to confirm.")
        m.setStandardButtons(QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel)
        if m.exec() == QMessageBox.StandardButton.Ok:
            roi = self.video.get_drawn_roi_in_frame_coords()
            if not roi:
                QMessageBox.warning(self, "ROI", "No ROI drawn. Try again.")
                self.video.enable_roi(False)
                return
            if which == "class":
                self.class_roi = roi
                self.prereq["class_roi"] = True
                self.log.appendPlainText(f"[INFO] Class ROI set to: {roi.as_tuple()}")
            else:
                self.trigger_roi = roi
                self.prereq["trigger_roi"] = True
                self.log.appendPlainText(f"[INFO] Trigger ROI set to: {roi.as_tuple()}")
            self.video.enable_roi(False)
            self.video.set_saved_rois(self.class_roi, self.trigger_roi)
            self._rebuild_checklist()
        else:
            self.video.enable_roi(False)

    # ------------------ previews ------------------
    def _preview_path(self, path: str):
        cap = cv2.VideoCapture(path); ok, frame = cap.read(); cap.release()
        if ok and frame is not None:
            self.video.setImage(cv_to_qimage(frame))
            self.video.set_saved_rois(self.class_roi, self.trigger_roi)
        else:
            self.log.appendPlainText("[ERROR] Could not preview this file. Try Start to stream it.")

    def _preview_webcam(self, index: int = 0):
        cap = cv2.VideoCapture(index); ok, frame = cap.read(); cap.release()
        if ok and frame is not None:
            self.video.setImage(cv_to_qimage(frame))
            self.video.set_saved_rois(self.class_roi, self.trigger_roi)
        else:
            self.log.appendPlainText("[ERROR] Could not preview webcam. Check camera permissions.")

    def _preview_desktop(self, monitor_idx: int):
        try:
            import mss
            with mss.mss() as sct:
                monitors = sct.monitors
                idx = min(max(1, monitor_idx), len(monitors)-0)
                shot = sct.grab(monitors[idx])
                arr = np.asarray(shot)
                bgr = np.ascontiguousarray(arr[:, :, :3])
                self.video.setImage(cv_to_qimage(bgr))
                self.video.set_saved_rois(self.class_roi, self.trigger_roi)
        except Exception as e:
            self.log.appendPlainText(f"[ERROR] Desktop preview failed: {e}")

    # ------------------ metadata helpers ------------------
    @staticmethod
    def _parse_from_filename(path: str) -> dict:
        name = Path(path).stem.lower()
        md = {}
        m = re.search(r'mag(?:nification)?\s*([0-9]+)', name)
        if m: md['magnification'] = m.group(1)
        m = re.search(r'(?:power|pwr)\s*([0-9]+(?:\.[0-9]+)?)', name)
        if m: md['laser_power'] = m.group(1)
        m = re.search(r'(?:speed|spd)\s*([0-9]+(?:\.[0-9]+)?)', name)
        if m: md['laser_speed'] = m.group(1)
        m = re.search(r'(?:aperture|ap)\s*([0-9]+(?:\.[0-9]+)?)', name)
        if m: md['laser_aperture'] = m.group(1)
        m = re.search(r'(?:pulse|finalpulse|fpulse)\s*([0-9]+(?:\.[0-9]+)?)', name)
        if m: md['final_pulse_power'] = m.group(1)
        if 'laser' in name: md['cut_method'] = 'laser'
        elif 'blade' in name: md['cut_method'] = 'blade'
        return md

    def _ocr_from_first_frame(self) -> dict:
        md = {}
        try:
            import pytesseract
        except Exception:
            return md
        if not isinstance(self.current_src, str) or self.current_src == "desktop":
            return md
        cap = cv2.VideoCapture(self.current_src)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            return md
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        try:
            txt = pytesseract.image_to_string(gray)
        except Exception:
            return md
        low = txt.lower()

        def grab(keys):
            for kw in keys:
                m = re.search(rf'{kw}\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)', low)
                if m: return m.group(1)
            return None

        v = grab(['mag','magnification']);       md.update({'magnification': v}) if v else None
        v = grab(['power','laser power','pwr']); md.update({'laser_power': v}) if v else None
        v = grab(['speed','laser speed','spd']); md.update({'laser_speed': v}) if v else None
        v = grab(['aperture','ap']);             md.update({'laser_aperture': v}) if v else None
        v = grab(['pulse','final pulse','pulse power']); md.update({'final_pulse_power': v}) if v else None
        if 'cut' in low:
            if 'laser' in low: md['cut_method'] = 'laser'
            elif 'blade' in low: md['cut_method'] = 'blade'
        return md

    # ------------------ output & run ------------------
    def on_choose_out(self):
        d = QFileDialog.getExistingDirectory(self, "Choose Output Folder", str(self.out_dir))
        if d:
            self.out_dir = Path(d)
            self.settings.setValue("out_dir", str(self.out_dir))
            self.log.appendPlainText(f"[INFO] Output folder: {self.out_dir}")

    def on_start(self):
        if self.worker is not None:
            self.log.appendPlainText("[WARN] Inference already running.")
            return
        if self.current_src is None:
            self.log.appendPlainText("[ERROR] Choose a source first.")
            return
        if self.require_metadata and not self.prereq["metadata"]:
            self.log.appendPlainText("[ERROR] Metadata required for this model. Click 'Fill/Edit metadata' in the checklist.")
            return
        try:
            cfg = self.registry.get_cfg(self.model_combo.currentText())
            self.adapter = build_adapter(cfg)
        except Exception as e:
            self.log.appendPlainText(f"[ERROR] Failed to load model: {e}")
            return

        csv_path = self.out_dir / "predictions_log.csv"
        use_hn = bool(cfg.get("use_hypernetwork", False))
        metadata = self.metadata_values if use_hn else None

        self.worker = InferenceWorker(
            src=self.current_src,
            adapter=self.adapter,
            output_dir=self.out_dir,
            save_frames=self.save_chk.isChecked(),
            csv_path=csv_path,
            roi=self.class_roi,
            trigger_roi=self.trigger_roi,
            red_frac_threshold=float(self.red_thr.value()),
            metadata=metadata,
            trigger_mode="edge" if self.edge_chk.isChecked() else "gate",
            burst_frames=int(self.burst_spin.value()),
            show_red_mask=self.show_mask_chk.isChecked(),
            desktop_monitor_idx=1,
            gradcam_live=self.gradcam_live_chk.isChecked(),
            save_gradcam=self.gradcam_save_chk.isChecked()
        )
        self.worker.frame_ready.connect(self.on_frame)
        self.worker.stats.connect(self.on_stats)
        self.worker.log.connect(self.log.appendPlainText)
        self.worker.alert.connect(self.on_alert)
        self.worker.finished.connect(self.on_finished)
        self.worker.start()
        self.log.appendPlainText("[INFO] Inference started.")

    def on_stop(self):
        if self.worker:
            self.worker.stop()

    def on_finished(self):
        self.log.appendPlainText("[INFO] Inference stopped.")
        self.worker = None

    def on_alert(self, msg: str):
        QMessageBox.warning(self, "Notice", msg)

    def on_frame(self, qimg):
        self.video.setImage(qimg)
        self.video.set_saved_rois(self.class_roi, self.trigger_roi)

    def on_stats(self, d: dict):
        active = d.get("active", False)
        mode = d.get("trigger_mode")
        if active:
            self.status_pill.setText("ACTIVE")
            self.status_pill.setStyleSheet("#statusPill { background:#10b981; color:white; padding:3px 8px; border-radius:12px; }")
        else:
            self.status_pill.setText("ARMED" if mode == "edge" else "PAUSED")
            self.status_pill.setStyleSheet("#statusPill { background:#ef4444; color:white; padding:3px 8px; border-radius:12px; }")


# ------------------ entry ------------------
if __name__ == "__main__":
    import argparse, traceback
    app = QApplication(sys.argv)

    parser = argparse.ArgumentParser()
    parser.add_argument("--safe", action="store_true", help="Skip styles and heavy scans")
    args, _ = parser.parse_known_args()

    try:
        w = MainWindow()
        if args.safe:
            try:
                w.registry.models = {"Demo (stub)": {"cfg": {"name": "Demo (stub)", "arch": "resnet50"}}}
                w.model_combo.clear()
                w.model_combo.addItem("Demo (stub)")
            except Exception:
                pass

        w.show()
        w.raise_()
        w.activateWindow()
        sys.exit(app.exec())
    except Exception as e:
        traceback.print_exc()
        from PyQt6.QtWidgets import QMessageBox
        QMessageBox.critical(None, "Startup error", f"{type(e).__name__}: {e}")
        sys.exit(1)
