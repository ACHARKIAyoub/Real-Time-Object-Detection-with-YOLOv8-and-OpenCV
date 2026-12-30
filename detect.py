"""Application de détection d'objets YOLO (PySide6 + Ultralytics).

Installation : pip install ultralytics pyside6 opencv-python
Lancement    : python detection_app.py
"""
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPushButton, QSizePolicy, QSpinBox, QStackedWidget, QTableWidget,
    QTableWidgetItem, QHeaderView, QVBoxLayout, QWidget,
)
from ultralytics import YOLO

WEBCAM, IMAGE, VIDEO, STREAM = range(4)
OUTPUT_DIR = Path("resultats")


def read_image(path):
    """Comme cv2.imread, mais accepte les chemins avec accents sous Windows."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def output_path(prefix, suffix):
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    return OUTPUT_DIR / f"{prefix}_{stamp}{suffix}"


class DetectionWorker(QThread):
    """Lit la source et lance YOLO hors du thread de l'interface."""

    frame_ready = Signal(np.ndarray, dict, float)  # image, comptage, FPS
    model_loaded = Signal(object, str)
    status = Signal(str)
    error = Signal(str)

    def __init__(self, model, model_path, mode, source, conf, iou):
        super().__init__()
        self.model, self.model_path = model, model_path
        self.mode, self.source = mode, source
        self.conf, self.iou = conf, iou
        self.paused = False
        self.recording = False
        self.display_busy = False  # évite d'empiler des images si l'affichage est lent
        self._writer = None

    def run(self):
        try:
            if self.model is None:
                self.status.emit("Chargement du modèle...")
                self.model = YOLO(self.model_path)
                self.model_loaded.emit(self.model, self.model_path)
            if self.mode == IMAGE:
                self._run_image()
            else:
                self._run_capture()
        except Exception as exc:
            self.error.emit(str(exc))
        finally:
            self._close_writer()

    def _detect(self, frame):
        result = self.model(frame, conf=self.conf, iou=self.iou, verbose=False)[0]
        boxes = result.obb if result.obb is not None else result.boxes
        classes = boxes.cls.int().tolist() if boxes is not None else []
        counts = dict(Counter(result.names[c] for c in classes))
        return result.plot(), counts

    def _run_image(self):
        frame = read_image(self.source)
        if frame is None:
            raise RuntimeError("Impossible de lire cette image.")
        annotated, counts = self._detect(frame)
        self.frame_ready.emit(annotated, counts, 0.0)
        self.status.emit("Image analysée.")

    def _open_capture(self):
        if self.mode == WEBCAM and sys.platform == "win32":
            return cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
        return cv2.VideoCapture(self.source)

    def _run_capture(self):
        cap = self._open_capture()
        try:
            if not cap.isOpened():
                raise RuntimeError("Impossible d'ouvrir la source vidéo.")
            source_fps = cap.get(cv2.CAP_PROP_FPS)
            if not 1 <= source_fps <= 120:
                source_fps = 25.0
            self.status.emit("Détection en cours...")

            while not self.isInterruptionRequested():
                if self.paused:
                    self.msleep(50)
                    continue
                start = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    self.status.emit("Fin de la vidéo." if self.mode == VIDEO
                                     else "Flux interrompu.")
                    break
                annotated, counts = self._detect(frame)
                self._record(annotated, source_fps)

                # Une vidéo est lue au maximum à sa vitesse d'origine
                if self.mode == VIDEO:
                    delay = 1 / source_fps - (time.perf_counter() - start)
                    if delay > 0:
                        time.sleep(delay)

                fps = 1 / max(time.perf_counter() - start, 1e-6)
                if not self.display_busy:
                    self.display_busy = True
                    self.frame_ready.emit(annotated, counts, fps)
        finally:
            cap.release()

    def _record(self, frame, fps):
        # Pour une webcam, la durée de la vidéo enregistrée peut différer du réel
        if not self.recording:
            self._close_writer()
            return
        if self._writer is None:
            path = output_path("video", ".mp4")
            height, width = frame.shape[:2]
            self._writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            if not self._writer.isOpened():
                self._writer = None
                self.recording = False
                self.status.emit("Impossible de créer le fichier vidéo.")
                return
            self.status.emit(f"Enregistrement : {path}")
        self._writer.write(frame)

    def _close_writer(self):
        if self._writer is not None:
            self._writer.release()
            self._writer = None


class VideoView(QLabel):
    """Zone d'affichage qui conserve les proportions de l'image."""

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(640, 480)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setObjectName("view")
        self._pixmap = None
        self.setText("Choisissez une source puis cliquez sur Démarrer")

    def show_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(image)
        self._refresh()

    def _refresh(self):
        if self._pixmap:
            self.setPixmap(self._pixmap.scaled(
                self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Détection d'objets YOLO")
        self.resize(1200, 750)
        self.model = None
        self.loaded_path = ""
        self.worker = None
        self.last_frame = None
        self._build_ui()
        self._set_running(False)

    # ---------- Interface ----------
    def _build_ui(self):
        self.view = VideoView()

        # Modèle
        self.model_edit = QLineEdit("model.pt")
        model_box = QGroupBox("Modèle")
        layout = QHBoxLayout(model_box)
        layout.addWidget(self.model_edit)
        self.model_btn = QPushButton("...")
        self.model_btn.clicked.connect(lambda: self._browse(
            self.model_edit, "Modèles YOLO (*.pt *.onnx *.engine)"))
        layout.addWidget(self.model_btn)

        # Source
        self.source_combo = QComboBox()
        self.source_combo.addItems(["Webcam", "Image", "Vidéo", "Flux réseau (RTSP/HTTP)"])
        self.pages = QStackedWidget()

        self.cam_spin = QSpinBox()
        self.cam_spin.setPrefix("Caméra n° ")
        self.pages.addWidget(self.cam_spin)

        self.image_edit = QLineEdit()
        self.pages.addWidget(self._file_page(
            self.image_edit, "Images (*.jpg *.jpeg *.png *.bmp *.webp)"))

        self.video_edit = QLineEdit()
        self.pages.addWidget(self._file_page(
            self.video_edit, "Vidéos (*.mp4 *.avi *.mov *.mkv)"))

        self.url_edit = QLineEdit()
        self.url_edit.setPlaceholderText("rtsp://adresse:port/flux")
        self.pages.addWidget(self.url_edit)
        self.pages.setMaximumHeight(40)
        self.source_combo.currentIndexChanged.connect(self.pages.setCurrentIndex)

        self.source_box = QGroupBox("Source")
        layout = QVBoxLayout(self.source_box)
        layout.addWidget(self.source_combo)
        layout.addWidget(self.pages)

        # Réglages
        self.conf_spin = self._threshold(0.25)
        self.iou_spin = self._threshold(0.70)
        settings_box = QGroupBox("Réglages")
        layout = QFormLayout(settings_box)
        layout.addRow("Confiance min.", self.conf_spin)
        layout.addRow("Seuil IoU (NMS)", self.iou_spin)

        # Commandes
        self.start_btn = QPushButton("Démarrer")
        self.start_btn.setObjectName("primary")
        self.pause_btn = QPushButton("Pause")
        self.stop_btn = QPushButton("Arrêter")
        self.snap_btn = QPushButton("Capture")
        self.record_btn = QPushButton("Enregistrer")
        self.pause_btn.setCheckable(True)
        self.record_btn.setCheckable(True)
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        self.pause_btn.toggled.connect(self._toggle_pause)
        self.record_btn.toggled.connect(self._toggle_record)
        self.snap_btn.clicked.connect(self.snapshot)

        # Résultats
        self.stats_label = QLabel("Objets : 0")
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Classe", "Nombre"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)

        side = QWidget()
        side.setFixedWidth(320)
        layout = QVBoxLayout(side)
        for widget in (model_box, self.source_box, settings_box, self.start_btn):
            layout.addWidget(widget)
        for pair in ((self.pause_btn, self.stop_btn), (self.snap_btn, self.record_btn)):
            row = QHBoxLayout()
            for button in pair:
                row.addWidget(button)
            layout.addLayout(row)
        layout.addWidget(self.stats_label)
        layout.addWidget(self.table, 1)

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.addWidget(self.view, 1)
        layout.addWidget(side)
        self.setCentralWidget(central)
        self.statusBar().showMessage("Prêt")

    def _file_page(self, edit, file_filter):
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(edit)
        button = QPushButton("Parcourir")
        button.clicked.connect(lambda: self._browse(edit, file_filter))
        layout.addWidget(button)
        return page

    def _browse(self, edit, file_filter):
        path, _ = QFileDialog.getOpenFileName(self, "Ouvrir", "", file_filter)
        if path:
            edit.setText(path)

    def _threshold(self, value):
        spin = QDoubleSpinBox()
        spin.setRange(0.01, 1.0)
        spin.setSingleStep(0.05)
        spin.setValue(value)
        spin.valueChanged.connect(self._update_thresholds)
        return spin

    # ---------- Actions ----------
    def _update_thresholds(self):
        if self.worker:
            self.worker.conf = self.conf_spin.value()
            self.worker.iou = self.iou_spin.value()

    def start(self):
        mode = self.source_combo.currentIndex()
        source = {
            WEBCAM: self.cam_spin.value(),
            IMAGE: self.image_edit.text().strip(),
            VIDEO: self.video_edit.text().strip(),
            STREAM: self.url_edit.text().strip(),
        }[mode]
        model_path = self.model_edit.text().strip()
        if not Path(model_path).is_file():
            QMessageBox.warning(self, "Modèle", f"Fichier introuvable : {model_path}")
            return
        if source == "":
            QMessageBox.warning(self, "Source", "Indiquez un fichier ou une adresse.")
            return

        model = self.model if model_path == self.loaded_path else None
        self.worker = DetectionWorker(model, model_path, mode, source,
                                      self.conf_spin.value(), self.iou_spin.value())
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.model_loaded.connect(self._on_model_loaded)
        self.worker.status.connect(self.statusBar().showMessage)
        self.worker.error.connect(self._on_error)
        self.worker.finished.connect(self._on_finished)
        self.last_frame = None
        self._set_running(True, mode)
        self.worker.start()

    def stop(self):
        if self.worker:
            self.worker.requestInterruption()
            self.statusBar().showMessage("Arrêt...")

    def _toggle_pause(self, paused):
        self.pause_btn.setText("Reprendre" if paused else "Pause")
        if self.worker:
            self.worker.paused = paused

    def _toggle_record(self, active):
        self.record_btn.setText("Stop enreg." if active else "Enregistrer")
        if self.worker:
            self.worker.recording = active

    def snapshot(self):
        if self.last_frame is None:
            return
        path = output_path("capture", ".jpg")
        ok, buffer = cv2.imencode(".jpg", self.last_frame)
        if ok:
            buffer.tofile(str(path))
            self.statusBar().showMessage(f"Capture enregistrée : {path}")

    # ---------- Retours du worker ----------
    def _on_model_loaded(self, model, path):
        self.model, self.loaded_path = model, path

    def _on_frame(self, frame, counts, fps):
        self.last_frame = frame
        self.view.show_frame(frame)
        text = f"Objets : {sum(counts.values())}"
        if fps:
            text += f"   |   FPS : {fps:.1f}"
        self.stats_label.setText(text)
        self.table.setRowCount(len(counts))
        for row, (name, count) in enumerate(sorted(counts.items())):
            self.table.setItem(row, 0, QTableWidgetItem(name))
            self.table.setItem(row, 1, QTableWidgetItem(str(count)))
        self.snap_btn.setEnabled(True)
        if self.worker:
            self.worker.display_busy = False

    def _on_error(self, message):
        self.statusBar().showMessage("Erreur")
        QMessageBox.critical(self, "Erreur", message)

    def _on_finished(self):
        self.worker = None
        self._set_running(False)

    def _set_running(self, running, mode=None):
        live = running and mode != IMAGE
        self.start_btn.setEnabled(not running)
        for widget in (self.source_box, self.model_edit, self.model_btn):
            widget.setEnabled(not running)
        for button in (self.pause_btn, self.stop_btn, self.record_btn):
            button.setEnabled(live)
        if not running:
            self.pause_btn.setChecked(False)
            self.record_btn.setChecked(False)
        self.snap_btn.setEnabled(self.last_frame is not None)

    def closeEvent(self, event):
        if self.worker:
            self.worker.requestInterruption()
            if not self.worker.wait(5000):
                self.statusBar().showMessage("Arrêt en cours, réessayez dans un instant.")
                event.ignore()
                return
        event.accept()


STYLE = """
QWidget { background: #1e1f26; color: #e6e6e6; font-size: 13px; }
QGroupBox { border: 1px solid #3a3c48; border-radius: 6px; margin-top: 12px; padding-top: 8px; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTableWidget {
    background: #2a2c36; border: 1px solid #3a3c48; border-radius: 4px; padding: 4px; }
QHeaderView::section { background: #2a2c36; border: none; padding: 4px; }
QPushButton { background: #353846; border: none; border-radius: 4px; padding: 8px 12px; }
QPushButton:hover { background: #434758; }
QPushButton:checked { background: #b45309; }
QPushButton#primary { background: #2563eb; font-weight: bold; }
QPushButton:disabled, QPushButton#primary:disabled { background: #2a2c36; color: #666; }
QLabel#view { background: #111217; border: 1px solid #3a3c48; border-radius: 8px; }
"""


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()