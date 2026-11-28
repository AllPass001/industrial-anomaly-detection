"""Qt views for paired inspection images and camera settings."""

import math

import cv2
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFormLayout, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPushButton, QSizePolicy, QVBoxLayout,
)

from camera import PARAMETERS


def label(text="", role=""):
    widget = QLabel(text)
    if role:
        widget.setObjectName(role)
    return widget


def button(text, role="", tip=""):
    widget = QPushButton(text)
    if role:
        widget.setObjectName(role)
    if tip:
        widget.setToolTip(tip)
    return widget


def tone(widget, value):
    widget.setProperty("tone", value)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def card():
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(14, 12, 14, 13)
    layout.setSpacing(8)
    return frame, layout


def heading_row(text, trailing=None):
    row = QHBoxLayout()
    row.addWidget(label(text, "section"))
    row.addStretch()
    if trailing:
        row.addWidget(trailing)
    return row


def to_image(image) -> QImage:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    return QImage(rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888).copy()


class Canvas(QLabel):
    def __init__(self, hint):
        super().__init__()
        self.hint = hint
        self.original = None
        self.setObjectName("canvas")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(225)
        self.setWordWrap(True)
        self.setText(hint)

    def display(self, image: QImage | None):
        self.original = QPixmap.fromImage(image) if image is not None and not image.isNull() else None
        self.refresh()

    def refresh(self):
        if self.original is None:
            self.setPixmap(QPixmap())
            self.setText(self.hint)
            return
        self.setPixmap(self.original.scaled(
            self.contentsRect().size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        ))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refresh()


class ImagePanel(QFrame):
    def __init__(self, title, hint, *, legend=False):
        super().__init__()
        self.setObjectName("card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 14)
        layout.setSpacing(10)
        top = heading_row(title)
        if legend:
            top.addWidget(label("低", "muted"))
            gradient = QFrame()
            gradient.setObjectName("gradient")
            gradient.setFixedSize(65, 7)
            top.addWidget(gradient, alignment=Qt.AlignmentFlag.AlignVCenter)
            top.addWidget(label("高", "muted"))
        layout.addLayout(top)
        self.canvas = Canvas(hint)
        layout.addWidget(self.canvas, 1)


class CameraSettings(QDialog):
    def __init__(self, readings, parent):
        super().__init__(parent)
        self.setWindowTitle("相机参数")
        self.setMinimumWidth(380)
        self.values = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)
        text = label("留空可保留当前设置。曝光和增益使用摄像头驱动的单位。", "muted")
        text.setWordWrap(True)
        layout.addWidget(text)
        form = QFormLayout()
        self.fields = {}
        for key, (title, _) in PARAMETERS.items():
            field = QLineEdit()
            value = readings.get(key)
            field.setPlaceholderText(f"当前读取 {value:g}" if value is not None and math.isfinite(value) else "输入目标值")
            self.fields[key] = field
            form.addRow(title, field)
        layout.addLayout(form)
        actions = QDialogButtonBox()
        apply_button = actions.addButton("应用", QDialogButtonBox.ButtonRole.AcceptRole)
        apply_button.setObjectName("primary")
        actions.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        actions.accepted.connect(self._validate)
        actions.rejected.connect(self.reject)
        layout.addWidget(actions)

    def _validate(self):
        values = {}
        for key, field in self.fields.items():
            raw = field.text().strip()
            if not raw:
                continue
            try:
                value = float(raw)
                if not math.isfinite(value) or (key == "fps" and value <= 0):
                    raise ValueError
            except ValueError:
                QMessageBox.warning(self, "参数无效", f"请输入有效的{PARAMETERS[key][0]}数值。")
                field.setFocus()
                return
            values[key] = value
        self.values = values
        self.accept()
