"""Collect the settings used to import an exported model."""

from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit, QMessageBox,
    QSpinBox, QVBoxLayout,
)

from model_profiles import NORMALIZATIONS, VERSION_PATTERN


class ImportOnnxDialog(QDialog):
    def __init__(self, path, parent):
        super().__init__(parent)
        self.setWindowTitle("导入 ONNX 模型")
        self.setMinimumWidth(425)
        layout = QVBoxLayout(self)
        hint = QLabel("请按模型导出时的设置填写尺寸和预处理。输出名称留空时自动识别。")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        form = QFormLayout()
        self.name = QLineEdit(path.stem[:80])
        self.name.setMaxLength(80)
        self.version = QLineEdit("1")
        self.version.setMaxLength(32)
        self.width, self.height = QSpinBox(), QSpinBox()
        for dimension in (self.width, self.height):
            dimension.setRange(1, 4096)
            dimension.setValue(224)
        self.normalization = QComboBox()
        for value, caption in NORMALIZATIONS.items():
            self.normalization.addItem(caption, value)
        self.score_name, self.map_name = QLineEdit(), QLineEdit()
        self.score_name.setPlaceholderText("自动识别标量输出")
        self.map_name.setPlaceholderText("自动识别二维输出")
        for caption, widget in (
            ("模型名称", self.name), ("版本号", self.version), ("输入宽度", self.width),
            ("输入高度", self.height), ("RGB 预处理", self.normalization),
            ("分数输出名称", self.score_name), ("异常图输出名称", self.map_name),
        ):
            form.addRow(caption, widget)
        layout.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("导入并加载")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def accept(self):
        version = self.version.text().strip()
        if not self.name.text().strip() or not VERSION_PATTERN.fullmatch(version) or version.endswith("."):
            QMessageBox.warning(self, "请检查模型信息", "请填写模型名称。版本号可用字母、数字、点、短横线和下划线。")
            return
        super().accept()

    def settings(self):
        return {
            "name": self.name.text().strip(),
            "kind": "onnx",
            "version": self.version.text().strip(),
            "file": "model.onnx",
            "threshold": 1.0,
            "input_size": [self.width.value(), self.height.value()],
            "normalization": self.normalization.currentData(),
            "score_output": self.score_name.text().strip(),
            "map_output": self.map_name.text().strip(),
        }
