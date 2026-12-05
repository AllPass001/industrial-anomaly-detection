"""Interactive workbench for local camera and file-based visual inspection."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from uuid import uuid4
import json
import hashlib
import logging
import math
import shutil
import sqlite3

import cv2
from PySide6.QtCore import QObject, QRunnable, QSettings, QThreadPool, QTimer, QUrl, Qt, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QDoubleSpinBox, QFileDialog, QFrame, QHBoxLayout,
    QHeaderView, QMainWindow, QProgressBar, QScrollArea,
    QSizePolicy, QStackedWidget, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget, QComboBox,
)

from camera import CameraThread, PARAMETERS
from camera_devices import VideoDevice, video_devices
from demo import examples
from history import History, metric_text
from image_io import decode_image, image_files, read_image
from model_dialog import ImportOnnxDialog
from model_profiles import BUILTIN, MANIFEST, PROJECT_LINK, THRESHOLD_LIMIT, ModelProfile
from model_session import ModelSession
from workbench_dataset import folder_name, save_photo
from widgets import CameraSettings, ImagePanel, button, card, heading_row, label, to_image, tone

IMAGE_FILTER = "图像文件 (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp)"
HISTORY_LIMIT = 300
BATCH_SOURCES = {"文件夹检测", "导入图片"}


@dataclass
class Observation:
    record_id: int
    timestamp: str
    source: str
    name: str
    score: float | None
    threshold: float | None
    verdict: str
    elapsed_ms: float
    image: object
    heatmap: object
    model: str


class JobSignals(QObject):
    progress = Signal(int, int)
    record = Signal(object)
    complete = Signal(object)
    failed = Signal(str)


class Job(QRunnable):
    def __init__(self, work, review_run=None):
        super().__init__()
        self.signals = JobSignals()
        self.stop = Event()
        self.work = work
        self.review_run = review_run

    def run(self):
        try:
            outcome = self.work(self.stop, self.signals.progress.emit, self.signals.record.emit)
        except InterruptedError:
            outcome = {"cancelled": True}
        except Exception as error:
            logging.exception("Inspection job failed")
            self.signals.failed.emit(next(iter(str(error).splitlines()), "操作失败"))
            return
        self.signals.complete.emit(outcome)


class Workbench(QMainWindow):
    def __init__(self, home: Path, data: Path):
        super().__init__()
        self.home = home
        self.data = data
        self.model_root = home / "模型"
        self.model_root.mkdir(parents=True, exist_ok=True)
        self.model_settings = QSettings(str(data / "模型设置.ini"), QSettings.Format.IniFormat)
        self.samples = data / "良品样本"
        self.datasets = data / "数据集"
        self.history = History(data / "检测记录.sqlite3")
        self.session = None
        self.model_info = None
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.job = None
        self.job_kind = ""
        self.camera = None
        self.camera_ready = False
        self.camera_readings = {}
        self.preview_sequence = None
        self.preview_held = False
        self.continuous = False
        self.continuous_sequence = None
        self.continuous_run = ""
        self.closing = False
        self.run_total = 0
        self.run_anomaly = 0
        self.review_ids = []
        self.review_index = -1

        self.setWindowTitle("工业异常检测与定位")
        self.setMinimumSize(1000, 660)
        self.resize(1230, 770)
        self.build()
        selected = self.model_settings.value("selected", BUILTIN, type=str)
        self.list_models(selected)
        self.refresh_samples()
        self.refresh_history()
        self.sync()
        self.preview_timer = QTimer(self, interval=70)
        self.preview_timer.timeout.connect(self.preview_tick)
        self.preview_timer.start()
        self.continuous_timer = QTimer(self, interval=550)
        self.continuous_timer.timeout.connect(self.continuous_tick)
        if self.model_select.count():
            QTimer.singleShot(0, self.reload_model)

    def build(self):
        base = QWidget()
        layout = QVBoxLayout(base)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.setCentralWidget(base)
        header = QFrame(objectName="topbar")
        line = QHBoxLayout(header)
        line.setContentsMargins(20, 13, 20, 13)
        line.setSpacing(9)
        line.addWidget(label("工业异常检测与定位", "brand"))
        line.addSpacing(15)
        self.work_nav = button("检测工作台", "nav")
        self.history_nav = button("历史记录", "nav")
        for tab in (self.work_nav, self.history_nav):
            tab.setCheckable(True)
            line.addWidget(tab)
        self.work_nav.clicked.connect(self.show_workbench)
        self.history_nav.clicked.connect(self.show_history)
        self.work_nav.setChecked(True)
        line.addStretch()
        self.demo_button = button("运行示例", "topAction", "用内置的良品和缺陷图像验证一次完整的检测")
        self.demo_button.clicked.connect(self.start_demo)
        line.addWidget(self.demo_button)
        layout.addWidget(header)

        self.pages = QStackedWidget()
        self.pages.addWidget(self.make_workbench())
        self.pages.addWidget(self.make_history())
        layout.addWidget(self.pages, 1)

    def make_workbench(self):
        page = QWidget()
        columns = QHBoxLayout(page)
        columns.setContentsMargins(16, 16, 16, 16)
        columns.setSpacing(14)
        self.controls = QTabWidget()
        self.controls.setFixedWidth(294)
        for title, cards in (
            ("拍照与检测", [self.make_camera_controls(), self.make_dataset_controls(), self.make_scan_controls()]),
            ("算法与训练", [self.make_model_controls()]),
        ):
            sidebar = QScrollArea()
            sidebar.setWidgetResizable(True)
            sidebar.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            rail = QWidget(objectName="rail")
            controls = QVBoxLayout(rail)
            controls.setContentsMargins(0, 5, 4, 0)
            controls.setSpacing(10)
            for panel in cards:
                controls.addWidget(panel)
            controls.addStretch(1)
            sidebar.setWidget(rail)
            self.controls.addTab(sidebar, title)
        columns.addWidget(self.controls)

        display = QVBoxLayout()
        display.setSpacing(12)
        view_bar = QHBoxLayout()
        view_bar.addWidget(label("检测画面", "heading"))
        self.source = label("等待检测", "badge")
        view_bar.addWidget(self.source, alignment=Qt.AlignmentFlag.AlignVCenter)
        view_bar.addStretch()
        self.threshold = QDoubleSpinBox()
        self.threshold.setDecimals(6)
        self.threshold.setRange(-THRESHOLD_LIMIT, THRESHOLD_LIMIT)
        self.threshold.setValue(1.0)
        self.threshold.setSingleStep(0.05)
        self.threshold.setKeyboardTracking(False)
        self.threshold.setFixedWidth(137)
        self.threshold.setToolTip("按分数判定时，分数达到此阈值即为 NG。自行判定的算法使用自己的规则。")
        self.threshold.setAccessibleName("判定阈值")
        self.threshold.editingFinished.connect(self.save_threshold)
        self.threshold_caption = label("判定阈值", "muted")
        view_bar.addWidget(self.threshold_caption)
        view_bar.addWidget(self.threshold)
        self.preview_button = button("返回预览")
        self.preview_button.clicked.connect(self.resume_preview)
        view_bar.addWidget(self.preview_button)
        display.addLayout(view_bar)

        frames = QHBoxLayout()
        frames.setSpacing(12)
        self.original = ImagePanel("采集图像", "开启相机或导入图片")
        self.localization = ImagePanel("异常定位", "检测后显示异常热图", legend=True)
        frames.addWidget(self.original, 1)
        frames.addWidget(self.localization, 1)
        display.addLayout(frames, 1)
        display.addWidget(self.make_metrics())

        footer, status_box = card()
        self.message = label("开启相机采集数据，或运行内置检测示例。", "status")
        self.message.setWordWrap(True)
        status_box.addWidget(self.message)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.hide()
        status_box.addWidget(self.progress)
        display.addWidget(footer)
        columns.addLayout(display, 1)
        return page

    def make_camera_controls(self):
        frame, layout = card()
        self.camera_mark = label("未连接", "badge")
        layout.addLayout(heading_row("摄像头", self.camera_mark))
        toggles = QHBoxLayout()
        self.connect_button = button("开启相机")
        self.disconnect_button = button("关闭相机")
        self.connect_button.clicked.connect(self.open_camera)
        self.disconnect_button.clicked.connect(self.close_camera)
        toggles.addWidget(self.connect_button)
        toggles.addWidget(self.disconnect_button)
        layout.addLayout(toggles)
        settings = QHBoxLayout()
        settings.addWidget(label("设备", "muted"))
        self.device = QComboBox()
        self.device.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.device.setMinimumContentsLength(8)
        self.device.setToolTip("按名称选相机。编号选项保留 Media Foundation 和 DirectShow 兼容模式。")
        self.device.setAccessibleName("摄像头设备")
        settings.addWidget(self.device, 1)
        self.refresh_devices_button = button("刷新", tip="插拔 USB 摄像头后更新设备列表")
        self.refresh_devices_button.clicked.connect(self.refresh_camera_devices)
        settings.addWidget(self.refresh_devices_button)
        layout.addLayout(settings)
        self.refresh_camera_devices()
        self.settings_button = button("相机参数")
        self.settings_button.clicked.connect(self.edit_camera_settings)
        layout.addWidget(self.settings_button)
        self.camera_description = label("等待连接", "muted")
        self.camera_description.setWordWrap(True)
        layout.addWidget(self.camera_description)
        return frame

    def refresh_camera_devices(self):
        previous = self.device.currentData()
        devices = [item for item in video_devices() if item.link]
        selected_index = 0
        preferred_index = None
        previous_index = None
        self.device.clear()
        for position, item in enumerate(devices):
            self.device.addItem(item.label, item)
            if item.is_sargo and preferred_index is None:
                preferred_index = position
            if isinstance(previous, VideoDevice) and previous.link == item.link:
                previous_index = position
        if devices:
            self.device.insertSeparator(self.device.count())
        for index in range(10):
            if isinstance(previous, int) and previous == index:
                previous_index = self.device.count()
            self.device.addItem(f"编号 {index}（兼容）" if devices else f"设备 {index}", index)
        if previous_index is not None:
            selected_index = previous_index
        elif preferred_index is not None:
            selected_index = preferred_index
        self.device.setCurrentIndex(selected_index)

    def make_dataset_controls(self):
        frame, layout = card()
        layout.addLayout(heading_row("拍照存图"))
        row = QHBoxLayout()
        row.addWidget(label("产品", "muted"))
        self.product = QComboBox()
        self.product.setEditable(True)
        self.product.setAccessibleName("产品名称")
        names = sorted(p.name for p in self.datasets.iterdir() if p.is_dir()) if self.datasets.is_dir() else []
        selected = self.model_settings.value("capture/product", "默认工件", type=str)
        self.product.addItems(list(dict.fromkeys([selected, *names])))
        self.product.setToolTip("选择已有产品，或输入新产品名。")
        row.addWidget(self.product, 1)
        layout.addLayout(row)
        row = QHBoxLayout()
        self.split = QComboBox()
        for title, key in (("训练集", "train"), ("验证集", "val"), ("测试集", "test")):
            self.split.addItem(title, key)
        self.category = QComboBox()
        self.category.setEditable(True)
        self.category.addItems(["good", "defect"])
        self.category.setAccessibleName("样本类别")
        self.category.setToolTip("good 表示良品。缺陷类别可直接输入，例如 scratch。")
        row.addWidget(self.split)
        row.addWidget(self.category, 1)
        layout.addLayout(row)
        row = QHBoxLayout()
        self.sample_button = button("拍入数据集")
        self.sample_button.clicked.connect(self.save_sample)
        self.save_input_button = button("只存预测图", tip="保存一张原始照片，稍后可从「导入图片」检测")
        self.save_input_button.clicked.connect(self.save_prediction_photo)
        row.addWidget(self.sample_button)
        row.addWidget(self.save_input_button)
        layout.addLayout(row)
        self.open_data_button = button("打开数据目录")
        self.open_data_button.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.data))))
        layout.addWidget(self.open_data_button)
        self.product.currentTextChanged.connect(self.refresh_samples)
        return frame

    def make_model_controls(self):
        frame, layout = card()
        self.model_mark = label("未加载", "badge")
        layout.addLayout(heading_row("检测模型", self.model_mark))
        self.model_select = QComboBox()
        self.model_select.setAccessibleName("选择检测模型")
        self.model_select.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.model_select.setMinimumContentsLength(8)
        self.model_select.activated.connect(lambda _: self.activate_model(self.model_select.currentData()))
        layout.addWidget(self.model_select)
        row = QHBoxLayout()
        self.import_model_button = button("导入 ONNX")
        self.reload_model_button = button("重载模型", tip="重新读入模型文件，应用模型目录中的改动")
        self.import_model_button.clicked.connect(self.import_onnx)
        self.reload_model_button.clicked.connect(self.reload_model)
        row.addWidget(self.import_model_button)
        row.addWidget(self.reload_model_button)
        layout.addLayout(row)
        self.link_button = button("连接 Python 项目", tip="选择 PyCharm 项目里的配置.json，直接使用项目中的代码")
        self.link_button.clicked.connect(self.link_project)
        row = QHBoxLayout()
        row.addWidget(self.link_button)
        self.model_directory = button("模型目录")
        self.model_directory.clicked.connect(self.open_model_directory)
        row.addWidget(self.model_directory)
        layout.addLayout(row)
        self.result_select = QComboBox()
        self.result_select.setAccessibleName("训练结果")
        self.result_select.activated.connect(self.select_result)
        layout.addWidget(label("用于预测的训练结果", "muted"))
        layout.addWidget(self.result_select)
        row = QHBoxLayout()
        self.external_result = button("载入已有成果")
        self.external_result.clicked.connect(self.choose_result)
        self.open_result = button("查看成果目录")
        self.open_result.clicked.connect(self.open_result_directory)
        row.addWidget(self.external_result)
        row.addWidget(self.open_result)
        layout.addLayout(row)
        self.training_source = QComboBox()
        self.training_source.setAccessibleName("训练数据集")
        self.training_source.addItem("当前产品的数据集", "")
        if self.samples.is_dir():
            self.training_source.addItem("旧版良品样本", str(self.samples))
        last = self.model_settings.value("training/source", "", type=str)
        if last:
            if self.training_source.findData(last) < 0:
                self.training_source.addItem(Path(last).name, last)
            self.training_source.setCurrentIndex(self.training_source.findData(last))
        self.training_source.currentIndexChanged.connect(self.training_source_changed)
        layout.addWidget(label("训练数据集", "muted"))
        layout.addWidget(self.training_source)
        self.sample_label = label("", "muted")
        self.sample_label.setWordWrap(True)
        layout.addWidget(self.sample_label)
        row = QHBoxLayout()
        self.sample_directory = button("选其他数据集")
        self.sample_directory.clicked.connect(self.choose_samples)
        row.addWidget(self.sample_directory)
        self.train_button = button("开始训练", tip="调用当前算法的训练函数；每次训练单独保存")
        self.train_button.clicked.connect(self.train)
        row.addWidget(self.train_button)
        layout.addLayout(row)
        return frame

    def make_scan_controls(self):
        frame, layout = card()
        layout.addLayout(heading_row("检测"))
        self.active_model_label = label("等待加载模型", "muted")
        self.active_model_label.setWordWrap(True)
        layout.addWidget(self.active_model_label)
        self.capture_button = button("拍照并检测", "primary", tip="保存原始照片并调用所选模型")
        self.capture_button.clicked.connect(self.capture_once)
        layout.addWidget(self.capture_button)
        live = QHBoxLayout()
        self.start_button = button("连续检测")
        self.stop_button = button("停止", "stop")
        self.start_button.clicked.connect(self.start_continuous)
        self.stop_button.clicked.connect(self.stop_detection)
        live.addWidget(self.start_button)
        live.addWidget(self.stop_button)
        layout.addLayout(live)
        files = QHBoxLayout()
        self.image_button = button("导入图片")
        self.folder_button = button("检测文件夹")
        self.image_button.clicked.connect(self.choose_images)
        self.folder_button.clicked.connect(self.choose_folder)
        files.addWidget(self.image_button)
        files.addWidget(self.folder_button)
        layout.addLayout(files)
        return frame

    def make_metrics(self):
        frame, root = card()
        top = QHBoxLayout()
        top.addWidget(label("检测结果", "section"))
        self.result_model = label("", "muted")
        self.result_model.setTextFormat(Qt.TextFormat.PlainText)
        self.result_model.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        top.addWidget(self.result_model, 1)
        self.run_summary = label("本批次 0 张", "muted")
        top.addWidget(self.run_summary)
        root.addLayout(top)
        self.review_bar = QWidget()
        review = QHBoxLayout(self.review_bar)
        review.setContentsMargins(0, 0, 0, 0)
        self.review_name = label("", "muted")
        self.review_name.setTextFormat(Qt.TextFormat.PlainText)
        self.review_name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        review.addWidget(self.review_name, 1)
        self.previous_image = button("上一张")
        self.previous_image.clicked.connect(lambda: self.browse_batch(self.review_index - 1))
        self.next_image = button("下一张")
        self.next_image.clicked.connect(lambda: self.browse_batch(self.review_index + 1))
        self.review_position = label("", "muted")
        self.review_position.setAccessibleName("批次图片序号")
        review.addWidget(self.previous_image)
        review.addWidget(self.review_position)
        review.addWidget(self.next_image)
        root.addWidget(self.review_bar)
        row = QHBoxLayout()
        row.setSpacing(14)
        self.verdict = label("—", "metric")
        self.score = label("—", "metric")
        self.applied_threshold = label("—", "metric")
        self.elapsed = label("—", "metric")
        for text, widget in (
            ("判定", self.verdict),
            ("异常分数", self.score),
            ("本次阈值", self.applied_threshold),
            ("推理耗时", self.elapsed),
        ):
            if row.count():
                bar = QFrame(objectName="divider")
                bar.setFixedWidth(1)
                row.addWidget(bar)
            column = QVBoxLayout()
            column.setSpacing(3)
            column.addWidget(label(text, "muted"))
            column.addWidget(widget, alignment=Qt.AlignmentFlag.AlignLeft)
            row.addLayout(column, 1)
        root.addLayout(row)
        return frame

    def make_history(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(16, 16, 16, 16)
        frame, items = card()
        actions = QHBoxLayout()
        actions.addWidget(label("历史检测记录", "heading"))
        actions.addStretch()
        self.filter = QComboBox()
        self.filter.addItem("全部结果", "")
        self.filter.addItem("仅合格 OK", "OK")
        self.filter.addItem("仅异常 NG", "NG")
        self.filter.currentIndexChanged.connect(self.refresh_history)
        actions.addWidget(self.filter)
        self.history_open = button("查看结果")
        self.history_open.clicked.connect(self.open_history_record)
        actions.addWidget(self.history_open)
        self.export_button = button("导出报告", "primary")
        self.export_button.clicked.connect(self.choose_report)
        actions.addWidget(self.export_button)
        items.addLayout(actions)
        self.history_count = label("共 0 条", "muted")
        items.addWidget(self.history_count)

        self.history_table = QTableWidget(0, 8)
        self.history_table.setHorizontalHeaderLabels(["检测时间", "来源", "图像", "判定", "异常分数", "阈值", "推理耗时", "模型版本"])
        self.history_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.history_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.history_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.history_table.setAlternatingRowColors(True)
        self.history_table.setShowGrid(False)
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.verticalHeader().setDefaultSectionSize(35)
        header = self.history_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(7, QHeaderView.ResizeMode.Interactive)
        header.resizeSection(7, 180)
        self.history_table.itemSelectionChanged.connect(self.update_history_open)
        self.history_table.cellDoubleClicked.connect(lambda *_: self.open_history_record())
        items.addWidget(self.history_table, 1)
        self.history_message = label("", "status")
        self.history_message.setWordWrap(True)
        self.history_message.hide()
        items.addWidget(self.history_message)
        layout.addWidget(frame, 1)
        return page

    def status(self, message, status_tone=""):
        self.message.setText(message)
        tone(self.message, status_tone)

    def show_workbench(self):
        self.pages.setCurrentIndex(0)
        self.work_nav.setChecked(True)
        self.history_nav.setChecked(False)

    def show_history(self):
        self.pages.setCurrentIndex(1)
        self.work_nav.setChecked(False)
        self.history_nav.setChecked(True)
        self.refresh_history()

    def list_models(self, selected=None):
        items = [folder for folder in self.model_root.iterdir()
                 if folder.is_dir() and not folder.name.startswith(".")
                 and ((folder / MANIFEST).is_file() or (folder / PROJECT_LINK).is_file())]
        entries = []
        for folder in items:
            try:
                name = ModelProfile.read(folder).label
            except (OSError, KeyError, TypeError, ValueError):
                name = f"{folder.name} · 配置错误"
            entries.append((folder.name != BUILTIN, name, folder.name))
        self.model_select.clear()
        for _, name, folder_name in sorted(entries, key=lambda entry: (entry[0], entry[1].casefold(), entry[2])):
            self.model_select.addItem(name, folder_name)
            self.model_select.setItemData(self.model_select.count() - 1, name, Qt.ItemDataRole.ToolTipRole)
        index = self.model_select.findData(selected)
        if index >= 0:
            self.model_select.setCurrentIndex(index)

    def reload_model(self):
        if self.job is not None or self.continuous or self.closing:
            return
        self.list_models(self.model_select.currentData())
        if self.model_select.count():
            self.activate_model(self.model_select.currentData())
        else:
            if self.session:
                self.session.close()
                self.session, self.model_info = None, None
            self.model_select.setToolTip("")
            self.status("请导入 ONNX，或将模型配置放入模型目录后重载。", "bad")
            self.sync()

    def open_model_directory(self):
        folder = self.session.profile.project if self.session else self.model_root
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def link_project(self):
        filename, _ = QFileDialog.getOpenFileName(self, "选择 Python 项目的配置.json", str(self.home), "工作台配置 (配置.json)")
        if not filename:
            return
        project = Path(filename).resolve().parent
        if project.parent == self.model_root:
            self.activate_model(project.name)
            return
        identifier = hashlib.sha256(str(project).casefold().encode("utf-8")).hexdigest()[:16]
        self.activate_model("python-" + identifier, project=project)

    def import_onnx(self):
        filename, _ = QFileDialog.getOpenFileName(self, "选择模型文件", str(self.home), "ONNX 模型 (*.onnx)")
        if not filename:
            return
        path = Path(filename)
        dialog = ImportOnnxDialog(path, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.activate_model(f"onnx-{uuid4().hex[:12]}", (path, dialog.settings()))

    def activate_model(self, folder_name, imported=None, *, project=None, artifact=None, restore=True):
        if not folder_name:
            return
        target = self.model_root / folder_name
        if restore and target.is_dir():
            try:
                profile = ModelProfile.read(target)
            except (OSError, KeyError, TypeError, ValueError):
                pass  # The loading job will report the configuration error.
            else:
                artifact = self.model_settings.value(self.artifact_key(profile), "", type=str)

        def work(stop, _progress, _record):
            candidate = None
            created = False
            try:
                if imported:
                    source, config = imported
                    target.mkdir()
                    created = True
                    shutil.copyfile(source, target / "model.onnx")
                    (target / MANIFEST).write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
                elif project and not target.exists():
                    target.mkdir()
                    created = True
                    (target / PROJECT_LINK).write_text(json.dumps({"project": str(project)}, ensure_ascii=False), encoding="utf-8")
                profile = ModelProfile.read(target)
                if project and profile.kind != "python":
                    raise ValueError("连接项目需要 kind 为 python 的配置。ONNX 文件可用「导入 ONNX」。")
                candidate = ModelSession(profile, self.data, artifact=artifact)
                warning = ""
                try:
                    info = candidate.load(stop)
                except RuntimeError as error:
                    if not restore or not artifact:
                        raise
                    candidate.close()
                    warning = f"上次的训练结果加载失败（{error}），已切回默认选项。"
                    candidate = ModelSession(profile, self.data)
                    info = candidate.load(stop)
                if stop.is_set():
                    raise InterruptedError
                return {"cancelled": False, "session": candidate, "info": info, "warning": warning}
            except BaseException:
                if candidate:
                    candidate.close()
                if created:
                    (target / MANIFEST).unlink(missing_ok=True)
                    (target / "model.onnx").unlink(missing_ok=True)
                    (target / PROJECT_LINK).unlink(missing_ok=True)
                    target.rmdir()
                raise

        self.start_job("model", "正在验证并导入 ONNX。" if imported else "正在加载检测模型。", work)

    def use_model(self, session, info):
        if self.session:
            self.session.close()
        self.session, self.model_info = session, info
        profile = session.profile
        self.list_models(profile.folder.name)
        self.model_select.setToolTip(profile.label)
        self.model_settings.setValue("selected", profile.folder.name)
        self.refresh_results()
        self.refresh_samples()
        self.restore_threshold()
        self.reset_batch()
        self.clear_result()
        if info.ready:
            self.status(f"已加载 {profile.label}，可以拍照或导入图片检测。", "good")
        elif info.notice:
            self.status(info.notice, "bad")
        elif info.can_train:
            self.status(f"已选择 {profile.label}。选择训练数据集后点击「开始训练」，或载入已有成果。")
        else:
            self.status(f"{profile.label} 等待权重。请载入已有成果，或在项目中配置默认权重后重载。")

    @staticmethod
    def artifact_key(profile):
        return f"artifacts/{profile.folder.name}/{profile.version}"

    def refresh_results(self):
        session = self.session
        key = self.artifact_key(session.profile)
        active = str(session.artifact) if session.artifact else ""
        self.result_select.clear()
        self.result_select.addItem("默认权重 / 待训练" if session.profile.api == 2 else "默认权重 / 旧版成果", "")
        for title, path in session.saved_runs():
            self.result_select.addItem(title, str(path))
        externals = self.model_settings.value(key + "_external", [], type=list)
        if active and self.result_select.findData(active) < 0 and active not in externals:
            externals.append(active)
            self.model_settings.setValue(key + "_external", externals)
        for path in externals:
            self.result_select.addItem(f"外部 · {Path(path).name}", path)
        self.result_select.setCurrentIndex(max(0, self.result_select.findData(active)))
        for index in range(self.result_select.count()):
            self.result_select.setItemData(index, self.result_select.itemData(index) or str(session.profile.project),
                                          Qt.ItemDataRole.ToolTipRole)
        self.result_select.setToolTip(active or "使用算法的默认权重或旧版缓存。")
        self.model_settings.setValue(key, active)
        title = session.profile.label
        if active:
            title += f" · {self.result_select.currentText()}"
        self.active_model_label.setText(title)
        self.active_model_label.setToolTip(active or str(session.profile.project))

    def select_result(self, index):
        if self.session:
            self.activate_model(self.session.profile.folder.name, artifact=self.result_select.itemData(index), restore=False)

    def choose_result(self):
        profile = self.session.profile
        if profile.api == 2:
            path = QFileDialog.getExistingDirectory(self, "选择算法能读取的训练成果目录", str(profile.project))
        else:
            path, _ = QFileDialog.getOpenFileName(self, "选择训练成果文件", str(profile.project))
        if path:
            self.activate_model(profile.folder.name, artifact=path, restore=False)

    def open_result_directory(self):
        session = self.session
        path = session.artifact
        if path is None:
            profile = session.profile
            cache = self.data / "模型缓存" / profile.folder.name / profile.version
            path = cache if profile.api == 1 and cache.is_dir() else profile.project
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path if path.is_dir() else path.parent)))

    def restore_model_selection(self):
        if self.session:
            index = self.model_select.findData(self.session.profile.folder.name)
            if index >= 0:
                self.model_select.setCurrentIndex(index)
            self.refresh_results()

    def threshold_key(self):
        profile = self.session.profile
        key = f"thresholds/{profile.folder.name}/{profile.version}"
        if self.session.artifact is not None:
            key += "/" + hashlib.sha256(str(self.session.artifact).casefold().encode("utf-8")).hexdigest()[:16]
        return key

    def restore_threshold(self):
        profile = self.session.profile
        self.threshold.setMinimum(0.000001 if profile.folder.name == BUILTIN else -THRESHOLD_LIMIT)
        try:
            threshold = self.model_settings.value(self.threshold_key(), profile.threshold, type=float)
        except (TypeError, ValueError):
            threshold = profile.threshold
        self.threshold.setValue(threshold if math.isfinite(threshold) else profile.threshold)

    def save_threshold(self):
        if self.session:
            self.model_settings.setValue(self.threshold_key(), self.threshold.value())

    def product_name(self):
        return folder_name(self.product.currentText())

    def training_dataset(self):
        folder = self.training_source.currentData()
        return Path(folder) if folder else self.datasets / self.product_name()

    def training_source_changed(self):
        self.model_settings.setValue("training/source", self.training_source.currentData() or "")
        self.refresh_samples()

    def refresh_samples(self):
        try:
            dataset = self.training_dataset()
        except ValueError as error:
            self.sample_label.setText(str(error))
            return
        hint = ""
        if self.session:
            profile = self.session.profile
            hint = profile.settings.get("data_hint", "") if profile.api == 2 else "使用同类良品图像"
        self.sample_label.setText(f"{dataset.name} · {hint}" if hint else dataset.name)
        self.sample_label.setToolTip(str(dataset))

    def sync(self):
        idle = self.job is None and not self.continuous and not self.closing
        ready = self.camera_ready and not self.closing
        info = self.model_info
        active = bool(info and info.ready and idle)
        trainable = bool(info and info.can_train)
        self.connect_button.setEnabled(self.camera is None and not self.closing)
        self.disconnect_button.setEnabled(self.camera is not None and not self.closing)
        self.device.setEnabled(self.camera is None and not self.closing)
        self.refresh_devices_button.setEnabled(self.camera is None and not self.closing)
        self.settings_button.setEnabled(ready and idle)
        self.sample_button.setEnabled(ready and idle)
        self.save_input_button.setEnabled(ready and idle)
        for widget in (self.product, self.split, self.category, self.training_source):
            widget.setEnabled(idle)
        self.sample_directory.setEnabled(idle)
        self.train_button.setEnabled(idle and trainable)
        self.model_select.setEnabled(idle and self.model_select.count() > 0)
        self.import_model_button.setEnabled(idle)
        self.reload_model_button.setEnabled(idle)
        self.link_button.setEnabled(idle)
        python_model = bool(self.session and self.session.profile.kind == "python")
        self.result_select.setEnabled(idle and python_model)
        self.external_result.setEnabled(idle and python_model)
        self.open_result.setEnabled(idle and self.session is not None)
        self.capture_button.setEnabled(active and ready)
        self.start_button.setEnabled(active and ready)
        self.stop_button.setEnabled(self.continuous or self.job is not None)
        self.image_button.setEnabled(active)
        self.folder_button.setEnabled(active)
        self.demo_button.setEnabled(idle and (self.model_root / BUILTIN / MANIFEST).is_file())
        self.preview_button.setEnabled(ready and self.preview_held and idle)
        model_decides = bool(self.session and self.session.profile.model_decides)
        self.threshold.setVisible(not model_decides)
        self.threshold_caption.setText("由算法判定" if model_decides else "判定阈值")
        self.threshold.setEnabled(active and not model_decides)
        reviewing = self.preview_held and self.review_index >= 0
        self.review_bar.setVisible(reviewing)
        self.previous_image.setEnabled(reviewing and idle and self.review_index > 0)
        self.next_image.setEnabled(reviewing and idle and self.review_index + 1 < len(self.review_ids))
        if self.job is not None and self.job_kind == "model":
            badge, badge_tone = "加载中", "busy"
        elif info and info.ready:
            badge, badge_tone = "已就绪", "good"
        elif trainable:
            badge, badge_tone = "待训练", ""
        else:
            badge, badge_tone = "未就绪", ""
        self.model_mark.setText(badge)
        self.model_mark.setToolTip(f"{info.count} 张有效良品" if info and info.count is not None else "")
        tone(self.model_mark, badge_tone)

    def open_camera(self):
        if self.camera is not None:
            return
        chosen = self.device.currentData()
        if isinstance(chosen, VideoDevice):
            self.camera = CameraThread(chosen.index, self, device_link=chosen.link)
        else:
            self.camera = CameraThread(chosen, self)
        self.camera.connected.connect(self.camera_connected)
        self.camera.problem.connect(self.camera_problem)
        self.camera.finished.connect(self.camera_finished)
        self.camera.parameters_applied.connect(self.camera_parameters_applied)
        self.camera_mark.setText("连接中")
        tone(self.camera_mark, "busy")
        self.camera_description.setText("尝试从摄像头读取画面")
        self.camera.start()
        self.status("正在开启摄像头。")
        self.sync()

    def camera_connected(self, backend, width, height, readings):
        if self.closing or self.camera is None or self.camera.stopping:
            return
        self.camera_ready = True
        self.camera_readings = readings
        self.camera_mark.setText("已连接")
        tone(self.camera_mark, "good")
        fps = readings.get("fps", 0)
        chosen = self.device.currentData()
        title = f"{chosen.label} · " if isinstance(chosen, VideoDevice) else ""
        details = f"{title}{width} × {height}"
        if fps > 0:
            details += f" · {fps:g} fps"
        self.camera_description.setText(details)
        self.camera_description.setToolTip(backend)
        self.resume_preview()
        self.sync()

    def camera_problem(self, message):
        self.camera_ready = False
        if self.continuous:
            self.stop_detection()
        self.camera_description.setText("画面不可用")
        self.status(message, "bad")
        self.sync()

    def close_camera(self):
        if self.camera is None:
            return
        if self.continuous:
            self.stop_detection()
        self.camera_ready = False
        self.camera.stop()
        self.camera_mark.setText("关闭中")
        tone(self.camera_mark, "busy")
        self.camera_description.setText("等待释放摄像头")
        self.status("正在关闭摄像头。")
        self.sync()

    def camera_finished(self):
        self.camera_ready = False
        camera, self.camera = self.camera, None
        if camera is not None:
            camera.deleteLater()
        self.camera_mark.setText("未连接")
        tone(self.camera_mark, "")
        if self.camera_description.text() != "画面不可用":
            self.camera_description.setText("等待连接")
        if not self.preview_held:
            self.original.canvas.display(None)
            self.source.setText("等待检测")
            tone(self.source, "")
        if self.message.text() == "正在关闭摄像头。":
            self.status("摄像头已关闭。")
        self.sync()
        self.maybe_close()

    def edit_camera_settings(self):
        dialog = CameraSettings(self.camera_readings, self)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.values and self.camera_ready:
            self.camera.apply(dialog.values)
            self.status("正在写入相机参数。")

    def camera_parameters_applied(self, results):
        messages = []
        for name, (accepted, matches, actual) in results.items():
            title = PARAMETERS[name][0]
            self.camera_readings[name] = actual
            if not accepted:
                messages.append(f"{title}不可通过当前驱动写入")
            elif not matches:
                messages.append(f"{title}实际读取 {actual:g}")
            else:
                messages.append(f"{title}已设为 {actual:g}")
        self.status("，".join(messages) + "。", "bad" if not all(r[0] and r[1] for r in results.values()) else "good")

    def preview_tick(self):
        if not self.camera_ready or self.preview_held or self.pages.currentIndex() != 0:
            return
        snapshot = self.camera.latest(after=self.preview_sequence)
        if snapshot is not None:
            self.preview_sequence, frame = snapshot
            self.original.canvas.display(to_image(frame))

    def resume_preview(self):
        if not self.camera_ready:
            return
        self.clear_result()
        self.status("相机已连接，可以拍入数据集、保存预测图或检测。")
        self.preview_tick()
        self.sync()

    def clear_result(self):
        self.preview_held = False
        self.preview_sequence = None
        self.original.canvas.display(None)
        self.localization.canvas.hint = "检测后显示异常热图"
        self.localization.canvas.display(None)
        for value in (self.verdict, self.score, self.applied_threshold, self.elapsed):
            value.setText("—")
        tone(self.verdict, "")
        self.result_model.clear()
        self.result_model.setToolTip("")
        self.source.setText("相机预览" if self.camera_ready else "等待检测")
        self.source.setToolTip("")
        tone(self.source, "good" if self.camera_ready else "")

    def save_sample(self):
        self.save_camera_photo(for_dataset=True)

    def save_prediction_photo(self):
        self.save_camera_photo(for_dataset=False)

    def save_camera_photo(self, *, for_dataset):
        snapshot = self.read_camera_frame()
        if snapshot is None:
            self.status("尚未取得摄像头画面。", "bad")
            return None
        _, frame = snapshot
        try:
            product = self.product_name()
            if for_dataset:
                directory = self.datasets / product / self.split.currentData() / folder_name(self.category.currentText())
            else:
                directory = self.data / "预测原图" / product
            path = save_photo(directory, frame)
        except (OSError, ValueError, cv2.error) as error:
            self.status(f"照片保存失败。{error}", "bad")
            return None
        self.model_settings.setValue("capture/product", product)
        if self.product.findText(product) < 0:
            self.product.addItem(product)
        self.status(f"已保存原图到 {path.relative_to(self.data)}", "good")
        return path, frame

    def choose_samples(self):
        path = QFileDialog.getExistingDirectory(self, "选择训练数据集的根目录", str(self.data))
        if path:
            path = str(Path(path))
            index = self.training_source.findData(path)
            if index < 0:
                self.training_source.addItem(Path(path).name, path)
                index = self.training_source.count() - 1
            self.training_source.setCurrentIndex(index)
            self.status(f"训练数据集已选定：{path}")

    def train(self):
        session = self.session
        if not self.model_info or not self.model_info.can_train:
            return
        try:
            dataset = self.training_dataset()
        except ValueError as error:
            self.status(str(error), "bad")
            return
        if not dataset.is_dir():
            self.status("请先拍入数据集，或选择已有训练数据集。", "bad")
            return

        def work(stop, progress, _):
            return {"cancelled": False, "info": session.train(dataset, stop, progress)}

        self.start_job("train", f"正在训练 {session.profile.name}，数据集为 {dataset.name}。", work)

    def read_camera_frame(self, after=None):
        return self.camera.latest(after) if self.camera_ready else None

    def capture_once(self):
        saved = self.save_camera_photo(for_dataset=False)
        if saved is None:
            return
        path, frame = saved
        self.detect_images("camera", "相机抓拍", [(str(path.relative_to(self.data)), frame)])

    def start_continuous(self):
        if not self.camera_ready or not self.model_info or not self.model_info.ready or self.job is not None:
            return
        self.continuous = True
        self.continuous_sequence = None
        self.continuous_run = uuid4().hex[:12]
        self.reset_batch()
        self.sync()
        self.continuous_timer.start()
        self.continuous_tick()

    def continuous_tick(self):
        if not self.continuous or self.job is not None:
            return
        snapshot = self.read_camera_frame(self.continuous_sequence)
        if snapshot is None:
            return
        self.continuous_sequence, frame = snapshot
        stamp = datetime.now().strftime("%H:%M:%S")
        self.detect_images("continuous", "连续检测", [(f"抓拍 {stamp}", frame)], self.continuous_run)

    def stop_detection(self):
        if self.continuous:
            self.continuous = False
            self.continuous_timer.stop()
        if self.job is not None:
            self.job.stop.set()
            self.status("正在停止，已完成的结果已保存在历史记录。")
        else:
            self.status("检测已停止。")
        self.sync()

    def choose_images(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "选择要检测的图片", str(self.home.parent), IMAGE_FILTER)
        if paths:
            files = [(Path(path).name, Path(path)) for path in paths]
            self.detect_images("offline", "导入图片", files)

    def choose_folder(self):
        requested = QFileDialog.getExistingDirectory(self, "选择检测图片目录", str(self.home.parent))
        if not requested:
            return
        folder = Path(requested)
        try:
            files = [(str(path.relative_to(folder)), path) for path in image_files(folder, recursive=True)]
        except OSError as error:
            self.status(f"无法读取检测目录。{error}", "bad")
            return
        if not files:
            self.status("目录中没有支持的图像文件。", "bad")
            return
        self.detect_images("offline", "文件夹检测", files)

    def detect_images(self, kind, source, files, run_id=None):
        session = self.session
        if not self.model_info or not self.model_info.ready:
            self.status("请先加载可用于检测的模型。", "bad")
            return
        threshold = self.threshold.value()
        batch = run_id or uuid4().hex[:12]
        if kind != "continuous":
            self.reset_batch()

        def work(stop, progress, record):
            return self.process_files(source, files, session, threshold, batch, stop, progress, record)

        self.start_job(kind, f"{source}进行中。", work, review_run=batch if kind == "offline" else None)

    def start_demo(self):
        self.show_workbench()
        self.reset_batch()
        batch = uuid4().hex[:12]

        def work(stop, progress, record):
            good, targets = examples()
            expected = len(good) + len(targets)
            profile = ModelProfile.read(self.model_root / BUILTIN)
            session = ModelSession(profile, self.data, demo=True)
            try:
                with TemporaryDirectory(prefix=".示例-", dir=self.data, ignore_cleanup_errors=True) as temporary:
                    for index, image in enumerate(good):
                        file = Path(temporary) / f"demo-{index:02d}.png"
                        ok, encoded = cv2.imencode(".png", image)
                        if not ok:
                            raise ValueError("无法准备示例图像。")
                        file.write_bytes(encoded.tobytes())
                    session.train(Path(temporary), stop, lambda done, _: progress(done, expected))
                    return self.process_files(
                        "示例", targets, session, 1.0, batch, stop,
                        lambda done, _: progress(len(good) + done, expected), record,
                    )
            finally:
                session.close()

        self.start_job("demo", "正在运行内置良品、表面划痕和局部污渍示例。", work)

    def process_files(self, source, items, session, threshold, batch_id, stop, progress, record):
        saved = 0
        errors = []
        model = session.result_label
        for index, (name, entry) in enumerate(items, 1):
            if stop.is_set():
                break
            try:
                image = read_image(entry) if isinstance(entry, Path) else entry
            except (OSError, ValueError, cv2.error):
                errors.append(name)
            else:
                result = session.predict(image, threshold, stop)
                if stop.is_set():
                    break
                record_id, timestamp = self.history.add(source, name, image, result, batch_id, model)
                saved += 1
                record(Observation(
                    record_id, timestamp, source, name, result.score, result.threshold,
                    result.verdict, result.elapsed_ms, image, result.heatmap, model,
                ))
            progress(index, len(items))
        return {"saved": saved, "errors": errors, "cancelled": stop.is_set()}

    def start_job(self, kind, description, work, *, review_run=None):
        if self.job is not None or self.closing:
            return
        self.job_kind = kind
        task = Job(work, review_run)
        task.signals.progress.connect(self.show_progress)
        task.signals.record.connect(self.show_observation)
        task.signals.complete.connect(self.job_finished)
        task.signals.failed.connect(self.job_failed)
        self.job = task
        self.progress.setRange(0, 0)
        if kind != "continuous":
            self.progress.show()
        self.status(description)
        self.sync()
        self.pool.start(task)

    def show_progress(self, index, total):
        self.progress.setRange(0, total)
        self.progress.setValue(index)

    def reset_batch(self):
        self.run_total = 0
        self.run_anomaly = 0
        self.run_summary.setText("本批次 0 张")
        self.review_ids = []
        self.review_index = -1

    def show_observation(self, observation):
        self.run_total += 1
        self.run_anomaly += observation.verdict == "NG"
        self.run_summary.setText(f"本批次 {self.run_total} 张 · NG {self.run_anomaly}")
        self.show_result(
            observation.source, observation.name, observation.verdict, observation.score,
            observation.threshold, observation.elapsed_ms, to_image(observation.image),
            to_image(observation.heatmap) if observation.heatmap is not None else None,
            observation.model,
        )

    def show_result(self, source, name, verdict, score, threshold, elapsed_ms, image, heatmap, model):
        self.preview_held = True
        self.original.canvas.display(image)
        self.localization.canvas.hint = "这次检测没有定位图"
        self.localization.canvas.display(heatmap)
        self.source.setText(source)
        self.source.setToolTip(name)
        self.result_model.setText(model)
        self.result_model.setToolTip(model)
        tone(self.source, "busy" if source == "示例" else "")
        self.verdict.setText(f"{verdict}  {'合格' if verdict == 'OK' else '异常'}")
        tone(self.verdict, "good" if verdict == "OK" else "bad")
        self.score.setText(metric_text(score))
        self.applied_threshold.setText(metric_text(threshold))
        self.elapsed.setText(f"{elapsed_ms:.0f} ms")

    def job_finished(self, outcome):
        kind = self.job_kind
        self.finish_job()
        if outcome["cancelled"]:
            if kind == "model":
                self.restore_model_selection()
            self.status("操作已停止。")
        elif kind == "model":
            self.use_model(outcome["session"], outcome["info"])
            if outcome["warning"]:
                self.status(outcome["warning"], "bad")
        elif kind == "train":
            self.model_info = outcome["info"]
            self.refresh_results()
            self.restore_threshold()
            self.reset_batch()
            self.clear_result()
            self.status(f"训练完成，已选用新成果。保存位置：{self.session.artifact}", "good")
        elif kind == "continuous" and self.continuous:
            self.status("连续检测进行中。停止后可查看本批次记录。")
        elif outcome["errors"]:
            skipped = outcome["errors"]
            self.status(f"已保存 {outcome['saved']} 条，跳过 {len(skipped)} 张无法读取的图片。首张为 {skipped[0]}。", "bad")
        else:
            self.status(f"检测完成，已保存 {outcome['saved']} 条记录。", "good")
        if self.pages.currentIndex() == 1:
            self.refresh_history()
        self.sync()
        self.maybe_close()

    def job_failed(self, text):
        if self.job_kind == "model":
            self.restore_model_selection()
        self.continuous = False
        self.continuous_timer.stop()
        self.finish_job()
        self.status(f"操作失败。{text}", "bad")
        self.sync()
        self.maybe_close()

    def finish_job(self):
        review_run = self.job.review_run
        self.job = None
        self.progress.hide()
        if review_run and not self.closing:
            try:
                self.load_review(review_run)
            except sqlite3.Error:
                logging.exception("Could not load the inspection batch")
            else:
                self.browse_batch(0)

    def load_review(self, run_id):
        records = self.history.batch(run_id) if run_id else []
        self.review_ids = [row["id"] for row in records]
        self.review_index = -1
        if records:
            anomalies = sum(row["verdict"] == "NG" for row in records)
            self.run_summary.setText(f"本批次 {len(records)} 张 · NG {anomalies}")

    def browse_batch(self, index):
        if not 0 <= index < len(self.review_ids) or self.job is not None or self.continuous:
            return
        try:
            row = self.history.detail(self.review_ids[index])
        except sqlite3.Error as error:
            self.status(f"无法打开定位图。{error}", "bad")
            return
        if row is None:
            self.status("这张图的检测记录已不可用。", "bad")
            return
        self.review_index = index
        self.show_saved_result(row, row["source"])
        self.sync()

    def show_saved_result(self, row, source):
        original = decode_image(row["image"])
        heatmap = decode_image(row["heatmap"])
        self.show_result(
            source, row["filename"], row["verdict"], row["score"], row["threshold"],
            row["elapsed_ms"], to_image(original) if original is not None else None,
            to_image(heatmap) if heatmap is not None else None,
            row["model"],
        )
        if self.review_index >= 0:
            self.review_name.setText(row["filename"])
            self.review_name.setToolTip(row["filename"])
            self.review_position.setText(f"{self.review_index + 1} / {len(self.review_ids)}")

    def refresh_history(self):
        try:
            rows, total = self.history.listing(self.filter.currentData(), HISTORY_LIMIT)
        except sqlite3.Error as error:
            self.history_notice(f"无法读取记录。{error}", "bad")
            return
        self.history_table.setRowCount(len(rows))
        for index, row in enumerate(rows):
            values = [
                row["detected_at"][:19].replace("T", " "), row["source"], row["filename"],
                row["verdict"], metric_text(row["score"]), metric_text(row["threshold"]),
                f'{row["elapsed_ms"]:.0f} ms', row["model"] or "—",
            ]
            for column, value in enumerate(values):
                cell = QTableWidgetItem(value)
                cell.setToolTip(value)
                if column == 0:
                    cell.setData(Qt.ItemDataRole.UserRole, row["id"])
                if column == 3:
                    cell.setForeground(QColor("#9e3641" if value == "NG" else "#086456"))
                self.history_table.setItem(index, column, cell)
        subtitle = f"共 {total} 条" if total <= HISTORY_LIMIT else f"显示最近 {HISTORY_LIMIT} 条，共 {total} 条"
        self.history_count.setText(subtitle)
        self.export_button.setEnabled(total > 0)
        self.update_history_open()

    def update_history_open(self):
        self.history_open.setEnabled(self.history_table.currentRow() >= 0 and bool(self.history_table.selectedItems()))

    def history_notice(self, message, status_tone=""):
        self.history_message.setText(message)
        self.history_message.show()
        tone(self.history_message, status_tone)

    def open_history_record(self):
        selection = self.history_table.item(self.history_table.currentRow(), 0)
        if selection is None:
            return
        try:
            row = self.history.detail(selection.data(Qt.ItemDataRole.UserRole))
            review = row and row["source"] in BATCH_SOURCES and self.job is None and not self.continuous
            self.load_review(row["run_id"] if review else None)
        except sqlite3.Error as error:
            self.history_notice(f"无法打开记录。{error}", "bad")
            return
        if row is None:
            self.history_notice("这条记录已不可用。", "bad")
            return
        self.show_workbench()
        if row["id"] in self.review_ids:
            self.review_index = self.review_ids.index(row["id"])
        self.show_saved_result(row, "历史记录")
        details = f' · {row["model"]}' if row["model"] else ""
        if self.review_index >= 0:
            self.status(f"历史批次{details}")
        else:
            self.status(f'{row["detected_at"][:19].replace("T", " ")} · {row["filename"]}{details}')
        self.sync()

    def choose_report(self):
        name = f"检测报告_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
        location, _ = QFileDialog.getSaveFileName(self, "导出 CSV 报告", str(self.home.parent / name), "CSV 文件 (*.csv)")
        if not location:
            return
        try:
            path = Path(location)
            if path.suffix.lower() != ".csv":
                path = path.with_suffix(".csv")
            count = self.history.export(path, self.filter.currentData())
        except (OSError, sqlite3.Error) as error:
            self.history_notice(f"报告导出失败。{error}", "bad")
        else:
            self.history_notice(f"已导出 {count} 条记录。{path}", "good")

    def maybe_close(self):
        if self.closing and self.camera is None and self.job is None:
            QTimer.singleShot(0, self.close)

    def closeEvent(self, event):
        if not self.closing:
            self.closing = True
            self.preview_timer.stop()
            self.continuous_timer.stop()
            self.continuous = False
            if self.job is not None:
                self.job.stop.set()
            if self.camera is not None:
                self.camera.stop()
        if self.camera is not None or self.job is not None:
            self.status("等待摄像头和检测任务关闭。")
            self.sync()
            event.ignore()
            return
        if self.session:
            self.session.close()
        self.model_settings.sync()
        super().closeEvent(event)
