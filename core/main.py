"""Run the inspection workbench from the desktop launcher."""

import logging
import os
from pathlib import Path
import pkgutil
import sys

import runtime_env

import cv2
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication

from window import Workbench


def create_app(data: Path, home: Path | None = None):
    data.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(4)
    application = QApplication(sys.argv[:1])
    application.setApplicationName("工业异常检测与定位")
    application.setStyle("Fusion")
    application.setFont(QFont("Microsoft YaHei UI", 10))
    application.setStyleSheet(pkgutil.get_data("main", "theme.qss").decode("utf-8"))
    return application, Workbench(home or data.parent, data)


def main():
    home = Path(os.environ.get("INSPECTION_APP_DIR", Path.cwd())).resolve()
    data = home / "数据"
    data.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=data / "运行日志.txt", level=logging.WARNING, encoding="utf-8",
        format="%(asctime)s %(levelname)s %(message)s",
    )

    def on_error(kind, error, traceback):
        logging.error("Uncaught error", exc_info=(kind, error, traceback))
        sys.__excepthook__(kind, error, traceback)

    sys.excepthook = on_error
    application, window = create_app(data, home)
    window.show()
    return application.exec()


if __name__ == "__main__":
    sys.exit(main())
