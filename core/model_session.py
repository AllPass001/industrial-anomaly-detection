"""Send workbench requests to the selected model process."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread

import numpy as np

from image_io import Result


@dataclass(frozen=True)
class ModelInfo:
    ready: bool
    can_train: bool
    count: int | None
    notice: str


class ModelSession:
    def __init__(self, profile, data: Path, *, demo=False):
        self.profile = profile
        self.data = data
        self.demo = demo
        self.process = None
        self.scratch = None
        self.messages = None

    def _start(self):
        self.close()
        self.scratch = TemporaryDirectory(prefix=".模型-", dir=self.data, ignore_cleanup_errors=True)
        python = self.profile.python or sys.executable
        archive = Path(__file__).resolve().parent
        entry = archive if archive.is_file() else archive / "__main__.py"
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONPYCACHEPREFIX"] = str(Path(self.scratch.name) / "pycache")
        log = self.data / "模型日志.txt"
        try:
            with log.open("ab") as errors:
                self.process = subprocess.Popen(
                    [python, "-B", "-u", str(entry), "--model-worker", str(self.profile.folder),
                     str(self.data), self.scratch.name, "demo" if self.demo else "normal"],
                    cwd=self.profile.folder, env=env,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
                    text=True, encoding="utf-8", errors="replace", bufsize=1,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
        except OSError as error:
            self.close()
            raise RuntimeError(f"无法启动该模型的 Python 环境。{error.strerror or error}") from error
        self.messages = Queue()

        def read_responses(stream, messages):
            with stream:
                for line in stream:
                    messages.put(line)
            messages.put(None)

        Thread(target=read_responses, args=(self.process.stdout, self.messages), daemon=True).start()

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait()
            try:
                self.process.stdin.close()
            except OSError:
                pass
            self.process = None
        if self.scratch is not None:
            self.scratch.cleanup()
            self.scratch = None

    def _ensure_started(self, stop):
        if stop.is_set():
            raise InterruptedError
        if self.process is None or self.process.poll() is not None:
            self._start()
        return Path(self.scratch.name)

    def _request(self, command, stop, progress=None):
        try:
            self.process.stdin.write(json.dumps(command) + "\n")
            self.process.stdin.flush()
        except OSError as error:
            self.close()
            raise RuntimeError("模型进程已退出，详情见数据目录的模型日志。") from error
        while True:
            try:
                line = self.messages.get(timeout=0.10)
            except Empty:
                if stop.is_set():
                    self.close()
                    raise InterruptedError
                continue
            if line is None:
                self.close()
                raise RuntimeError("模型进程已退出，详情见数据目录的模型日志。")
            try:
                response = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" in response:
                raise RuntimeError(response["error"])
            if "result" in response:
                return response["result"]
            if "progress" in response:
                if stop.is_set():
                    self.close()
                    raise InterruptedError
                if progress:
                    progress(*response["progress"])

    def load(self, stop):
        self._ensure_started(stop)
        return ModelInfo(**self._request({"action": "info"}, stop))

    def train(self, files, stop, progress):
        scratch = self._ensure_started(stop)
        sources = scratch / "training.json"
        try:
            sources.write_text(json.dumps([str(path) for path in files]), encoding="utf-8")
            return ModelInfo(**self._request({"action": "train"}, stop, progress))
        finally:
            sources.unlink(missing_ok=True)

    def predict(self, image, threshold, stop):
        scratch = self._ensure_started(stop)
        source, overlay = scratch / "input.npy", scratch / "heatmap.npy"
        try:
            np.save(source, image, allow_pickle=False)
            output = self._request({"action": "predict", "threshold": threshold}, stop)
            heatmap = np.load(overlay, allow_pickle=False) if output["heatmap"] else None
        finally:
            source.unlink(missing_ok=True)
            overlay.unlink(missing_ok=True)
        score = output["score"]
        return Result(heatmap, score, threshold, "NG" if score >= threshold else "OK", output["elapsed_ms"])
