"""Send workbench requests to the selected model process."""

from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import shutil
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from uuid import uuid4

import numpy as np

from image_io import Result


@dataclass(frozen=True)
class ModelInfo:
    ready: bool
    can_train: bool
    count: int | None
    notice: str


class ModelSession:
    def __init__(self, profile, data: Path, *, demo=False, artifact=None):
        self.profile = profile
        self.data = data
        self.demo = demo
        self.artifact = Path(artifact) if artifact else None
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
                args = [python, "-B", "-u", str(entry), "--model-worker", str(self.profile.folder),
                        str(self.data), self.scratch.name, "demo" if self.demo else "normal"]
                if self.artifact is not None:
                    args.append(str(self.artifact))
                self.process = subprocess.Popen(
                    args, cwd=self.profile.project, env=env,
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

    @property
    def runs(self):
        return self.data / "训练结果" / self.profile.folder.name / self.profile.version

    def output_path(self, run):
        files = run / "文件"
        return files if self.profile.api == 2 else files / self.profile.checkpoint

    def saved_runs(self):
        if not self.runs.is_dir():
            return
        for marker in sorted(self.runs.glob("*/训练.json"), reverse=True):
            try:
                metadata = json.loads(marker.read_text(encoding="utf-8"))
                title = f"{metadata['time']} · {Path(metadata['dataset']).name}"
            except (OSError, ValueError, KeyError, TypeError):
                continue
            yield title, self.output_path(marker.parent)

    @property
    def result_label(self):
        if self.artifact is None or self.demo:
            return self.profile.label
        if self.artifact.is_relative_to(self.runs):
            source = self.artifact.relative_to(self.runs).parts[0]
        else:
            source = str(self.artifact)
        return f"{self.profile.label} · {source}"

    def train(self, dataset, stop, progress):
        dataset = Path(dataset).resolve()
        if not dataset.is_dir():
            raise ValueError("训练数据集目录不存在。")
        # Training gets its own process so the previous network need not occupy GPU memory.
        self.close()
        scratch = self._ensure_started(stop)
        now = datetime.now()
        run_id = f"{now:%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
        run = (scratch if self.demo else self.runs) / run_id
        (run / "文件").mkdir(parents=True)
        output = self.output_path(run)
        try:
            info = ModelInfo(**self._request({"action": "train", "dataset": str(dataset),
                                             "output": str(output)}, stop, progress))
            if stop.is_set():
                raise InterruptedError
            metadata = {"time": now.isoformat(sep=" ", timespec="milliseconds"), "dataset": str(dataset),
                        "model": self.profile.label}
            marker = run / "训练.tmp"
            marker.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            marker.replace(run / "训练.json")
        except BaseException:
            self.close()
            shutil.rmtree(run, ignore_errors=True)
            raise
        self.artifact = output
        return info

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
        return Result(heatmap, output["score"], output["threshold"], output["verdict"], output["elapsed_ms"])
