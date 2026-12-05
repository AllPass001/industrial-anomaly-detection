"""Regression checks for training artifacts and the legacy good-only input."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))
import runtime_env  # Sets up Anaconda DLL paths before importing OpenCV on Windows.
import numpy as np

from model_profiles import ModelProfile
from model_session import ModelSession
from workbench_dataset import normal_images, save_photo


class ModelContractTests(unittest.TestCase):
    def test_each_training_run_can_be_reloaded(self):
        profile = ModelProfile.read(ROOT / "模型" / "亮度分类示例")
        stop = Event()
        dark = np.full((32, 40, 3), 20, np.uint8)
        light = np.full_like(dark, 200)
        with TemporaryDirectory() as temporary:
            data = Path(temporary)
            session = ModelSession(profile, data)
            try:
                self.assertFalse(session.load(stop).ready)
                for dataset, good, defect in (("first", dark, light), ("second", light, dark)):
                    root = data / dataset
                    save_photo(root / "train" / "good", good)
                    save_photo(root / "train" / "scratch", defect)
                    self.assertTrue(session.train(root, stop, lambda *_: None).ready)
                    if dataset == "first":
                        first = session.artifact
                self.assertEqual(len(list(session.saved_runs())), 2)
                self.assertEqual(session.predict(light, 999, stop).verdict, "OK")
            finally:
                session.close()
            previous = ModelSession(profile, data, artifact=first)
            try:
                self.assertTrue(previous.load(stop).ready)
                result = previous.predict(light, 999, stop)
                self.assertEqual(result.verdict, "NG")
                self.assertEqual(result.threshold, 0)
                self.assertIsNone(result.heatmap)
            finally:
                previous.close()

    def test_legacy_adapter_only_receives_training_good_images(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            frame = np.zeros((9, 11, 3), dtype=np.uint8)
            good = save_photo(root / "train" / "good", frame)
            for other in ("train/defect", "val/good", "test/good"):
                save_photo(root / other, frame)
            self.assertEqual(normal_images(root), [good])
            self.assertEqual(normal_images(good.parent), [good])


if __name__ == "__main__":
    unittest.main()
