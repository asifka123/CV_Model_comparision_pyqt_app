import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from core.model_adapter import ModelAdapter
from models.model_info import InferenceConfig
from models.prediction import ModelOutput, Prediction


class FakeAdapter(ModelAdapter):
    """Deterministic stand-in for a trained model (tests only)."""
    format_name = "fake"

    def __init__(self, preds, names=None, task="detection", delay=0.0):
        super().__init__("fake.pt", InferenceConfig())
        self.preds, self.delay = preds, delay
        self.info.class_names = names or {0: "packet", 1: "scissor"}
        self.info.task = task
        self.seen = []

    def load(self):
        return self.info

    def predict(self, image):
        import time
        self.seen.append(image)
        if self.delay:
            time.sleep(self.delay)
        return ModelOutput(list(self.preds), image.shape[:2], 1.0, 0.1, 0.1, 1.2, "fake")

    def unload(self):
        pass


def P(cls, name, conf, box, mask=None):
    return Prediction(cls, name, conf, box, mask)


@pytest.fixture
def fake():
    return FakeAdapter
