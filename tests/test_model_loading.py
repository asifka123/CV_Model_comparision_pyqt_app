import pytest

from core.model_adapter import ModelLoadError, available_devices
from core.model_manager import ModelManager, build_compatibility, create_adapter
from models.model_info import InferenceConfig, ModelInfo


def test_invalid_path_pt():
    with pytest.raises(ModelLoadError):
        create_adapter("does_not_exist.pt", InferenceConfig()).load()


def test_invalid_path_onnx():
    with pytest.raises(ModelLoadError):
        create_adapter("nope.onnx", InferenceConfig()).load()


def test_unsupported_format():
    with pytest.raises(ModelLoadError):
        create_adapter("model.engine", InferenceConfig())


def test_devices_always_include_cpu():
    assert "cpu" in available_devices()


def test_class_mapping_different_order():
    a = ModelInfo(task="detection", class_names={0: "packet", 1: "scissor"})
    b = ModelInfo(task="detection", class_names={0: "scissor", 1: "packet"})
    r = build_compatibility(a, b)
    assert r.ok and r.same_names and not r.same_order
    assert r.mapping == {"scissor": "scissor", "packet": "packet"}


def test_incompatible_classes_need_manual_mapping_then_resolve():
    a = ModelInfo(task="detection", class_names={0: "packet", 1: "scissor"})
    b = ModelInfo(task="detection", class_names={0: "pkt", 1: "scissor"})
    r = build_compatibility(a, b)
    assert not r.ok and r.unmatched_b == ["pkt"]
    r2 = build_compatibility(a, b, {"pkt": "packet"})
    assert r2.ok and r2.mapping["pkt"] == "packet"


def test_task_mismatch_warns():
    a = ModelInfo(task="detection", class_names={0: "x"})
    b = ModelInfo(task="segmentation", class_names={0: "x"})
    r = build_compatibility(a, b)
    assert not r.task_match and r.warnings


def test_manager_unload_and_reload_without_model():
    m = ModelManager()
    m.unload("A")
    with pytest.raises(ModelLoadError):
        m.reload("A")
    assert not m.both_loaded
