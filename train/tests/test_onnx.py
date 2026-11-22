import os
import sys
import numpy as np
import pytest

_TRAIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TRAIN_DIR not in sys.path:
    sys.path.insert(0, _TRAIN_DIR)


def test_onnx_model_inference():
    try:
        import onnxruntime as ort
    except ImportError:
        pytest.skip("onnxruntime not installed")

    onnx_path = os.path.join(_TRAIN_DIR, "..", "public", "models", "car_agent.onnx")
    assert os.path.exists(onnx_path), f"ONNX model file not found at {onnx_path}"

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_names = [i.name for i in session.get_inputs()]
    output_names = [o.name for o in session.get_outputs()]

    assert "observation" in input_names
    assert "action" in output_names

    # Test with batch size 1
    dummy_obs = np.zeros((1, 30), dtype=np.float32)
    results = session.run(None, {"observation": dummy_obs})
    action = results[0]

    assert action.shape == (1, 3)
    assert np.all(action >= -1.0) and np.all(action <= 1.0)

    # Test with batch size 4
    batch_obs = np.random.uniform(-1.0, 1.0, (4, 30)).astype(np.float32)
    batch_results = session.run(None, {"observation": batch_obs})
    batch_action = batch_results[0]

    assert batch_action.shape == (4, 3)
    assert np.all(batch_action >= -1.0) and np.all(batch_action <= 1.0)
