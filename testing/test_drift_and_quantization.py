"""pytest suite: drift monitor, quantization, forecaster and C++/Python cross-validation."""
import os, subprocess, sys
import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "ai_model"))

from drift_monitor import PageHinkleyMonitor
from quantize import quantize_tensor, dequantize_tensor, fake_quantize_model
from model import TinyCNNForecaster, make_windows, T_WINDOW
from dataset import generate_dataset


def test_pht_no_alarm_on_baseline_error():
    m = PageHinkleyMonitor(20.0, 7.0, 100.0)
    assert not any(m.update_and_detect(20.0, 0.0) for _ in range(1000))


def test_pht_alarm_on_sustained_error_and_reset():
    m = PageHinkleyMonitor(20.0, 7.0, 100.0)
    flags = [m.update_and_detect(80.0, 0.0) for _ in range(20)]
    assert any(flags)
    assert m.running_sum == 0.0 or m.running_sum < 100.0  # monitor reset after alarm


def test_pht_state_is_constant_size():
    m = PageHinkleyMonitor(20.0, 7.0, 100.0)
    before = set(vars(m))
    for i in range(5000):
        m.update_and_detect(float(i % 90), 0.0)
    assert set(vars(m)) == before  # O(1): no growing buffers


def test_quantize_roundtrip_error_bounded():
    R = np.random.default_rng(0).normal(0, 1, 500)
    Q, S, Z = quantize_tensor(R)
    assert Q.dtype == np.int8
    assert np.max(np.abs(dequantize_tensor(Q, S, Z) - R)) <= S


def test_model_param_count_and_shapes():
    m = TinyCNNForecaster(T=T_WINDOW, seed=0)
    assert m.param_count() == 1189
    assert m.forward(np.zeros((3, T_WINDOW, 1))).shape == (3, 1)


def test_dataset_drift_lowers_daytime_irradiance():
    d = generate_dataset(seed=1)
    g, i = d["ghi"], d["drift_onset_idx"]
    assert g[i:][g[i:] > 1].mean() < 0.8 * g[:i][g[:i] > 1].mean()


@pytest.mark.skipif(subprocess.call(["which", "g++"], stdout=subprocess.DEVNULL) != 0, reason="g++ not available")
def test_cpp_matches_python_int8_reference(tmp_path):
    """Firmware ForecastEngine must reproduce the Python fake-quantized forward pass."""
    exe = tmp_path / "t"
    subprocess.check_call(["g++", "-std=c++17", "-I" + os.path.join(ROOT, "firmware/Core/Inc"),
                           os.path.join(ROOT, "testing/test_forecast_cpp.cpp"),
                           os.path.join(ROOT, "firmware/Core/Src/forecast_engine.cpp"), "-o", str(exe)])
    cpp = float(subprocess.check_output([str(exe)]).decode().strip())
    # Re-derive the weights header's model deterministically
    np.random.seed(1)
    from model import train
    from dataset import STEPS_PER_DAY
    d = generate_dataset(n_days=120, drift_start_day=70, seed=1)
    g = d["ghi"] / 1000.0
    Xtr, ytr = make_windows(g[:55 * STEPS_PER_DAY], T_WINDOW)
    Xv, yv = make_windows(g[55 * STEPS_PER_DAY:d["drift_onset_idx"]], T_WINDOW)
    model = TinyCNNForecaster(T=T_WINDOW, seed=0)
    train(model, Xtr, ytr, Xv, yv, epochs=60, batch_size=128, lr=0.01, verbose=False)
    x = np.array([0.3 + 0.02 * i for i in range(T_WINDOW)], dtype=np.float32).reshape(1, T_WINDOW, 1)
    py = float(fake_quantize_model(model).forward(x)[0, 0]) * 1000.0
    assert abs(cpp - py) < 0.01
