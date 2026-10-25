import logging
import pytest
from ai.quantum_optimization.backend_selector import is_gpu_available, select_aer_backend
from ai.quantum_optimization.qaoa_optimizer import QAOAOptimizer


class _FakeAerCPUOnly:
    def __init__(self, device=None, seed_simulator=None):
        if device == "GPU":
            raise RuntimeError("No CUDA device available")
        self.device = device or "CPU"
        self.seed_simulator = seed_simulator

    def available_devices(self):
        return ("CPU",)


class _FakeAerWithGPU:
    def __init__(self, device=None, seed_simulator=None):
        self.device = device or "CPU"
        self.seed_simulator = seed_simulator

    def available_devices(self):
        return ("CPU", "GPU")


def test_invalid_device_raises_value_error():
    with pytest.raises(ValueError, match="Unsupported Qiskit backend device"):
        select_aer_backend(device="tpu", aer_simulator_cls=_FakeAerCPUOnly)


def test_cpu_mode_selects_cpu_without_fallback(caplog):
    with caplog.at_level(logging.INFO, logger="RailTwinQ.QuantumBackend"):
        res = select_aer_backend(device="cpu", seed=7, aer_simulator_cls=_FakeAerWithGPU)

    assert res["requested_device"] == "cpu"
    assert res["selected_device"] == "CPU"
    assert res["fallback_used"] is False
    assert res["fallback_reason"] is None
    assert res["simulator"].device == "CPU"
    assert "device=CPU" in caplog.text


def test_auto_mode_prefers_gpu_when_available():
    res = select_aer_backend(device="auto", seed=11, aer_simulator_cls=_FakeAerWithGPU)
    assert res["requested_device"] == "auto"
    assert res["selected_device"] == "GPU"
    assert res["fallback_used"] is False
    assert res["simulator"].device == "GPU"


def test_auto_mode_falls_back_to_cpu_when_gpu_unavailable(caplog):
    with caplog.at_level(logging.WARNING, logger="RailTwinQ.QuantumBackend"):
        res = select_aer_backend(device="auto", seed=42, aer_simulator_cls=_FakeAerCPUOnly)

    assert res["requested_device"] == "auto"
    assert res["selected_device"] == "CPU"
    assert res["fallback_used"] is True
    assert "GPU" in res["fallback_reason"]
    assert res["simulator"].device == "CPU"
    assert "falling back to CPU" in caplog.text


def test_gpu_mode_raises_when_unavailable():
    with pytest.raises(RuntimeError, match="Requested GPU backend is unavailable"):
        select_aer_backend(device="gpu", aer_simulator_cls=_FakeAerCPUOnly)


def test_gpu_mode_succeeds_when_available():
    res = select_aer_backend(device="gpu", seed=99, aer_simulator_cls=_FakeAerWithGPU)
    assert res["requested_device"] == "gpu"
    assert res["selected_device"] == "GPU"
    assert res["fallback_used"] is False


def test_is_gpu_available_reports_reason():
    ok, reason = is_gpu_available(aer_simulator_cls=_FakeAerCPUOnly)
    assert ok is False
    assert "CPU" in reason

    ok_gpu, reason_gpu = is_gpu_available(aer_simulator_cls=_FakeAerWithGPU)
    assert ok_gpu is True
    assert reason_gpu is None


def test_qaoa_optimizer_validates_device_mode():
    with pytest.raises(ValueError, match="Unsupported Qiskit backend device"):
        QAOAOptimizer(device="invalid")

    opt = QAOAOptimizer(reps=1, shots=64, seed=42, device="auto")
    assert opt.device == "auto"
    res = opt.solve(2, {(0, 0): -1.0, (1, 1): 0.5}, mode="NUMPY")
    assert res["status"] == "SUCCESS"
    assert res["actual_mode"] == "NUMPY"
