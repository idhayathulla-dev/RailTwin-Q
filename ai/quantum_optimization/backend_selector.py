import logging
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger("RailTwinQ.QuantumBackend")

SUPPORTED_DEVICES = ("auto", "cpu", "gpu")


def _normalize_device(device: Optional[str]) -> str:
    """Normalize and validate the requested execution device mode."""
    normalized = (device or "auto").strip().lower()
    if normalized not in SUPPORTED_DEVICES:
        raise ValueError(
            f"Unsupported Qiskit backend device '{device}'. "
            f"Supported modes: {', '.join(SUPPORTED_DEVICES)}."
        )
    return normalized


def is_gpu_available(aer_simulator_cls: Any = None) -> Tuple[bool, Optional[str]]:
    """
    Detect whether Qiskit Aer GPU execution is available at runtime.

    Returns:
        Tuple of (available, reason_if_unavailable).
    """
    if aer_simulator_cls is None:
        try:
            from qiskit_aer import AerSimulator as aer_simulator_cls
        except Exception as ex:
            return False, f"qiskit_aer import failed: {ex}"

    try:
        probe = aer_simulator_cls()
        available_devices = [d.upper() for d in probe.available_devices()]
        if "GPU" not in available_devices:
            return False, f"GPU not listed in Aer available_devices {available_devices}"

        # Verify GPU simulator instantiation succeeds on this host.
        aer_simulator_cls(device="GPU")
        return True, None
    except Exception as ex:
        return False, f"Aer GPU initialization failed: {ex}"


def select_aer_backend(
    device: str = "auto",
    seed: int = 42,
    aer_simulator_cls: Any = None,
) -> Dict[str, Any]:
    """
    Select and instantiate a Qiskit AerSimulator backend for the requested device mode.

    Supported modes:
        - "auto": Use GPU when available, otherwise fall back to CPU.
        - "cpu": Force CPU execution.
        - "gpu": Force GPU execution (raises RuntimeError if unavailable).
    """
    requested = _normalize_device(device)

    if aer_simulator_cls is None:
        from qiskit_aer import AerSimulator as aer_simulator_cls

    if requested == "cpu":
        sim = aer_simulator_cls(device="CPU", seed_simulator=seed)
        logger.info("Qiskit Aer backend selected: device=CPU (requested=cpu, seed=%s)", seed)
        return {
            "simulator": sim,
            "requested_device": "cpu",
            "selected_device": "CPU",
            "fallback_used": False,
            "fallback_reason": None,
        }

    gpu_ok, gpu_reason = is_gpu_available(aer_simulator_cls=aer_simulator_cls)

    if requested == "gpu":
        if not gpu_ok:
            logger.error("Requested Qiskit Aer GPU backend is unavailable: %s", gpu_reason)
            raise RuntimeError(f"Requested GPU backend is unavailable: {gpu_reason}")
        sim = aer_simulator_cls(device="GPU", seed_simulator=seed)
        logger.info("Qiskit Aer backend selected: device=GPU (requested=gpu, seed=%s)", seed)
        return {
            "simulator": sim,
            "requested_device": "gpu",
            "selected_device": "GPU",
            "fallback_used": False,
            "fallback_reason": None,
        }

    # auto mode: prefer GPU, fall back to CPU when unavailable
    if gpu_ok:
        sim = aer_simulator_cls(device="GPU", seed_simulator=seed)
        logger.info("Qiskit Aer backend selected: device=GPU (requested=auto, seed=%s)", seed)
        return {
            "simulator": sim,
            "requested_device": "auto",
            "selected_device": "GPU",
            "fallback_used": False,
            "fallback_reason": None,
        }

    sim = aer_simulator_cls(device="CPU", seed_simulator=seed)
    logger.warning(
        "Qiskit Aer GPU unavailable (%s); falling back to CPU (requested=auto, seed=%s)",
        gpu_reason,
        seed,
    )
    return {
        "simulator": sim,
        "requested_device": "auto",
        "selected_device": "CPU",
        "fallback_used": True,
        "fallback_reason": gpu_reason,
    }
