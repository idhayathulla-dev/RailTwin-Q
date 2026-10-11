import os
from ai.adaptive_control.control_orchestrator import ControlOrchestrator
from ai.quantum_optimization.benchmark import OptimizationBenchmark
from ai.quantum_optimization.quantum_orchestrator import QuantumOrchestrator
from services.data_loader import DataLoader
from services.frontend_generator import FrontendGenerator
from services.graph_builder import GraphBuilder
from services.state_engine import StateEngine


def test_frontend_generator_renders_operations_dashboard():
    """Verify FrontendGenerator renders operations.html without f-string template errors."""
    network = DataLoader.load_network("data")
    GraphBuilder.build_graph(network)
    StateEngine.update_occupancies(network)
    ctrl = ControlOrchestrator()

    state = FrontendGenerator.generate_pages(network, 0, "08:00", [], [], {}, {}, ctrl)
    assert state["tick"] == 0
    assert os.path.exists("frontend/operations.html")

    with open("frontend/operations.html", "r", encoding="utf-8") as f:
        html = f.read()

    assert "export-dataset" in html
    assert "exportDashboardData('csv')" in html
    assert "${activeDis}" in html
    assert "${st.name}" in html
    assert "subst_congestion" not in html
    assert "subst_tname" not in html


def test_orchestrator_and_benchmark_device_metadata():
    """Verify QuantumOrchestrator and OptimizationBenchmark propagate device metadata."""
    orch = QuantumOrchestrator(device="cpu")
    assert orch.device == "cpu"

    reduced_vars = {
        1: {"action_id": 1, "index": 0, "action": "HOLD", "target": "T1"},
        2: {"action_id": 2, "index": 1, "action": "HOLD", "target": "T2"},
    }
    res = OptimizationBenchmark.run_benchmark(
        2,
        {(0, 0): -1.0, (1, 1): 0.5},
        reduced_vars,
        [],
        {},
        {},
        {},
        qaoa_reps=1,
        qaoa_shots=32,
        mode="NUMPY",
        device="auto",
    )
    qaoa_entry = res["comparison"]["qaoa"]
    assert qaoa_entry["requested_device"] == "auto"
    assert "selected_device" in qaoa_entry
