import random
from ai.quantum_optimization.hybrid_optimizer import HybridOptimizer


def _build_qubo(num_vars: int, seed: int = 42):
    rng = random.Random(seed)
    return {
        (i, j): round(rng.uniform(-2.0, 2.0), 4)
        for i in range(num_vars)
        for j in range(i, num_vars)
    }


def test_evaluate_candidates_empty_list():
    assert HybridOptimizer.evaluate_candidates([], {}) == []


def test_evaluate_candidates_parallel_matches_sequential():
    num_vars = 8
    qubo = _build_qubo(num_vars, seed=123)
    rng = random.Random(123)
    candidates = [[rng.randint(0, 1) for _ in range(num_vars)] for _ in range(64)]

    seq = HybridOptimizer.evaluate_candidates(candidates, qubo, parallel=False)
    par = HybridOptimizer.evaluate_candidates(
        candidates, qubo, parallel=True, max_workers=4, parallel_threshold=1
    )
    assert par == seq


def test_solve_hybrid_sequential_and_parallel_equivalence():
    num_vars = 8
    qubo = _build_qubo(num_vars, seed=7)
    qaoa_result = {
        "status": "SUCCESS",
        "backend": "AerSimulator",
        "bitstring": [0, 1, 0, 1, 0, 1, 0, 1],
        "top_k_bitstrings": [
            [0, 1, 0, 1, 0, 1, 0, 1],
            [1, 0, 1, 0, 1, 0, 1, 0],
            [1, 1, 0, 0, 1, 1, 0, 0],
            [0, 0, 1, 1, 0, 0, 1, 1],
        ],
        "runtime_seconds": 0.05,
    }

    seq_res = HybridOptimizer.solve_hybrid(num_vars, qubo, qaoa_result, parallel=False)
    par_res = HybridOptimizer.solve_hybrid(
        num_vars, qubo, qaoa_result, parallel=True, max_workers=4, parallel_threshold=8
    )

    assert par_res["refined_bitstring"] == seq_res["refined_bitstring"]
    assert par_res["refined_energy"] == seq_res["refined_energy"]
    assert par_res["ablation_stages"] == seq_res["ablation_stages"]


def test_benchmark_candidate_evaluation():
    stats = HybridOptimizer.benchmark_candidate_evaluation(num_vars=8, num_candidates=100, max_workers=4)
    assert stats["num_candidates"] == 100
    assert stats["sequential_seconds"] >= 0.0
    assert stats["parallel_seconds"] >= 0.0
