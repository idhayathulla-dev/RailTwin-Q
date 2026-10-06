from ai.quantum_optimization.classical_baselines import ClassicalBaselines


def test_evaluate_qubo_matches_explicit_formula():
    qubo = {
        (0, 0): -2.5,
        (1, 1): 1.25,
        (2, 2): -0.75,
        (0, 1): 3.0,
        (1, 2): -1.5,
        (0, 2): 0.5,
    }
    for b0 in (0, 1):
        for b1 in (0, 1):
            for b2 in (0, 1):
                bitstring = [b0, b1, b2]
                expected = (
                    qubo[(0, 0)] * b0
                    + qubo[(1, 1)] * b1
                    + qubo[(2, 2)] * b2
                    + qubo[(0, 1)] * b0 * b1
                    + qubo[(1, 2)] * b1 * b2
                    + qubo[(0, 2)] * b0 * b2
                )
                assert ClassicalBaselines.evaluate_qubo(bitstring, qubo) == float(expected)


def test_evaluate_qubo_empty():
    assert ClassicalBaselines.evaluate_qubo([], {}) == 0.0
