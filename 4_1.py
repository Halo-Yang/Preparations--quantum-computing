from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorcircuit as tc


K = tc.set_backend("tensorflow")
tc.set_dtype("complex128")


def build_circuit() -> tc.Circuit:
    circuit = tc.Circuit(2)
    circuit.h(0)
    circuit.h(1)
    circuit.cx(0, 1)
    return circuit


def exact_zz_expectation() -> float:
    circuit = build_circuit()
    expectation = K.real(circuit.expectation_ps(z=[0, 1]))
    return float(np.asarray(K.numpy(expectation)))


def state_probabilities() -> np.ndarray:
    state = np.asarray(K.numpy(build_circuit().state())).reshape(-1)
    return np.abs(state) ** 2


def main() -> None:
    probabilities = state_probabilities()
    expectation = exact_zz_expectation()

    np.testing.assert_allclose(probabilities, np.full(4, 0.25), atol=1e-12)
    np.testing.assert_allclose(expectation, 0.0, atol=1e-12)

    print("TensorCircuit backend: tensorflow")
    for bitstring, probability in zip(("00", "01", "10", "11"), probabilities):
        print(f"P({bitstring}) = {probability:.6f}")
    print(f"<Z0 Z1> = {expectation:.6f}")


if __name__ == "__main__":
    main()
