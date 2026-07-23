from __future__ import annotations

import argparse
import os
from collections import Counter
from dataclasses import dataclass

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


def sample_bitstrings(shots: int) -> np.ndarray:
    status = K.convert_to_tensor(np.random.default_rng(42).random(shots))
    samples = build_circuit().sample(
        batch=shots,
        allow_state=True,
        format="sample_bin",
        status=status,
    )
    bitstrings = np.asarray(K.numpy(samples), dtype=np.int8)
    return bitstrings


def zz_values(bitstrings: np.ndarray) -> np.ndarray:
    bitstrings = np.asarray(bitstrings)
    return (1 - 2 * bitstrings[:, 0]) * (1 - 2 * bitstrings[:, 1])


@dataclass(frozen=True)
class Estimate:
    value: float
    standard_error: float
    confidence_interval_95: tuple[float, float]


def estimate_zz(bitstrings: np.ndarray) -> Estimate:
    values = zz_values(bitstrings).astype(np.float64)
    estimate = float(np.mean(values))
    standard_error = float(np.std(values, ddof=1) / np.sqrt(len(values)))
    half_width = 1.96 * standard_error
    confidence_interval = (
        estimate - half_width,
        estimate + half_width,
    )
    return Estimate(estimate, standard_error, confidence_interval)


def main() -> None:
    bitstrings = sample_bitstrings(10000)
    result = estimate_zz(bitstrings)
    exact = 0.0

    counts = Counter("".join(map(str, row)) for row in bitstrings)

    print("TensorCircuit backend: tensorflow")
    print(f"shots = {10000}, seed = {42}")
    print("counts:", {key: counts.get(key, 0) for key in ("00", "01", "10", "11")})
    print(f"sample estimate <Z0 Z1> = {result.value:.6f}")
    print(f"standard error           = {result.standard_error:.6f}")
    print(
        "approx. 95% interval     = "
        f"[{result.confidence_interval_95[0]:.6f}, "
        f"{result.confidence_interval_95[1]:.6f}]"
    )
    print(f"exact expectation        = {exact:.6f}")


if __name__ == "__main__":
    main()
