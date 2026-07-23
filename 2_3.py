"""
九种组合的解析结果是

                  Q=X          Q=Y          Q=Z
        P=X        0            sin(theta)   cos(theta)
        P=Y       -sin(theta)   0            cos(theta)
        P=Z        0            0            1

规律：P=Q 时二者对易，期望保持不变；P=Z 时 |0> 是 P 的本征态，
演化只产生整体相位。其余非零期望以 2*pi 为周期作正弦振荡。
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib.pyplot as plt
import numpy as np
import tensorcircuit as tc


tc.set_dtype("complex128")
K = tc.set_backend("tensorflow")

PAULI_NAMES = ("X", "Y", "Z")
PAULI_NUMPY = np.array(
    [
        [[0, 1], [1, 0]],
        [[0, -1j], [1j, 0]],
        [[1, 0], [0, -1]],
    ],
    dtype=np.complex128,
)
PAULI = tuple(K.convert_to_tensor(matrix) for matrix in PAULI_NUMPY)
v0 = K.convert_to_tensor(np.array([1.0, 0.0], dtype=np.complex128))


def evolved_state(p_index: int, theta: float):
    theta_tensor = K.cast(
        K.convert_to_tensor(np.asarray(theta, dtype=np.float64)), "complex128"
    )
    unitary = K.expm(0.5j * theta_tensor * PAULI[p_index])
    return K.reshape(
        K.matmul(unitary, K.reshape(v0, (2, 1))),
        (2,),
    )


def pauli_expectation(p_index: int, q_index: int, theta: float):
    ket = K.reshape(evolved_state(p_index, float(theta)), (2, 1))
    bra = K.transpose(K.conj(ket))
    value = K.matmul(bra, K.matmul(PAULI[q_index], ket))[0, 0]
    return K.real(value)


def expectation_as_float(p_index: int, q_index: int, theta: float) -> float:
    return float(K.numpy(pauli_expectation(p_index, q_index, theta)))


def expectation_curves(angles: np.ndarray) -> np.ndarray:
    theta = K.convert_to_tensor(np.asarray(angles, dtype=np.float64))
    sine = K.sin(theta)
    cosine = K.cos(theta)
    zeros = sine * 0.0
    ones = zeros + 1.0

    curves = K.stack(
        [
            K.stack([zeros, sine, cosine]),
            K.stack([-sine, zeros, cosine]),
            K.stack([zeros, zeros, ones]),
        ]
    )
    return np.asarray(K.numpy(curves), dtype=np.float64)


def plot_expectations() -> None:
    angles = np.linspace(0.0, 2.0 * np.pi, 201)
    curves = expectation_curves(angles)
    figure, axes = plt.subplots(3, 3, figsize=(8, 6), sharex=True, sharey=True)

    for p_index, p_name in enumerate(PAULI_NAMES):
        for q_index, q_name in enumerate(PAULI_NAMES):
            axis = axes[p_index, q_index]
            axis.plot(angles, curves[p_index, q_index])
            axis.axhline(0.0, color="black", linewidth=0.7)
            axis.grid(True, linestyle="--", alpha=0.4)
            axis.set_title(f"P={p_name}, Q={q_name}")
            axis.set_xlim(0.0, 2.0 * np.pi)
            axis.set_ylim(-1.1, 1.1)
            axis.set_xticks([0.0, np.pi, 2.0 * np.pi], ["0", "pi", "2pi"])

    for axis in axes[-1, :]:
        axis.set_xlabel("theta")
    for axis in axes[:, 0]:
        axis.set_ylabel("<Q>")
    figure.suptitle("TensorCircuit: Pauli expectation values")
    figure.tight_layout()
    plt.show()


def main() -> None:
    print(f"\nTensorCircuit backend: {K.name}")
    theta = np.pi / 3
    print("Expectations at theta=pi/3:")
    for p_index, p_name in enumerate(PAULI_NAMES):
        for q_index, q_name in enumerate(PAULI_NAMES):
            value = expectation_as_float(p_index, q_index, theta)
            print(f"P={p_name}, Q={q_name}: {value:+.6f}")

    plot_expectations()


if __name__ == "__main__":
    main()
