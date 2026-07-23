"""
矩阵指数定义为 exp(A)=sum(A^n/n!, n=0,...)。
因 P^2=I，则
P^(2k)=I、P^(2k+1)=P，将偶数项和奇数项分别求和便得到

    exp(i * theta * P) = cos(theta) * I + i * sin(theta) * P.

因此该公式成立的关键限制是 P^2=I .
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorcircuit as tc


tc.set_dtype("complex128")
K = tc.set_backend("tensorflow")

PAULI_NUMPY = {
    "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
}
PAULI = {name: K.convert_to_tensor(matrix) for name, matrix in PAULI_NUMPY.items()}


def _complex_scalar(value: float):
    real = K.convert_to_tensor(np.asarray(value, dtype=np.float64))
    return K.cast(real, "complex128")


def matrix_exponential(theta: float, p):
    return K.expm(1j * _complex_scalar(theta) * p)


def pauli_euler_formula(theta: float, p):
    theta_tensor = K.convert_to_tensor(np.asarray(theta, dtype=np.float64))
    cosine = K.cast(K.cos(theta_tensor), "complex128")
    sine = K.cast(K.sin(theta_tensor), "complex128")
    I = K.eye(2, dtype="complex128")
    return cosine * I + 1j * sine * p


def verify_formula() -> float:
    identity = np.eye(2, dtype=np.complex128)
    test_angles = [0.0, 0.3, 1.0, np.pi / 2, np.pi, 2 * np.pi]
    maximum_error = 0.0

    for name, p in PAULI.items():
        p_numpy = K.numpy(p)
        assert np.allclose(p_numpy @ p_numpy, identity, atol=1e-12), "p^2 is not I"

        for theta in test_angles:
            direct = K.numpy(matrix_exponential(theta, p))
            formula = K.numpy(pauli_euler_formula(theta, p))
            maximum_error = max(maximum_error, float(np.max(np.abs(direct - formula))))

    assert maximum_error < 1e-12
    return maximum_error


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True)
    print(f"\nTensorCircuit backend: {K.name}")
    print("Example: theta = 1.0")

    for name, p in PAULI.items():
        print(f"\nexp(i * theta * {name}) =")
        print(K.numpy(matrix_exponential(1.0, p)))

    error = verify_formula()
    print(f"\nEuler formula maximum error: {error:.3e}")
    print("Requirements: p^2 = I. Pauli matrices do satisfy this equation.")