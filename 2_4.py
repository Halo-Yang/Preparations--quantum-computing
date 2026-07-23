from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorcircuit as tc


K = tc.set_backend("tensorflow")
tc.set_dtype("complex128")

I = K.eye(2)
X_MATRIX = tc.gates.x().tensor
Z_MATRIX = tc.gates.z().tensor


def matrix_tensor_product(matrices: list):
    result = matrices[0]
    for matrix in matrices[1:]:
        result = K.kron(result, matrix)
    return result


def pauli_string_matrix(n: int, site_matrices: dict[int, object]):
    factors = [I] * n
    for site, matrix in site_matrices.items():
        factors[site] = matrix
    return matrix_tensor_product(factors)


def build_h(n: int):
    h = K.zeros((2**n, 2**n))
    for site in range(n):
        h = h + pauli_string_matrix(n, {site: Z_MATRIX})
    for site in range(n - 1):
        h = h + pauli_string_matrix(
            n, {site: X_MATRIX, site + 1: X_MATRIX}
        )
    return h


def expectation_via_matrix(n: int):
    ket = K.reshape(tc.Circuit(n).state(), (2**n, 1))
    value = K.matmul(K.adjoint(ket), K.matmul(build_h(n), ket))[0, 0]
    return K.real(value)


def main() -> None:
    n = 3
    h = np.asarray(K.numpy(build_h(n)))
    matrix_value = float(K.numpy(expectation_via_matrix(n)))

    print(f"\nTensorCircuit backend: {K.name}")
    print("Example: n = 3")
    print(f"H.shape = {h.shape}")
    print("H =")
    print(h)
    print(f"matrix result = {matrix_value:g}")
    print(f"analytic result = {n} = n")


if __name__ == "__main__":
    main()
