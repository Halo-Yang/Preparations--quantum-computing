from __future__ import annotations

from collections.abc import Callable

import numpy as np


ScalarFunction = Callable[[np.ndarray], float]


def gradient(
    function: ScalarFunction,
    x: np.ndarray,
    delta: float = 1e-6,
) -> np.ndarray:
    base = function(x.copy())
    gradient = np.empty_like(x)

    for index in range(x.size):
        shifted = x.copy()
        shifted[index] += delta
        shifted_value = function(shifted)
        gradient[index] = (shifted_value - base) / delta

    return gradient


def example_function(x: np.ndarray) -> float:
    # f(x) = x0^2 + x1^2 + x2^2 + sin(x0)
    return float(np.sum(x**2) + np.sin(x[0]))


def example_function_gradient(x: np.ndarray) -> np.ndarray:
    # example_function 的梯度
    gradient = 2.0 * np.asarray(x, dtype=np.float64)
    gradient[0] += np.cos(x[0])
    return gradient


def verify_solution() -> None:
    test_points = (
        np.array([1.0, 2.0, -1.5]),
        np.array([0.0, -0.3, 4.0]),
        np.array([-2.2, 1.7, 0.1]),
    )
    for point in test_points:
        numerical = gradient(example_function, point, delta=1e-6)
        analytical = example_function_gradient(point)
        assert np.allclose(numerical, analytical, atol=2e-6, rtol=1e-6)


def main() -> None:
    x = np.array([1.0, 2.0, -1.5])
    numerical = gradient(example_function, x)
    analytical = example_function_gradient(x)

    print("x =", x)
    print("f(x) =", example_function(x))
    print("numerical gradient =", numerical)
    print("analytical gradient =", analytical)
    print("absolute error =", np.abs(numerical - analytical))

    verify_solution()
    print("Verification passed.")


if __name__ == "__main__":
    main()
