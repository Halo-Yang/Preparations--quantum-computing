from __future__ import annotations

import os
from dataclasses import dataclass

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib.pyplot as plt
import numpy as np
import tensorcircuit as tc


K = tc.set_backend("tensorflow")
tc.set_dtype("complex128")


def exp_z(theta):
    circuit = tc.Circuit(1)
    circuit.rx(0, theta=theta)
    return K.real(circuit.expectation_ps(z=[0]))


value_and_grad_exp_z = K.jit(K.value_and_grad(exp_z))


@dataclass
class GradientDescentResult:
    theta: float
    value: float
    gradient: float
    theta_history: np.ndarray
    value_history: np.ndarray
    gradient_history: np.ndarray


def _as_float(value) -> float:
    return float(np.asarray(K.numpy(value)))


def gradient_descent(
    initial_theta: float = 0.2,
    learning_rate: float = 0.2,
    max_steps: int = 200,
    tolerance: float = 1e-10,
) -> GradientDescentResult:
    theta = K.convert_to_tensor(np.asarray(initial_theta, dtype=np.float64))
    theta_history: list[float] = []
    value_history: list[float] = []
    gradient_history: list[float] = []

    for _ in range(max_steps):
        value, gradient = value_and_grad_exp_z(theta)
        theta_history.append(_as_float(theta))
        value_history.append(_as_float(value))
        gradient_history.append(_as_float(gradient))

        if abs(gradient_history[-1]) < tolerance:
            break
        theta = theta - learning_rate * gradient

    return GradientDescentResult(
        theta=theta_history[-1],
        value=value_history[-1],
        gradient=gradient_history[-1],
        theta_history=np.asarray(theta_history),
        value_history=np.asarray(value_history),
        gradient_history=np.asarray(gradient_history),
    )


def plot_optimization(result: GradientDescentResult) -> None:
    theta_min = min(float(result.theta_history.min()), -0.25)
    theta_max = max(float(result.theta_history.max()), 2 * np.pi + 0.25)
    theta_grid = np.linspace(theta_min - 0.25, theta_max + 0.25, 600)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(theta_grid, np.cos(theta_grid), label=r"$f(\theta)=\langle Z\rangle$")
    axes[0].scatter(
        result.theta_history,
        result.value_history,
        c=np.arange(len(result.theta_history)),
        cmap="viridis",
        s=20,
        zorder=3,
        label="gradient-descent path",
    )
    axes[0].scatter(
        [result.theta],
        [result.value],
        color="red",
        marker="*",
        s=150,
        zorder=4,
        label="final point",
    )
    axes[0].set_xlabel(r"$\theta$")
    axes[0].set_ylabel(r"$f(\theta)$")
    axes[0].set_title("Objective and optimization path")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    iterations = np.arange(len(result.value_history))
    axes[1].plot(iterations, result.value_history, color="tab:blue")
    axes[1].axhline(-1.0, color="tab:red", linestyle="--", label="theoretical minimum")
    axes[1].set_xlabel("iteration")
    axes[1].set_ylabel(r"$f(\theta)$")
    axes[1].set_title("Convergence")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    figure.tight_layout()
    plt.show()


def main() -> None:
    result = gradient_descent(
        initial_theta=0.2,
        learning_rate=0.2,
        max_steps=200,
        tolerance=1e-10,
    )

    nearest_exact_minimum = np.pi + 2 * np.pi * round((result.theta - np.pi) / (2 * np.pi))
    print("\nTensorCircuit backend: tensorflow")
    print(f"initial theta       = 0.2")
    print(f"iterations          = {len(result.theta_history) - 1}")
    print(f"optimized theta     = {result.theta:.12f}")
    print(f"nearest (2k+1)*pi   = {nearest_exact_minimum:.12f}")
    print(f"f(theta)            = {result.value:.12f}")
    print(f"gradient            = {result.gradient:.3e}")
    print("theoretical minimum = -1.000000000000")

    plot_optimization(result)


if __name__ == "__main__":
    main()
