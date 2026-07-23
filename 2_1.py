from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib.pyplot as plt
import numpy as np
import tensorcircuit as tc


tc.set_dtype("complex128")
K = tc.set_backend("tensorflow")


def rotation_matrix(theta: float):
    theta_tensor = K.convert_to_tensor(np.asarray(theta, dtype=np.float64))
    cosine = K.cos(theta_tensor)
    sine = K.sin(theta_tensor)
    return K.stack([K.stack([cosine, sine]), K.stack([-sine, cosine])])


def rotate_tensorcircuit(theta: float, vector: np.ndarray | None = None):
    if vector is None:
        vector = np.array([1.0, 0.0])
    vector = np.asarray(vector, dtype=np.float64)

    vector_tensor = K.convert_to_tensor(vector)
    column = K.reshape(vector_tensor, (2, 1))
    return K.reshape(K.matmul(rotation_matrix(theta), column), (2,))


def plot_rotation() -> None:
    angles = np.linspace(0.0, 2.0 * np.pi, 361)
    trajectory = np.array(
        [K.numpy(rotate_tensorcircuit(float(theta))) for theta in angles]
    )

    figure, axis = plt.subplots(figsize=(6, 6))
    axis.plot(trajectory[:, 0], trajectory[:, 1], label="v'(theta) trajectory")

    for theta, color in zip(
        [0.0, np.pi / 4, np.pi / 2, np.pi],
        ["tab:blue", "tab:orange", "tab:green", "tab:red"],
    ):
        vector = np.asarray(K.numpy(rotate_tensorcircuit(theta)))
        axis.quiver(
            0,
            0,
            vector[0],
            vector[1],
            angles="xy",
            scale_units="xy",
            scale=1,
            color=color,
            label=f"theta={theta / np.pi:g} pi",
        )

    axis.set_aspect("equal", adjustable="box")
    axis.set_xlim(-1.2, 1.2)
    axis.set_ylim(-1.2, 1.2)
    axis.axhline(0.0, color="black", linewidth=0.7)
    axis.axvline(0.0, color="black", linewidth=0.7)
    axis.grid(True, linestyle="--", alpha=0.4)
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.set_title("R(theta)(1, 0): clockwise rotation on the unit circle")
    axis.legend(loc="upper right")
    figure.tight_layout()
    plt.show()


def main() -> None:
    theta = np.pi / 4
    tc_result = np.asarray(K.numpy(rotate_tensorcircuit(theta)))

    print(f"\nTensorCircuit backend: {K.name}")
    print("theta = pi/4")
    print("TensorCircuit v' =", tc_result)
    print("Geometry meaning: rotating on the unit circle by theta clockwise.")

    plot_rotation()


if __name__ == "__main__":
    main()
