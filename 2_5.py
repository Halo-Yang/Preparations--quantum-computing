from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorcircuit as tc


K = tc.set_backend("tensorflow")
tc.set_dtype("complex128")


def build_target_circuit() -> tc.Circuit:
    circuit = tc.Circuit(3)
    circuit.x(1)      # |010>
    circuit.h(0)      # (|010>+|110>)/sqrt(2)
    circuit.cnot(0, 1)# (|010>+|100>)/sqrt(2)
    circuit.cnot(0, 2)# (|010>+|101>)/sqrt(2)
    circuit.z(0)      # (|010>-|101>)/sqrt(2)
    return circuit


def main() -> None:
    circuit = build_target_circuit()
    state = np.asarray(K.numpy(circuit.state()))
    gate_names = [instruction["name"] for instruction in circuit.to_qir()]

    np.set_printoptions(precision=6, suppress=True)
    print(f"TensorCircuit backend: {K.name}")
    print("Preparation gates:", " -> ".join(gate_names))
    print("Basis order: |000>, |001>, |010>, |011>, |100>, |101>, |110>, |111>")
    print("\n(|010> - |101>) / sqrt(2) =")
    print(state.reshape(-1, 1))


if __name__ == "__main__":
    main()
