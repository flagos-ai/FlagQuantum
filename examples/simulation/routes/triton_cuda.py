"""Train and replay a two-qubit circuit with Triton on NVIDIA CUDA."""

from ._triton_statevector import train_and_replay


def main() -> None:
    train_and_replay("cuda")


if __name__ == "__main__":
    main()
