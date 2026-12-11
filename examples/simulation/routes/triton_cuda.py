"""Train and replay a two-qubit circuit with Triton on NVIDIA CUDA."""

from .triton_flagos import main as _train_and_replay


def main() -> None:
    _train_and_replay("cuda")


if __name__ == "__main__":
    main()
