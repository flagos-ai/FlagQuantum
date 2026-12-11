"""Train and replay a two-qubit circuit with Triton on FlagOS."""

from ._triton_statevector import train_and_replay


def main() -> None:
    train_and_replay("flagos")


if __name__ == "__main__":
    main()
