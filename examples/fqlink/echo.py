"""Send one binary request across a process boundary."""

import argparse

from flagquantum.compute.local.fqlink import Controller, Server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    server = Server(device=parser.parse_args().device)
    server.register("echo", "echo")
    with server:
        print(Controller(server).call("echo", b"hello", request_id=1))


if __name__ == "__main__":
    main()
