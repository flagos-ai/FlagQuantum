"""Submit two batches across a three-slot ring and verify all four replies."""

from flagquantum.compute import realtime as rt
from flagquantum.compute.local.fqlink import Controller, Server


def main() -> None:
    server = Server(slot_count=3)
    server.register("echo", "echo")
    with server:
        controller = Controller(server)
        for start in (0, 2):
            slots = [
                rt.frame_request(
                    rt.RPCHeader(rt.function_id("echo"), 1, i),
                    bytes([i]),
                    slot_size=server.slot_size,
                )
                for i in (start, start + 1)
            ]
            if controller.replay(slots) != [bytes([start]), bytes([start + 1])]:
                raise RuntimeError("replay mismatch")
    print("verified 4 simulated FPGA requests")


if __name__ == "__main__":
    main()
