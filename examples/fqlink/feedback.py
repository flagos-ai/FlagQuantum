"""Classical one-bit feedback with two simulated readout errors."""

from flagquantum.compute import realtime as rt
from flagquantum.compute.local.fqlink import Controller, Server


def main() -> None:
    schema = rt.HandlerSchema(
        args=(rt.TypeDescriptor(rt.PayloadType.BIT_PACKED, 1, 5),),
        results=(rt.TypeDescriptor(rt.PayloadType.UINT8, 1),),
    )
    server = Server()
    server.register("majority_decode", "majority_vote")
    state = 1
    with server:
        controller = Controller(server)
        for step, disturbance in enumerate((0, 1, 0)):
            state ^= disturbance
            samples = tuple(state ^ error for error in (0, 1, 0, 0, 1))
            result = controller.call(
                "majority_decode",
                rt.encode_arguments(schema, (samples,)),
                request_id=step,
            )
            if result not in (b"\x00", b"\x01"):
                raise ValueError("invalid feedback bit")
            state ^= result[0]
            print(f"round={step} state={state}")


if __name__ == "__main__":
    main()
