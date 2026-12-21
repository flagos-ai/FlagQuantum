"""Fixed paired comparison of node-local protocols and cross-host transports."""

from typing import NamedTuple


class Transport(NamedTuple):
    local: str
    flagcx: bool


BRIDGE = {
    "overlap": Transport("nccl", False),
    "hybrid": Transport("pull", False),
    "flagcx": Transport("pull", True),
    "remote_only": Transport("nccl", True),
    "write": Transport("push", False),
    "write_flagcx": Transport("push", True),
    "deferred_flagcx": Transport("async", True),
    "deferred": Transport("async", False),
}


def bridge_order(writes: bool) -> tuple[str, ...]:
    modes = tuple(BRIDGE) if writes else tuple(BRIDGE)[:4]
    return modes + modes[::-1]


def select_exchange(mode, route, bridge):
    """Attach the inter-host transport only at the two boundary owners."""
    choice = BRIDGE[mode]
    local = choice.local != "nccl"
    if bridge is not None:
        bridge.counters = [0, 0, 0, 0]
        if choice.flagcx:
            return bridge.attach(route) if local else bridge.remote_only(route)
    return route if local else None
