"""Batched finiteness diagnostics shared by tensor-network reverse executors."""

from collections.abc import Iterable

import torch


@torch.no_grad()
def _count_nonfinite_tensors(values: Iterable[torch.Tensor]) -> int:
    """Check small gate tensors together and read one count per device."""
    items = tuple(values)
    if len(items) <= 2 and all(item.device.type == "cpu" for item in items):
        return sum(int(not bool(torch.isfinite(item).all())) for item in items)
    groups: dict[tuple[torch.device, torch.dtype, torch.Size], list[torch.Tensor]] = {}
    flags: dict[torch.device, list[torch.Tensor]] = {}
    for value in items:
        device = value.device
        # A two-qubit gate can have up to eight leading slice members.
        # Larger tensors are scanned without an extra stacked copy.
        if value.layout == torch.strided and value.numel() <= 128:
            groups.setdefault((device, value.dtype, value.shape), []).append(value)
        else:
            flags.setdefault(device, []).append(torch.isfinite(value).all().view(1))
    for (device, _, _), group in groups.items():
        if len(group) == 1:
            flags.setdefault(device, []).append(torch.isfinite(group[0]).all().view(1))
            continue
        width = group[0].numel()
        limit = 16384 // max(1, width)
        for start in range(0, len(group), limit):
            chunk = group[start : start + limit]
            batch = torch.stack(chunk).reshape(len(chunk), width)
            flags.setdefault(device, []).append(torch.isfinite(batch).all(dim=1))
    return sum(int((~torch.cat(parts)).sum().item()) for parts in flags.values())
