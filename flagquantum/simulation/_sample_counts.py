"""Convert sampled basis indices into batched histograms."""

import torch


def _counts_from_indices(
    samples: torch.Tensor, n_qubits: int, format: str
) -> list[dict[str | int, int]]:
    outputs: list[dict[str | int, int]] = []
    for row in samples:
        unique, counts = torch.unique(row, return_counts=True)
        batch_counts: dict[str | int, int] = {}
        for key, count in zip(unique.tolist(), counts.tolist(), strict=True):
            index = int(key)
            out_key: str | int = index if format == "int" else f"{index:0{n_qubits}b}"
            batch_counts[out_key] = int(count)
        outputs.append(batch_counts)
    return outputs
