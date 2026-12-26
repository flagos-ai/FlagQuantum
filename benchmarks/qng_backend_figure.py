"""Aggregate and plot the matched Torch/Triton/JAX QNG benchmark."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

COLORS = {
    "reverse_jacobian": "#0072B2",
    "fused_forward": "#D55E00",
    "jax_forward": "#009E73",
}
LABELS = {
    "reverse_jacobian": "Torch (autograd Jacobian)",
    "fused_forward": "Triton (fused forward tangent)",
    "jax_forward": "JAX (jacfwd)",
}
MARKERS = {"reverse_jacobian": "o", "fused_forward": "s", "jax_forward": "^"}
METHODS = ("reverse_jacobian", "fused_forward", "jax_forward")


def _load(directory: Path) -> list[dict[str, Any]]:
    summary = json.loads((directory / "summary.json").read_text())
    results = []
    for case in summary["cases"]:
        if case["status"] != "completed":
            raise ValueError(f"non-completed case: {case['case']} ({case['status']})")
        result = json.loads((directory / case["result"]).read_text())
        if not result.get("parity", {}).get("passed", False):
            raise ValueError(f"parity failed: {case['case']}")
        results.append(result)
    return results


def _stats(values: list[float]) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=float)
    return float(np.median(array)), float(np.min(array)), float(np.max(array))


def _aggregate(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        workload = result["workload"]
        grouped[(result["method"], workload["qubits"], workload["depth"])].append(
            result
        )
    rows = []
    for (method, qubits, depth), group in sorted(
        grouped.items(), key=lambda item: (item[0][0], item[0][1], item[0][2])
    ):
        metric_medians = [
            float(np.median([step["metric_seconds"] for step in result["trace"]])) * 1e3
            for result in group
        ]
        first = [result["first_call_seconds"] for result in group]
        total = [result["total_measured_seconds"] for result in group]
        targets = [
            result["time_to_target_total_seconds"]
            for result in group
            if result["time_to_target_total_seconds"] is not None
        ]
        row: dict[str, Any] = {
            "method": method,
            "label": LABELS[method],
            "qubits": qubits,
            "depth": depth,
            "parameters": group[0]["parameter_count"],
            "seeds": len(group),
            "metric_ms": _stats(metric_medians)[0],
            "metric_min": _stats(metric_medians)[1],
            "metric_max": _stats(metric_medians)[2],
            "first_s": _stats(first)[0],
            "first_min": _stats(first)[1],
            "first_max": _stats(first)[2],
            "total_s": _stats(total)[0],
            "total_min": _stats(total)[1],
            "total_max": _stats(total)[2],
            "target_s": _stats(targets)[0] if len(targets) == len(group) else None,
            "target_min": _stats(targets)[1] if len(targets) == len(group) else None,
            "target_max": _stats(targets)[2] if len(targets) == len(group) else None,
            "final_error": float(
                np.median([r["final_relative_energy_error"] for r in group])
            ),
            "metric_error_max": max(
                r["parity"].get("metric_max_absolute_error", 0.0) for r in group
            ),
            "direction_error_max": max(
                r["parity"].get("direction_relative_l2_error", 0.0) for r in group
            ),
        }
        rows.append(row)
    return rows


def _workloads(rows: list[dict[str, Any]]) -> list[tuple[int, int]]:
    return sorted({(row["qubits"], row["depth"]) for row in rows})


def _write_table(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "| Workload | Method | Params | Steady metric (ms) | Cold first step (s) | 30-step total (s) | Time to target (s) | Final error | Metric parity max error |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        target = "—" if row["target_s"] is None else f"{row['target_s']:.3f}"
        lines.append(
            f"| {row['qubits']}×{row['depth']} | {row['label']} | {row['parameters']} | "
            f"{row['metric_ms']:.3f} | {row['first_s']:.3f} | {row['total_s']:.3f} | "
            f"{target} | {row['final_error']:.3g} | {row['metric_error_max']:.2g} |"
        )
    path.with_suffix(".md").write_text("\n".join(lines) + "\n")


def _plot(rows: list[dict[str, Any]], path: Path) -> None:
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.bbox": "tight",
        }
    )
    workloads = _workloads(rows)
    x = np.arange(len(workloads))
    lookup = {(row["method"], row["qubits"], row["depth"]): row for row in rows}
    offsets = {"reverse_jacobian": -0.24, "fused_forward": 0.0, "jax_forward": 0.24}
    labels = [f"{q}×{d}" for q, d in workloads]

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 7.4))
    # (a) steady metric
    ax = axes[0, 0]
    for method in METHODS:
        centers = [lookup[(method, q, d)]["metric_ms"] for q, d in workloads]
        lower = [
            lookup[(method, q, d)]["metric_ms"] - lookup[(method, q, d)]["metric_min"]
            for q, d in workloads
        ]
        upper = [
            lookup[(method, q, d)]["metric_max"] - lookup[(method, q, d)]["metric_ms"]
            for q, d in workloads
        ]
        ax.errorbar(
            x + offsets[method],
            centers,
            yerr=[lower, upper],
            marker=MARKERS[method],
            color=COLORS[method],
            linewidth=1.4,
            markersize=5,
            capsize=2,
            label=LABELS[method],
        )
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("HVA: qubits × depth")
    ax.set_ylabel("Metric construction time (ms)")
    ax.set_title("(a) Steady-state QNG metric time")

    # (b) cold start
    ax = axes[0, 1]
    for method in METHODS:
        centers = [lookup[(method, q, d)]["first_s"] for q, d in workloads]
        lower = [
            lookup[(method, q, d)]["first_s"] - lookup[(method, q, d)]["first_min"]
            for q, d in workloads
        ]
        upper = [
            lookup[(method, q, d)]["first_max"] - lookup[(method, q, d)]["first_s"]
            for q, d in workloads
        ]
        ax.errorbar(
            x + offsets[method],
            centers,
            yerr=[lower, upper],
            marker=MARKERS[method],
            color=COLORS[method],
            linewidth=1.4,
            markersize=5,
            capsize=2,
        )
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("HVA: qubits × depth")
    ax.set_ylabel("First QNG step (s)")
    ax.set_title("(b) Cold-start cost")

    # (c) fixed-budget total
    ax = axes[0, 2]
    for method in METHODS:
        centers = [lookup[(method, q, d)]["total_s"] for q, d in workloads]
        lower = [
            lookup[(method, q, d)]["total_s"] - lookup[(method, q, d)]["total_min"]
            for q, d in workloads
        ]
        upper = [
            lookup[(method, q, d)]["total_max"] - lookup[(method, q, d)]["total_s"]
            for q, d in workloads
        ]
        ax.errorbar(
            x + offsets[method],
            centers,
            yerr=[lower, upper],
            marker=MARKERS[method],
            color=COLORS[method],
            linewidth=1.4,
            markersize=5,
            capsize=2,
        )
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("HVA: qubits × depth")
    ax.set_ylabel("Total wall time (s)")
    ax.set_title("(c) Fixed-budget total (30 updates)")

    # (d) time to target, only shapes where every method reached it
    ax = axes[1, 0]
    target_workloads = [
        (q, d)
        for q, d in workloads
        if all(lookup[(method, q, d)]["target_s"] is not None for method in METHODS)
    ]
    tx = np.arange(len(target_workloads))
    width = 0.25
    for index, method in enumerate(METHODS):
        centers = [lookup[(method, q, d)]["target_s"] for q, d in target_workloads]
        lower = [
            lookup[(method, q, d)]["target_s"] - lookup[(method, q, d)]["target_min"]
            for q, d in target_workloads
        ]
        upper = [
            lookup[(method, q, d)]["target_max"] - lookup[(method, q, d)]["target_s"]
            for q, d in target_workloads
        ]
        ax.bar(
            tx + (index - 1) * width,
            centers,
            width=width,
            color=COLORS[method],
            label=LABELS[method],
            alpha=0.88,
            yerr=[lower, upper],
            capsize=2,
        )
    ax.set_yscale("log")
    ax.set_xticks(tx)
    ax.set_xticklabels([f"{q}×{d}" for q, d in target_workloads])
    ax.set_xlabel("HVA: qubits × depth")
    ax.set_ylabel("Time to 1% target (s, total)")
    ax.set_title("(d) Time to energy target")

    # (e) steady metric speedup versus Torch
    ax = axes[1, 1]
    width = 0.34
    for index, method in enumerate(("fused_forward", "jax_forward")):
        speed = [
            lookup[("reverse_jacobian", q, d)]["metric_ms"]
            / lookup[(method, q, d)]["metric_ms"]
            for q, d in workloads
        ]
        ax.bar(
            x + (index - 0.5) * width,
            speed,
            width=width,
            color=COLORS[method],
            label=LABELS[method],
            alpha=0.88,
        )
    ax.axhline(1.0, color="#666666", linestyle="--", linewidth=1)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("HVA: qubits × depth")
    ax.set_ylabel("Speedup vs Torch (metric)")
    ax.set_title("(e) Steady metric speedup")

    # (f) final accuracy match
    ax = axes[1, 2]
    for method in METHODS:
        centers = [lookup[(method, q, d)]["final_error"] for q, d in workloads]
        ax.plot(
            x + offsets[method],
            centers,
            marker=MARKERS[method],
            color=COLORS[method],
            linewidth=1.4,
            markersize=5,
            linestyle="none",
        )
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("HVA: qubits × depth")
    ax.set_ylabel("Final relative energy error")
    ax.set_title("(f) Matched accuracy after 30 updates")

    handles, labels_legend = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels_legend,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.015),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=300)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = _load(args.artifact)
    rows = _aggregate(results)
    args.output.mkdir(parents=True, exist_ok=True)
    _write_table(rows, args.output / "aggregated.csv")
    (args.output / "aggregated.json").write_text(json.dumps(rows, indent=2) + "\n")
    _plot(rows, args.output / "qng_torch_triton_jax_performance")
    (args.output / "caption.txt").write_text(
        "Torch, Triton and JAX quantum natural-gradient geometry on the canonical "
        "bond-resolved-phase HVA (complex64, NVIDIA A800, 30 fixed updates, "
        "three seeds, error bars min-max). (a) steady metric construction only "
        "(excludes shared objective gradient and solve); (b) first QNG step "
        "including compilation; (c) total measured wall time for the fixed "
        "30-step budget; (d) time to 1% relative energy target for the two "
        "workloads reached by every method; (e) steady metric speedup relative "
        "to Torch; (f) final relative energy error after 30 updates. Lower is "
        "better in (a-d,f); higher is better in (e). All parity checks passed.\n"
    )
    print(json.dumps({"rows": len(rows), "workloads": len(_workloads(rows))}))


if __name__ == "__main__":
    main()
