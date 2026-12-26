"""Aggregate and plot the multi-ansatz Torch/Triton/JAX QNG suite."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

COLORS = {
    "torch_jacobian": "#0072B2",
    "triton_jvp": "#D55E00",
    "jax_jacfwd": "#009E73",
}
LABELS = {
    "torch_jacobian": "Torch (autograd Jacobian)",
    "triton_jvp": "Triton (generic statevector JVP)",
    "jax_jacfwd": "JAX (jacfwd)",
}
MARKERS = {"torch_jacobian": "o", "triton_jvp": "s", "jax_jacfwd": "^"}
METHODS = ("torch_jacobian", "triton_jvp", "jax_jacfwd")
SHORT = {
    "hva_bond_resolved_phase_n4_d2_c64": "HVA-B 4×2 c64",
    "hva_shared_parity_n4_d2_c64": "HVA-S 4×2 c64",
    "hea_linear_n4_l2_c64": "HEA 4×2 c64",
    "qaoa_ring_n4_p2_c64": "QAOA 4×2 c64",
    "uccsd_h2_n4_e2_c64": "UCCSD H2 c64",
    "random_n4_l3_c64": "Random 4×3 c64",
    "hea_circular_n6_l3_c64": "HEA-ring 6×3 c64",
    "hea_linear_n6_l4_c64": "HEA 6×4 c64",
    "hea_linear_n8_l2_c64": "HEA 8×2 c64",
    "hva_bond_resolved_phase_n4_d2_c128": "HVA-B 4×2 c128",
    "hea_linear_n4_l2_c128": "HEA 4×2 c128",
}


def _stats(values: list[float]) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=float)
    return float(np.median(array)), float(np.min(array)), float(np.max(array))


def _load(directory: Path) -> tuple[list[dict[str, Any]], list[str]]:
    summary = json.loads((directory / "summary.json").read_text())
    out = []
    failures = []
    for case in summary["cases"]:
        if case["status"] != "completed":
            failures.append(case["case"])
            continue
        result = json.loads((directory / case["result"]).read_text())
        if not result.get("parity", {}).get("passed", False):
            failures.append(case["case"])
            continue
        out.append(result)
    return out, failures


def _aggregate(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    order: list[str] = []
    for result in results:
        name = result["workload"]["name"]
        if name not in order:
            order.append(name)
        grouped[(name, result["method"])].append(result)
    rows = []
    for name in order:
        for method in METHODS:
            group = grouped[(name, method)]
            metrics = [
                float(np.median([step["metric_seconds"] for step in result["trace"]]))
                * 1e3
                for result in group
            ]
            first = [result["first_call_seconds"] for result in group]
            total = [result["total_measured_seconds"] for result in group]
            targets = [
                result["time_to_target_total_seconds"]
                for result in group
                if result["time_to_target_total_seconds"] is not None
            ]
            rss = [result["process_peak_rss_bytes"] / 2**20 for result in group]
            parity = [
                result["parity"].get("metric_max_absolute_error", 0.0)
                for result in group
            ]
            row = {
                "name": name,
                "short": SHORT.get(name, name),
                "method": method,
                "label": LABELS[method],
                "family": group[0]["workload"]["family"],
                "qubits": group[0]["workload"]["qubits"],
                "depth": group[0]["workload"]["depth"],
                "precision": group[0]["workload"]["precision"],
                "parameters": group[0]["parameter_count"],
                "seeds": len(group),
                "metric_ms": _stats(metrics)[0],
                "metric_min": _stats(metrics)[1],
                "metric_max": _stats(metrics)[2],
                "first_s": _stats(first)[0],
                "first_min": _stats(first)[1],
                "first_max": _stats(first)[2],
                "total_s": _stats(total)[0],
                "total_min": _stats(total)[1],
                "total_max": _stats(total)[2],
                "target_s": _stats(targets)[0] if len(targets) == len(group) else None,
                "target_min": _stats(targets)[1]
                if len(targets) == len(group)
                else None,
                "target_max": _stats(targets)[2]
                if len(targets) == len(group)
                else None,
                "rss_mib": _stats(rss)[0],
                "rss_min": _stats(rss)[1],
                "rss_max": _stats(rss)[2],
                "parity_max": max(parity),
                "final_error": float(
                    np.median(
                        [result["final_relative_energy_error"] for result in group]
                    )
                ),
            }
            rows.append(row)
    return rows


def _write_table(rows: list[dict[str, Any]], path: Path) -> None:
    fields = list(rows[0])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "| Ansatz | params | Method | Steady metric ms | Cold first s | 10-step total s | Time to target s | Peak RSS MiB | Parity max |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        target = "—" if row["target_s"] is None else f"{row['target_s']:.3f}"
        lines.append(
            f"| {row['short']} | {row['parameters']} | {row['label']} | {row['metric_ms']:.3f} | "
            f"{row['first_s']:.3f} | {row['total_s']:.3f} | {target} | "
            f"{row['rss_mib']:.0f} | {row['parity_max']:.2g} |"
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
            "xtick.labelsize": 7.5,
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
    names = []
    for row in rows:
        if row["name"] not in names:
            names.append(row["name"])
    x = np.arange(len(names))
    lookup = {(row["name"], row["method"]): row for row in rows}
    short = [SHORT.get(name, name) for name in names]
    offsets = {"torch_jacobian": -0.24, "triton_jvp": 0.0, "jax_jacfwd": 0.24}

    fig, axes = plt.subplots(2, 3, figsize=(18.0, 8.6))

    def series(ax, field: str, min_field: str, max_field: str, title: str, ylabel: str):
        for method in METHODS:
            centers = [lookup[(name, method)][field] for name in names]
            lower = [
                lookup[(name, method)][field] - lookup[(name, method)][min_field]
                for name in names
            ]
            upper = [
                lookup[(name, method)][max_field] - lookup[(name, method)][field]
                for name in names
            ]
            ax.errorbar(
                x + offsets[method],
                centers,
                yerr=[lower, upper],
                marker=MARKERS[method],
                color=COLORS[method],
                linewidth=1.2,
                markersize=4,
                capsize=2,
                label=LABELS[method],
            )
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(short, rotation=28, ha="right")
        ax.set_xlabel("Ansatz / precision")
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    series(
        axes[0, 0],
        "metric_ms",
        "metric_min",
        "metric_max",
        "(a) Steady metric construction",
        "Metric time (ms)",
    )
    series(
        axes[0, 1],
        "first_s",
        "first_min",
        "first_max",
        "(b) Cold-start QNG step",
        "First step (s)",
    )
    series(
        axes[0, 2],
        "total_s",
        "total_min",
        "total_max",
        "(c) Fixed-budget total (10 updates)",
        "Total wall (s)",
    )

    ax = axes[1, 0]
    for method in METHODS:
        values = [lookup[(name, method)]["target_s"] for name in names]
        valid = [i for i, value in enumerate(values) if value is not None]
        if valid:
            ax.plot(
                np.asarray(valid) + offsets[method],
                [values[i] for i in valid],
                marker=MARKERS[method],
                color=COLORS[method],
                linestyle="none",
                markersize=4,
                label=LABELS[method],
            )
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(short, rotation=28, ha="right")
    ax.set_xlabel("Ansatz / precision")
    ax.set_ylabel("Time to 1% target (s)")
    ax.set_title("(d) Time to energy target (reached cases only)")

    series(
        axes[1, 1],
        "rss_mib",
        "rss_min",
        "rss_max",
        "(e) Peak process RSS",
        "Peak RSS (MiB)",
    )

    ax = axes[1, 2]
    for method in METHODS:
        values = [max(lookup[(name, method)]["parity_max"], 1e-12) for name in names]
        ax.plot(
            x + offsets[method],
            values,
            marker=MARKERS[method],
            color=COLORS[method],
            linewidth=1.2,
            markersize=4,
            label=LABELS[method],
        )
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(short, rotation=28, ha="right")
    ax.set_xlabel("Ansatz / precision")
    ax.set_ylabel("Metric max abs error")
    ax.set_title("(f) Independent parity check")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.01),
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
    results, failures = _load(args.artifact)
    if not results:
        raise ValueError("no completed parity-passing results")
    rows = _aggregate(results)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "failed_cases.json").write_text(
        json.dumps(failures, indent=2) + "\n"
    )
    _write_table(rows, args.output / "aggregated.csv")
    (args.output / "aggregated.json").write_text(json.dumps(rows, indent=2) + "\n")
    _plot(rows, args.output / "qng_multi_ansatz_comparison")
    caption = (
        "Multi-ansatz matched Torch/Triton/JAX QNG geometry (complex64 except marked "
        "c128; NVIDIA A800; 10 fixed updates; three seeds; medians with min-max "
        "error bars). (a) steady metric construction only; (b) first QNG step "
        "including compilation; (c) total measured wall time for the 10-step "
        "fixed budget; (d) time to the 1% relative energy target where every "
        "method reached it; (e) peak host process RSS; (f) maximum absolute "
        "metric error against the independent complex128 finite-difference "
        "reference. Lower is better in (a-c,e,f); higher is better in (d). "
        "Triton is the generic statevector JVP path for non-HVA ansatze; it is "
        "not the fused HVA forward-tangent kernel.\n"
    )
    if failures:
        caption += (
            " Strict parity failures were excluded from the plotted aggregates: "
            + ", ".join(failures)
            + ".\n"
        )
    (args.output / "caption.txt").write_text(caption)
    print(json.dumps({"rows": len(rows), "results": len(results), "failed": failures}))


if __name__ == "__main__":
    main()
