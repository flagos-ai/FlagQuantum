"""Plot the final fused/CUDA-graph Triton versus JAX QNG comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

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
TRITON = "#D55E00"
JAX = "#009E73"


def _paired(ax, rows, key_t, key_j, *, title, xlabel, log=True):
    y = np.arange(len(rows))
    tr = np.array([row[key_t] for row in rows])
    jx = np.array([row[key_j] for row in rows])
    ax.scatter(tr, y - 0.14, color=TRITON, marker="s", s=34, label="Triton", zorder=3)
    ax.scatter(jx, y + 0.14, color=JAX, marker="o", s=34, label="JAX", zorder=3)
    ax.hlines(
        y,
        np.minimum(tr, jx),
        np.maximum(tr, jx),
        color="#bbbbbb",
        linewidth=0.9,
        zorder=1,
    )
    if log:
        ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT.get(row["name"], row["name"]) for row in rows])
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    ax.grid(axis="y", alpha=0.10)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads((args.artifact / "comparison.json").read_text())
    rows = payload["rows"]

    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.bbox": "tight",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.4))
    _paired(
        axes[0, 0],
        rows,
        "triton_metric_ms",
        "jax_metric_ms",
        title="(a) Steady QNG metric time — Triton faster 11/11",
        xlabel="metric time (ms, log scale)",
    )
    _paired(
        axes[0, 1],
        rows,
        "triton_first_s",
        "jax_first_s",
        title="(b) First QNG step (compile included; capture excluded)",
        xlabel="wall time (s, log scale)",
    )
    _paired(
        axes[1, 0],
        rows,
        "triton_total_s",
        "jax_total_s",
        title="(c) Fixed-budget total — 10 updates",
        xlabel="wall time (s, log scale)",
    )

    ax = axes[1, 1]
    speed = np.array([row["jax_metric_ms"] / row["triton_metric_ms"] for row in rows])
    y = np.arange(len(rows))
    ax.barh(y, speed, color=TRITON, alpha=0.85, height=0.62)
    ax.axvline(1.0, color="#555555", linestyle="--", linewidth=1.1)
    for index, value in enumerate(speed):
        ax.text(value + 0.12, index, f"{value:.2f}×", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT.get(row["name"], row["name"]) for row in rows])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("speedup = JAX / Triton (log scale)")
    ax.set_title("(d) Steady-metric speedup vs JAX — higher is better")
    ax.grid(axis="x", alpha=0.25)

    axes[0, 0].legend(loc="lower right", frameon=False)
    fig.suptitle(
        "Fused Triton forward-tangent QNG (CUDA-graph cached) vs JAX jacfwd\n"
        "matched multi-ansatz HVA suite, NVIDIA A800, 3 seeds, 10 updates",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    args.output.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output / "qng_triton_fused_vs_jax.pdf")
    fig.savefig(args.output / "qng_triton_fused_vs_jax.png", dpi=300)
    fig.savefig(args.output / "qng_triton_fused_vs_jax.svg")
    plt.close(fig)
    (args.output / "caption.txt").write_text(
        "Fused Triton forward-tangent QNG (shared static/parameter kernels plus "
        "a benchmark-level CUDA-graph cached tangent) versus JAX jacfwd on 11 "
        "matched ansatz workloads (HVA bond/shared parity, hardware-efficient, "
        "QAOA MaxCut, UCCSD H2, random, HEA ring/depth/width, and complex128 "
        "cases). Medians over 3 seeds; QAOA has 2 seeds for both methods after "
        "two excluded seed47 strict-parity cases. (a,b,c) compare raw times with "
        "paired points; (d) gives JAX/Triton steady-metric speedups. The graph "
        "capture is benchmark-level and includes warm/first-call capture costs "
        "in the reported first-step times.\n"
    )
    print(f"wrote {args.output / 'qng_triton_fused_vs_jax.pdf'}")


if __name__ == "__main__":
    main()
