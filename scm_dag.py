"""Longitudinal structural causal model for occupational heat strain."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


WEATHER = ("T_a", "RH", "R_s", "v")
INTERVENTIONS = ("work_rest", "shift_start", "acclimatization", "staffing")
MEDIATORS = ("core_temp_PSI", "heart_rate_drift", "dehydration")
OUTCOMES = ("heat_illness", "acute_injury")

# A compact time-indexed DAG template. Each set of edges is repeated over t;
# the final three edges express longitudinal feedback into the next period.
SCM_DAG = {
    "W_t": ("M_t", "Y_t"),
    "A_t": ("M_t", "Y_t"),
    "C_t": ("A_t", "M_t", "Y_t"),
    "M_t": ("Y_t", "A_t+1", "C_t+1", "M_t+1"),
    "Y_t": (),
    "W_t+1": ("M_t+1", "Y_t+1"),
    "A_t+1": ("M_t+1", "Y_t+1"),
    "C_t+1": ("A_t+1", "M_t+1", "Y_t+1"),
    "M_t+1": ("Y_t+1",),
    "Y_t+1": (),
}


def draw_dag(output_path: str | Path = "results/figures/heat_strain_dag.png") -> Path:
    """Draw the longitudinal DAG without requiring a graph-layout package."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13, 5.5))
    positions = {
        "Wₜ": (0.06, 0.78),
        "Cₜ": (0.06, 0.32),
        "Aₜ": (0.31, 0.32),
        "Mₜ": (0.53, 0.72),
        "Yₜ": (0.76, 0.72),
        "Cₜ₊₁": (0.38, 0.05),
        "Aₜ₊₁": (0.62, 0.05),
        "Mₜ₊₁": (0.82, 0.32),
        "Yₜ₊₁": (0.98, 0.32),
    }
    labels = {
        "Wₜ": "Weather Wₜ\nTₐ, RH, Rₛ, v",
        "Cₜ": "Task / worker\ncontext Cₜ",
        "Aₜ": "Organizational\npolicy Aₜ",
        "Mₜ": "Physiological\nstrain Mₜ",
        "Yₜ": "Illness / injury\nYₜ",
        "Cₜ₊₁": "Next task /\ncontext Cₜ₊₁",
        "Aₜ₊₁": "Next policy\nAₜ₊₁",
        "Mₜ₊₁": "Next strain\nMₜ₊₁",
        "Yₜ₊₁": "Next outcome\nYₜ₊₁",
    }
    for node, (x, y) in positions.items():
        ax.text(
            x,
            y,
            labels[node],
            ha="center",
            va="center",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.45", "fc": "#e8f1f8", "ec": "#31556f"},
            transform=ax.transAxes,
        )
    edges = (
        ("Wₜ", "Mₜ"), ("Wₜ", "Yₜ"), ("Cₜ", "Aₜ"), ("Cₜ", "Mₜ"),
        ("Cₜ", "Yₜ"), ("Aₜ", "Mₜ"), ("Aₜ", "Yₜ"), ("Mₜ", "Yₜ"),
        ("Mₜ", "Cₜ₊₁"), ("Mₜ", "Aₜ₊₁"), ("Mₜ", "Mₜ₊₁"),
        ("Cₜ₊₁", "Aₜ₊₁"), ("Cₜ₊₁", "Mₜ₊₁"), ("Aₜ₊₁", "Mₜ₊₁"),
        ("Mₜ₊₁", "Yₜ₊₁"),
    )
    for source, target in edges:
        x1, y1 = positions[source]
        x2, y2 = positions[target]
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            xycoords=ax.transAxes,
            textcoords=ax.transAxes,
            arrowprops={"arrowstyle": "->", "color": "#647887", "lw": 1.1, "shrinkA": 28, "shrinkB": 29},
        )
    ax.text(
        0.5,
        0.96,
        "Longitudinal SCM (time-varying confounding and strain → later assignment feedback)",
        ha="center",
        va="top",
        transform=ax.transAxes,
        fontsize=12,
        weight="bold",
    )
    ax.text(
        0.5,
        0.88,
        "Mₜ includes core temperature / PSI, heart-rate drift, and dehydration; Aₜ components are separately modifiable.",
        ha="center",
        va="top",
        transform=ax.transAxes,
        fontsize=9,
    )
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output


if __name__ == "__main__":
    print(draw_dag())
