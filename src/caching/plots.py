"""Vector (PDF) figures for the report, drawn from the experiment CSVs.

    python -m caching.experiments --out results    # writes the CSVs
    python -m caching.plots --results results --out figures

Writes three figures, each about the width of a LaTeX text column:

* ``fig_lookahead.pdf``  LRU-LA(ℓ) on the cycle over k+1 pages, and weak vs
  strong lookahead on the trace that repeats every request ℓ+1 times.
* ``fig_error.pdf``      Blind oracle and Predictive Marker under early-only
  and late-only noise on the working-set trace.
* ``fig_hybrid.pdf``     Predictive Marker, LRU-LA(3) and Hybrid(3) under
  two-sided noise on the working-set and Zipf traces.

Error bars are one sample standard deviation over the seeds (the " sd"
columns). Most are smaller than the markers.
"""

from __future__ import annotations

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, INK, INK2 = "#9a9a9a", "#191919", "#666666"

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "lines.linewidth": 1.5,
        "lines.markersize": 4,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)

WIDTH = 6.3  # inches, a full text column


def read(results: str, name: str) -> list[dict]:
    with open(os.path.join(results, f"{name}.csv"), newline="") as f:
        return list(csv.DictReader(f))


def col(rows, key) -> list[float]:
    return [float(r[key]) for r in rows]


def sigma_axis(ax, sigmas) -> list[int]:
    """σ = 0 cannot sit on a log axis, so σ is plotted at evenly spaced positions."""
    x = list(range(len(sigmas)))
    ax.set_xticks(x, [str(int(float(s))) for s in sigmas])
    ax.set_xlabel(r"noise scale $\sigma$")
    return x


def fig_lookahead(results: str, out: str) -> str:
    la = [r for r in read(results, "2_lookahead") if r["trace"] == "cyclic(k+1)"]
    ws = read(results, "2b_weak_vs_strong")
    k = int(la[0]["k"])
    ell = [int(r["ell"]) for r in la]

    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.3), constrained_layout=True)

    a.plot(ell, [k - e for e in ell], color=GRAY, ls="--", lw=1, label=r"bound $k-\ell$")
    a.plot(ell, [k / (e + 1) for e in ell], color=ORANGE, ls=":", lw=1.5, label=r"$k/(\ell+1)$")
    a.plot(ell, col(la, "LRU-LA/OPT"), color=BLUE, marker="o", lw=0, label="LRU-LA measured")
    a.set_xlabel(r"strong lookahead $\ell$")
    a.set_ylabel("faults / OPT")
    a.set_title(f"(a) cycle over $k+1$ pages, $k={k}$", loc="left")
    a.set_ylim(0, k + 0.5)
    a.legend(loc="upper right")

    e2 = [int(r["ell"]) for r in ws]
    b.plot(e2, col(ws, "weak LRU-LA/OPT"), color=ORANGE, marker="s", ls="--", label="weak window (= LRU)")
    b.plot(e2, col(ws, "strong LRU-LA/OPT"), color=BLUE, marker="o", label="strong window")
    b.plot(e2, col(ws, "bound strong"), color=GRAY, ls="--", lw=1, label=r"bound $k-\ell$")
    b.set_xlabel(r"lookahead $\ell$")
    b.set_title(r"(b) every request repeated $\ell+1$ times", loc="left")
    b.set_ylim(0, k + 0.5)
    b.set_xticks(e2)
    b.legend(loc="upper right", bbox_to_anchor=(1.0, 0.9))

    path = os.path.join(out, "fig_lookahead.pdf")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_error(results: str, out: str, trace: str = "working-set") -> str:
    rows = [r for r in read(results, "3_prediction_error") if r["trace"] == trace]
    early = [r for r in rows if r["error"] == "early"]
    late = [r for r in rows if r["error"] == "late"]

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.3), sharey=True, constrained_layout=True)
    for ax, alg, title in zip(axes, ("BlindOracle", "PredictiveMarker"), ("(a) blind oracle", "(b) Predictive Marker")):
        x = sigma_axis(ax, [r["sigma"] for r in early])
        ax.axhline(float(rows[0]["LRU"]), color=GRAY, ls="--", lw=1)
        ax.text(x[0], float(rows[0]["LRU"]) + 0.05, "LRU", color=INK2, fontsize=7, va="bottom")
        ax.errorbar(x, col(early, alg), yerr=col(early, f"{alg} sd"), color=BLUE, marker="o",
                    capsize=2, label=r"early only ($\eta^-$)")
        ax.errorbar(x, col(late, alg), yerr=col(late, f"{alg} sd"), color=ORANGE, marker="s", ls="--",
                    capsize=2, label=r"late only ($\eta^+$)")
        ax.set_title(f"{title}, {trace} trace", loc="left")
    axes[0].set_ylabel("faults / OPT")
    axes[0].set_ylim(0.8, None)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0.0, 0.92))

    path = os.path.join(out, "fig_error.pdf")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_hybrid(results: str, out: str, ell: int = 3) -> str:
    rows = [r for r in read(results, "4_hybrid") if int(r["ell"]) == ell]
    traces = list(dict.fromkeys(r["trace"] for r in rows))

    fig, axes = plt.subplots(1, len(traces), figsize=(WIDTH, 2.3), constrained_layout=True)
    for i, (ax, trace) in enumerate(zip(axes, traces)):
        sub = [r for r in rows if r["trace"] == trace]
        x = sigma_axis(ax, [r["sigma"] for r in sub])
        ax.plot(x, col(sub, "LRU-LA"), color=GRAY, ls="--", lw=1.5, label=f"LRU-LA({ell})")
        ax.errorbar(x, col(sub, "PredictiveMarker"), yerr=col(sub, "PredictiveMarker sd"), color=ORANGE,
                    marker="s", ls="--", capsize=2, label="Predictive Marker")
        ax.errorbar(x, col(sub, "Hybrid"), yerr=col(sub, "Hybrid sd"), color=BLUE, marker="o",
                    capsize=2, label=f"Hybrid({ell})")
        ax.set_title(f"({'ab'[i]}) {trace} trace, $\\ell={ell}$", loc="left")
        if i == 0:
            ax.set_ylabel("faults / OPT")
            ax.legend(loc="lower right")

    path = os.path.join(out, "fig_hybrid.pdf")
    fig.savefig(path)
    plt.close(fig)
    return path


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="results", help="directory with the experiment CSVs")
    parser.add_argument("--out", default="figures", help="directory for the PDF figures")
    args = parser.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    for make in (fig_lookahead, fig_error, fig_hybrid):
        print(make(args.results, args.out))


if __name__ == "__main__":
    main()
