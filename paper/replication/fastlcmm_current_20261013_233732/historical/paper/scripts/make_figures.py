from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tables"
OUT = ROOT / "figures"

COLORS = {
    "ink": "#263238",
    "muted": "#607D8B",
    "fast": "#2878B5",
    "r": "#8C8C8C",
    "accent": "#E07A5F",
    "good": "#4C956C",
    "pale": "#EAF1F5",
}

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 8,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)


def read_csv(name: str) -> list[dict[str, str]]:
    with (TABLES / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def panel(ax: plt.Axes, label: str) -> None:
    ax.text(-0.12, 1.08, label, transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")


def save(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext, kwargs in {
        "svg": {},
        "pdf": {},
        "png": {"dpi": 300},
        "tiff": {"dpi": 600},
    }.items():
        fig.savefig(OUT / f"{stem}.{ext}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


def box(ax: plt.Axes, xy: tuple[float, float], width: float, height: float, title: str, body: str, color: str) -> None:
    patch = FancyBboxPatch(xy, width, height, boxstyle="round,pad=0.012,rounding_size=0.018", fc="white", ec=color, lw=1.2)
    ax.add_patch(patch)
    ax.text(xy[0] + 0.025, xy[1] + height - 0.055, title, weight="bold", color=color, va="top", fontsize=8)
    ax.text(xy[0] + 0.025, xy[1] + height - 0.12, body, color=COLORS["ink"], va="top", fontsize=5.8, linespacing=1.12)


def figure1() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.20, 2.55), gridspec_kw={"width_ratios": [1.05, 1.25, 0.9]})
    for ax in axes:
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax = axes[0]; panel(ax, "a")
    box(ax, (0.05, 0.62), 0.9, 0.25, "Longitudinal input", "Irregular repeated measures\nsubject ID + time + markers", COLORS["muted"])
    box(ax, (0.05, 0.22), 0.9, 0.25, "Likelihood-based LCMM", "Class-specific fixed effects\nrandom effects + posterior classes", COLORS["fast"])
    ax.annotate("", (0.5, 0.52), (0.5, 0.61), arrowprops={"arrowstyle": "-|>", "color": COLORS["ink"]})
    ax = axes[1]; panel(ax, "b")
    box(
        ax,
        (0.16, 0.70),
        0.68,
        0.20,
        "Reproducible starts",
        "Seeded CPU float64 stream\n5-strategy diversified cycle",
        COLORS["good"],
    )
    box(ax, (0.16, 0.40), 0.68, 0.20, "Tensor likelihood", "Vectorized subjects/classes\nautodiff on CPU or CUDA", COLORS["fast"])
    box(ax, (0.16, 0.10), 0.68, 0.20, "Auditable selection", "Per-start logLik and convergence\nclass proportions and errors", COLORS["accent"])
    ax.annotate("", (0.5, 0.61), (0.5, 0.69), arrowprops={"arrowstyle": "-|>", "color": COLORS["ink"]})
    ax.annotate("", (0.5, 0.31), (0.5, 0.39), arrowprops={"arrowstyle": "-|>", "color": COLORS["ink"]})
    ax = axes[2]; panel(ax, "c")
    ax.text(0.05, 0.83, "Implemented scope", weight="bold", fontsize=8, color=COLORS["fast"])
    items = ["Gaussian HLME", "single-marker LCMM links", "continuous multivariate LCMM", "CPU/CUDA + explicit dtype", "posterior probabilities"]
    for i, item in enumerate(items):
        ax.text(0.08, 0.70 - i * 0.105, "\u2022 " + item, color=COLORS["ink"], fontsize=6.8)
    ax.axhline(0.22, xmin=0.05, xmax=0.95, color=COLORS["pale"], lw=1.5)
    ax.text(0.05, 0.14, "Not the full R lcmm feature set", color=COLORS["accent"], fontsize=6.8, weight="bold")
    fig.subplots_adjust(left=0.04, right=0.99, top=0.92, bottom=0.08, wspace=0.24)
    save(fig, "figure1_workflow")


def figure2() -> None:
    rows = read_csv("table_r_lcmm_k2.csv")
    labels = [r["Method"].replace("hlme_", "").replace("lcmm_", "").replace("mult_linear_", "mult-") for r in rows]
    y = np.arange(len(rows))
    ari = np.array([float(r["Aligned vs R"]) for r in rows])
    dbic = np.abs([float(r["Delta BIC (Fast-R)"]) for r in rows])
    ratio = np.array([float(r["R time (s)"]) / float(r["Fast time (s)"]) for r in rows])
    colors = [COLORS["good"] if r["Validation status"] == "strict_pass" else COLORS["accent"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(7.20, 3.65), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    ax = axes[0]; panel(ax, "a"); ax.barh(y, ari, color=colors, height=0.65); ax.set_yticks(y, labels); ax.invert_yaxis(); ax.set_xlim(0.95, 1.002); ax.set_xlabel("Aligned agreement vs R"); ax.axvline(1, color=COLORS["ink"], lw=0.7)
    ax = axes[1]; panel(ax, "b"); ax.barh(y, dbic, color=colors, height=0.65); ax.invert_yaxis(); ax.set_yticks([]); ax.set_xscale("symlog", linthresh=0.02); ax.set_xlabel("|\u0394BIC| (Fast \u2212 R)")
    ax = axes[2]; panel(ax, "c"); ax.barh(y, ratio, color=colors, height=0.65); ax.invert_yaxis(); ax.set_yticks([]); ax.axvline(1, color=COLORS["ink"], lw=0.8, ls="--"); ax.set_xlabel("Runtime ratio (R / Fast)")
    handles = [mpl.patches.Patch(color=COLORS["good"], label="Strict numerical parity"), mpl.patches.Patch(color=COLORS["accent"], label="Qualified interpretation")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.58, 1.015), ncol=2, fontsize=6.5)
    fig.subplots_adjust(left=0.19, right=0.99, top=0.88, bottom=0.14, wspace=0.18)
    save(fig, "figure2_r_reference")


def figure3() -> None:
    matrix = read_csv("table_fastlcmm_true_k_matrix.csv")
    truth = read_csv("table_simulation_truth_recovery.csv")
    ks = [2, 3, 4, 5]; families = ["single", "multi"]
    conv = np.zeros((2, 4)); ari = np.zeros((2, 4))
    for row in matrix:
        i, j = families.index(row["Family"]), ks.index(int(row["True K"]))
        a, b = row["Converged"].split("/"); conv[i, j] = int(a) / int(b)
        ari[i, j] = float(row["ARI range"].split("-")[0])
    fig, axes = plt.subplots(1, 3, figsize=(7.20, 2.65), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    for ax, data, title, label in [(axes[0], conv, "Convergence fraction", "a"), (axes[1], ari, "Minimum ARI", "b")]:
        panel(ax, label); im=ax.imshow(data, vmin=0, vmax=1, cmap=mpl.colors.LinearSegmentedColormap.from_list("fast", ["#F5E3DD", "#DCEBF2", COLORS["fast"]]), aspect="auto")
        ax.set_xticks(range(4), ks); ax.set_yticks(range(2), ["Single-marker", "Multivariate"]); ax.set_xlabel("True K"); ax.set_title(title, pad=8)
        for i in range(2):
            for j in range(4): ax.text(j, i, f"{data[i,j]:.2f}", ha="center", va="center", color="white" if data[i,j] > .82 else COLORS["ink"], fontsize=7)
    ax=axes[2]; panel(ax, "c")
    x=np.arange(len(truth)); selected=[int(r["BIC selected true K"].split("/")[0]) for r in truth]; total=[int(r["Datasets"]) for r in truth]
    perfect_ari = []
    for row, n_datasets in zip(truth, total):
        ari_low, ari_high = (float(value) for value in row["ARI range"].split("-"))
        if np.isclose(ari_low, 1.0) and np.isclose(ari_high, 1.0):
            perfect_ari.append(n_datasets)
        elif ari_high < 1.0:
            perfect_ari.append(0)
        else:
            raise ValueError("ARI range does not identify the number of perfect-recovery datasets")
    ax.bar(x-0.17, selected, 0.34, color=COLORS["fast"], label="BIC selected true K"); ax.bar(x+0.17, perfect_ari, 0.34, facecolor="white", edgecolor=COLORS["good"], lw=1.2, label="Selected-model ARI = 1")
    ax.set_xticks(x, [f"K={r['True K']}" for r in truth]); ax.set_ylim(0, 3.65); ax.set_yticks([0,1,2,3]); ax.set_ylabel("Datasets (n=3 per K)"); ax.set_title("Hidden-label four-marker recovery", pad=8); ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.02), fontsize=6.2, ncol=1)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.88, bottom=0.17, wspace=0.42)
    save(fig, "figure3_validation")


def figure4() -> None:
    rows=read_csv("table_icu_core4_scalability.csv"); ks=np.array([int(r["K"]) for r in rows]); elapsed=np.array([float(r["Elapsed (s)"]) for r in rows]); bic=np.array([float(r["BIC"]) for r in rows]); pp=np.array([float(r["Average posterior"]) for r in rows]); mins=np.array([min(map(int,r["Class counts"].split("/"))) for r in rows])
    fig, axes=plt.subplots(1,3,figsize=(7.20,2.65))
    ax=axes[0]; panel(ax,"a"); ax.plot(ks,elapsed,"o-",color=COLORS["fast"],lw=1.5); ax.set_ylabel("Elapsed time (s)"); ax.set_xlabel("Number of classes (K)"); ax.set_xticks(ks)
    ax=axes[1]; panel(ax,"b"); ax.plot(ks,bic/1e6,"o-",color=COLORS["accent"],lw=1.5); ax.set_ylabel("BIC (\xd710\u2076)"); ax.set_xlabel("Number of classes (K)"); ax.set_xticks(ks)
    ax=axes[2]; panel(ax,"c"); ax.plot(ks,pp,"o-",color=COLORS["good"],lw=1.5,label="Average max posterior"); ax.set_ylabel("Average max posterior"); ax.set_ylim(.9,1.0); ax.set_xlabel("Number of classes (K)"); ax.set_xticks(ks); ax2=ax.twinx(); ax2.plot(ks,mins,"s--",color=COLORS["muted"],lw=1,label="Minimum class size"); ax2.set_ylabel("Minimum class size")
    lines=ax.get_lines()+ax2.get_lines(); ax.legend(lines,[l.get_label() for l in lines],loc="lower center",bbox_to_anchor=(0.5,1.02),fontsize=6.1)
    fig.suptitle("Four-marker ICU feasibility: 6,017 subjects and 237,249 rows", y=1.01, fontsize=8.5, weight="bold")
    fig.subplots_adjust(left=0.08,right=0.94,top=0.78,bottom=0.19,wspace=0.48)
    save(fig,"figure4_icu_scalability")


if __name__ == "__main__":
    figure1(); figure2(); figure3(); figure4()
    print(f"Figures written to {OUT}")
