"""Copy retained figures and revise displays from saved public/aggregate results."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--old-dir', type=Path, default=ROOT / "paper/figures/validation_20261023_independent")
parser.add_argument('--example-dir', type=Path, default=ROOT / "paper/tables/validation_20261121_worked_example_final")
parser.add_argument('--out', type=Path, default=ROOT / "paper/figures/validation_20261121_reviewed")
args = parser.parse_args()
old = args.old_dir.resolve()
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=False)
records = []
for stem in ("figure1_workflow", "figure3_simulation_recovery", "figure4_public_scale",
             "figure5_search_quality", "figure6_full_hourly"):
    matches = list(old.glob(stem + ".*"))
    if not matches and stem == "figure4_public_scale":
        matches = list(old.glob("figure4_public_surrogate.*"))
    if not matches:
        raise FileNotFoundError(stem)
    for path in matches:
        shutil.copy2(path, out / path.name)
        records.append(dict(source=str(path), output=path.name,
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest(), unchanged=True))
example = args.example_dir.resolve()
for extension in ("png", "svg", "pdf"):
    path = example / f"figure2_worked_example.{extension}"
    shutil.copy2(path, out / path.name)
    records.append(dict(source=str(path), output=path.name,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
tables = ROOT / "paper/tables/validation_20261013"
pairs = pd.read_csv(tables / "historical_table5_device_pairs.csv")
full = pd.read_csv(tables / "historical_table7_full_device_search.csv").iloc[0]
kernel = pd.read_csv(tables / "historical_table6_fixed_kernel.csv").iloc[0]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "svg.fonttype": "none",
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.25), layout="constrained")
offsets = np.linspace(-.06, .06, len(pairs))
for offset, row in zip(offsets, pairs.itertuples()):
    axes[0].plot([offset, 1 + offset], [row.cpu_mixture_sec, row.gpu_mixture_sec], color="#CCCCCC", lw=.7)
for index, (key, color) in enumerate((("cpu_mixture_sec", "#767676"), ("gpu_mixture_sec", "#3775BA"))):
    values = pairs[key].to_numpy()
    axes[0].scatter(index + offsets, values, color=color, s=22)
    axes[0].plot([index - .12, index + .12], [np.median(values)] * 2, color="#222222")
axes[0].set(ylabel="Search time (s)", title="300 stays; three pairs", ylim=(0, pairs[["cpu_mixture_sec", "gpu_mixture_sec"]].to_numpy().max() * 1.15))
for ax, row, keys, ylabel, title in (
    (axes[1], full, ["cpu_mixture_sec", "gpu_mixture_sec"], "Search time (s)", "6,017 stays; one pair"),
    (axes[2], kernel, ["cpu_median_ms", "gpu_median_ms"], "Likelihood + gradient (ms)", "6,017 stays; fixed parameters")):
    ax.bar([0, 1], [row[k] for k in keys], color=["#767676", "#3775BA"], width=.55)
    ax.set(ylabel=ylabel, title=title)
for ax, letter in zip(axes, "abc"):
    ax.set_xticks([0, 1], ["CPU", "GPU"])
    ax.text(-.12, 1.05, letter, transform=ax.transAxes, fontweight="bold", fontsize=10)
    ax.title.set_fontsize(8)
for extension in ("png", "svg", "pdf", "tiff"):
    path = out / f"figure7_device_comparison.{extension}"
    fig.savefig(path, dpi=600 if extension == "tiff" else 240,
                **({"pil_kwargs": {"compression": "tiff_lzw"}} if extension == "tiff" else {}))
    records.append(dict(source="three original aggregate device CSVs", output=path.name,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(), values_unchanged=True))
plt.close(fig)
(out / "FIGURE_PROVENANCE.json").write_text(json.dumps(dict(model_jobs=0, R_jobs=0,
    changes=["Replace redundant BIC difference plot with worked-example outputs", "Figure7a uses zero baseline"],
    files=records), ensure_ascii=False, indent=2), encoding="utf-8")
print(out)
