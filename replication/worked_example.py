"""Public multivariate example: generate input, fit explicitly, or display saved fits.

No fitting happens unless --fit is supplied. --saved-dir reads only the author's
previously verified public synthetic states, with input/source/state checks.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd


def make_example_data(seed=88403):
    """Two observed markers at five times; generating labels are never returned."""
    rng = np.random.default_rng(seed)
    n, visits = 60, 5
    groups = np.zeros(n)
    groups[:n // 2] = 1
    rng.shuffle(groups)
    time_values = np.tile(np.linspace(0, 1, visits), n)
    latent = np.repeat(1.5 * groups + rng.normal(0, .6, n), visits) + .7 * time_values
    y1 = 1.2 + .9 * latent + rng.normal(0, .35, n * visits)
    y2 = -.4 + 1.3 * latent + rng.normal(0, .45, n * visits)
    return pd.DataFrame({"ID": np.repeat(np.arange(n), visits), "Time": time_values,
                         "Y": y1, "Y2": 100 / (1 + np.exp(-y2))})


def fit_example(data):
    from fast_lcmm import multlcmm
    settings = dict(data=data, fixed="Y + Y2 ~ Time + I(Time^2)", subject="ID",
                    random="~ 1", link=["linear", "beta"], device="cpu",
                    dtype="float64", seed=88691, maxiter=80, verbose=False)
    m1 = multlcmm(ng=1, rep=1, **settings)
    m2 = multlcmm(ng=2, B=m1, rep=5, search_branches=2, **settings)
    m3 = multlcmm(ng=3, B=m2, rep=5, search_branches=2, **settings)
    return [m1, m2, m3]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def load_checked_states(folder, data):
    import torch
    release = json.loads((ROOT / "replication/CURRENT_RELEASE_SOURCE.json").read_text())
    expected = {Path(name).name: digest for name, digest in release["engine_sha256"].items()}
    for relative, digest in release["engine_sha256"].items():
        if sha(ROOT / relative) != digest:
            raise ValueError("Current source differs from the declared release: " + relative)
    models, provenance = [], []
    for name in ("beta_control_K1", "beta_control_mode_K2", "beta_control_mode_K3"):
        case = folder / name
        context = json.loads((case / "CONTEXT.json").read_text())
        record = json.loads((case / "RESULT.json").read_text())
        got = {Path(p).name: h for p, h in context["engine_sha256"].items()}
        if got != expected:
            raise ValueError("Saved fit source differs: " + name)
        state = case / "fitted_result.pt"
        if sha(state) != record["result_sha256"]:
            raise ValueError("Saved fit checksum differs: " + name)
        original = Path(context["input_path"])
        if sha(original) != context["input_sha256"]:
            raise ValueError("Saved input checksum differs")
        original_data = pd.read_csv(original)
        if list(data.columns) != list(original_data.columns) or not np.allclose(
                data.to_numpy(), original_data.to_numpy(), atol=1e-12, rtol=1e-12):
            raise ValueError("Generated example differs from the original public input")
        # These are explicitly supplied local, checked states, never remote files.
        model = torch.load(state, map_location="cpu", weights_only=False)
        if model.conv != 1 or abs(model.BIC - record["BIC"]) > 1e-9:
            raise ValueError("Saved result and output disagree")
        models.append(model)
        provenance.append(dict(case=name, state_sha256=sha(state),
                               original_input_sha256=context["input_sha256"],
                               original_fit_seconds=record["fit_elapsed_sec"]))
    return models, provenance


def export_example(data, models, out):
    import torch
    from fast_lcmm import summarytable
    from fast_lcmm._state import restore_model
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = summarytable(*models)
    table.to_csv(out / "model_comparison.csv", index=False)
    selected = models[1]  # Explicit K=2 illustration; BIC selection is reported separately.
    stream = io.StringIO()
    with redirect_stdout(stream):
        selected.summary()
    (out / "summary_K2.txt").write_text(stream.getvalue(), encoding="utf-8")
    write(out / "link_parameters_K2.json", selected.link_params)
    pd.DataFrame(selected.latent_fixef, index=[f"class{k+1}" for k in range(selected.ng)],
                 columns=[f"time_power_{d}" for d in range(selected.latent_fixef.shape[1])]).to_csv(
                     out / "latent_coefficients_K2.csv")
    selected.pprob.to_csv(out / "posterior_K2.csv", index=False, float_format="%.17g")
    diagnostics = pd.DataFrame(selected.rep_diagnostics)
    diagnostics["reported_loglik"] = [row.get("final_loglik", row.get("loglik", np.nan))
                                      for row in selected.rep_diagnostics]
    columns = [c for c in ("rep", "start_strategy", "initial_loglik", "reported_loglik",
                          "max_abs_score", "conv", "verified_converged") if c in diagnostics]
    diagnostics[columns].to_csv(out / "start_diagnostics_K2.csv", index=False)
    probability_columns = [f"prob_class{k+1}" for k in range(selected.ng)]
    probs = selected.pprob[probability_columns].to_numpy()
    counts = np.bincount(selected.assigned_class, minlength=selected.ng)
    average = np.vstack([probs[selected.assigned_class == k].mean(axis=0)
                         for k in range(selected.ng)])
    class_table = pd.DataFrame(average, columns=probability_columns)
    class_table.insert(0, "class", np.arange(1, selected.ng + 1))
    class_table.insert(1, "n", counts)
    class_table.to_csv(out / "classification_K2.csv", index=False)
    settings = dict(figure_dpi=240, font_family="DejaVu Sans")
    plt.rcParams.update({"font.family": settings["font_family"], "font.size": 8,
                         "axes.spines.right": False, "axes.spines.top": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    model = restore_model(selected, dtype=torch.float64)
    times = np.linspace(0, 1, 101)
    design = np.column_stack([np.ones(len(times))] + [
        (times / selected._time_scale) ** power for power in range(1, selected._degree + 1)])
    latent = design @ selected.latent_fixef.T
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 4.7), layout="constrained")
    colors = ("#3775BA", "#B86B35")
    for k in range(selected.ng):
        axes[0, 0].plot(times, latent[:, k], color=colors[k], label=f"Class {k+1}")
    axes[0, 0].set(xlabel="Time", ylabel="Latent location (b = 0)")
    axes[0, 0].legend(fontsize=7)
    curve_records = []
    for marker_index, marker in enumerate(selected.outcomes):
        link = model.link_fns[marker_index]
        with torch.no_grad():
            inverse = link.inverse(torch.as_tensor(latent, dtype=torch.float64)).numpy()
            observed = np.linspace(data[marker].min(), data[marker].max(), 101)
            transformed = link(torch.as_tensor(observed, dtype=torch.float64)).numpy()
        for k in range(selected.ng):
            axes[0, marker_index + 1].plot(times, inverse[:, k], color=colors[k])
            for t, l, value in zip(times, latent[:, k], inverse[:, k]):
                curve_records.append(dict(outcome=marker, class_=k+1, time=t,
                                          latent_location=l, inverse_link_location=value))
        axes[0, marker_index + 1].set(xlabel="Time", ylabel=f"{marker}: inverse-link location")
        axes[1, marker_index].plot(observed, transformed, color="#3775BA")
        axes[1, marker_index].set(xlabel=f"Observed {marker}", ylabel=f"h({marker})")
    order = np.lexsort((-probs.max(axis=1), selected.assigned_class))
    im = axes[1, 2].imshow(probs[order], aspect="auto", vmin=0, vmax=1, cmap="Blues")
    axes[1, 2].set(xlabel="Class", ylabel="Synthetic units (sorted)", xticks=[0, 1], xticklabels=[1, 2])
    fig.colorbar(im, ax=axes[1, 2], label="Posterior probability", fraction=.05)
    for ax, letter in zip(axes.flat, "abcdef"):
        ax.set_title(letter, loc="left", fontweight="bold", fontsize=9)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(out / f"figure2_worked_example.{extension}", dpi=240)
    plt.close(fig)
    pd.DataFrame(curve_records).to_csv(out / "trajectory_locations_K2.csv", index=False)
    entropy = 1 + float((probs * np.log(np.clip(probs, 1e-300, 1))).sum()) / (len(probs) * np.log(selected.ng))
    return dict(BIC=[m.BIC for m in models], conv=[m.conv for m in models],
                BIC_selected_K=int(table.loc[table.BIC.idxmin(), "g"]),
                illustrated_K=selected.ng, hard_counts=counts.tolist(),
                entropy=entropy, average_max_posterior=float(probs.max(axis=1).mean()),
                mean_posterior_matrix=average.tolist(), diagnostics_rows=len(diagnostics),
                curve_interpretation="fixed latent b=0 and inverse-link locations; not marginal means or intervals")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fit", action="store_true", help="Explicitly run three CPU fits")
    group.add_argument("--saved-dir", type=Path, help="Read checked author's local public synthetic states")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    import torch
    import fast_lcmm
    torch.set_num_threads(1)
    context = dict(state="running", generation_seed=88403, fitting_seed=88691,
                   source_version=fast_lcmm.__version__, R_jobs=0,
                   model_jobs=0, mode="fit" if args.fit else "display_saved", python=platform.python_version(),
                   numpy=np.__version__, pandas=pd.__version__, torch=torch.__version__)
    write(args.out / "RUN_SUMMARY.json", context)
    try:
        data = make_example_data()
        input_path = args.out / "input.csv"
        data.to_csv(input_path, index=False)
        context["input_sha256"] = sha(input_path)
        if args.fit:
            models = fit_example(data)
            for model in models:
                torch.save(model, args.out / f"K{model.ng}.pt")
            context["model_jobs"] = len(models)
            provenance = []
        else:
            models, provenance = load_checked_states(args.saved_dir, data)
        context.update(export_example(data, models, args.out), original_states=provenance, state="completed")
    except BaseException as exc:
        context.update(state="failed", error=repr(exc))
        raise
    finally:
        context["actual_elapsed_sec"] = time.perf_counter() - started
        context["output_sha256"] = {p.name: sha(p) for p in sorted(args.out.iterdir())
                                    if p.is_file() and p.name != "RUN_SUMMARY.json"}
        write(args.out / "RUN_SUMMARY.json", context)
        print(json.dumps(context, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
