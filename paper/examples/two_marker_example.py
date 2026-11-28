"""Self-contained paper example; fitting occurs only with the explicit --fit flag.

Requires the installed fast-lcmm package and its numerical dependencies.
--model reads a trusted local fitted object without optimization. Model-based
standard errors are computed separately from fitting using the original input.
"""
import argparse
from pathlib import Path
import time
import sys

import numpy as np
import pandas as pd


def make_example_data(seed=88403):
    rng = np.random.default_rng(seed)
    n, visits = 60, 5
    groups = np.zeros(n)
    groups[:n // 2] = 1
    rng.shuffle(groups)
    times = np.tile(np.linspace(0, 1, visits), n)
    latent = np.repeat(1.5 * groups + rng.normal(0, .6, n), visits) + .7 * times
    y1 = 1.2 + .9 * latent + rng.normal(0, .35, n * visits)
    y2 = -.4 + 1.3 * latent + rng.normal(0, .45, n * visits)
    return pd.DataFrame({"ID": np.repeat(np.arange(n), visits), "Time": times,
                         "Y": y1, "Y2": 100 / (1 + np.exp(-y2))})


def parameter_table(model):
    """Example-specific identified parameters, plus derived class probabilities.

    This example uses a common unit-variance random intercept, linear/beta links
    and quadratic class-specific time effects. Measurement intercept/loading
    fixed to 0/1 after linking are distinct from the estimated link parameters.
    """
    if model.fixed_formula != "Y + Y2 ~ Time + I(Time^2)":
        raise ValueError("This display is specific to the declared paper example")
    if [x["link"] for x in model.link_params] != ["linear", "beta"]:
        raise ValueError("Expected the paper's linear/beta link configuration")
    rows = []

    def add(block, term, value, kind="estimated"):
        rows.append(dict(block=block, term=term, estimate=float(value),
                         kind=kind, standard_error=np.nan))

    for g, coefficients in enumerate(model.latent_fixef, start=1):
        for j, value in enumerate(coefficients):
            kind = "fixed" if g == 1 and j == 0 else "estimated"
            add("latent trajectory", f"class{g}: {['Intercept', 'Time', 'Time^2'][j]}",
                value, kind)
    probabilities = np.asarray(model.proportions, dtype=float)
    if np.any(probabilities <= 0) or not np.isclose(probabilities.sum(), 1):
        raise ValueError("Class probabilities must be positive and sum to one")
    for g in range(1, model.ng):
        add("class membership", f"log(pi{g+1}/pi1)",
            np.log(probabilities[g] / probabilities[0]))
    for name, values in zip(model.outcomes, model.link_params):
        # beta's `scale` is an alias for beta4, not a fifth free parameter.
        terms = ("intercept", "scale") if values["link"] == "linear" else (
            "beta1", "beta2", "beta3", "beta4")
        for term in terms:
            add(name + " " + values["link"] + " link", term, values[term])
    for name, sigma in zip(model.outcomes, model.stderr):
        add("residual SD", name, sigma)
    add("random intercept variance", "common latent scale", model.ranef_var[0, 0], "fixed")
    for g, probability in enumerate(probabilities, start=1):
        add("class probability", f"pi{g}", probability, "derived")
    return pd.DataFrame(rows)


def classification_certainty(model):
    if model.ng < 2:
        return np.nan
    p = model.pprob[[f"prob_class{k+1}" for k in range(model.ng)]].to_numpy()
    return 1 + np.sum(p * np.log(np.clip(p, 1e-300, 1))) / (len(p) * np.log(model.ng))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    route = parser.add_mutually_exclusive_group(required=True)
    route.add_argument("--fit", action="store_true", help="Run the three CPU models")
    route.add_argument("--model", type=Path, help="Read a trusted saved K=2 example object; no fit")
    parser.add_argument("--input", type=Path, help="Original input CSV, otherwise regenerate this example")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    import torch
    import fast_lcmm
    import json
    import os
    from fast_lcmm import multlcmm, summarytable
    torch.set_num_threads(1)
    started = time.perf_counter()
    data = pd.read_csv(args.input) if args.input else make_example_data()
    data.to_csv(args.out / "input.csv", index=False, float_format="%.17g")
    settings = dict(data=data, fixed="Y + Y2 ~ Time + I(Time^2)", subject="ID",
                    random="~ 1", link=["linear", "beta"], device="cpu",
                    dtype="float64", seed=88691, maxiter=80, verbose=False)
    def fit_stage(k, **kwargs):
        print(json.dumps({'event':'fit_begin','K':k}), flush=True)
        model = multlcmm(ng=k, **kwargs, **settings)
        target = args.out / f'model_K{k}.pt'
        temporary = target.with_suffix('.pt.partial')
        torch.save(model, temporary)
        os.replace(temporary, target)
        event = {'event':'fit_saved','K':k,'conv':int(model.conv),
                 'BIC':float(model.BIC),'elapsed_sec':time.perf_counter()-started}
        with (args.out/'progress.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(event)+'\n');stream.flush();os.fsync(stream.fileno())
        print(json.dumps(event), flush=True)
        return model
    if args.fit:
        m1 = fit_stage(1, rep=1)
        m2 = fit_stage(2, B=m1, rep=5, search_branches=2)
        m3 = fit_stage(3, B=m2, rep=5, search_branches=2)
        comparison = summarytable(m1, m2, m3)
        comparison.to_csv(args.out / "model_comparison.csv", index=False)
        print(comparison[["g", "loglik", "conv", "npm", "BIC"]].to_string(index=False))
    else:
        m2 = torch.load(args.model, map_location='cpu', weights_only=False)
    if m2.ng != 2:
        raise ValueError('This display expects the declared K=2 example')
    m2.summary()
    parameters = parameter_table(m2).drop(columns=["standard_error"])
    parameters.to_csv(args.out / "parameter_readout_K2.csv", index=False)
    print(parameters.to_string(index=False, na_rep="NA"))
    from fast_lcmm.inference_mult import infer
    uncertainty = infer(m2, data, subject='ID')
    (args.out/'inference_K2.json').write_text(
        json.dumps(uncertainty.to_json(), allow_nan=False, indent=2), encoding='utf-8')
    print('Inference status:', uncertainty.status)
    uncertainty.coef_table().to_csv(args.out/'parameters_K2.csv', index=False)
    if uncertainty.status != 'ok':
        raise RuntimeError('Inference is unavailable or weak; inspect retained inference_K2.json and parameters_K2.csv')
    print(uncertainty.coef_table().to_string(index=False))
    print('Residual SD and parameter SE are reported separately.')
    print("K=2 illustrates posterior output; use BIC to select the model separately.")
    print("Normalized classification certainty:", classification_certainty(m2))
    print("Generation/fitting seeds: 88403 / 88691 (saved-model route draws no fitting starts)")
    import hashlib
    print("Input SHA256:", hashlib.sha256((args.out / "input.csv").read_bytes()).hexdigest())
    print("Actual elapsed seconds:", time.perf_counter() - started)
    print("Versions:", sys.version, fast_lcmm.__version__, torch.__version__,
          np.__version__, pd.__version__)


if __name__ == "__main__":
    main()
