from __future__ import annotations

import argparse
import json
import sys
import time
import importlib
import os
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from fast_lcmm import adjusted_rand_index, multlcmm  # noqa: E402


def parse_k_values(raw: str) -> list[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def aligned_rate(reference: np.ndarray, candidate: np.ndarray) -> float:
    labels_ref = sorted(np.unique(reference).tolist())
    labels_cand = sorted(np.unique(candidate).tolist())
    if len(labels_ref) != len(labels_cand) or len(labels_cand) > 8:
        return float("nan")
    best = 0.0
    for perm in permutations(labels_ref):
        mapping = dict(zip(labels_cand, perm))
        mapped = np.asarray([mapping[x] for x in candidate])
        best = max(best, float(np.mean(mapped == reference)))
    return best


def strip_truth(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[c for c in ["generated_class", "true_class"] if c in df.columns])


def class_counts(labels: np.ndarray, k: int) -> str:
    return "/".join(str(int((labels == idx).sum())) for idx in range(k))


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit FastLCMM truth-recovery validation models.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--markers", type=int, choices=[1, 2, 4], default=4)
    parser.add_argument("--k-values", default="2,3,4")
    parser.add_argument("--rep", type=int, default=5)
    parser.add_argument("--maxiter", type=int, default=10)
    parser.add_argument("--minit-maxiter", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--seed", type=int, default=20260709)
    parser.add_argument("--gh-nodes", type=int, default=10)
    parser.add_argument("--start-strategies", default=None)
    parser.add_argument("--durable-checkpoints", action="store_true")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input)
    marker_cols = [f"Y{i}" for i in range(1, args.markers + 1)]
    missing = [col for col in marker_cols if col not in df.columns]
    if missing:
        raise ValueError(f"missing marker columns: {missing}")
    if "generated_class" not in df.columns:
        raise ValueError("input must contain generated_class for post-fit truth evaluation")
    truth_per_subject = df.groupby("ID")["generated_class"].nunique()
    if int(truth_per_subject.max()) != 1:
        raise ValueError("generated_class must be constant within each subject")
    truth_lookup = df.groupby("ID")["generated_class"].first()
    fit_df = strip_truth(df)
    if args.durable_checkpoints:
        import torch
        module = importlib.import_module('fast_lcmm._multlcmm')
        original_fit_one = module._fit_one
        checkpoint_counter = 0
        checkpoint_dir = out / 'checkpoints'
        checkpoint_dir.mkdir(exist_ok=False)
        def checkpointed(model, tensors, maxiter, tol, optimizer_strategy='staged'):
            nonlocal checkpoint_counter
            print(f'START K={model.K} ordinal={checkpoint_counter+1}', flush=True)
            result = original_fit_one(model, tensors, maxiter, tol, optimizer_strategy)
            checkpoint_counter += 1
            temporary = checkpoint_dir / 'current.tmp'
            with temporary.open('wb') as stream:
                torch.save({'state_dict': {name:value.detach().cpu().clone()
                    for name,value in model.state_dict().items()},
                    'K':model.K,'p':model.p,'q':model.q,'M':model.M,
                    'formula':formula,'truth_removed':True,
                    'input':args.input,'ordinal':checkpoint_counter},stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary,checkpoint_dir/f'start_{checkpoint_counter:03d}.pt')
            event={'K':model.K,'ordinal':checkpoint_counter,'loglik':result[0],
                   'conv':bool(result[1]),'niter':result[2]}
            with (out/'start_events.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(event)+'\n')
                stream.flush()
                os.fsync(stream.fileno())
            print(json.dumps(event),flush=True)
            return result
        module._fit_one = checkpointed
    formula = f"{' + '.join(marker_cols)} ~ Time + I(Time^2)"
    link = ["linear"] * args.markers

    minit = None
    if args.minit_maxiter > 0:
        minit = multlcmm(
            fit_df,
            formula,
            subject="ID",
            ng=1,
            random="~ 1",
            link=link,
            rep=1,
            maxiter=args.minit_maxiter,
            gh_nodes=args.gh_nodes,
            device=args.device,
            dtype=args.dtype,
            seed=args.seed,
            verbose=False,
        )
        if args.durable_checkpoints:
            with (out/'minit_result.pt').open('wb') as stream:
                torch.save(minit,stream)
                stream.flush()
                os.fsync(stream.fileno())
    rows = []
    for k in parse_k_values(args.k_values):
        started = time.perf_counter()
        model = multlcmm(
            fit_df,
            formula,
            subject="ID",
            ng=k,
            random="~ 1",
            link=link,
            rep=args.rep,
            maxiter=args.maxiter,
            gh_nodes=args.gh_nodes,
            B=minit,
            start_strategies=args.start_strategies,
            device=args.device,
            dtype=args.dtype,
            seed=args.seed,
            verbose=False,
        )
        elapsed = time.perf_counter() - started
        assigned = np.asarray(model.assigned_class, dtype=int)
        assigned_one_based = assigned + 1
        subject_ids = np.asarray(model.subject_ids)
        truth = truth_lookup.reindex(subject_ids)
        if truth.isna().any():
            missing_ids = subject_ids[truth.isna().to_numpy()]
            raise ValueError(f"missing truth labels for model subject IDs: {missing_ids[:5].tolist()}")
        truth = truth.to_numpy(dtype=int)
        true_k = int(np.unique(truth).size)
        row = {
            "K": int(k),
            "markers": int(args.markers),
            "subjects": int(model.n_subjects),
            "rows": int(model.n_obs),
            "rep": int(args.rep),
            "maxiter": int(args.maxiter),
            "minit_maxiter": int(args.minit_maxiter),
            "device": args.device,
            "requested_dtype": args.dtype,
            "seed": int(args.seed),
            "requested_start_strategies": args.start_strategies or "default",
            "effective_start_strategies": getattr(model, "start_strategy", ""),
            "loglik": float(model.loglik),
            "BIC": float(model.BIC),
            "conv": int(model.conv),
            "niter": int(model.niter),
            "avg_postprob": float(model.avg_postprob),
            "class_counts": class_counts(assigned, k),
            "truth_ari": float(adjusted_rand_index(truth, assigned_one_based)),
            "truth_aligned": (
                float(aligned_rate(truth, assigned_one_based)) if k == true_k else float("nan")
            ),
            "elapsed_sec": float(elapsed),
            "optimization_notes": json.dumps(getattr(model, "optimization_notes", {}) or {}, sort_keys=True),
        }
        rows.append(row)
        # Save every completed K, even if a later candidate fails.
        temporary_summary=out/'truth_recovery_summary.csv.tmp'
        pd.DataFrame(rows).to_csv(temporary_summary,index=False)
        os.replace(temporary_summary,out/'truth_recovery_summary.csv')
        if args.durable_checkpoints:
            with (out/f'K{k}_fitted_result.pt').open('wb') as stream:
                torch.save(model,stream)
                stream.flush()
                os.fsync(stream.fileno())
        pd.DataFrame(model.rep_diagnostics).to_csv(out / f"K{k}_rep_diagnostics.csv", index=False)
        pd.DataFrame(
            {
                "ID": subject_ids,
                "generated_class": truth,
                "fast_class": assigned_one_based,
            }
        ).to_csv(out / f"K{k}_classes.csv", index=False)
        print(
            f"K={k} BIC={model.BIC:.3f} ARI={row['truth_ari']:.3f} "
            f"aligned={row['truth_aligned']:.3f} elapsed={elapsed:.1f}s",
            flush=True,
        )
    pd.DataFrame(rows).to_csv(out / "truth_recovery_summary.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
