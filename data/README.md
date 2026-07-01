# Data Directory

Generated validation datasets are local engineering artifacts and are not committed to GitHub.

| Path | Commit policy | Purpose |
|---|---|---|
| `data/generated/` | ignored | generated CSV inputs for validation and benchmarks |

Public GitHub content should include generation scripts and generation-parameter documentation, not generated data files. This keeps the repository small while still making every validation input reproducible.

Terminology:

- `generated_class`: simulated class label produced by the generator, used for audit only.
- `generation parameters`: deterministic simulation settings such as seed, class proportions, trajectory functions, random-effect variance, residual variance, and scale.

These are simulation metadata, not real-world truth. R-vs-fast comparisons should primarily use fitted R class assignments, label-aligned agreement, ARI, original-scale log-likelihood, BIC, and runtime.

Generate scale-benchmark synthetic data:

```powershell
python validation/benchmarks/synthetic_lcmm_scale/generate_data.py
```

Default output:

```text
data/generated/synthetic_lcmm_scale/
```
