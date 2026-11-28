# Saved-model inference checks

The user API is `fast_lcmm.inference_mult.infer`; see
[the inference guide](../../docs/multivariate_inference.md).
These programs independently inspect local fitted objects. They do not fit
models or download clinical data.

```text
python replication/inference/check_saved_inference.py --model LOCAL.pt --input ORIGINAL.csv --out NEW_DIR --require-ok --finite-difference
```

Use the original fitted input and preprocessing, and a fresh output directory.
`--chunk-units` bounds complete analysis units per Hessian block.
`--scaled-differences` uses a diagonal change of units for derivative checking;
it does not change model estimates or SE.
Only load Python model files from a trusted source.

Optional R tools require separately installed `lcmm` and derivative packages:

- `export_r_vcov.R` exports a trusted local R model's parameters/covariance.
- `prepare_r_endpoint.py` maps an identified Python endpoint and covariance
  into corresponding R coordinates for continuous shared-intercept models.
- `check_lcmm_kernel.R` evaluates the actual lcmm likelihood at that fixed point
  and recomputes observed information; it intercepts optimization before it runs.
- `check_linear_information.R` provides the Gaussian rank-one diagnostic.
- `inspect_r_information.R` records installed R source and session information.

Keep a saved-R covariance comparison separate from a same-parameter-point
likelihood-kernel comparison. They test different numerical outputs. Restricted
inputs, admission-level posteriors and clinical fitted states stay local.

`run_saved_checks.py` accepts an explicit case manifest and runs the Python
checks sequentially with durable logs. A manifest is a JSON list with `id`,
`model`, `input` and optional `chunk_units`, `scaled` and `finite_difference`.
Paths may be absolute or relative to the checkout. No local author-run directory
is required by the API or the standalone two-marker example.

Weak-information output has status `ok_weak_information`. The default strict
check rejects it. Derivative diagnostics may explicitly pass
`--allow-weak-inference --expected-status ok_weak_information`; the runner
manifest uses `allow_weak_inference: true` and `expected_status` for the same
purpose. This does not relabel the result as ordinary `ok`.
The fixed-endpoint exporter likewise requires `--allow-weak-inference` and
writes a qualification receipt. Historical evidence files retain their original
status semantics; they are not rewritten after an interface change.
