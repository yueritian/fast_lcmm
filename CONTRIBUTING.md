# Contributing

Thank you for your interest in `fast_lcmm`.

The project welcomes issues, benchmark reproductions, documentation fixes, and
well-scoped pull requests. For statistical code, please include a validation
case whenever possible.

## Development Setup

```powershell
git clone https://github.com/yueritian/fast_lcmm.git
cd fast_lcmm
python -m pip install -e .[dev,validation]
python -m pytest tests/test_public_api.py tests/test_inference_mult.py -q
```

The full `python -m pytest tests -q` suite also runs model fits. Do not use it
as a no-fit delivery check. Logging/resume tests and longer numerical workflows
are listed in [tests/README.md](tests/README.md).

## Validation Contributions

Validation scripts live under `validation/benchmarks`.

A new parity case should include:

- generated input data or a script that creates it;
- an R reference script when R `lcmm` parity is claimed;
- a Python script that calls `fast_lcmm`;
- log-likelihood, BIC, runtime, posterior class probabilities, ARI, and
  label-aligned classification agreement when applicable;
- a short README explaining the model and command.

Generated CSV files and benchmark outputs should not be committed unless they
are intentionally small examples.

## Code Style

- Keep public APIs small and documented.
- Prefer explicit statistical parameters over R-style string parsing when a
  Python argument is clearer.
- Use generated datasets for public validation.
- Do not include private clinical data in issues, tests, or pull requests.

## Reporting Issues

Please include:

- Python version and operating system;
- GPU model and CUDA/PyTorch versions if relevant;
- exact command and minimal data generation command;
- full error message or validation summary.
