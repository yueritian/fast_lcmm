"""Bounded, read-only curvature audit of an owned multivariate saved fit."""
import argparse
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import pandas as pd
import torch
from fast_lcmm._fit import _score_diagnostics
from fast_lcmm._state import restore_model
from fast_lcmm._multlcmm import _prepare_multivariate
from run_logged_job import atomic_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    saved = torch.load(args.source, map_location='cpu', weights_only=False)
    data = pd.read_csv(args.data, usecols=['ID', 'Time', *saved.outcomes])
    model = restore_model(saved, 'cpu', torch.float64)
    tens = _prepare_multivariate(data, saved.fixed_formula, 'ID', saved.random_formula,
        torch.device('cpu'), tensor_dtype=torch.float64, standardize_y=False)
    assert tens['time_scale'] == saved._time_scale
    call = tuple(tens[k] for k in ('X', 'Z', 'Y', 'subject_idx', 'N'))
    bases = {name: p.detach().clone() for name, p in model.named_parameters()}
    specs, pieces, names, size = [], [], [], 0
    for name, parameter in model.named_parameters():
        mask = torch.full(parameter.shape, parameter.requires_grad, dtype=torch.bool)
        if name == 'pi_logits': mask[-1] = False
        if name == 'beta': mask[0, 0] = False
        if name == 'chol_D': mask[:] = False
        indices = mask.reshape(-1).nonzero().reshape(-1)
        if not indices.numel(): continue
        specs.append((name, indices, size, indices.numel()))
        pieces.append(parameter.detach().reshape(-1)[indices])
        size += indices.numel()
        names += [f'{name}[{int(i)}]' for i in indices]
    work = tens['Y'].numel() * size * size
    if size > 64 or work > 20_000_000:
        raise ValueError(f'Curvature audit budget exceeded: {size=}, {work=}')
    flat = torch.cat(pieces).requires_grad_(True)
    def parameters(values):
        updated = dict(bases)
        for name, indices, start, count in specs:
            updated[name] = bases[name].reshape(-1).scatter(0, indices,
                values[start:start+count]).reshape(bases[name].shape)
        return updated
    def objective(values):
        return torch.func.functional_call(model, parameters(values), call)
    value = objective(flat)
    gradient = torch.autograd.grad(value, flat)[0]
    score = _score_diagnostics(model, call)
    assert abs(score['evaluated_loglik'] - saved.loglik) < 1e-8
    hessian = torch.autograd.functional.hessian(objective, flat)
    hessian = (hessian + hessian.T) / 2
    eigenvalues, eigenvectors = torch.linalg.eigh(hessian)
    threshold = max(1e-10, float(eigenvalues[-1]) * 1e-12)
    scale = hessian.diag().abs().clamp_min(1e-10).rsqrt()
    scaled = scale[:, None] * hessian * scale[None, :]
    weak_modes = []
    for j in range(min(5, size)):
        vector = eigenvectors[:, j]
        top = vector.abs().argsort(descending=True)[:6]
        weak_modes.append(dict(eigenvalue=float(eigenvalues[j]),
            gradient_projection=float(vector @ gradient),
            components=[dict(name=names[int(i)], coefficient=float(vector[i])) for i in top]))
    with torch.no_grad():
        posterior = model.posterior_probs(*call)
    ordered = gradient.abs().argsort(descending=True)
    result = dict(source=str(Path(args.source).resolve()),
        source_sha256=hashlib.sha256(Path(args.source).read_bytes()).hexdigest(),
        input_sha256=hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        engine_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT/'src/fast_lcmm').glob('*.py'))},
        N=tens['N'], L=len(data), K=saved.ng, free_size=size, curvature_work=work,
        saved_conv=saved.conv, saved_loglik=saved.loglik, score=score,
        posterior_class_proportions=posterior.mean(0).tolist(),
        free_names=names, gradient=gradient.detach().tolist(),
        top_gradients=[dict(name=names[int(i)], gradient=float(gradient[i])) for i in ordered[:10]],
        hessian=hessian.detach().tolist(), raw_eigenvalues=eigenvalues.tolist(),
        information_threshold=threshold, positive_information=bool(eigenvalues[0]>threshold),
        scaled_eigenvalues=torch.linalg.eigvalsh(scaled).tolist(), weak_modes=weak_modes,
        optimizer_notes=saved.optimization_notes,
        R_used=False, truth_columns_loaded=False, optimization_performed=False)
    atomic_json(Path(args.out), result)
    print(dict(K=saved.ng, score=score['max_abs_score'], min_eigenvalue=float(eigenvalues[0]),
        threshold=threshold, top_gradients=result['top_gradients'][:3], weak_modes=weak_modes[:2]), flush=True)


if __name__ == '__main__': main()
