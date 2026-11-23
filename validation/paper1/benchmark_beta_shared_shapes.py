"""Paired current/baseline special-function benchmark; no model fitting."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
import torch
from fast_lcmm._link import BetaLink


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--devices', nargs='+', default=['cpu'])
    parser.add_argument('--sizes', nargs='+', type=int, default=[300, 1200, 10000])
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 10 or not all(1 <= n <= 10000 for n in args.sizes):
        raise ValueError('Bounded benchmark requires 1..10 repeats and at most 10,000 observations')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    spec = importlib.util.spec_from_file_location('fast_lcmm._baseline_beta_link', args.baseline)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    torch.set_num_threads(1)

    def save(value):
        target = out/'RESULT.json'
        temporary = target.with_suffix('.tmp')
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)

    context = {'baseline_path': str(Path(args.baseline).resolve()),
        'baseline_sha256': hashlib.sha256(Path(args.baseline).read_bytes()).hexdigest(),
        'current_sha256': hashlib.sha256((ROOT/'src/fast_lcmm/_link.py').read_bytes()).hexdigest(),
        'R_used': False, 'fitting_executed': False, 'truth_used': False,
        'purpose': 'Repeated same mathematical inputs, comparing value/gradient/Hessian kernel wall times; not a fitting or whole-software speed claim',
        'repeats': args.repeats, 'threads': 1, 'torch_version': torch.__version__}
    rows = []
    for device in args.devices:
        if device.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('Requested CUDA is unavailable')
        def sync():
            if device.startswith('cuda'):
                torch.cuda.synchronize(device)
        for n in args.sizes:
            z = torch.linspace(.001, .999, n, dtype=torch.float64, device=device)
            for a, b in ((1e-8, .8), (2., 5.)):
                point = torch.tensor([a, b], dtype=z.dtype, device=device).log().requires_grad_(True)
                for mode in ('value', 'gradient', 'hessian'):
                    def evaluated(link):
                        def objective(p):
                            aa, bb = p.exp().unbind()
                            return link._beta_tail(z, aa, bb)[1].sum()
                        if mode == 'value':
                            return objective(point).detach()
                        if mode == 'gradient':
                            return torch.autograd.grad(objective(point), point)[0].detach()
                        return torch.autograd.functional.hessian(objective, point).detach()
                    links = {'baseline': baseline.BetaLink().double().to(device),
                             'current': BetaLink().double().to(device)}
                    values, timings = {}, {key: [] for key in links}
                    for key, link in links.items():
                        evaluated(link)
                        sync()
                    for repeat in range(args.repeats):
                        # Alternate order to reduce one-sided warm-cache bias.
                        order = ('baseline', 'current') if repeat % 2 == 0 else ('current', 'baseline')
                        for key in order:
                            sync()
                            begin = time.perf_counter()
                            values[key] = evaluated(links[key])
                            sync()
                            timings[key].append(time.perf_counter()-begin)
                    difference = float((values['current']-values['baseline']).abs().max())
                    magnitudes = float(values['baseline'].abs().max())
                    torch.testing.assert_close(values['current'], values['baseline'], atol=1e-9, rtol=1e-10)
                    medians = {key: statistics.median(value) for key, value in timings.items()}
                    row = {'device': device, 'n_observations': n, 'alpha': a, 'beta': b, 'mode': mode,
                        'paired_absolute_difference': difference, 'baseline_max_magnitude': magnitudes,
                        'times_sec': timings, 'medians_sec': medians,
                        'baseline_over_current': medians['baseline']/medians['current']}
                    rows.append(row)
                    save({'context': context, 'rows': rows, 'completed': False})
                    print(json.dumps({key: value for key, value in row.items() if key != 'times_sec'}), flush=True)
    save({'context': context, 'rows': rows, 'completed': True})


if __name__ == '__main__':
    main()
