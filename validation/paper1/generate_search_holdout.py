"""Generate a fresh common-latent-process search fixture without fit labels.

The CSV contains observations only. Ground truth is stored separately and is
never supplied to the fitting or original-row verification drivers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--seed', type=int, default=20261013)
    parser.add_argument('--subjects', type=int, default=120)
    parser.add_argument('--timepoints', type=int, default=12)
    args = parser.parse_args()
    if args.subjects < 20 or args.timepoints < 4:
        parser.error('At least 20 subjects and 4 timepoints are required')
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)
    coefficients = np.array([[0., .3, -.1], [2.1, -1.2, .6], [-1.6, 1.8, -.3]])
    proportions = np.array([.4, .35, .25])
    locations = np.array([1.2, -.5, 2.])
    scales = np.array([1., .7, 1.4])
    residual_sd = np.array([.3, .45, .35])
    labels = rng.choice(3, args.subjects, p=proportions)
    random_intercepts = rng.normal(0., 1., args.subjects)
    time = np.linspace(0., 1., args.timepoints)
    design = np.column_stack([np.ones(args.timepoints), time, time**2])
    rows = []
    markers = ['MarkerA', 'MarkerB', 'MarkerC']
    for subject in range(args.subjects):
        mean = design @ coefficients[labels[subject]] + random_intercepts[subject]
        observed = locations + scales*(mean[:, None] + rng.normal(
            0., residual_sd, size=(args.timepoints, len(markers))))
        keep = rng.random(args.timepoints) >= .1
        if keep.sum() < 4:
            keep[:4] = True
        for j in np.flatnonzero(keep):
            rows.append({'ID': subject+1, 'Time': float(time[j]),
                         **dict(zip(markers, observed[j].tolist()))})
    frame = pd.DataFrame(rows)
    path = out/'observations.csv'
    frame.to_csv(path, index=False)
    manifest = {'input': str(path), 'input_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'formula': 'MarkerA + MarkerB + MarkerC ~ Time01 + I(Time01^2)',
        'markers': markers, 'time_divisor': 1., 'rows': len(frame), 'subjects': args.subjects,
        'scale': {marker: {'mean': float(frame[marker].mean()),
                          'sd': float(frame[marker].std(ddof=0))} for marker in markers},
        'generator_seed': args.seed, 'truth_columns_in_fitting_input': False,
        'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    truth = {'true_K': 3, 'coefficients': coefficients.tolist(),
        'proportions': proportions.tolist(), 'marker_locations': locations.tolist(),
        'marker_scales': scales.tolist(), 'latent_residual_sd': residual_sd.tolist(),
        'subject_random_intercept_sd': 1., 'subject_class': (labels+1).tolist(),
        'not_used_for_fitting_or_candidate_selection': True}
    (out/'truth_not_used_for_fitting.json').write_text(json.dumps(truth, indent=2), encoding='utf-8')
    print(json.dumps({'N': args.subjects, 'L': len(frame), 'M': len(markers),
                      'manifest': str(out/'manifest.json')}))


if __name__ == '__main__':
    main()
