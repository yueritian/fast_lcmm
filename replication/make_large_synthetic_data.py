"""Independent, publicly generated large longitudinal benchmark.

The design is fixed before fitting: 6,000 units, 240,000 rows, four markers,
four latent trajectory classes, and unequal follow-up lengths. It does not
read SICdb records or match their exact dimensions or median follow-up.
"""
import argparse
import time
import numpy as np
import pandas as pd
from common import fresh_out, sha, write, finish


def generate(n=6000, rows=240000, seed=20261023):
    if n < 2 or not 12 * n <= rows <= 73 * n:
        raise ValueError('Require at least two units and 12\u201373 rows per unit')
    rng = np.random.default_rng(seed)
    counts = rng.integers(12, 74, size=n)
    while int(counts.sum()) != rows:
        delta = rows - int(counts.sum())
        eligible = np.flatnonzero(counts < 73 if delta > 0 else counts > 12)
        take = rng.choice(eligible, size=min(abs(delta), len(eligible)), replace=False)
        counts[take] += 1 if delta > 0 else -1
    labels = rng.choice(4, size=n, p=[.4, .3, .2, .1])
    coefficients = np.array([[-1.4, .6, .2], [0., -1., .4],
                             [1.2, .4, -.8], [2., -1.4, 1.]])
    random_intercept = rng.normal(0, .6, n)
    frames = []
    for i, count in enumerate(counts):
        hours = np.sort(rng.choice(73, size=int(count), replace=False))
        t = hours / 72
        b = coefficients[labels[i]]
        latent = b[0] + b[1] * t + b[2] * t * t + random_intercept[i]
        y = latent[:, None] * np.array([1., .8, 1.2, .65]) + np.array([0., .4, -.3, .2])
        y += rng.normal(size=(len(t), 4)) * np.array([.4, .5, .35, .6])
        frames.append(pd.DataFrame(dict(ID=i + 1, Time=hours,
            Y1=y[:, 0], Y2=y[:, 1], Y3=y[:, 2], Y4=y[:, 3])))
    frame = pd.concat(frames, ignore_index=True)
    for marker in ('Y1', 'Y2', 'Y3', 'Y4'):
        frame[marker] = (frame[marker] - frame[marker].mean()) / frame[marker].std(ddof=1)
    assert len(frame) == rows and frame.ID.nunique() == n
    return frame


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out')
    p.add_argument('--subjects', type=int, default=6000)
    p.add_argument('--rows', type=int, default=240000)
    p.add_argument('--seed', type=int, default=20261023)
    a = p.parse_args()
    started = time.perf_counter()
    out = fresh_out(a.out, 'large_synthetic_input')
    frame = generate(a.subjects, a.rows, a.seed)
    inp = out / 'input.csv'
    frame.to_csv(inp, index=False, float_format='%.17g')
    markers = ['Y1', 'Y2', 'Y3', 'Y4']
    counts = frame.groupby('ID').size()
    manifest = dict(input=str(inp.resolve()), input_sha256=sha(inp),
        subjects=a.subjects, rows=a.rows,
        formula='Y1 + Y2 + Y3 + Y4 ~ Time01 + I(Time01^2)', markers=markers,
        scale={m: dict(mean=0., sd=1.) for m in markers}, time_divisor=72.,
        generated=True, seed=a.seed, clinical_records_used=False,
        generator='replication/make_large_synthetic_data.py',
        design='independent large synthetic benchmark; no SICdb dimension matching',
        generated_classes=4, median_rows=float(counts.median()),
        min_rows=int(counts.min()), max_rows=int(counts.max()))
    write(out / 'MANIFEST.json', manifest)
    finish(out, started, input_sha256=sha(inp), seed=a.seed,
        N=a.subjects, L=a.rows, M=4,
        median_rows_per_subject=float(counts.median()),
        output_bytes=inp.stat().st_size, clinical_records_used=False,
        interpretation=manifest['design'])


if __name__ == '__main__':
    main()
