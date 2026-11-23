"""Whole-subject Hessian summation prototype; not imported by production.

No fitting, model mutation, checkpoint I/O or automatic execution occurs here.
The caller keeps the original full-data objective, gradient, line search and
score checks. Only its oversized information calculation may use this helper.
"""
import time

import torch


def plan_subject_batches(call, free_size, work_limit=20_000_000):
    """Plan complete subjects, rejecting irregular indices and long singletons.

    ``work_limit`` bounds each batch's conservative row/coordinate proxy; it
    is not a peak-memory formula or a bound on the total arithmetic work.
    """
    if free_size < 1 or work_limit < 1:
        raise ValueError('Positive coordinate and work limits are required')
    X, Z, Y, subject_idx, N = call
    plan = {'supported': False, 'reason': '', 'free_size': int(free_size),
            'work_limit': int(work_limit), 'chunks': []}
    if (Y.ndim != 2 or Y.shape[0] == 0 or Y.shape[1] == 0
            or subject_idx.ndim != 1 or subject_idx.dtype != torch.long
            or X.shape[0] != Y.shape[0] or Z.shape[0] != Y.shape[0]
            or subject_idx.numel() != Y.shape[0] or int(N) < 1 or int(N) > Y.shape[0]):
        plan['reason'] = 'unsupported_subject_layout'
        return plan
    rows, markers, N = int(Y.shape[0]), int(Y.shape[1]), int(N)
    plan.update(rows=rows, markers=markers, subjects=N,
                total_work_estimate=rows * markers * free_size * free_size)
    if (int(subject_idx[0]) != 0 or int(subject_idx[-1]) != N - 1
            or bool((subject_idx[1:] < subject_idx[:-1]).any())):
        plan['reason'] = 'unsupported_subject_layout'
        return plan
    counts = torch.bincount(subject_idx, minlength=N).detach().cpu().tolist()
    if len(counts) != N or any(count == 0 for count in counts):
        plan['reason'] = 'unsupported_subject_layout'
        return plan
    row_limit = work_limit // (markers * free_size * free_size)
    plan.update(row_limit=int(row_limit), largest_subject_rows=max(counts))
    if max(counts) > row_limit:
        plan['reason'] = 'single_subject_exceeds_batch_work_limit'
        return plan
    first_subject, first_row, batch_rows = 0, 0, 0
    for subject, count in enumerate(counts):
        if batch_rows + count > row_limit:
            plan['chunks'].append({'first_subject': first_subject,
                'last_subject_exclusive': subject, 'first_row': first_row,
                'last_row_exclusive': first_row + batch_rows,
                'work_estimate': batch_rows * markers * free_size * free_size})
            first_subject, first_row, batch_rows = subject, first_row + batch_rows, 0
        batch_rows += count
    plan['chunks'].append({'first_subject': first_subject,
        'last_subject_exclusive': N, 'first_row': first_row,
        'last_row_exclusive': rows,
        'work_estimate': batch_rows * markers * free_size * free_size})
    plan.update(supported=True, chunk_count=len(plan['chunks']),
        maximum_batch_work_estimate=max(chunk['work_estimate'] for chunk in plan['chunks']))
    return plan


def sum_subject_information(model, parameters, call, values, plan):
    """Sum original unregularized batch Hessians, releasing each graph.

    ``parameters(values)`` must supply the same identified coordinates used by
    the full-data functional objective. Its original raw information threshold
    remains the caller's responsibility. Unsupported plans return no matrix.
    """
    metadata = {'method': 'original_likelihood_subject_hessian_sum',
        'supported': bool(plan['supported']), 'reason': plan['reason'],
        'batch_hessian_evaluations': 0, 'work_estimate': 0,
        'maximum_batch_work_estimate': 0, 'elapsed_sec': 0.}
    if not plan['supported']:
        return None, metadata
    X, Z, Y, subject_idx, N = call
    if (values.numel() != plan['free_size'] or Y.shape != (plan['rows'], plan['markers'])
            or int(N) != plan['subjects']):
        raise ValueError('Information plan does not match the current call')
    information = torch.zeros((values.numel(), values.numel()),
                              dtype=values.dtype, device=values.device)
    started = time.perf_counter()
    for chunk in plan['chunks']:
        first, last = chunk['first_row'], chunk['last_row_exclusive']
        local_idx = subject_idx[first:last] - chunk['first_subject']
        local_N = chunk['last_subject_exclusive'] - chunk['first_subject']
        batch_call = (X[first:last], Z[first:last], Y[first:last], local_idx, local_N)
        def objective(current):
            return torch.func.functional_call(model, parameters(current), batch_call)
        metadata['batch_hessian_evaluations'] += 1
        metadata['work_estimate'] += chunk['work_estimate']
        metadata['maximum_batch_work_estimate'] = max(
            metadata['maximum_batch_work_estimate'], chunk['work_estimate'])
        batch_information = torch.autograd.functional.hessian(
            objective, values, create_graph=False)
        if not bool(torch.isfinite(batch_information).all()):
            metadata.update(supported=False, reason='non_finite_batch_information',
                            elapsed_sec=time.perf_counter() - started)
            return None, metadata
        information.add_(batch_information.detach())
        del batch_information, batch_call, local_idx
    metadata['elapsed_sec'] = time.perf_counter() - started
    return information, metadata
