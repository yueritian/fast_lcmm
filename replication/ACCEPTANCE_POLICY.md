# Numerical comparison policy

Policy identifier: `weak_uninformative_exp_log_v1`.

Estimates, SE, covariance, parameter layout and numerical status must pass
their original comparisons. Finite ordinary intervals are compared on their
reported scale with rtol=1e-5 and atol=1e-8.

An interval endpoint is compared after taking its logarithm only when both
results have status `ok_weak_information`, both free-parameter rows have
interval `uninformative` and warning `large_log_coordinate_uncertainty`,
both coordinate transforms are `exp`, and both endpoints are positive and
finite. The log-coordinate tolerance is rtol=1e-5 and atol=1e-8.

This rule follows parameter attributes; it has no case-name or parameter-name
exceptions. Each qualified comparison records its scale and whether the
original-scale comparison passed. The weak-information status is retained.
