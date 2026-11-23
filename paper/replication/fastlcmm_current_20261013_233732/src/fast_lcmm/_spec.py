"""Validate the deliberately bounded polynomial formula API before fitting."""
from __future__ import annotations

import re


def polynomial_terms(rhs: str) -> tuple[str, tuple[int, ...]]:
    """Parse contiguous raw time powers; never discard unknown formula terms."""
    text = re.sub(r"\s+", "", rhs)
    poly = re.fullmatch(r"poly\((\w+),(\d+),raw=(?:TRUE|True)\)", text)
    if poly:
        degree = int(poly.group(2))
        if not 1 <= degree <= 5:
            raise ValueError("Supported polynomial degree is 1 through 5")
        return poly.group(1), tuple(range(1, degree + 1))
    terms = text.split("+")
    variable = None
    powers = set()
    for term in terms:
        if term == "1":
            continue
        if term.startswith("I(") and term.endswith(")"):
            term = term[2:-1]
        match = re.fullmatch(r"([A-Za-z_]\w*)(?:(?:\^|\*\*)([1-5]))?", term)
        if match is None:
            raise ValueError(
                "Only an intercept and contiguous raw time powers are supported; "
                f"unsupported formula term {term!r}"
            )
        name, degree = match.groups()
        if variable is not None and name != variable:
            raise ValueError("Additional fixed covariates are not implemented")
        variable = name
        powers.add(int(degree or 1))
    if variable is None or powers != set(range(1, max(powers, default=0) + 1)):
        raise ValueError("Specify time and every lower power, e.g. Time + I(Time^2)")
    return variable, tuple(sorted(powers))


def validate_formula(fixed, mixture, random, data, ng):
    if not isinstance(fixed, str) or fixed.count("~") != 1:
        raise ValueError("fixed must be a two-sided formula string")
    lhs, rhs = fixed.split("~")
    outcomes = [term.strip() for term in lhs.split("+")]
    if len(set(outcomes)) != len(outcomes):
        raise ValueError("Outcome names must be unique")
    if any(not re.fullmatch(r"[A-Za-z_]\w*", term) for term in outcomes):
        raise ValueError("The outcome must be a column name (or names joined by '+')")
    time_col, powers = polynomial_terms(rhs)
    for column in outcomes + [time_col]:
        if column not in data.columns:
            raise ValueError(f"Formula column {column!r} is missing from data")
    if ng > 1 and mixture not in (None, ""):
        mix_time, mix_powers = polynomial_terms(mixture.split("~", 1)[-1])
        if mix_time != time_col or mix_powers != powers:
            raise ValueError(
                "Shared fixed effects and a partial mixture are not implemented; "
                "mixture must contain all fixed time terms"
            )
    random_rhs = re.sub(r"\s+", "", (random or "").split("~", 1)[-1])
    if random_rhs not in ("1", time_col, f"1+{time_col}", f"{time_col}+1"):
        raise ValueError("random must be '~ 1' or the same time variable with an intercept")
    return outcomes, time_col, max(powers), random_rhs != "1"


def validate_fit_controls(ng, rep, maxiter, tol):
    for name, value in (("ng", ng), ("rep", rep), ("maxiter", maxiter)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    import math
    if not math.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be a finite positive number")
