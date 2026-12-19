"""Generic numeric-vs-analytic Jacobian checker for ANY gtsam factor.

Usage:
    check_factor_jacobians(factor, values)          # assert all blocks match
    errs = jacobian_errors(factor, values)          # {key: max_abs_diff}

Works for factors over Pose3, Rot3, Point3/Vector, and scalar (Double)
variables — the perturbation is applied on the manifold (retract) where
one exists, additively otherwise. Whitening is undone via the factor's
noise model so the comparison happens on the raw error.

This exists because a hand-written NHC CustomFactor shipped a wrong
rotation Jacobian for months (R^T*skew(v) instead of skew(R^T v)) and
nothing caught it: ISAM2 happily descends along a wrong gradient. Any
new hand-written factor should get a one-line test through this helper.
"""
import numpy as np
import gtsam


def _get(values, key):
    for getter in (values.atPose3, values.atRot3, values.atPoint3,
                   values.atVector, values.atDouble):
        try:
            return getter(key)
        except Exception:
            continue
    raise TypeError(f"unsupported variable type for key {key}")


def _dim(val):
    if isinstance(val, gtsam.Pose3):
        return 6
    if isinstance(val, gtsam.Rot3):
        return 3
    if isinstance(val, float):
        return 1
    return np.asarray(val).size


def _perturb(val, delta):
    if isinstance(val, (gtsam.Pose3, gtsam.Rot3)):
        return val.retract(delta)
    if isinstance(val, float):
        return val + float(delta[0])
    return np.asarray(val, dtype=float) + delta


def _replace(values, key, val):
    out = gtsam.Values(values)
    out.erase(key)
    if isinstance(val, float):
        out.insert(key, float(val))
    else:
        out.insert(key, val)
    return out


def _unwhiten_sigmas(factor):
    model = factor.noiseModel()
    robust_base = getattr(model, 'noise', None)
    if callable(robust_base):        # Robust wrapper: use the base model
        model = model.noise()
    return np.asarray(model.sigmas(), dtype=float)


def _is_diagonal(factor):
    model = factor.noiseModel()
    robust_base = getattr(model, 'noise', None)
    if callable(robust_base):
        model = model.noise()
    return isinstance(model, gtsam.noiseModel.Diagonal)


def jacobian_errors(factor, values, eps=1e-3):
    """Max |analytic - numeric| per variable (unwhitened for Diagonal NoiseModelFactor,
    whitened via linearize().jacobian() for general/correlated factors)."""
    use_unwhitened = (hasattr(factor, "noiseModel") and hasattr(factor, "unwhitenedError")
                      and _is_diagonal(factor))
    sig = _unwhiten_sigmas(factor) if use_unwhitened else None
    A, _ = factor.linearize(values).jacobian()
    keys = list(factor.keys())
    errs = {}
    col = 0
    for key in keys:
        val = _get(values, key)
        d = _dim(val)
        J_ana = A[:, col:col + d] * sig[:, None] if sig is not None else A[:, col:col + d]
        J_num = np.zeros_like(J_ana)
        for i in range(d):
            step = np.zeros(d); step[i] = eps
            vp = _replace(values, key, _perturb(val, step))
            vm = _replace(values, key, _perturb(val, -step))
            if use_unwhitened:
                J_num[:, i] = (factor.unwhitenedError(vp)
                               - factor.unwhitenedError(vm)) / (2 * eps)
            else:
                _, bp = factor.linearize(vp).jacobian()
                _, bm = factor.linearize(vm).jacobian()
                J_num[:, i] = (bm - bp) / (2 * eps)
        errs[key] = float(np.abs(J_ana - J_num).max())
        col += d
    return errs


def check_factor_jacobians(factor, values, atol=1e-4, eps=1e-3):
    """Assert every Jacobian block matches its numeric differentiation.

    eps=1e-3 is deliberate for ~2e7 m range-scale operands: central
    differences lose ~eps^-1 * ulp(range) to cancellation, so 1e-5 put
    the noise floor AT the tolerance (r6 #8: the error scales exactly
    as 1/eps — 1e-3 -> 3e-6, 1e-5 -> 3e-4, 1e-7 -> 2e-2 — proving the
    analytic side right and the old eps fragile)."""
    errs = jacobian_errors(factor, values, eps=eps)
    bad = {k: e for k, e in errs.items() if e > atol}
    assert not bad, f"Jacobian mismatch (atol={atol}): {bad}"
    return errs
