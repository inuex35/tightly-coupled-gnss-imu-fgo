"""Manifold-aware ambiguity conditioning built on top of gtsam.AmbiguityGraph.

GTSAM's ``AmbiguityGraph`` handles integer ambiguity resolution (MAP, Z-space
PAR, and truncated BIE / hybrid) with Euclidean target states. This module
adds manifold conditioning (e.g. ``Pose3``, ``Rot3``, ``NavState``, or mixed
targets) on top of ``AmbiguityGraph`` using only its upstream Euclidean API.

For ``gtsam.ISAM2`` sources, ``jointMarginalCovariance()`` is expressed in the
tangent space at ``isam.getLinearizationPoint()``, whereas
``isam.calculateEstimate()`` is already retracted by ``isam.getDelta()``.
To avoid mixing two tangent spaces on curved manifolds, conditional tangent
updates are added to ``isam.getDelta()`` and retracted once from
``isam.getLinearizationPoint()``.
"""
from dataclasses import dataclass
from typing import Sequence, Union

import gtsam
import numpy as np

GraphSource = Union[gtsam.NonlinearFactorGraph, gtsam.ISAM2]


@dataclass
class ManifoldArResult:
    """Conditional MAP result retracted onto target manifolds."""
    integer_cycles: np.ndarray
    target_values: gtsam.Values
    target_delta: np.ndarray
    target_covariance: np.ndarray
    squared_distance: float
    second_squared_distance: float


@dataclass
class ManifoldParResult:
    """Conditional Z-space PAR result retracted onto target manifolds."""
    fixed: bool
    num_fixed: int
    num_total: int
    ratio: float
    success_rate: float
    fixed_z: np.ndarray
    z_transform: np.ndarray
    target_values: gtsam.Values
    target_delta: np.ndarray
    target_covariance: np.ndarray
    squared_distance: float
    second_squared_distance: float


@dataclass
class ManifoldHybridResult:
    """Truncated BIE (hybrid) result retracted onto target manifolds."""
    integer_candidates: np.ndarray
    squared_distances: np.ndarray
    weights: np.ndarray
    bie_values: gtsam.Values
    bie_delta: np.ndarray
    target_covariance: np.ndarray


@dataclass
class _ConditioningPrep:
    target_keys: list
    target_dims: list
    est: gtsam.Values
    base_values: gtsam.Values
    cur_delta: object  # gtsam.VectorValues | None
    u_hat: np.ndarray
    sigma_xx: np.ndarray
    sigma_xu: np.ndarray
    q_uu: np.ndarray


def _symmetrize(mat: np.ndarray) -> np.ndarray:
    return 0.5 * (mat + mat.T)


def _solve_gain(q_mat: np.ndarray, sigma_cross: np.ndarray) -> np.ndarray:
    """Compute G = sigma_cross @ q_mat^{-1} cleanly."""
    try:
        return np.linalg.solve(q_mat, sigma_cross.T).T
    except np.linalg.LinAlgError:
        return (np.linalg.lstsq(q_mat, sigma_cross.T, rcond=None)[0]).T


class ManifoldAmbiguityConditioner:
    """Condition manifold targets on integer solutions from ``gtsam.AmbiguityGraph``."""

    def __init__(self, amb_graph: gtsam.AmbiguityGraph):
        self.amb_graph = amb_graph
        self._edge_keys = [e.key for e in amb_graph.edges()]
        self._cycle_basis = np.asarray(amb_graph.cycleBasis(), dtype=float)
        if not self._edge_keys or self._cycle_basis.size == 0:
            raise ValueError("AmbiguityGraph has no observable integer cycles")

    @property
    def cycle_basis(self) -> np.ndarray:
        return self._cycle_basis

    @property
    def edge_keys(self) -> list:
        return list(self._edge_keys)

    def _prepare(self, source: GraphSource, values: gtsam.Values,
                 target_keys: Sequence[int]) -> _ConditioningPrep:
        t_keys = list(target_keys)
        if not t_keys:
            raise ValueError("target_keys must not be empty")

        is_isam = isinstance(source, gtsam.ISAM2)
        est = source.calculateEstimate() if (is_isam and values is None) else values
        query_keys = list(dict.fromkeys([*t_keys, *self._edge_keys]))

        if is_isam:
            jm = source.jointMarginalCovariance(query_keys)
            base_values = source.getLinearizationPoint()
            cur_delta = source.getDelta()
        else:
            jm = gtsam.Marginals(source, est).jointMarginalCovariance(query_keys)
            base_values = est
            cur_delta = None

        t_dims = [int(jm.at(k, k).shape[0]) for k in t_keys]
        dim_x = sum(t_dims)
        m = len(self._edge_keys)

        sigma_xx = np.empty((dim_x, dim_x), dtype=float)
        sigma_xn = np.empty((dim_x, m), dtype=float)
        sigma_nn = np.empty((m, m), dtype=float)

        row_off = 0
        for ki, di in zip(t_keys, t_dims):
            col_off = 0
            for kj, dj in zip(t_keys, t_dims):
                sigma_xx[row_off:row_off + di, col_off:col_off + dj] = jm.at(ki, kj)
                col_off += dj
            for j, ej in enumerate(self._edge_keys):
                sigma_xn[row_off:row_off + di, j:j + 1] = jm.at(ki, ej)
            row_off += di

        for i, ei in enumerate(self._edge_keys):
            for j, ej in enumerate(self._edge_keys):
                sigma_nn[i, j] = float(jm.at(ei, ej)[0, 0])

        c_mat = self._cycle_basis
        sigma_xu = sigma_xn @ c_mat.T
        q_uu = _symmetrize(c_mat @ sigma_nn @ c_mat.T)
        n_hat = np.array([est.atDouble(k) for k in self._edge_keys], dtype=float)
        u_hat = c_mat @ n_hat

        return _ConditioningPrep(
            target_keys=t_keys,
            target_dims=t_dims,
            est=est,
            base_values=base_values,
            cur_delta=cur_delta,
            u_hat=u_hat,
            sigma_xx=_symmetrize(sigma_xx),
            sigma_xu=sigma_xu,
            q_uu=q_uu,
        )

    @staticmethod
    def _retract(prep: _ConditioningPrep, delta_x: np.ndarray) -> gtsam.Values:
        vv = gtsam.VectorValues()
        offset = 0
        for key, dim in zip(prep.target_keys, prep.target_dims):
            step = np.asarray(delta_x[offset:offset + dim], dtype=float)
            if prep.cur_delta is not None and prep.cur_delta.exists(key):
                step = np.asarray(prep.cur_delta.at(key), dtype=float) + step
            vv.insert(key, step)
            offset += dim
        return prep.base_values.retract(vv)

    def resolve(self, source: GraphSource, values: gtsam.Values,
                target_keys: Sequence[int], compute_second: bool = True,
                reduction: gtsam.LatticeReduction = gtsam.LatticeReduction.MLAMBDA,
                ) -> ManifoldArResult:
        """Full integer ambiguity resolution with manifold conditioning."""
        prep = self._prepare(source, values, target_keys)
        dummy_target = [self._edge_keys[0]]
        res = self.amb_graph.resolve(
            source, prep.est, dummy_target, compute_second, reduction)

        u_int = np.asarray(res.integerCycles, dtype=float)
        gain = _solve_gain(prep.q_uu, prep.sigma_xu)
        delta_x = gain @ (u_int - prep.u_hat)
        cond_cov = _symmetrize(prep.sigma_xx - gain @ prep.sigma_xu.T)
        target_values = self._retract(prep, delta_x)

        return ManifoldArResult(
            integer_cycles=u_int,
            target_values=target_values,
            target_delta=delta_x,
            target_covariance=cond_cov,
            squared_distance=float(res.squaredDistance),
            second_squared_distance=float(res.secondSquaredDistance),
        )

    def resolve_partial(self, source: GraphSource, values: gtsam.Values,
                        target_keys: Sequence[int],
                        params: gtsam.GnssPartialAmbiguityParams,
                        ) -> ManifoldParResult:
        """Z-space partial ambiguity resolution with manifold conditioning."""
        prep = self._prepare(source, values, target_keys)
        dummy_target = [self._edge_keys[0]]
        res = self.amb_graph.resolvePartial(source, prep.est, dummy_target, params)

        if not res.fixed:
            return ManifoldParResult(
                fixed=False,
                num_fixed=int(res.numFixed),
                num_total=int(res.numTotal),
                ratio=float(res.ratio()),
                success_rate=float(res.successRate),
                fixed_z=np.asarray(res.fixedZ, dtype=float),
                z_transform=np.asarray(res.zTransform, dtype=float),
                target_values=gtsam.Values(),
                target_delta=np.zeros(prep.sigma_xx.shape[0], dtype=float),
                target_covariance=prep.sigma_xx,
                squared_distance=float(res.squaredDistance),
                second_squared_distance=float(res.secondSquaredDistance),
            )

        z_transform = np.asarray(res.zTransform, dtype=float)
        fixed_z = np.asarray(res.fixedZ, dtype=float)
        z_hat2 = z_transform @ prep.u_hat
        q_z2 = _symmetrize(z_transform @ prep.q_uu @ z_transform.T)
        sigma_xz2 = prep.sigma_xu @ z_transform.T
        gain_z2 = _solve_gain(q_z2, sigma_xz2)
        delta_x = gain_z2 @ (fixed_z - z_hat2)
        cond_cov = _symmetrize(prep.sigma_xx - gain_z2 @ sigma_xz2.T)
        target_values = self._retract(prep, delta_x)

        return ManifoldParResult(
            fixed=True,
            num_fixed=int(res.numFixed),
            num_total=int(res.numTotal),
            ratio=float(res.ratio()),
            success_rate=float(res.successRate),
            fixed_z=fixed_z,
            z_transform=z_transform,
            target_values=target_values,
            target_delta=delta_x,
            target_covariance=cond_cov,
            squared_distance=float(res.squaredDistance),
            second_squared_distance=float(res.secondSquaredDistance),
        )

    def resolve_hybrid(self, source: GraphSource, values: gtsam.Values,
                       target_keys: Sequence[int], k_best: int = 10,
                       reduction: gtsam.LatticeReduction = gtsam.LatticeReduction.MLAMBDA,
                       ) -> ManifoldHybridResult:
        """Truncated BIE (Teunissen 2003) retracted onto target manifolds."""
        prep = self._prepare(source, values, target_keys)
        dummy_target = [self._edge_keys[0]]
        hyb = self.amb_graph.resolveHybrid(
            source, prep.est, dummy_target, k_best, reduction)

        candidates = np.asarray(hyb.integerCandidates, dtype=float)
        d2 = np.asarray(hyb.squaredDistances, dtype=float)
        if candidates.ndim == 1:
            candidates = candidates.reshape(1, -1)

        log_w = -0.5 * (d2 - float(np.min(d2)))
        weights = np.exp(log_w)
        weights /= float(np.sum(weights))

        u_bie = weights @ candidates
        gain = _solve_gain(prep.q_uu, prep.sigma_xu)
        delta_bie = gain @ (u_bie - prep.u_hat)
        cond_cov = _symmetrize(prep.sigma_xx - gain @ prep.sigma_xu.T)
        bie_values = self._retract(prep, delta_bie)

        return ManifoldHybridResult(
            integer_candidates=candidates,
            squared_distances=d2,
            weights=weights,
            bie_values=bie_values,
            bie_delta=delta_bie,
            target_covariance=cond_cov,
        )
