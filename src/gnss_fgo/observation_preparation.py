"""Shared raw rover/base observation preparation for sequential and batch FGO."""

from dataclasses import dataclass

import numpy as np


@dataclass
class PreparedObservations:
    """Aligned raw observation rows, satellite geometry and validity masks.

    The legacy zero-SD sentinel is retained for the sequential pipeline;
    no single-difference observation values are computed here.
    """
    sat: object = ()
    iu: object = ()
    ir: object = ()
    el: object = ()
    rs: object = None
    rsb: object = None
    vs: object = None
    code_valid: object = None
    phase_valid: object = None

    @classmethod
    def from_common(cls, common, obs, obsb, nf):
        iu, ir = common.iu, common.ir
        code_valid = np.zeros((len(iu), nf), dtype=bool)
        phase_valid = np.zeros_like(code_valid)
        for dst, typ in ((code_valid, "P"), (phase_valid, "L")):
            rover, base = getattr(obs, typ), getattr(obsb, typ)
            n = min(nf, rover.shape[1], base.shape[1])
            u, b = rover[iu, :n], base[ir, :n]
            dst[:, :n] = ((u != 0) & (b != 0) & (u != b)
                          & ~common.edt[:, :n] & ~common.edtb[:, :n])
        return cls(common.sat, iu, ir, common.el, common.rs, common.rsb,
                   common.vs, code_valid, phase_valid)


def prepare_observations(engine, obs, obsb, pos_pred):
    """Compute satellite states and QC once; leave differencing to the FGO."""
    if obsb is None:
        return None
    common = engine.prepare_common_observations(obs, obsb, pos_pred=pos_pred)
    if common is None:
        return None
    return PreparedObservations.from_common(common, obs, obsb, engine.nav.nf)
