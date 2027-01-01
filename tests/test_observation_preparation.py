"""Observation selection retains receiver ordering and zero-SD validity."""

from types import SimpleNamespace

import numpy as np

from gnss_fgo.observation_preparation import prepare_observations


def test_common_preparation_builds_masks_without_differencing():
    obs = SimpleNamespace(P=np.array([[10., 20.], [30., 40.]]),
                          L=np.array([[100., 200.], [300., 400.]]))
    base = SimpleNamespace(P=np.array([[30., 35.], [9., 0.]]),
                           L=np.array([[299., 399.], [100., 190.]]))
    common = SimpleNamespace(
        sat=np.array([1, 2]), iu=np.array([1, 0]), ir=np.array([0, 1]),
        el=np.array([0.5, 0.8]), rs=np.zeros((2, 3)), rsb=np.ones((2, 3)),
        vs=np.zeros((2, 3)), edt=np.array([[False, True], [False, False]]),
        edtb=np.zeros((2, 2), dtype=bool))

    class Engine:
        nav = SimpleNamespace(nf=2)

        def prepare_common_observations(self, rover, receiver, pos_pred):
            assert rover is obs and receiver is base
            return common

    epoch = prepare_observations(Engine(), obs, base, np.zeros(3))
    np.testing.assert_array_equal(epoch.code_valid, [[False, False], [True, False]])
    np.testing.assert_array_equal(epoch.phase_valid, [[True, False], [False, True]])
    assert epoch.rs is common.rs and epoch.rsb is common.rsb
    assert prepare_observations(Engine(), obs, None, np.zeros(3)) is None
