"""Conversion from observed Doppler shifts to per-satellite range rates."""
import numpy as np

from gnss_fgo.factors import doppler_factor


def test_doppler_uses_each_wavelength_and_snr():
    l1, l5 = 0.190293672798365, 299792458.0 / 1176450000.0
    rows = [
        (np.array([2e7, 1e7, 0.]), np.array([0., 3e3, 0.]), -350., l5, 35.),
        (np.array([1e7, 0., 2e7]), np.array([3e3, 0., 0.]), 500., l1, 45.),
    ]
    factor = doppler_factor(0, rows, np.array([-3961900., 3349000., 3698215.]), 0.05)
    epoch = factor.epoch()
    assert epoch.size() == 2
    np.testing.assert_allclose([epoch.measured(i) for i in range(2)], [350 * l5, -500 * l1])
    np.testing.assert_allclose([epoch.sigma(i) for i in range(2)], [0.05 * np.sqrt(10), 0.05])


def test_rover_doppler_rows_include_noncommon_satellites(monkeypatch):
    from types import SimpleNamespace
    import gnss_fgo.factors as factors

    obs = SimpleNamespace(sat=np.arange(1, 7))
    tc = SimpleNamespace(
        nav=SimpleNamespace(nf=2, glo_ch={}, elmin=np.deg2rad(15.)),
        cfg=SimpleNamespace(cnr_min_dbhz=25.),
        R_enu2ecef=np.eye(3),
    )
    receiver = np.array([6378137., 0., 0.])
    rs = receiver + np.array([
        [0, 0, 2e7], [1e7, 0, 2e7], [0, 1e7, 2e7],
        [0, 0, -2e7], [1e7, 0, 2e7], [0, 0, 2e7],
    ])
    vs = np.zeros_like(rs)
    svh = np.array([0, 0, 1, 0, 0, 0])
    dd = SimpleNamespace(rs=rs, vs=vs, svh=svh, iu=[0])

    def signal(_obs, i, *_):
        if i == 5:
            return None
        return (float(i + 1), 0.19, 20. if i == 4 else 45.)

    monkeypatch.setattr(factors, "doppler_signal", signal)
    # Only the first row is common to the base; second is healthy rover-only.
    # Reject unhealthy, below mask, low C/N0 and missing Doppler.
    rows = factors.rover_doppler_rows(tc, obs, dd, receiver)
    assert [row[2] for row in rows] == [1., 2.]

    # No shared base/rover rows must not prevent a Doppler factor.
    monkeypatch.setattr(factors, "satposs", lambda *_: (rs, vs, None, svh, 6))
    rows = factors.rover_doppler_rows(tc, obs, None, receiver)
    assert [row[2] for row in rows] == [1., 2.]
