"""Conversion from observed Doppler shifts to per-satellite range rates."""
import gtsam
import numpy as np

from gnss_fgo.factors import fill_sd_doppler


def test_doppler_uses_each_wavelength_and_snr():
    l1, l5 = 0.190293672798365, 299792458.0 / 1176450000.0
    rows = [
        (np.array([2e7, 1e7, 0.]), np.array([0., 3e3, 0.]), -350., l5, 35.),
        (np.array([1e7, 0., 2e7]), np.array([3e3, 0., 0.]), 500., l1, 45.),
    ]
    factor = gtsam.SingleDifferenceDopplerFactor(0, gtsam.ClockElimination.Projection)
    fill_sd_doppler(factor, rows, np.array([-3961900., 3349000., 3698215.]), 0.05)
    epoch = factor.epoch()
    assert epoch.size() == 2
    np.testing.assert_allclose([epoch.measured(i) for i in range(2)], [350 * l5, -500 * l1])
    np.testing.assert_allclose([epoch.sigma(i) for i in range(2)], [0.05 * np.sqrt(10), 0.05])
