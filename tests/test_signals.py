from types import SimpleNamespace

import numpy as np
import pytest
from cssrlib.gnss import prn2sat, rSigRnx, uGNSS
from cssrlib.rinex import rnxdec

from gnss_fgo import batch_preparation as bp
from gnss_fgo.factors import doppler_signal, sd_observations, sd_obs_sigma
from gnss_fgo.slip import (SatStateMap, detect_dop_slip, detect_slips_and_reset_ambiguities,
                           slipped_frequencies)
from gnss_fgo.utils import auto_detect_signals_with_doppler


def test_common_bands_in_priority_order_with_rover_doppler():
    def signals(names):
        return {uGNSS.GPS: dict(enumerate(map(rSigRnx, names.split())))}

    rover = signals('GC5Q GL5Q GS5Q GD5Q GC2W GL2W GS2W GD2W '
                    'GC1C GL1C GS1C GD1C GC1W GD1W')
    base = signals('GC1C GL1C GS1C GD1C GC2W GL2W GC5Q GL5Q GS5Q')
    # L2 lacks base SNR. Keep the first L1 code and the last L1 Doppler.
    selected, reference = auto_detect_signals_with_doppler(rover, base)
    common = 'GC1C GL1C GS1C GC5Q GL5Q GS5Q'.split()
    assert list(map(str, selected)) == common + ['GD1W', 'GD5Q']
    assert list(map(str, reference)) == common


def test_sd_keeps_zero_phase_difference_and_code_only_bands():
    rover = SimpleNamespace(P=np.array([[1., 2., 3., 0.]]), L=np.array([[1., 2., 3., 4.]]))
    base = SimpleNamespace(P=np.full((1, 4), 1.), L=np.array([[1., 0., 4., 5.]]))
    rows = list(sd_observations(rover, base, 0, 0, [0.2, 0.3], 4))
    assert [(f, code, phase) for f, code, phase, *_ in rows] == [
        (0, 0., 0.), (1, 1., None), (2, 2., None)]


def test_slip_history_across_missing_epoch():
    obs = SimpleNamespace(L=np.array([[10., 20.]]), lli=np.array([[1, 0]]))
    batch, sequential = SatStateMap(), SatStateMap()

    def detect(history, epoch=None):
        return slipped_frequencies(obs, 0, 1, [0.2, 0.3], 2, None, history, 0.1, epoch)

    assert detect(batch, 0) == detect(sequential) == {0}
    obs.lli[:] = 0
    obs.L[0, 0] += 1
    assert detect(batch, 2) == set()
    assert detect(sequential) == {0, 1}
    obs.L[0, 0] += 1
    assert detect(batch, 3) == {0, 1}


def test_outage_advances_key_generation_even_before_phase_is_available():
    history = SatStateMap(maxout=1)
    tc = SimpleNamespace(_sat_states=history, nav=SimpleNamespace(nf=2, glo_ch={}),
                         cfg=SimpleNamespace(thres_slip=0.1))
    obs = SimpleNamespace(sig={}, L=np.zeros((1, 2)))
    detect_slips_and_reset_ambiguities(tc, obs, obs, [1], [0])
    detect_slips_and_reset_ambiguities(tc, obs, obs, [], [])
    assert history.get(1, 1).amb_gen == 0
    detect_slips_and_reset_ambiguities(tc, obs, obs, [], [])
    assert history.get(1, 1).amb_gen == 1


def test_varerr_zenith_values():
    tc = SimpleNamespace(cfg=SimpleNamespace(err_eratio_pr=100., err_a=0.001))
    code = sd_obs_sigma(tc, True, 45., 45., 0.2)
    phase = sd_obs_sigma(tc, False, 45., 45., 0.2)
    low = sd_obs_sigma(tc, True, 35., 45., 0.2)
    assert np.hypot(code, code) == pytest.approx(0.2828, abs=2e-3)
    assert np.hypot(phase, phase) == pytest.approx(0.002860, abs=2e-5)
    assert np.hypot(code, low) / np.hypot(code, code) == pytest.approx(np.sqrt(13 / 4), rel=1e-3)


@pytest.mark.parametrize("system,prefix,tracking,channel", [
    (uGNSS.GPS, "G", "W", None),
    (uGNSS.GLO, "R", "C", -7),
])
@pytest.mark.parametrize("missing_first", [False, True])
def test_doppler_columns_match_carrier_band(system, prefix, tracking, channel, missing_first):
    # The decoder stores each measurement type in its own compact columns.
    def signal(typ, band):
        return rSigRnx(f"{prefix}{typ}{band}{tracking}")

    decoder = rnxdec()
    decoder.setSignals([signal("L", 1), signal("L", 2),
                        signal("S", 1), signal("S", 2)] +
                       ([] if missing_first else [signal("D", 1)]) + [signal("D", 2)])
    sat = prn2sat(system, 1)
    obs = SimpleNamespace(sat=[sat], sig=decoder.sig_tab, L=np.array([[1000., 2000.]]),
                          D=np.array([[100.] if missing_first else [0., 100.]]),
                          S=np.array([[40., 31.]]))
    glo_ch = {sat: channel} if channel is not None else {}
    wavelength = signal("D", 2).wavelength(channel)
    assert doppler_signal(obs, 0, sat, glo_ch, 2) == pytest.approx((100., wavelength, 31.))
    rows = []
    bp._doppler_rows(rows, 0, obs, np.array([[2e7, 0., 0.]]), np.zeros((1, 3)),
                     np.zeros(3), np.array([1., 0., 0.]), 0., glo_ch)
    assert len(rows) == 1
    row = rows[0]
    assert (row[bp.D_HZ], row[bp.D_LAM], row[bp.D_SNR]) == pytest.approx(
        (100., wavelength, 31.))

    history = {}
    assert detect_dop_slip(obs, 0, sat, 2, 0., history) == set()
    # L1 changes by a different number of cycles, but L2 agrees with Doppler.
    obs.L[0] -= [80., 100.]
    assert detect_dop_slip(obs, 0, sat, 2, 1., history) == set()
    assert set(history) == {(sat, 1)}
    # A genuine jump resets the L2 arc, never the L1 arc.
    obs.L[0] -= [80., 90.]
    assert detect_dop_slip(obs, 0, sat, 2, 2., history) == {1}


def test_doppler_missing_matching_snr_and_phase():
    decoder = rnxdec()
    decoder.setSignals([rSigRnx(s) for s in ("GL1C", "GS1C", "GD2W")])
    sat = prn2sat(uGNSS.GPS, 1)
    obs = SimpleNamespace(sig=decoder.sig_tab, L=np.array([[100.]]),
                          D=np.array([[100.]]), S=np.array([[40.]]))
    assert doppler_signal(obs, 0, sat, {}, 2) == pytest.approx(
        (100., rSigRnx("GD2W").wavelength(), 0.))
    history = {}
    assert detect_dop_slip(obs, 0, sat, 2, 0., history) == set()
    assert history == {}
