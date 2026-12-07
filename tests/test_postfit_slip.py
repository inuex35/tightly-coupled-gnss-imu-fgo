"""Post-fit DDCP integer-jump slip detection."""
from types import SimpleNamespace

import numpy as np

from gnss_fgo.slip import SatStateMap, detect_postfit_slips, integer_jump

LAM = 0.19
SIG = 0.003


class _Factor:
    def __init__(self, res):
        self.res = res

    def unwhitenedError(self, _est):
        return np.array([self.res])


def _tc():
    tc = SimpleNamespace(_sat_states=SatStateMap())
    for s in (1, 2, 3, 4):
        tc._sat_states.get(s, 0).amb_key = 100 + s
    return tc


def _cp(res_by_sat, ref=1):
    return [(ref, s, 0, LAM, SIG, _Factor(r)) for s, r in res_by_sat.items()]


def test_integer_jump_accepts_whole_cycles_only():
    assert integer_jump(2 * LAM + 0.002, LAM, SIG) == 2
    assert integer_jump(-LAM, LAM, SIG) == -1
    assert integer_jump(0.3 * LAM, LAM, SIG) == 0       # below half a cycle
    assert integer_jump(1.4 * LAM, LAM, SIG) == 0       # multipath / position error


def test_single_epoch_jump_is_flagged_not_reset():
    tc = _tc()
    flagged, reset = detect_postfit_slips(tc, None, _cp({2: LAM, 3: 0.0, 4: 0.001}))
    assert flagged == {(2, 0)} and not reset
    assert tc._sat_states.get(2, 0).amb_key == 102


def test_same_jump_twice_resets_target_arc():
    tc = _tc()
    detect_postfit_slips(tc, None, _cp({2: LAM, 3: 0.0, 4: 0.001}))
    _, reset = detect_postfit_slips(tc, None, _cp({2: LAM, 3: 0.0, 4: 0.001}))
    assert reset == {(2, 0)}
    assert tc._sat_states.get(2, 0).amb_key is None


def test_common_jump_blames_reference():
    tc = _tc()
    cp = _cp({2: LAM, 3: LAM, 4: LAM})
    detect_postfit_slips(tc, None, cp)
    _, reset = detect_postfit_slips(tc, None, cp)
    assert reset == {(1, 0)}
    assert tc._sat_states.get(2, 0).amb_key == 102


def test_non_integer_offset_is_ignored():
    tc = _tc()
    for _ in range(3):
        flagged, reset = detect_postfit_slips(tc, None, _cp({2: 0.7 * LAM, 3: 1.5 * LAM, 4: 0.0}))
    assert not flagged and not reset
