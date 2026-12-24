"""Position and mode transitions for float, BIE and integer solutions."""
from types import SimpleNamespace

import numpy as np
import pytest

from gnss_fgo.runner import _decide_fix_or_flt


@pytest.mark.parametrize("fixed,offset,tag,mode", [
    (0, None, "FLT", 5),
    (0, 0.01, "FLT", 5),
    (12, 0.01, "FIX", 4),
])
def test_solution_mode(fixed, offset, tag, mode):
    tc = SimpleNamespace(nav=SimpleNamespace(smode=4 if mode == 5 else 5))
    info = {}
    candidate = None if offset is None else np.array([offset, 0., 0.])
    sol, result, count = _decide_fix_or_flt(tc, np.zeros(3), fixed, candidate, info)
    np.testing.assert_array_equal(sol, [offset or 0., 0., 0.])
    assert (result, count, tc.nav.smode) == (tag, fixed, mode)
    assert info == ({"lambda_correction": offset} if fixed else {})
