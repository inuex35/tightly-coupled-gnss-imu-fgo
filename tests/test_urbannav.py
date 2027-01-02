"""UrbanNav benchmark adapters and evaluation edge cases."""
import importlib.util
from pathlib import Path

import numpy as np

from gnss_fgo.config import observation_fill_from_env


def load_example(name):
    path = Path(__file__).resolve().parents[1] / "examples" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_observation_fill(monkeypatch):
    monkeypatch.delenv("DT_FILL", raising=False)
    assert observation_fill_from_env() == 0.2
    monkeypatch.setenv("DT_FILL", "none")
    assert observation_fill_from_env() is None
    monkeypatch.setenv("DT_FILL", "1")
    assert observation_fill_from_env() == 1.0


def test_reference_matching(tmp_path):
    batch = load_example("run_batch_tc")
    ref = np.zeros((2, 14))
    ref[:, 0] = [20, 25]
    ref[:, 5:8] = [[1, 2, 3], [4, 5, 6]]
    path = tmp_path / "ref.csv"
    np.savetxt(path, ref, delimiter=",", header="reference", comments="")
    xyz = batch.reference_ecef(path, np.array([20.04, 22, 24.97]))
    np.testing.assert_equal(xyz, [[1, 2, 3], [np.nan]*3, [4, 5, 6]])


def test_urbannav_reports_raw_when_no_fix(tmp_path, capsys):
    urban = load_example("run_urbannav")
    path = tmp_path / "result.npz"
    base = np.array([6378137., 0., 0.])
    np.savez(path, base_xyz=base, sol_xyz=[base + [0, 1, 0], base],
             truth_xyz=[base, [np.nan]*3], smode=[5, 4])
    urban._print_metrics(path, tokyo=True)
    output = capsys.readouterr().out
    assert "Raw antenna vs GT: n=1/2 FIX=0.00%" in output
    assert "RMS=1.0000m" in output
    assert "Aligned diagnostic" not in output
