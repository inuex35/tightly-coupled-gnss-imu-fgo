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


def test_urbannav_f9p_doppler_default_and_override(monkeypatch, tmp_path):
    import sys

    urban = load_example("run_urbannav")
    monkeypatch.setattr(urban, "_prepare_tokyo", lambda *_: (
        tmp_path / "rov", tmp_path / "base", tmp_path / "nav",
        tmp_path / "imu", tmp_path / "ref", "0,0,0", "0.2", {}))
    monkeypatch.setattr(urban.runpy, "run_path", lambda *a, **kw: None)
    monkeypatch.setattr(urban, "_print_metrics", lambda *a, **kw: None)
    for value in (None, "0.07"):
        env = {} if value is None else {"DOP_SIGMA0": value}
        monkeypatch.setattr(urban.os, "environ", env)
        monkeypatch.setattr(sys, "argv", ["run_urbannav.py", "Odaiba", "seq",
                                        "--work-dir", str(tmp_path)])
        urban.main()
        assert env["DOP_SIGMA0"] == (value or "0.05")


def test_hk_converts_imu_sample_noise_to_density(monkeypatch, tmp_path):
    urban = load_example("run_urbannav")
    data = tmp_path / "data"
    hk = data / "HK-Medium"
    hk.mkdir(parents=True)
    (hk / "gt.txt").write_text("")
    (hk / "imu.csv").write_text(
        "%time,field.angular_velocity.x,field.angular_velocity.y,"
        "field.angular_velocity.z,field.linear_acceleration.x,"
        "field.linear_acceleration.y,field.linear_acceleration.z\n"
        "1621234560000000000,0,0,0,0,0,9.81\n")
    monkeypatch.setattr(urban, "_fix_rinex_bds_c1i", lambda *_: None)
    _, _, _, _, _, lever, dt_fill, cfg = urban._prepare_hk(
        "HK-Medium", data, tmp_path)
    assert lever == "-0.56,0,-0.21"
    assert dt_fill == "none"
    assert {k: float(v) for k, v in cfg.items()} == {
        "ACC_NOISE": 1.1197412605492375e-02 / np.sqrt(400.0),
        "GYRO_NOISE": 1.0270904839480961e-02 / np.sqrt(400.0),
        "ACC_BIAS_RW": 4.65e-6,
        "GYRO_BIAS_RW": 8.73e-5,
    }
