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
        tmp_path / "imu", tmp_path / "ref"))
    monkeypatch.setattr(urban.runpy, "run_path", lambda *a, **kw: None)
    monkeypatch.setattr(urban, "_print_metrics", lambda *a, **kw: None)
    for value in (None, "0.07"):
        env = {} if value is None else {"DOP_SIGMA0": value, "LEVER_ARM": "1,2,3",
                                        "ACC_NOISE": "0.001", "ARMODE": "0", "DT_FILL": "none"}
        monkeypatch.setattr(urban.os, "environ", env)
        monkeypatch.setattr(sys, "argv", ["run_urbannav.py", "Odaiba", "seq",
                                        "--work-dir", str(tmp_path), "--data-dir", str(tmp_path),
                                        "--max-epochs", "100"])
        urban.main()
        assert env["DOP_SIGMA0"] == (value or "0.05")
        assert env["MAX_EP"] == "100"
        assert env["LEVER_ARM"] == ("1,2,3" if value else "0.0,0.0,0.0")
        assert env["DT_FILL"] == ("none" if value else "0.2")
        if value:
            assert env["ACC_NOISE"] == "0.001"
            assert env["ARMODE"] == "0"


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
    urban._prepare_hk("HK-Medium", data, tmp_path)
    config = urban._load_config(Path(urban.__file__).with_name("configs") / "urbannav_hk.yaml")
    assert config["LEVER_ARM"] == "-0.56,0.0,-0.21"
    assert config["DT_FILL"] == "none"
    assert {k: float(config[k]) for k in ("ACC_NOISE", "GYRO_NOISE", "ACC_BIAS_RW", "GYRO_BIAS_RW")} == {
        "ACC_NOISE": 1.1197412605492375e-02 / np.sqrt(400.0),
        "GYRO_NOISE": 1.0270904839480961e-02 / np.sqrt(400.0),
        "ACC_BIAS_RW": 4.65e-6,
        "GYRO_BIAS_RW": 8.73e-5,
    }


def test_batch_frontend_config_from_environment(monkeypatch):
    import sys

    batch = load_example("run_batch_tc")
    monkeypatch.setattr(sys, "argv", ["run_batch_tc.py", "rov", "base", "nav", "imu"])
    for name in ("CACHE", "MAX_EP", "OUT_NPZ", "SAVE_NPZ", "BASE_LLH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ELMIN_DEG", "20")
    monkeypatch.setenv("THRES_SLIP", "0.2")
    monkeypatch.setenv("CNR_MIN_DBHZ", "30")
    monkeypatch.setenv("DOP_SIGMA0", "0.07")
    calls = {}
    monkeypatch.setattr(batch, "prepare", lambda *args, **kwargs: calls.update(kwargs) or {})
    monkeypatch.setattr(batch, "load_imu_csv", lambda *_: None)

    def run(_meas, _imu, cfg, **kwargs):
        assert cfg.tc.dop_sigma0 == 0.07
        return {}

    monkeypatch.setattr(batch, "run_batch", run)
    batch.main()
    assert calls["elmin_deg"] == 20
    assert calls["gf_jump"] == 0.2
    assert calls["cnr_min_dbhz"] == 30


def test_urbannav_yaml_override(monkeypatch, tmp_path):
    urban = load_example("run_urbannav")
    env = {"DOP_SIGMA0": "0.06"}
    monkeypatch.setattr(urban.os, "environ", env)
    config = tmp_path / "custom.yaml"
    config.write_text("DOP_SIGMA0: 0.07\nLEVER_ARM: [1, 2, 3]\nARMODE: 0\n")
    urban._apply_config("HK-Deep", config)
    assert env["DOP_SIGMA0"] == "0.06"
    assert env["LEVER_ARM"] == "1,2,3"
    assert env["ARMODE"] == "0"
    assert float(env["ACC_NOISE"]) == 1.1197412605492375e-02 / np.sqrt(400.0)


def test_plot_datum_alignment_uses_only_gt_matched_fix(monkeypatch):
    from cssrlib.gnss import ecef2pos, xyz2enu

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    plot = load_example("plot_urbannav")
    base = np.array([-3950000., 3350000., 3700000.])
    R = xyz2enu(ecef2pos(base))
    truth = np.tile(base, (4, 1))
    truth[3] = np.nan
    offset = np.array([-0.72, 0.03, -0.05])
    sol = base + np.array([offset, offset, offset + [2., 0., 0.], [9., 9., 9.]]) @ R
    corrected, fitted = plot.datum_aligned_solution(sol, truth, base,
                                                    np.array([True, True, False, True]))
    np.testing.assert_allclose(fitted, offset, atol=1e-8)
    np.testing.assert_allclose((corrected[:3] - truth[:3]) @ R.T,
                               [[0., 0., 0.], [0., 0., 0.], [2., 0., 0.]], atol=1e-8)
