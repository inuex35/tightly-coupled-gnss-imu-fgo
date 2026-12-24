"""IMU input formats and integration boundaries."""
import gtsam
import numpy as np

from gnss_fgo import batch, load_imu_csv
from gnss_fgo.utils import as_imu_arrays, imu_cut, integrate_imu_segment, make_imu_params


def test_imu_csv_single_sample(tmp_path):
    path = tmp_path / "imu.csv"
    path.write_text("tow,id,ax,ay,az,gx,gy,gz\n1,0,2,3,4,90,0,-90\n")
    rows = load_imu_csv(path)
    assert rows[0]["tow"] == 1
    for imu in (as_imu_arrays(rows), load_imu_csv(path, as_arrays=True), batch.load_imu_csv(path)):
        np.testing.assert_array_equal(imu[1], [[2, 3, 4]])
        np.testing.assert_allclose(imu[2], [[np.pi / 2, 0, -np.pi / 2]])


def test_imu_boundary_and_gap():
    imu = np.array([0., 0.01, 0.0200005, 0.25]), np.zeros((4, 3)), np.ones((4, 3))
    cut = imu_cut(imu[0], np.array([0.02, 0.04, 0.25]))
    np.testing.assert_array_equal(cut, [3, 3, 4])
    params, bias = make_imu_params(), gtsam.imuBias.ConstantBias()
    # Sequential integration bounds the duration assigned to a late sample.
    pim, count, _ = integrate_imu_segment(params, bias, imu, cut[1], cut[2])
    assert count == 1 and np.isclose(pim.deltaTij(), 0.01)
    # Batch integration extends the last known measurement over an empty interval.
    pim, count, mean = integrate_imu_segment(params, bias, imu, cut[0], cut[1], 0.02, 0.04)
    assert count == 0 and np.isclose(pim.deltaTij(), 0.02)
    np.testing.assert_array_equal(mean, np.zeros(3))
