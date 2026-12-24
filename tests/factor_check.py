"""Check GTSAM Jacobians by central differences in local coordinates."""
import gtsam
import numpy as np


def check_factor_jacobians(factor, values, atol=1e-4, eps=1e-3):
    """A 1 mm step avoids cancellation when subtracting GNSS ranges near 2e7 m."""
    analytic, _ = factor.linearize(values).jacobian()
    noise = factor.noiseModel()
    if isinstance(noise, gtsam.noiseModel.Diagonal):
        analytic = analytic * noise.sigmas()[:, None]
        residual = factor.unwhitenedError
    else:
        # The linearized RHS is the negative whitened residual.
        def residual(point):
            return -factor.linearize(point).jacobian()[1]

    zeros = values.zeroVectors()
    column = 0
    for key in factor.keys():
        for step in eps * np.eye(zeros.at(key).size):
            delta = gtsam.VectorValues()
            delta.insert(key, step)
            plus = residual(values.retract(delta))
            minus = residual(values.retract(delta.scale(-1.0)))
            numeric = (plus - minus) / (2 * eps)
            np.testing.assert_allclose(analytic[:, column], numeric, atol=atol, rtol=0,
                                       err_msg=f"key={key}, column={column}")
            column += 1
    assert column == analytic.shape[1]
