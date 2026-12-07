"""SingleDifferenceDopplerFactor shim: prefer upstream gtsam, fallback to local C++ extension."""

import gtsam

if hasattr(gtsam, "SingleDifferenceDopplerFactor") and hasattr(
    gtsam, "SingleDifferenceDopplerFactorArm"
):
    SingleDifferenceDopplerFactor = gtsam.SingleDifferenceDopplerFactor
    SingleDifferenceDopplerFactorArm = gtsam.SingleDifferenceDopplerFactorArm
else:
    from ._extra_factors import (
        SingleDifferenceDopplerFactor,
        SingleDifferenceDopplerFactorArm,
    )

__all__ = [
    "SingleDifferenceDopplerFactor",
    "SingleDifferenceDopplerFactorArm",
]
