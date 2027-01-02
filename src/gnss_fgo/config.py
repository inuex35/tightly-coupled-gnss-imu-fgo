"""TcConfig and BatchConfig — physical & statistical parameters (env-overridable)."""

import os
from dataclasses import dataclass, field, fields

import numpy as np

from .utils import (
    IMU_ACCEL_BIAS_SIGMA,
    IMU_ACCEL_NOISE,
    IMU_GYRO_BIAS_SIGMA,
    IMU_GYRO_NOISE,
    make_imu_params,
)


def _env(name, default):
    raw = os.getenv(name, str(default))
    try:
        return type(default)(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} must be of type {type(default).__name__}") from None


def lever_arm_from_env():
    values = np.array([float(x) for x in os.getenv("LEVER_ARM", "0.31,0,0.55").split(",")])
    return np.repeat(values, 3) if values.size == 1 else values


def observation_fill_from_env():
    """GNSS epoch spacing for gap filling; 'none' or '0' disables filling."""
    value = os.getenv("DT_FILL", "0.2").strip().lower()
    return None if value in ("", "none", "0") else float(value)


@dataclass
class TcConfig:
    """Minimal physical & statistical parameters for ImuGnssTc (env-overridable)."""

    # 1. GNSS observation model (4)
    err_a: float = 0.003           # carrier-phase σ scale [m] at 45 dB-Hz
    err_eratio_pr: float = 300.0   # pseudorange / carrier-phase σ ratio
    elmin_deg: float = 15.0        # satellite elevation mask [deg]
    cnr_min_dbhz: float = 25.0     # minimum C/N0 [dB-Hz]

    # 2. Non-holonomic vehicle constraint (4)
    nhc_sigma_lat: float = 0.3     # body lateral velocity σ [m/s] (0 = off)
    nhc_sigma_vert: float = 0.2    # body vertical velocity σ [m/s] (0 = off)
    nhc_lever: str = '0,0,0'       # IMU -> rear-axle lever arm [m]
    nhc_calib_rw: float = 1e-5     # mount [pitch, yaw] random walk σ [rad/epoch]

    # 3. Cycle slip, ambiguity random walk, AR & sliding window (4)
    thres_slip: float = 0.15       # geometry-free cycle slip threshold [m]
    amb_rw_sigma: float = 0.001    # carrier-phase ambiguity random walk σ [cyc/epoch] (> 0)
    armode: int = 2                # AR mode (0=off, 1=continuous, 2=fix-and-hold)
    fls_lag: float = 1.0           # FixedLagSmoother window [s]
    factorization: str = "CHOLESKY"  # use "QR" if ill-conditioned

    # SD Doppler sigma [m/s] (env DOP_SIGMA0); 0.03 = mosaic-X5 open-sky velocity accuracy 3 cm/s RMS
    dop_sigma0: float = 0.03

    # 4. IMU noise PSDs (env ACC_NOISE, GYRO_NOISE, ACC_BIAS_RW, GYRO_BIAS_RW)
    acc_noise: float = IMU_ACCEL_NOISE
    gyro_noise: float = IMU_GYRO_NOISE
    acc_bias_rw: float = IMU_ACCEL_BIAS_SIGMA
    gyro_bias_rw: float = IMU_GYRO_BIAS_SIGMA

    @classmethod
    def from_env(cls):
        """Build a TcConfig with every field overridable via its UPPER_CASE env var."""
        return cls(**{f.name: _env(f.name.upper(), f.default) for f in fields(cls)})

    def imu_params(self):
        return make_imu_params(self.acc_noise, self.gyro_noise, self.acc_bias_rw, self.gyro_bias_rw)


@dataclass
class BatchConfig:
    """Batch-only runtime options; GNSS/IMU/NHC physics are shared via ``tc``."""

    tc: TcConfig = field(default_factory=TcConfig.from_env)
    lever: np.ndarray = field(default_factory=lever_arm_from_env)
    solver: str = field(default_factory=lambda: _env("BATCH_SOLVER", "auto"))
    max_iters: int = field(default_factory=lambda: _env("BATCH_MAX_ITERS", 200))
    lambda_workers: int = field(default_factory=lambda: _env("AR_LAMBDA_WORKERS", 0))  # 0 = all cores, 1 = serial
    ratio: float | None = field(
        default_factory=lambda: _env("AR_RATIO", 0.0) or None)  # None = FFRT

    @property
    def sig_cp(self) -> float:
        return self.tc.err_a

    @property
    def sig_pr(self) -> float:
        return self.tc.err_a * self.tc.err_eratio_pr
