#pragma once

#include <gtsam/geometry/Point3.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/NoiseModelFactorN.h>

#include <memory>
#include <optional>
#include <string>

#include "gnss_fgo/cpp/gnss_common.hpp"

namespace gnss_fgo {

/**
 * Single-difference GNSS Doppler (range-rate) factor.
 *
 * Matches upstream borglab/gtsam#2964 two-wavelength model:
 *   error = offset + velCoeff . v_r
 */
class SingleDifferenceDopplerFactor
    : public gtsam::NoiseModelFactorN<gtsam::Vector3> {
 private:
  using Base = gtsam::NoiseModelFactorN<gtsam::Vector3>;

  double offset_ = 0.0;
  gtsam::Point3 velCoeff_{0, 0, 0};

 public:
  using Base::evaluateError;
  using shared_ptr = std::shared_ptr<SingleDifferenceDopplerFactor>;
  using This = SingleDifferenceDopplerFactor;

  SingleDifferenceDopplerFactor() = default;
  ~SingleDifferenceDopplerFactor() override = default;

  SingleDifferenceDopplerFactor(
      gtsam::Key velocityKey, double measuredDopplerTarget,
      double measuredDopplerRef, double wavelengthTarget, double wavelengthRef,
      const gtsam::Point3& satellitePosTarget,
      const gtsam::Point3& satelliteVelTarget,
      const gtsam::Point3& satellitePosRef,
      const gtsam::Point3& satelliteVelRef,
      const gtsam::Point3& receiverPosition,
      const gtsam::SharedNoiseModel& model = gtsam::noiseModel::Unit::Create(1),
      double satelliteClkDriftTarget = 0.0, double satelliteClkDriftRef = 0.0);

  gtsam::NonlinearFactor::shared_ptr clone() const override;

  void print(const std::string& s = "",
             const gtsam::KeyFormatter& keyFormatter =
                 gtsam::DefaultKeyFormatter) const override;

  bool equals(const gtsam::NonlinearFactor& expected,
              double tol = 1e-9) const override;

  gtsam::Vector evaluateError(
      const gtsam::Vector3& velocity,
      gtsam::OptionalMatrixType Hvelocity = nullptr) const override;

  double offset() const { return offset_; }
  const gtsam::Point3& velocityCoefficient() const { return velCoeff_; }
};

/**
 * Single-difference Doppler factor with a kinematic lever-arm correction.
 *
 * Matches upstream borglab/gtsam#2964 two-wavelength model with optional
 * ECEF-from-nav transform.
 */
class SingleDifferenceDopplerFactorArm
    : public gtsam::NoiseModelFactorN<gtsam::Pose3, gtsam::Vector3> {
 private:
  using Base = gtsam::NoiseModelFactorN<gtsam::Pose3, gtsam::Vector3>;

  double offset_ = 0.0;
  gtsam::Point3 velCoeff_{0, 0, 0};
  gtsam::Point3 leverArm_{0, 0, 0};
  std::optional<gtsam::Pose3> ecefTnav_;
  gtsam::Point3 leverVel_{0, 0, 0};

 public:
  using Base::evaluateError;
  using shared_ptr = std::shared_ptr<SingleDifferenceDopplerFactorArm>;
  using This = SingleDifferenceDopplerFactorArm;

  SingleDifferenceDopplerFactorArm() = default;
  ~SingleDifferenceDopplerFactorArm() override = default;

  /// Construct with an ECEF body pose key.
  SingleDifferenceDopplerFactorArm(
      gtsam::Key poseKey, gtsam::Key velocityKey, double measuredDopplerTarget,
      double measuredDopplerRef, double wavelengthTarget, double wavelengthRef,
      const gtsam::Point3& satellitePosTarget,
      const gtsam::Point3& satelliteVelTarget,
      const gtsam::Point3& satellitePosRef,
      const gtsam::Point3& satelliteVelRef,
      const gtsam::Point3& receiverPosition, const gtsam::Point3& leverArm,
      const gtsam::Point3& angularVelocity,
      const gtsam::SharedNoiseModel& model = gtsam::noiseModel::Unit::Create(1),
      double satelliteClkDriftTarget = 0.0, double satelliteClkDriftRef = 0.0);

  /// Construct with a local nav-frame pose key and ecef_T_nav.
  SingleDifferenceDopplerFactorArm(
      gtsam::Key poseKey, gtsam::Key velocityKey, double measuredDopplerTarget,
      double measuredDopplerRef, double wavelengthTarget, double wavelengthRef,
      const gtsam::Point3& satellitePosTarget,
      const gtsam::Point3& satelliteVelTarget,
      const gtsam::Point3& satellitePosRef,
      const gtsam::Point3& satelliteVelRef,
      const gtsam::Point3& receiverPosition, const gtsam::Point3& leverArm,
      const gtsam::Pose3& ecef_T_nav, const gtsam::Point3& angularVelocity,
      const gtsam::SharedNoiseModel& model = gtsam::noiseModel::Unit::Create(1),
      double satelliteClkDriftTarget = 0.0, double satelliteClkDriftRef = 0.0);

  gtsam::NonlinearFactor::shared_ptr clone() const override;

  void print(const std::string& s = "",
             const gtsam::KeyFormatter& keyFormatter =
                 gtsam::DefaultKeyFormatter) const override;

  bool equals(const gtsam::NonlinearFactor& expected,
              double tol = 1e-9) const override;

  gtsam::Vector evaluateError(
      const gtsam::Pose3& pose, const gtsam::Vector3& velocity,
      gtsam::OptionalMatrixType Hpose = nullptr,
      gtsam::OptionalMatrixType Hvelocity = nullptr) const override;

  double offset() const { return offset_; }
  const gtsam::Point3& velocityCoefficient() const { return velCoeff_; }
  const gtsam::Point3& leverArm() const { return leverArm_; }
  const std::optional<gtsam::Pose3>& ecefTnav() const { return ecefTnav_; }
};

}  // namespace gnss_fgo
