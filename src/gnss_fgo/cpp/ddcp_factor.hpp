#pragma once

#include <gtsam/geometry/Point3.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/NoiseModelFactorN.h>

#include <memory>
#include <string>

#include "gnss_fgo/cpp/gnss_common.hpp"

namespace gnss_fgo {

/**
 * Two-wavelength double-difference carrier-phase factor.
 *
 * Error:
 *   dd.model(pos) + lamRef * ambRef - lamTarget * ambTarget - dd.observed()
 *
 * Keys: [position (Point3, ECEF m), ambRef (double, cycles), ambTarget (double, cycles)].
 */
class DoubleDifferenceCarrierPhaseFactor
    : public gtsam::NoiseModelFactorN<gtsam::Point3, double, double> {
 private:
  using Base = gtsam::NoiseModelFactorN<gtsam::Point3, double, double>;
  DoubleDifferenceData dd_;
  double lamRef_ = 0.0;
  double lamTarget_ = 0.0;

 public:
  using Base::evaluateError;
  using shared_ptr = std::shared_ptr<DoubleDifferenceCarrierPhaseFactor>;
  using This = DoubleDifferenceCarrierPhaseFactor;

  DoubleDifferenceCarrierPhaseFactor() = default;
  ~DoubleDifferenceCarrierPhaseFactor() override = default;

  DoubleDifferenceCarrierPhaseFactor(
      gtsam::Key positionKey, gtsam::Key ambRefKey, gtsam::Key ambTargetKey,
      double cpRovRefMeters, double cpBaseRefMeters, double cpRovTargetMeters,
      double cpBaseTargetMeters, const gtsam::Point3& satRefRov,
      const gtsam::Point3& satTargetRov, const gtsam::Point3& satRefBase,
      const gtsam::Point3& satTargetBase, const gtsam::Point3& basePos,
      double lamRef, double lamTarget,
      const gtsam::SharedNoiseModel& model = gtsam::noiseModel::Unit::Create(1));

  gtsam::NonlinearFactor::shared_ptr clone() const override;

  void print(const std::string& s = "",
             const gtsam::KeyFormatter& keyFormatter =
                 gtsam::DefaultKeyFormatter) const override;

  bool equals(const gtsam::NonlinearFactor& expected,
              double tol = 1e-9) const override;

  gtsam::Vector evaluateError(
      const gtsam::Point3& pos, const double& ambRef, const double& ambTarget,
      gtsam::OptionalMatrixType Hpos = nullptr,
      gtsam::OptionalMatrixType HambRef = nullptr,
      gtsam::OptionalMatrixType HambTarget = nullptr) const override;

  double lamRef() const { return lamRef_; }
  double lamTarget() const { return lamTarget_; }
};

/**
 * Two-wavelength double-difference carrier-phase factor with lever arm.
 *
 * Keys: [pose (Pose3), ambRef (double, cycles), ambTarget (double, cycles)].
 */
class DoubleDifferenceCarrierPhaseFactorArm
    : public gtsam::NoiseModelFactorN<gtsam::Pose3, double, double> {
 private:
  using Base = gtsam::NoiseModelFactorN<gtsam::Pose3, double, double>;
  DoubleDifferenceData dd_;
  double lamRef_ = 0.0;
  double lamTarget_ = 0.0;
  LeverArm arm_;

 public:
  using Base::evaluateError;
  using shared_ptr = std::shared_ptr<DoubleDifferenceCarrierPhaseFactorArm>;
  using This = DoubleDifferenceCarrierPhaseFactorArm;

  DoubleDifferenceCarrierPhaseFactorArm() = default;
  ~DoubleDifferenceCarrierPhaseFactorArm() override = default;

  DoubleDifferenceCarrierPhaseFactorArm(
      gtsam::Key poseKey, gtsam::Key ambRefKey, gtsam::Key ambTargetKey,
      double cpRovRefMeters, double cpBaseRefMeters, double cpRovTargetMeters,
      double cpBaseTargetMeters, const gtsam::Point3& satRefRov,
      const gtsam::Point3& satTargetRov, const gtsam::Point3& satRefBase,
      const gtsam::Point3& satTargetBase, const gtsam::Point3& basePos,
      double lamRef, double lamTarget, const gtsam::Point3& leverArm,
      const gtsam::SharedNoiseModel& model = gtsam::noiseModel::Unit::Create(1));

  DoubleDifferenceCarrierPhaseFactorArm(
      gtsam::Key poseKey, gtsam::Key ambRefKey, gtsam::Key ambTargetKey,
      double cpRovRefMeters, double cpBaseRefMeters, double cpRovTargetMeters,
      double cpBaseTargetMeters, const gtsam::Point3& satRefRov,
      const gtsam::Point3& satTargetRov, const gtsam::Point3& satRefBase,
      const gtsam::Point3& satTargetBase, const gtsam::Point3& basePos,
      double lamRef, double lamTarget, const gtsam::Point3& leverArm,
      const gtsam::Pose3& ecef_T_nav,
      const gtsam::SharedNoiseModel& model = gtsam::noiseModel::Unit::Create(1));

  gtsam::NonlinearFactor::shared_ptr clone() const override;

  void print(const std::string& s = "",
             const gtsam::KeyFormatter& keyFormatter =
                 gtsam::DefaultKeyFormatter) const override;

  bool equals(const gtsam::NonlinearFactor& expected,
              double tol = 1e-9) const override;

  gtsam::Vector evaluateError(
      const gtsam::Pose3& pose, const double& ambRef, const double& ambTarget,
      gtsam::OptionalMatrixType Hpose = nullptr,
      gtsam::OptionalMatrixType HambRef = nullptr,
      gtsam::OptionalMatrixType HambTarget = nullptr) const override;

  double lamRef() const { return lamRef_; }
  double lamTarget() const { return lamTarget_; }
};

/**
 * Two-wavelength DDCP factor with linear inter-frequency bias (IFB).
 *
 * Error:
 *   dd.model(pos) + lamRef * ambRef - lamTarget * ambTarget
 *   + deltaChannel * ifb - dd.observed()
 *
 * where deltaChannel = k_ref - k_target [FDMA channel difference],
 * ifb [m/channel].
 *
 * Keys: [position (Point3), ambRef (double), ambTarget (double), ifb (double)].
 */
class DoubleDifferenceCarrierPhaseIfbFactor
    : public gtsam::NoiseModelFactorN<gtsam::Point3, double, double, double> {
 private:
  using Base = gtsam::NoiseModelFactorN<gtsam::Point3, double, double, double>;
  DoubleDifferenceData dd_;
  double lamRef_ = 0.0;
  double lamTarget_ = 0.0;
  double deltaChannel_ = 0.0;

 public:
  using Base::evaluateError;
  using shared_ptr = std::shared_ptr<DoubleDifferenceCarrierPhaseIfbFactor>;
  using This = DoubleDifferenceCarrierPhaseIfbFactor;

  DoubleDifferenceCarrierPhaseIfbFactor() = default;
  ~DoubleDifferenceCarrierPhaseIfbFactor() override = default;

  DoubleDifferenceCarrierPhaseIfbFactor(
      gtsam::Key positionKey, gtsam::Key ambRefKey, gtsam::Key ambTargetKey,
      gtsam::Key ifbKey, double cpRovRefMeters, double cpBaseRefMeters,
      double cpRovTargetMeters, double cpBaseTargetMeters,
      const gtsam::Point3& satRefRov, const gtsam::Point3& satTargetRov,
      const gtsam::Point3& satRefBase, const gtsam::Point3& satTargetBase,
      const gtsam::Point3& basePos, double lamRef, double lamTarget,
      double deltaChannel,
      const gtsam::SharedNoiseModel& model = gtsam::noiseModel::Unit::Create(1));

  gtsam::NonlinearFactor::shared_ptr clone() const override;

  void print(const std::string& s = "",
             const gtsam::KeyFormatter& keyFormatter =
                 gtsam::DefaultKeyFormatter) const override;

  bool equals(const gtsam::NonlinearFactor& expected,
              double tol = 1e-9) const override;

  gtsam::Vector evaluateError(
      const gtsam::Point3& pos, const double& ambRef, const double& ambTarget,
      const double& ifb, gtsam::OptionalMatrixType Hpos = nullptr,
      gtsam::OptionalMatrixType HambRef = nullptr,
      gtsam::OptionalMatrixType HambTarget = nullptr,
      gtsam::OptionalMatrixType Hifb = nullptr) const override;

  double lamRef() const { return lamRef_; }
  double lamTarget() const { return lamTarget_; }
  double deltaChannel() const { return deltaChannel_; }
};

/**
 * Two-wavelength DDCP factor with lever arm and linear IFB.
 *
 * Keys: [pose (Pose3), ambRef (double), ambTarget (double), ifb (double)].
 */
class DoubleDifferenceCarrierPhaseIfbFactorArm
    : public gtsam::NoiseModelFactorN<gtsam::Pose3, double, double, double> {
 private:
  using Base = gtsam::NoiseModelFactorN<gtsam::Pose3, double, double, double>;
  DoubleDifferenceData dd_;
  double lamRef_ = 0.0;
  double lamTarget_ = 0.0;
  double deltaChannel_ = 0.0;
  LeverArm arm_;

 public:
  using Base::evaluateError;
  using shared_ptr = std::shared_ptr<DoubleDifferenceCarrierPhaseIfbFactorArm>;
  using This = DoubleDifferenceCarrierPhaseIfbFactorArm;

  DoubleDifferenceCarrierPhaseIfbFactorArm() = default;
  ~DoubleDifferenceCarrierPhaseIfbFactorArm() override = default;

  DoubleDifferenceCarrierPhaseIfbFactorArm(
      gtsam::Key poseKey, gtsam::Key ambRefKey, gtsam::Key ambTargetKey,
      gtsam::Key ifbKey, double cpRovRefMeters, double cpBaseRefMeters,
      double cpRovTargetMeters, double cpBaseTargetMeters,
      const gtsam::Point3& satRefRov, const gtsam::Point3& satTargetRov,
      const gtsam::Point3& satRefBase, const gtsam::Point3& satTargetBase,
      const gtsam::Point3& basePos, double lamRef, double lamTarget,
      double deltaChannel, const gtsam::Point3& leverArm,
      const gtsam::SharedNoiseModel& model = gtsam::noiseModel::Unit::Create(1));

  DoubleDifferenceCarrierPhaseIfbFactorArm(
      gtsam::Key poseKey, gtsam::Key ambRefKey, gtsam::Key ambTargetKey,
      gtsam::Key ifbKey, double cpRovRefMeters, double cpBaseRefMeters,
      double cpRovTargetMeters, double cpBaseTargetMeters,
      const gtsam::Point3& satRefRov, const gtsam::Point3& satTargetRov,
      const gtsam::Point3& satRefBase, const gtsam::Point3& satTargetBase,
      const gtsam::Point3& basePos, double lamRef, double lamTarget,
      double deltaChannel, const gtsam::Point3& leverArm,
      const gtsam::Pose3& ecef_T_nav,
      const gtsam::SharedNoiseModel& model = gtsam::noiseModel::Unit::Create(1));

  gtsam::NonlinearFactor::shared_ptr clone() const override;

  void print(const std::string& s = "",
             const gtsam::KeyFormatter& keyFormatter =
                 gtsam::DefaultKeyFormatter) const override;

  bool equals(const gtsam::NonlinearFactor& expected,
              double tol = 1e-9) const override;

  gtsam::Vector evaluateError(
      const gtsam::Pose3& pose, const double& ambRef, const double& ambTarget,
      const double& ifb, gtsam::OptionalMatrixType Hpose = nullptr,
      gtsam::OptionalMatrixType HambRef = nullptr,
      gtsam::OptionalMatrixType HambTarget = nullptr,
      gtsam::OptionalMatrixType Hifb = nullptr) const override;

  double lamRef() const { return lamRef_; }
  double lamTarget() const { return lamTarget_; }
  double deltaChannel() const { return deltaChannel_; }
};

}  // namespace gnss_fgo
