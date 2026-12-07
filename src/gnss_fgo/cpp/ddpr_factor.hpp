#pragma once

#include <gtsam/geometry/Point3.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/NoiseModelFactorN.h>

#include <memory>
#include <string>

#include "gnss_fgo/cpp/gnss_common.hpp"

namespace gnss_fgo {

/**
 * Double-difference pseudorange factor with linear inter-frequency bias (IFB).
 *
 * Error:
 *   dd.model(pos) + deltaChannel * ifb - dd.observed()
 *
 * Keys: [position (Point3, ECEF m), ifb (double, m/channel)].
 */
class DoubleDifferencePseudorangeIfbFactor
    : public gtsam::NoiseModelFactorN<gtsam::Point3, double> {
 private:
  using Base = gtsam::NoiseModelFactorN<gtsam::Point3, double>;
  DoubleDifferenceData dd_;
  double deltaChannel_ = 0.0;

 public:
  using Base::evaluateError;
  using shared_ptr = std::shared_ptr<DoubleDifferencePseudorangeIfbFactor>;
  using This = DoubleDifferencePseudorangeIfbFactor;

  DoubleDifferencePseudorangeIfbFactor() = default;
  ~DoubleDifferencePseudorangeIfbFactor() override = default;

  DoubleDifferencePseudorangeIfbFactor(
      gtsam::Key positionKey, gtsam::Key ifbKey, double prRovRefMeters,
      double prBaseRefMeters, double prRovTargetMeters,
      double prBaseTargetMeters, const gtsam::Point3& satRefRov,
      const gtsam::Point3& satTargetRov, const gtsam::Point3& satRefBase,
      const gtsam::Point3& satTargetBase, const gtsam::Point3& basePos,
      double deltaChannel,
      const gtsam::SharedNoiseModel& model = gtsam::noiseModel::Unit::Create(1));

  gtsam::NonlinearFactor::shared_ptr clone() const override;

  void print(const std::string& s = "",
             const gtsam::KeyFormatter& keyFormatter =
                 gtsam::DefaultKeyFormatter) const override;

  bool equals(const gtsam::NonlinearFactor& expected,
              double tol = 1e-9) const override;

  gtsam::Vector evaluateError(
      const gtsam::Point3& pos, const double& ifb,
      gtsam::OptionalMatrixType Hpos = nullptr,
      gtsam::OptionalMatrixType Hifb = nullptr) const override;

  double deltaChannel() const { return deltaChannel_; }
};

/**
 * Double-difference pseudorange factor with lever arm and linear IFB.
 *
 * Keys: [pose (Pose3), ifb (double, m/channel)].
 */
class DoubleDifferencePseudorangeIfbFactorArm
    : public gtsam::NoiseModelFactorN<gtsam::Pose3, double> {
 private:
  using Base = gtsam::NoiseModelFactorN<gtsam::Pose3, double>;
  DoubleDifferenceData dd_;
  double deltaChannel_ = 0.0;
  LeverArm arm_;

 public:
  using Base::evaluateError;
  using shared_ptr = std::shared_ptr<DoubleDifferencePseudorangeIfbFactorArm>;
  using This = DoubleDifferencePseudorangeIfbFactorArm;

  DoubleDifferencePseudorangeIfbFactorArm() = default;
  ~DoubleDifferencePseudorangeIfbFactorArm() override = default;

  DoubleDifferencePseudorangeIfbFactorArm(
      gtsam::Key poseKey, gtsam::Key ifbKey, double prRovRefMeters,
      double prBaseRefMeters, double prRovTargetMeters,
      double prBaseTargetMeters, const gtsam::Point3& satRefRov,
      const gtsam::Point3& satTargetRov, const gtsam::Point3& satRefBase,
      const gtsam::Point3& satTargetBase, const gtsam::Point3& basePos,
      double deltaChannel, const gtsam::Point3& leverArm,
      const gtsam::SharedNoiseModel& model = gtsam::noiseModel::Unit::Create(1));

  DoubleDifferencePseudorangeIfbFactorArm(
      gtsam::Key poseKey, gtsam::Key ifbKey, double prRovRefMeters,
      double prBaseRefMeters, double prRovTargetMeters,
      double prBaseTargetMeters, const gtsam::Point3& satRefRov,
      const gtsam::Point3& satTargetRov, const gtsam::Point3& satRefBase,
      const gtsam::Point3& satTargetBase, const gtsam::Point3& basePos,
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
      const gtsam::Pose3& pose, const double& ifb,
      gtsam::OptionalMatrixType Hpose = nullptr,
      gtsam::OptionalMatrixType Hifb = nullptr) const override;

  double deltaChannel() const { return deltaChannel_; }
};

}  // namespace gnss_fgo
