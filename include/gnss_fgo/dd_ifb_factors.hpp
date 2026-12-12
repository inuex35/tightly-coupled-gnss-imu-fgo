#pragma once

#include <gtsam/geometry/Point3.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/navigation/GnssCommon.h>
#include <gtsam/nonlinear/NoiseModelFactorN.h>

#include <cmath>
#include <iostream>
#include <memory>
#include <string>

namespace gnss_fgo {

/// Two-wavelength DDCP factor with linear inter-frequency bias (IFB).
class DoubleDifferenceCarrierPhaseIfbFactor
    : public gtsam::NoiseModelFactorN<gtsam::Point3, double, double, double> {
  using Base = gtsam::NoiseModelFactorN<gtsam::Point3, double, double, double>;
  gtsam::gnss::DoubleDifferenceData dd_;
  double lamRef_ = 0.0, lamTarget_ = 0.0, deltaChannel_ = 0.0;

 public:
  using Base::evaluateError;
  using shared_ptr = std::shared_ptr<DoubleDifferenceCarrierPhaseIfbFactor>;

  DoubleDifferenceCarrierPhaseIfbFactor() = default;
  DoubleDifferenceCarrierPhaseIfbFactor(
      gtsam::Key posKey, gtsam::Key ambRefKey, gtsam::Key ambTargetKey,
      gtsam::Key ifbKey, double cpRovRef, double cpBaseRef, double cpRovTgt,
      double cpBaseTgt, const gtsam::Point3& satRefRov,
      const gtsam::Point3& satTgtRov, const gtsam::Point3& satRefBase,
      const gtsam::Point3& satTgtBase, const gtsam::Point3& basePos,
      double lamRef, double lamTarget, double deltaChannel,
      const gtsam::SharedNoiseModel& model = gtsam::noiseModel::Unit::Create(1))
      : Base(model, posKey, ambRefKey, ambTargetKey, ifbKey),
        dd_{cpRovRef,  cpBaseRef,  cpRovTgt,   cpBaseTgt, satRefRov,
            satTgtRov, satRefBase, satTgtBase, basePos},
        lamRef_(lamRef),
        lamTarget_(lamTarget),
        deltaChannel_(deltaChannel) {}

  gtsam::NonlinearFactor::shared_ptr clone() const override {
    return std::make_shared<DoubleDifferenceCarrierPhaseIfbFactor>(*this);
  }

  void print(const std::string& s = "",
             const gtsam::KeyFormatter& kf =
                 gtsam::DefaultKeyFormatter) const override {
    std::cout << (s.empty() ? "" : s + " ")
              << "DoubleDifferenceCarrierPhaseIfbFactor\n";
    Base::print("", kf);
  }

  bool equals(const gtsam::NonlinearFactor& expected,
              double tol = 1e-9) const override {
    const auto* e =
        dynamic_cast<const DoubleDifferenceCarrierPhaseIfbFactor*>(&expected);
    return e && Base::equals(*e, tol) && dd_.equals(e->dd_, tol) &&
           std::abs(lamRef_ - e->lamRef_) < tol &&
           std::abs(lamTarget_ - e->lamTarget_) < tol &&
           std::abs(deltaChannel_ - e->deltaChannel_) < tol;
  }

  gtsam::Vector evaluateError(
      const gtsam::Point3& pos, const double& ambRef, const double& ambTarget,
      const double& ifb, gtsam::OptionalMatrixType Hpos = nullptr,
      gtsam::OptionalMatrixType HambRef = nullptr,
      gtsam::OptionalMatrixType HambTarget = nullptr,
      gtsam::OptionalMatrixType Hifb = nullptr) const override {
    gtsam::Matrix13 H_pos;
    const double m = dd_.model(pos, Hpos ? &H_pos : nullptr);
    if (Hpos) *Hpos = H_pos;
    if (HambRef) *HambRef = gtsam::Matrix11::Constant(lamRef_);
    if (HambTarget) *HambTarget = gtsam::Matrix11::Constant(-lamTarget_);
    if (Hifb) *Hifb = gtsam::Matrix11::Constant(deltaChannel_);
    return gtsam::Vector1(m + lamRef_ * ambRef - lamTarget_ * ambTarget +
                          deltaChannel_ * ifb - dd_.observed());
  }

  double lamRef() const { return lamRef_; }
  double lamTarget() const { return lamTarget_; }
  double deltaChannel() const { return deltaChannel_; }
};

/// Two-wavelength DDCP factor with lever arm and linear IFB.
class DoubleDifferenceCarrierPhaseIfbFactorArm
    : public gtsam::NoiseModelFactorN<gtsam::Pose3, double, double, double> {
  using Base = gtsam::NoiseModelFactorN<gtsam::Pose3, double, double, double>;
  gtsam::gnss::DoubleDifferenceData dd_;
  double lamRef_ = 0.0, lamTarget_ = 0.0, deltaChannel_ = 0.0;
  gtsam::gnss::LeverArm arm_;

 public:
  using Base::evaluateError;
  using shared_ptr = std::shared_ptr<DoubleDifferenceCarrierPhaseIfbFactorArm>;

  DoubleDifferenceCarrierPhaseIfbFactorArm() = default;
  DoubleDifferenceCarrierPhaseIfbFactorArm(
      gtsam::Key poseKey, gtsam::Key ambRefKey, gtsam::Key ambTargetKey,
      gtsam::Key ifbKey, double cpRovRef, double cpBaseRef, double cpRovTgt,
      double cpBaseTgt, const gtsam::Point3& satRefRov,
      const gtsam::Point3& satTgtRov, const gtsam::Point3& satRefBase,
      const gtsam::Point3& satTgtBase, const gtsam::Point3& basePos,
      double lamRef, double lamTarget, double deltaChannel,
      const gtsam::Point3& leverArm,
      const gtsam::SharedNoiseModel& model = gtsam::noiseModel::Unit::Create(1))
      : Base(model, poseKey, ambRefKey, ambTargetKey, ifbKey),
        dd_{cpRovRef,  cpBaseRef,  cpRovTgt,   cpBaseTgt, satRefRov,
            satTgtRov, satRefBase, satTgtBase, basePos},
        lamRef_(lamRef),
        lamTarget_(lamTarget),
        deltaChannel_(deltaChannel),
        arm_(leverArm) {}

  DoubleDifferenceCarrierPhaseIfbFactorArm(
      gtsam::Key poseKey, gtsam::Key ambRefKey, gtsam::Key ambTargetKey,
      gtsam::Key ifbKey, double cpRovRef, double cpBaseRef, double cpRovTgt,
      double cpBaseTgt, const gtsam::Point3& satRefRov,
      const gtsam::Point3& satTgtRov, const gtsam::Point3& satRefBase,
      const gtsam::Point3& satTgtBase, const gtsam::Point3& basePos,
      double lamRef, double lamTarget, double deltaChannel,
      const gtsam::Point3& leverArm, const gtsam::Pose3& ecef_T_nav,
      const gtsam::SharedNoiseModel& model = gtsam::noiseModel::Unit::Create(1))
      : Base(model, poseKey, ambRefKey, ambTargetKey, ifbKey),
        dd_{cpRovRef,  cpBaseRef,  cpRovTgt,   cpBaseTgt, satRefRov,
            satTgtRov, satRefBase, satTgtBase, basePos},
        lamRef_(lamRef),
        lamTarget_(lamTarget),
        deltaChannel_(deltaChannel),
        arm_(leverArm, ecef_T_nav) {}

  gtsam::NonlinearFactor::shared_ptr clone() const override {
    return std::make_shared<DoubleDifferenceCarrierPhaseIfbFactorArm>(*this);
  }

  void print(const std::string& s = "",
             const gtsam::KeyFormatter& kf =
                 gtsam::DefaultKeyFormatter) const override {
    std::cout << (s.empty() ? "" : s + " ")
              << "DoubleDifferenceCarrierPhaseIfbFactorArm\n";
    Base::print("", kf);
  }

  bool equals(const gtsam::NonlinearFactor& expected,
              double tol = 1e-9) const override {
    const auto* e =
        dynamic_cast<const DoubleDifferenceCarrierPhaseIfbFactorArm*>(&expected);
    return e && Base::equals(*e, tol) && dd_.equals(e->dd_, tol) &&
           std::abs(lamRef_ - e->lamRef_) < tol &&
           std::abs(lamTarget_ - e->lamTarget_) < tol &&
           std::abs(deltaChannel_ - e->deltaChannel_) < tol &&
           arm_.equals(e->arm_, tol);
  }

  gtsam::Vector evaluateError(
      const gtsam::Pose3& pose, const double& ambRef, const double& ambTarget,
      const double& ifb, gtsam::OptionalMatrixType Hpose = nullptr,
      gtsam::OptionalMatrixType HambRef = nullptr,
      gtsam::OptionalMatrixType HambTarget = nullptr,
      gtsam::OptionalMatrixType Hifb = nullptr) const override {
    gtsam::gnss::LeverArm::PoseFrame frame;
    const gtsam::Point3 ant = arm_.antennaPosition(pose, Hpose ? &frame : nullptr);
    gtsam::Matrix13 H_ant;
    const double m = dd_.model(ant, Hpose ? &H_ant : nullptr);
    if (Hpose) *Hpose = arm_.antennaPoseJacobian(H_ant, frame);
    if (HambRef) *HambRef = gtsam::Matrix11::Constant(lamRef_);
    if (HambTarget) *HambTarget = gtsam::Matrix11::Constant(-lamTarget_);
    if (Hifb) *Hifb = gtsam::Matrix11::Constant(deltaChannel_);
    return gtsam::Vector1(m + lamRef_ * ambRef - lamTarget_ * ambTarget +
                          deltaChannel_ * ifb - dd_.observed());
  }

  double lamRef() const { return lamRef_; }
  double lamTarget() const { return lamTarget_; }
  double deltaChannel() const { return deltaChannel_; }
};

/// DDPR factor with linear inter-frequency bias (IFB).
class DoubleDifferencePseudorangeIfbFactor
    : public gtsam::NoiseModelFactorN<gtsam::Point3, double> {
  using Base = gtsam::NoiseModelFactorN<gtsam::Point3, double>;
  gtsam::gnss::DoubleDifferenceData dd_;
  double deltaChannel_ = 0.0;

 public:
  using Base::evaluateError;
  using shared_ptr = std::shared_ptr<DoubleDifferencePseudorangeIfbFactor>;

  DoubleDifferencePseudorangeIfbFactor() = default;
  DoubleDifferencePseudorangeIfbFactor(
      gtsam::Key posKey, gtsam::Key ifbKey, double prRovRef, double prBaseRef,
      double prRovTgt, double prBaseTgt, const gtsam::Point3& satRefRov,
      const gtsam::Point3& satTgtRov, const gtsam::Point3& satRefBase,
      const gtsam::Point3& satTgtBase, const gtsam::Point3& basePos,
      double deltaChannel,
      const gtsam::SharedNoiseModel& model = gtsam::noiseModel::Unit::Create(1))
      : Base(model, posKey, ifbKey),
        dd_{prRovRef,  prBaseRef,  prRovTgt,   prBaseTgt, satRefRov,
            satTgtRov, satRefBase, satTgtBase, basePos},
        deltaChannel_(deltaChannel) {}

  gtsam::NonlinearFactor::shared_ptr clone() const override {
    return std::make_shared<DoubleDifferencePseudorangeIfbFactor>(*this);
  }

  void print(const std::string& s = "",
             const gtsam::KeyFormatter& kf =
                 gtsam::DefaultKeyFormatter) const override {
    std::cout << (s.empty() ? "" : s + " ")
              << "DoubleDifferencePseudorangeIfbFactor\n";
    Base::print("", kf);
  }

  bool equals(const gtsam::NonlinearFactor& expected,
              double tol = 1e-9) const override {
    const auto* e =
        dynamic_cast<const DoubleDifferencePseudorangeIfbFactor*>(&expected);
    return e && Base::equals(*e, tol) && dd_.equals(e->dd_, tol) &&
           std::abs(deltaChannel_ - e->deltaChannel_) < tol;
  }

  gtsam::Vector evaluateError(
      const gtsam::Point3& pos, const double& ifb,
      gtsam::OptionalMatrixType Hpos = nullptr,
      gtsam::OptionalMatrixType Hifb = nullptr) const override {
    gtsam::Matrix13 H_pos;
    const double m = dd_.model(pos, Hpos ? &H_pos : nullptr);
    if (Hpos) *Hpos = H_pos;
    if (Hifb) *Hifb = gtsam::Matrix11::Constant(deltaChannel_);
    return gtsam::Vector1(m + deltaChannel_ * ifb - dd_.observed());
  }

  double deltaChannel() const { return deltaChannel_; }
};

/// DDPR factor with lever arm and linear IFB.
class DoubleDifferencePseudorangeIfbFactorArm
    : public gtsam::NoiseModelFactorN<gtsam::Pose3, double> {
  using Base = gtsam::NoiseModelFactorN<gtsam::Pose3, double>;
  gtsam::gnss::DoubleDifferenceData dd_;
  double deltaChannel_ = 0.0;
  gtsam::gnss::LeverArm arm_;

 public:
  using Base::evaluateError;
  using shared_ptr = std::shared_ptr<DoubleDifferencePseudorangeIfbFactorArm>;

  DoubleDifferencePseudorangeIfbFactorArm() = default;
  DoubleDifferencePseudorangeIfbFactorArm(
      gtsam::Key poseKey, gtsam::Key ifbKey, double prRovRef, double prBaseRef,
      double prRovTgt, double prBaseTgt, const gtsam::Point3& satRefRov,
      const gtsam::Point3& satTgtRov, const gtsam::Point3& satRefBase,
      const gtsam::Point3& satTgtBase, const gtsam::Point3& basePos,
      double deltaChannel, const gtsam::Point3& leverArm,
      const gtsam::SharedNoiseModel& model = gtsam::noiseModel::Unit::Create(1))
      : Base(model, poseKey, ifbKey),
        dd_{prRovRef,  prBaseRef,  prRovTgt,   prBaseTgt, satRefRov,
            satTgtRov, satRefBase, satTgtBase, basePos},
        deltaChannel_(deltaChannel),
        arm_(leverArm) {}

  DoubleDifferencePseudorangeIfbFactorArm(
      gtsam::Key poseKey, gtsam::Key ifbKey, double prRovRef, double prBaseRef,
      double prRovTgt, double prBaseTgt, const gtsam::Point3& satRefRov,
      const gtsam::Point3& satTgtRov, const gtsam::Point3& satRefBase,
      const gtsam::Point3& satTgtBase, const gtsam::Point3& basePos,
      double deltaChannel, const gtsam::Point3& leverArm,
      const gtsam::Pose3& ecef_T_nav,
      const gtsam::SharedNoiseModel& model = gtsam::noiseModel::Unit::Create(1))
      : Base(model, poseKey, ifbKey),
        dd_{prRovRef,  prBaseRef,  prRovTgt,   prBaseTgt, satRefRov,
            satTgtRov, satRefBase, satTgtBase, basePos},
        deltaChannel_(deltaChannel),
        arm_(leverArm, ecef_T_nav) {}

  gtsam::NonlinearFactor::shared_ptr clone() const override {
    return std::make_shared<DoubleDifferencePseudorangeIfbFactorArm>(*this);
  }

  void print(const std::string& s = "",
             const gtsam::KeyFormatter& kf =
                 gtsam::DefaultKeyFormatter) const override {
    std::cout << (s.empty() ? "" : s + " ")
              << "DoubleDifferencePseudorangeIfbFactorArm\n";
    Base::print("", kf);
  }

  bool equals(const gtsam::NonlinearFactor& expected,
              double tol = 1e-9) const override {
    const auto* e =
        dynamic_cast<const DoubleDifferencePseudorangeIfbFactorArm*>(&expected);
    return e && Base::equals(*e, tol) && dd_.equals(e->dd_, tol) &&
           std::abs(deltaChannel_ - e->deltaChannel_) < tol &&
           arm_.equals(e->arm_, tol);
  }

  gtsam::Vector evaluateError(
      const gtsam::Pose3& pose, const double& ifb,
      gtsam::OptionalMatrixType Hpose = nullptr,
      gtsam::OptionalMatrixType Hifb = nullptr) const override {
    gtsam::gnss::LeverArm::PoseFrame frame;
    const gtsam::Point3 ant = arm_.antennaPosition(pose, Hpose ? &frame : nullptr);
    gtsam::Matrix13 H_ant;
    const double m = dd_.model(ant, Hpose ? &H_ant : nullptr);
    if (Hpose) *Hpose = arm_.antennaPoseJacobian(H_ant, frame);
    if (Hifb) *Hifb = gtsam::Matrix11::Constant(deltaChannel_);
    return gtsam::Vector1(m + deltaChannel_ * ifb - dd_.observed());
  }

  double deltaChannel() const { return deltaChannel_; }
};

}  // namespace gnss_fgo
