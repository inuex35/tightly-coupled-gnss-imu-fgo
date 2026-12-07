#include "gnss_fgo/cpp/ddcp_factor.hpp"

#include <cmath>
#include <iostream>

namespace gnss_fgo {

//***************************************************************************
DoubleDifferenceCarrierPhaseFactor::DoubleDifferenceCarrierPhaseFactor(
    gtsam::Key positionKey, gtsam::Key ambRefKey, gtsam::Key ambTargetKey,
    double cpRovRefMeters, double cpBaseRefMeters, double cpRovTargetMeters,
    double cpBaseTargetMeters, const gtsam::Point3& satRefRov,
    const gtsam::Point3& satTargetRov, const gtsam::Point3& satRefBase,
    const gtsam::Point3& satTargetBase, const gtsam::Point3& basePos,
    double lamRef, double lamTarget, const gtsam::SharedNoiseModel& model)
    : Base(model, positionKey, ambRefKey, ambTargetKey),
      dd_{cpRovRefMeters, cpBaseRefMeters, cpRovTargetMeters,
          cpBaseTargetMeters, satRefRov, satTargetRov, satRefBase,
          satTargetBase, basePos},
      lamRef_(lamRef),
      lamTarget_(lamTarget) {}

gtsam::NonlinearFactor::shared_ptr DoubleDifferenceCarrierPhaseFactor::clone()
    const {
  return std::static_pointer_cast<gtsam::NonlinearFactor>(
      std::make_shared<This>(*this));
}

void DoubleDifferenceCarrierPhaseFactor::print(
    const std::string& s, const gtsam::KeyFormatter& keyFormatter) const {
  std::cout << (s.empty() ? "" : s + " ")
            << "DoubleDifferenceCarrierPhaseFactor\n"
            << "  lamRef: " << lamRef_ << ", lamTarget: " << lamTarget_ << "\n";
  Base::print("", keyFormatter);
}

bool DoubleDifferenceCarrierPhaseFactor::equals(
    const gtsam::NonlinearFactor& expected, double tol) const {
  const This* e = dynamic_cast<const This*>(&expected);
  return e != nullptr && Base::equals(*e, tol) && dd_.equals(e->dd_, tol) &&
         std::abs(lamRef_ - e->lamRef_) < tol &&
         std::abs(lamTarget_ - e->lamTarget_) < tol;
}

gtsam::Vector DoubleDifferenceCarrierPhaseFactor::evaluateError(
    const gtsam::Point3& pos, const double& ambRef, const double& ambTarget,
    gtsam::OptionalMatrixType Hpos, gtsam::OptionalMatrixType HambRef,
    gtsam::OptionalMatrixType HambTarget) const {
  gtsam::Matrix13 H_pos;
  const double ddModel = dd_.model(pos, Hpos ? &H_pos : nullptr);
  const double error =
      ddModel + lamRef_ * ambRef - lamTarget_ * ambTarget - dd_.observed();

  if (Hpos) *Hpos = H_pos;
  if (HambRef) *HambRef = gtsam::Matrix11::Constant(lamRef_);
  if (HambTarget) *HambTarget = gtsam::Matrix11::Constant(-lamTarget_);
  return gtsam::Vector1(error);
}

//***************************************************************************
DoubleDifferenceCarrierPhaseFactorArm::DoubleDifferenceCarrierPhaseFactorArm(
    gtsam::Key poseKey, gtsam::Key ambRefKey, gtsam::Key ambTargetKey,
    double cpRovRefMeters, double cpBaseRefMeters, double cpRovTargetMeters,
    double cpBaseTargetMeters, const gtsam::Point3& satRefRov,
    const gtsam::Point3& satTargetRov, const gtsam::Point3& satRefBase,
    const gtsam::Point3& satTargetBase, const gtsam::Point3& basePos,
    double lamRef, double lamTarget, const gtsam::Point3& leverArm,
    const gtsam::SharedNoiseModel& model)
    : Base(model, poseKey, ambRefKey, ambTargetKey),
      dd_{cpRovRefMeters, cpBaseRefMeters, cpRovTargetMeters,
          cpBaseTargetMeters, satRefRov, satTargetRov, satRefBase,
          satTargetBase, basePos},
      lamRef_(lamRef),
      lamTarget_(lamTarget),
      arm_(leverArm) {}

DoubleDifferenceCarrierPhaseFactorArm::DoubleDifferenceCarrierPhaseFactorArm(
    gtsam::Key poseKey, gtsam::Key ambRefKey, gtsam::Key ambTargetKey,
    double cpRovRefMeters, double cpBaseRefMeters, double cpRovTargetMeters,
    double cpBaseTargetMeters, const gtsam::Point3& satRefRov,
    const gtsam::Point3& satTargetRov, const gtsam::Point3& satRefBase,
    const gtsam::Point3& satTargetBase, const gtsam::Point3& basePos,
    double lamRef, double lamTarget, const gtsam::Point3& leverArm,
    const gtsam::Pose3& ecef_T_nav, const gtsam::SharedNoiseModel& model)
    : Base(model, poseKey, ambRefKey, ambTargetKey),
      dd_{cpRovRefMeters, cpBaseRefMeters, cpRovTargetMeters,
          cpBaseTargetMeters, satRefRov, satTargetRov, satRefBase,
          satTargetBase, basePos},
      lamRef_(lamRef),
      lamTarget_(lamTarget),
      arm_(leverArm, ecef_T_nav) {}

gtsam::NonlinearFactor::shared_ptr
DoubleDifferenceCarrierPhaseFactorArm::clone() const {
  return std::static_pointer_cast<gtsam::NonlinearFactor>(
      std::make_shared<This>(*this));
}

void DoubleDifferenceCarrierPhaseFactorArm::print(
    const std::string& s, const gtsam::KeyFormatter& keyFormatter) const {
  std::cout << (s.empty() ? "" : s + " ")
            << "DoubleDifferenceCarrierPhaseFactorArm\n"
            << "  lamRef: " << lamRef_ << ", lamTarget: " << lamTarget_ << "\n";
  Base::print("", keyFormatter);
}

bool DoubleDifferenceCarrierPhaseFactorArm::equals(
    const gtsam::NonlinearFactor& expected, double tol) const {
  const This* e = dynamic_cast<const This*>(&expected);
  return e != nullptr && Base::equals(*e, tol) && dd_.equals(e->dd_, tol) &&
         std::abs(lamRef_ - e->lamRef_) < tol &&
         std::abs(lamTarget_ - e->lamTarget_) < tol &&
         arm_.equals(e->arm_, tol);
}

gtsam::Vector DoubleDifferenceCarrierPhaseFactorArm::evaluateError(
    const gtsam::Pose3& pose, const double& ambRef, const double& ambTarget,
    gtsam::OptionalMatrixType Hpose, gtsam::OptionalMatrixType HambRef,
    gtsam::OptionalMatrixType HambTarget) const {
  LeverArm::PoseFrame frame;
  const gtsam::Point3 antennaPos =
      arm_.antennaPosition(pose, Hpose ? &frame : nullptr);

  gtsam::Matrix13 H_antenna;
  const double ddModel =
      dd_.model(antennaPos, Hpose ? &H_antenna : nullptr);
  const double error =
      ddModel + lamRef_ * ambRef - lamTarget_ * ambTarget - dd_.observed();

  if (Hpose) *Hpose = arm_.antennaPoseJacobian(H_antenna, frame);
  if (HambRef) *HambRef = gtsam::Matrix11::Constant(lamRef_);
  if (HambTarget) *HambTarget = gtsam::Matrix11::Constant(-lamTarget_);
  return gtsam::Vector1(error);
}

//***************************************************************************
DoubleDifferenceCarrierPhaseIfbFactor::DoubleDifferenceCarrierPhaseIfbFactor(
    gtsam::Key positionKey, gtsam::Key ambRefKey, gtsam::Key ambTargetKey,
    gtsam::Key ifbKey, double cpRovRefMeters, double cpBaseRefMeters,
    double cpRovTargetMeters, double cpBaseTargetMeters,
    const gtsam::Point3& satRefRov, const gtsam::Point3& satTargetRov,
    const gtsam::Point3& satRefBase, const gtsam::Point3& satTargetBase,
    const gtsam::Point3& basePos, double lamRef, double lamTarget,
    double deltaChannel, const gtsam::SharedNoiseModel& model)
    : Base(model, positionKey, ambRefKey, ambTargetKey, ifbKey),
      dd_{cpRovRefMeters, cpBaseRefMeters, cpRovTargetMeters,
          cpBaseTargetMeters, satRefRov, satTargetRov, satRefBase,
          satTargetBase, basePos},
      lamRef_(lamRef),
      lamTarget_(lamTarget),
      deltaChannel_(deltaChannel) {}

gtsam::NonlinearFactor::shared_ptr
DoubleDifferenceCarrierPhaseIfbFactor::clone() const {
  return std::static_pointer_cast<gtsam::NonlinearFactor>(
      std::make_shared<This>(*this));
}

void DoubleDifferenceCarrierPhaseIfbFactor::print(
    const std::string& s, const gtsam::KeyFormatter& keyFormatter) const {
  std::cout << (s.empty() ? "" : s + " ")
            << "DoubleDifferenceCarrierPhaseIfbFactor\n"
            << "  lamRef: " << lamRef_ << ", lamTarget: " << lamTarget_
            << ", deltaChannel: " << deltaChannel_ << "\n";
  Base::print("", keyFormatter);
}

bool DoubleDifferenceCarrierPhaseIfbFactor::equals(
    const gtsam::NonlinearFactor& expected, double tol) const {
  const This* e = dynamic_cast<const This*>(&expected);
  return e != nullptr && Base::equals(*e, tol) && dd_.equals(e->dd_, tol) &&
         std::abs(lamRef_ - e->lamRef_) < tol &&
         std::abs(lamTarget_ - e->lamTarget_) < tol &&
         std::abs(deltaChannel_ - e->deltaChannel_) < tol;
}

gtsam::Vector DoubleDifferenceCarrierPhaseIfbFactor::evaluateError(
    const gtsam::Point3& pos, const double& ambRef, const double& ambTarget,
    const double& ifb, gtsam::OptionalMatrixType Hpos,
    gtsam::OptionalMatrixType HambRef, gtsam::OptionalMatrixType HambTarget,
    gtsam::OptionalMatrixType Hifb) const {
  gtsam::Matrix13 H_pos;
  const double ddModel = dd_.model(pos, Hpos ? &H_pos : nullptr);
  const double error = ddModel + lamRef_ * ambRef - lamTarget_ * ambTarget +
                       deltaChannel_ * ifb - dd_.observed();

  if (Hpos) *Hpos = H_pos;
  if (HambRef) *HambRef = gtsam::Matrix11::Constant(lamRef_);
  if (HambTarget) *HambTarget = gtsam::Matrix11::Constant(-lamTarget_);
  if (Hifb) *Hifb = gtsam::Matrix11::Constant(deltaChannel_);
  return gtsam::Vector1(error);
}

//***************************************************************************
DoubleDifferenceCarrierPhaseIfbFactorArm::
    DoubleDifferenceCarrierPhaseIfbFactorArm(
        gtsam::Key poseKey, gtsam::Key ambRefKey, gtsam::Key ambTargetKey,
        gtsam::Key ifbKey, double cpRovRefMeters, double cpBaseRefMeters,
        double cpRovTargetMeters, double cpBaseTargetMeters,
        const gtsam::Point3& satRefRov, const gtsam::Point3& satTargetRov,
        const gtsam::Point3& satRefBase, const gtsam::Point3& satTargetBase,
        const gtsam::Point3& basePos, double lamRef, double lamTarget,
        double deltaChannel, const gtsam::Point3& leverArm,
        const gtsam::SharedNoiseModel& model)
    : Base(model, poseKey, ambRefKey, ambTargetKey, ifbKey),
      dd_{cpRovRefMeters, cpBaseRefMeters, cpRovTargetMeters,
          cpBaseTargetMeters, satRefRov, satTargetRov, satRefBase,
          satTargetBase, basePos},
      lamRef_(lamRef),
      lamTarget_(lamTarget),
      deltaChannel_(deltaChannel),
      arm_(leverArm) {}

DoubleDifferenceCarrierPhaseIfbFactorArm::
    DoubleDifferenceCarrierPhaseIfbFactorArm(
        gtsam::Key poseKey, gtsam::Key ambRefKey, gtsam::Key ambTargetKey,
        gtsam::Key ifbKey, double cpRovRefMeters, double cpBaseRefMeters,
        double cpRovTargetMeters, double cpBaseTargetMeters,
        const gtsam::Point3& satRefRov, const gtsam::Point3& satTargetRov,
        const gtsam::Point3& satRefBase, const gtsam::Point3& satTargetBase,
        const gtsam::Point3& basePos, double lamRef, double lamTarget,
        double deltaChannel, const gtsam::Point3& leverArm,
        const gtsam::Pose3& ecef_T_nav, const gtsam::SharedNoiseModel& model)
    : Base(model, poseKey, ambRefKey, ambTargetKey, ifbKey),
      dd_{cpRovRefMeters, cpBaseRefMeters, cpRovTargetMeters,
          cpBaseTargetMeters, satRefRov, satTargetRov, satRefBase,
          satTargetBase, basePos},
      lamRef_(lamRef),
      lamTarget_(lamTarget),
      deltaChannel_(deltaChannel),
      arm_(leverArm, ecef_T_nav) {}

gtsam::NonlinearFactor::shared_ptr
DoubleDifferenceCarrierPhaseIfbFactorArm::clone() const {
  return std::static_pointer_cast<gtsam::NonlinearFactor>(
      std::make_shared<This>(*this));
}

void DoubleDifferenceCarrierPhaseIfbFactorArm::print(
    const std::string& s, const gtsam::KeyFormatter& keyFormatter) const {
  std::cout << (s.empty() ? "" : s + " ")
            << "DoubleDifferenceCarrierPhaseIfbFactorArm\n"
            << "  lamRef: " << lamRef_ << ", lamTarget: " << lamTarget_
            << ", deltaChannel: " << deltaChannel_ << "\n";
  Base::print("", keyFormatter);
}

bool DoubleDifferenceCarrierPhaseIfbFactorArm::equals(
    const gtsam::NonlinearFactor& expected, double tol) const {
  const This* e = dynamic_cast<const This*>(&expected);
  return e != nullptr && Base::equals(*e, tol) && dd_.equals(e->dd_, tol) &&
         std::abs(lamRef_ - e->lamRef_) < tol &&
         std::abs(lamTarget_ - e->lamTarget_) < tol &&
         std::abs(deltaChannel_ - e->deltaChannel_) < tol &&
         arm_.equals(e->arm_, tol);
}

gtsam::Vector DoubleDifferenceCarrierPhaseIfbFactorArm::evaluateError(
    const gtsam::Pose3& pose, const double& ambRef, const double& ambTarget,
    const double& ifb, gtsam::OptionalMatrixType Hpose,
    gtsam::OptionalMatrixType HambRef, gtsam::OptionalMatrixType HambTarget,
    gtsam::OptionalMatrixType Hifb) const {
  LeverArm::PoseFrame frame;
  const gtsam::Point3 antennaPos =
      arm_.antennaPosition(pose, Hpose ? &frame : nullptr);

  gtsam::Matrix13 H_antenna;
  const double ddModel =
      dd_.model(antennaPos, Hpose ? &H_antenna : nullptr);
  const double error = ddModel + lamRef_ * ambRef - lamTarget_ * ambTarget +
                       deltaChannel_ * ifb - dd_.observed();

  if (Hpose) *Hpose = arm_.antennaPoseJacobian(H_antenna, frame);
  if (HambRef) *HambRef = gtsam::Matrix11::Constant(lamRef_);
  if (HambTarget) *HambTarget = gtsam::Matrix11::Constant(-lamTarget_);
  if (Hifb) *Hifb = gtsam::Matrix11::Constant(deltaChannel_);
  return gtsam::Vector1(error);
}

}  // namespace gnss_fgo
