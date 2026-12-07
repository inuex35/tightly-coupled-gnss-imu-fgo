#include "gnss_fgo/cpp/ddpr_factor.hpp"

#include <cmath>
#include <iostream>

namespace gnss_fgo {

//***************************************************************************
DoubleDifferencePseudorangeIfbFactor::DoubleDifferencePseudorangeIfbFactor(
    gtsam::Key positionKey, gtsam::Key ifbKey, double prRovRefMeters,
    double prBaseRefMeters, double prRovTargetMeters, double prBaseTargetMeters,
    const gtsam::Point3& satRefRov, const gtsam::Point3& satTargetRov,
    const gtsam::Point3& satRefBase, const gtsam::Point3& satTargetBase,
    const gtsam::Point3& basePos, double deltaChannel,
    const gtsam::SharedNoiseModel& model)
    : Base(model, positionKey, ifbKey),
      dd_{prRovRefMeters, prBaseRefMeters, prRovTargetMeters,
          prBaseTargetMeters, satRefRov, satTargetRov, satRefBase,
          satTargetBase, basePos},
      deltaChannel_(deltaChannel) {}

gtsam::NonlinearFactor::shared_ptr
DoubleDifferencePseudorangeIfbFactor::clone() const {
  return std::static_pointer_cast<gtsam::NonlinearFactor>(
      std::make_shared<This>(*this));
}

void DoubleDifferencePseudorangeIfbFactor::print(
    const std::string& s, const gtsam::KeyFormatter& keyFormatter) const {
  std::cout << (s.empty() ? "" : s + " ")
            << "DoubleDifferencePseudorangeIfbFactor\n"
            << "  deltaChannel: " << deltaChannel_ << "\n";
  Base::print("", keyFormatter);
}

bool DoubleDifferencePseudorangeIfbFactor::equals(
    const gtsam::NonlinearFactor& expected, double tol) const {
  const This* e = dynamic_cast<const This*>(&expected);
  return e != nullptr && Base::equals(*e, tol) && dd_.equals(e->dd_, tol) &&
         std::abs(deltaChannel_ - e->deltaChannel_) < tol;
}

gtsam::Vector DoubleDifferencePseudorangeIfbFactor::evaluateError(
    const gtsam::Point3& pos, const double& ifb,
    gtsam::OptionalMatrixType Hpos, gtsam::OptionalMatrixType Hifb) const {
  gtsam::Matrix13 H_pos;
  const double ddModel = dd_.model(pos, Hpos ? &H_pos : nullptr);
  const double error = ddModel + deltaChannel_ * ifb - dd_.observed();

  if (Hpos) *Hpos = H_pos;
  if (Hifb) *Hifb = gtsam::Matrix11::Constant(deltaChannel_);
  return gtsam::Vector1(error);
}

//***************************************************************************
DoubleDifferencePseudorangeIfbFactorArm::
    DoubleDifferencePseudorangeIfbFactorArm(
        gtsam::Key poseKey, gtsam::Key ifbKey, double prRovRefMeters,
        double prBaseRefMeters, double prRovTargetMeters,
        double prBaseTargetMeters, const gtsam::Point3& satRefRov,
        const gtsam::Point3& satTargetRov, const gtsam::Point3& satRefBase,
        const gtsam::Point3& satTargetBase, const gtsam::Point3& basePos,
        double deltaChannel, const gtsam::Point3& leverArm,
        const gtsam::SharedNoiseModel& model)
    : Base(model, poseKey, ifbKey),
      dd_{prRovRefMeters, prBaseRefMeters, prRovTargetMeters,
          prBaseTargetMeters, satRefRov, satTargetRov, satRefBase,
          satTargetBase, basePos},
      deltaChannel_(deltaChannel),
      arm_(leverArm) {}

DoubleDifferencePseudorangeIfbFactorArm::
    DoubleDifferencePseudorangeIfbFactorArm(
        gtsam::Key poseKey, gtsam::Key ifbKey, double prRovRefMeters,
        double prBaseRefMeters, double prRovTargetMeters,
        double prBaseTargetMeters, const gtsam::Point3& satRefRov,
        const gtsam::Point3& satTargetRov, const gtsam::Point3& satRefBase,
        const gtsam::Point3& satTargetBase, const gtsam::Point3& basePos,
        double deltaChannel, const gtsam::Point3& leverArm,
        const gtsam::Pose3& ecef_T_nav, const gtsam::SharedNoiseModel& model)
    : Base(model, poseKey, ifbKey),
      dd_{prRovRefMeters, prBaseRefMeters, prRovTargetMeters,
          prBaseTargetMeters, satRefRov, satTargetRov, satRefBase,
          satTargetBase, basePos},
      deltaChannel_(deltaChannel),
      arm_(leverArm, ecef_T_nav) {}

gtsam::NonlinearFactor::shared_ptr
DoubleDifferencePseudorangeIfbFactorArm::clone() const {
  return std::static_pointer_cast<gtsam::NonlinearFactor>(
      std::make_shared<This>(*this));
}

void DoubleDifferencePseudorangeIfbFactorArm::print(
    const std::string& s, const gtsam::KeyFormatter& keyFormatter) const {
  std::cout << (s.empty() ? "" : s + " ")
            << "DoubleDifferencePseudorangeIfbFactorArm\n"
            << "  deltaChannel: " << deltaChannel_ << "\n";
  Base::print("", keyFormatter);
}

bool DoubleDifferencePseudorangeIfbFactorArm::equals(
    const gtsam::NonlinearFactor& expected, double tol) const {
  const This* e = dynamic_cast<const This*>(&expected);
  return e != nullptr && Base::equals(*e, tol) && dd_.equals(e->dd_, tol) &&
         std::abs(deltaChannel_ - e->deltaChannel_) < tol &&
         arm_.equals(e->arm_, tol);
}

gtsam::Vector DoubleDifferencePseudorangeIfbFactorArm::evaluateError(
    const gtsam::Pose3& pose, const double& ifb,
    gtsam::OptionalMatrixType Hpose, gtsam::OptionalMatrixType Hifb) const {
  LeverArm::PoseFrame frame;
  const gtsam::Point3 antennaPos =
      arm_.antennaPosition(pose, Hpose ? &frame : nullptr);

  gtsam::Matrix13 H_antenna;
  const double ddModel =
      dd_.model(antennaPos, Hpose ? &H_antenna : nullptr);
  const double error = ddModel + deltaChannel_ * ifb - dd_.observed();

  if (Hpose) *Hpose = arm_.antennaPoseJacobian(H_antenna, frame);
  if (Hifb) *Hifb = gtsam::Matrix11::Constant(deltaChannel_);
  return gtsam::Vector1(error);
}

}  // namespace gnss_fgo
