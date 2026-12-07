#include "gnss_fgo/cpp/sd_doppler_factor.hpp"

#include <gtsam/base/Testable.h>

#include <iostream>

namespace gnss_fgo {
namespace {

double measuredRangeRateDifference(double dopplerTarget, double dopplerRef,
                                   double wavelengthTarget,
                                   double wavelengthRef) {
  return -wavelengthTarget * dopplerTarget + wavelengthRef * dopplerRef;
}

void initSingleDifferenceGeometry(
    const gtsam::Point3& satPosTarget, const gtsam::Point3& satVelTarget,
    const gtsam::Point3& satPosRef, const gtsam::Point3& satVelRef,
    const gtsam::Point3& receiverPosition, double satClkDriftTarget,
    double satClkDriftRef, double measRangeRateDiff, double* offset,
    gtsam::Point3* velCoeff) {
  gtsam::Point3 eTarget, eRef;
  gtsam::gnss::geodist(satPosTarget, receiverPosition, eTarget);
  gtsam::gnss::geodist(satPosRef, receiverPosition, eRef);

  const double k = gtsam::gnss::OMGE / gtsam::gnss::C_LIGHT;
  const double sagnacOffsetTarget =
      k * (satVelTarget.x() * receiverPosition.y() -
           satVelTarget.y() * receiverPosition.x());
  const double sagnacOffsetRef =
      k * (satVelRef.x() * receiverPosition.y() -
           satVelRef.y() * receiverPosition.x());
  const gtsam::Point3 velSagnacTarget(-k * satPosTarget.y(),
                                      k * satPosTarget.x(), 0.0);
  const gtsam::Point3 velSagnacRef(-k * satPosRef.y(), k * satPosRef.x(), 0.0);

  *offset = eTarget.dot(satVelTarget) - eRef.dot(satVelRef) +
            sagnacOffsetTarget - sagnacOffsetRef -
            gtsam::gnss::C_LIGHT * (satClkDriftTarget - satClkDriftRef) -
            measRangeRateDiff;
  *velCoeff = (velSagnacTarget - velSagnacRef) - (eTarget - eRef);
}

}  // namespace

SingleDifferenceDopplerFactor::SingleDifferenceDopplerFactor(
    gtsam::Key velocityKey, double measuredDopplerTarget,
    double measuredDopplerRef, double wavelengthTarget, double wavelengthRef,
    const gtsam::Point3& satellitePosTarget,
    const gtsam::Point3& satelliteVelTarget,
    const gtsam::Point3& satellitePosRef, const gtsam::Point3& satelliteVelRef,
    const gtsam::Point3& receiverPosition, const gtsam::SharedNoiseModel& model,
    double satelliteClkDriftTarget, double satelliteClkDriftRef)
    : Base(model, velocityKey) {
  initSingleDifferenceGeometry(
      satellitePosTarget, satelliteVelTarget, satellitePosRef, satelliteVelRef,
      receiverPosition, satelliteClkDriftTarget, satelliteClkDriftRef,
      measuredRangeRateDifference(measuredDopplerTarget, measuredDopplerRef,
                                  wavelengthTarget, wavelengthRef),
      &offset_, &velCoeff_);
}

gtsam::NonlinearFactor::shared_ptr SingleDifferenceDopplerFactor::clone()
    const {
  return std::static_pointer_cast<gtsam::NonlinearFactor>(
      std::make_shared<This>(*this));
}

void SingleDifferenceDopplerFactor::print(
    const std::string& s, const gtsam::KeyFormatter& keyFormatter) const {
  Base::print(s, keyFormatter);
  gtsam::print(offset_, "offset (m/s): ");
  gtsam::print(gtsam::Vector(velCoeff_), "velocity coefficient: ");
  if (this->noiseModel_) this->noiseModel_->print("  noise model: ");
}

bool SingleDifferenceDopplerFactor::equals(
    const gtsam::NonlinearFactor& expected, double tol) const {
  const This* e = dynamic_cast<const This*>(&expected);
  return e != nullptr && Base::equals(*e, tol) &&
         gtsam::traits<double>::Equals(offset_, e->offset_, tol) &&
         gtsam::traits<gtsam::Point3>::Equals(velCoeff_, e->velCoeff_, tol);
}

gtsam::Vector SingleDifferenceDopplerFactor::evaluateError(
    const gtsam::Vector3& velocity, gtsam::OptionalMatrixType Hvelocity) const {
  if (Hvelocity) *Hvelocity = velCoeff_.transpose();
  return gtsam::Vector1(offset_ + velCoeff_.dot(velocity));
}

SingleDifferenceDopplerFactorArm::SingleDifferenceDopplerFactorArm(
    gtsam::Key poseKey, gtsam::Key velocityKey, double measuredDopplerTarget,
    double measuredDopplerRef, double wavelengthTarget, double wavelengthRef,
    const gtsam::Point3& satellitePosTarget,
    const gtsam::Point3& satelliteVelTarget,
    const gtsam::Point3& satellitePosRef, const gtsam::Point3& satelliteVelRef,
    const gtsam::Point3& receiverPosition, const gtsam::Point3& leverArm,
    const gtsam::Point3& angularVelocity, const gtsam::SharedNoiseModel& model,
    double satelliteClkDriftTarget, double satelliteClkDriftRef)
    : Base(model, poseKey, velocityKey), leverArm_(leverArm) {
  initSingleDifferenceGeometry(
      satellitePosTarget, satelliteVelTarget, satellitePosRef, satelliteVelRef,
      receiverPosition, satelliteClkDriftTarget, satelliteClkDriftRef,
      measuredRangeRateDifference(measuredDopplerTarget, measuredDopplerRef,
                                  wavelengthTarget, wavelengthRef),
      &offset_, &velCoeff_);
  leverVel_ = angularVelocity.cross(leverArm);
}

SingleDifferenceDopplerFactorArm::SingleDifferenceDopplerFactorArm(
    gtsam::Key poseKey, gtsam::Key velocityKey, double measuredDopplerTarget,
    double measuredDopplerRef, double wavelengthTarget, double wavelengthRef,
    const gtsam::Point3& satellitePosTarget,
    const gtsam::Point3& satelliteVelTarget,
    const gtsam::Point3& satellitePosRef, const gtsam::Point3& satelliteVelRef,
    const gtsam::Point3& receiverPosition, const gtsam::Point3& leverArm,
    const gtsam::Pose3& ecef_T_nav, const gtsam::Point3& angularVelocity,
    const gtsam::SharedNoiseModel& model, double satelliteClkDriftTarget,
    double satelliteClkDriftRef)
    : Base(model, poseKey, velocityKey),
      leverArm_(leverArm),
      ecefTnav_(ecef_T_nav) {
  initSingleDifferenceGeometry(
      satellitePosTarget, satelliteVelTarget, satellitePosRef, satelliteVelRef,
      receiverPosition, satelliteClkDriftTarget, satelliteClkDriftRef,
      measuredRangeRateDifference(measuredDopplerTarget, measuredDopplerRef,
                                  wavelengthTarget, wavelengthRef),
      &offset_, &velCoeff_);
  leverVel_ = angularVelocity.cross(leverArm);
}

gtsam::NonlinearFactor::shared_ptr SingleDifferenceDopplerFactorArm::clone()
    const {
  return std::static_pointer_cast<gtsam::NonlinearFactor>(
      std::make_shared<This>(*this));
}

void SingleDifferenceDopplerFactorArm::print(
    const std::string& s, const gtsam::KeyFormatter& keyFormatter) const {
  std::cout << (s.empty() ? "" : s + " ") << "SingleDifferenceDopplerFactorArm("
            << keyFormatter(key<1>()) << "," << keyFormatter(key<2>()) << ")\n";
  Base::print("", keyFormatter);
  gtsam::print(offset_, "offset (m/s): ");
  gtsam::print(gtsam::Vector(velCoeff_), "velocity coefficient: ");
  gtsam::print(gtsam::Vector(leverArm_), "lever arm (body m): ");
  gtsam::print(gtsam::Vector(leverVel_), "lever velocity omega x b (m/s): ");
}

bool SingleDifferenceDopplerFactorArm::equals(
    const gtsam::NonlinearFactor& expected, double tol) const {
  const This* e = dynamic_cast<const This*>(&expected);
  if (e == nullptr) return false;
  const bool ecefEq =
      (ecefTnav_.has_value() == e->ecefTnav_.has_value()) &&
      (!ecefTnav_.has_value() ||
       gtsam::traits<gtsam::Pose3>::Equals(*ecefTnav_, *e->ecefTnav_, tol));
  return Base::equals(*e, tol) &&
         gtsam::traits<double>::Equals(offset_, e->offset_, tol) &&
         gtsam::traits<gtsam::Point3>::Equals(velCoeff_, e->velCoeff_, tol) &&
         gtsam::traits<gtsam::Point3>::Equals(leverArm_, e->leverArm_, tol) &&
         ecefEq &&
         gtsam::traits<gtsam::Point3>::Equals(leverVel_, e->leverVel_, tol);
}

gtsam::Vector SingleDifferenceDopplerFactorArm::evaluateError(
    const gtsam::Pose3& pose, const gtsam::Vector3& velocity,
    gtsam::OptionalMatrixType Hpose,
    gtsam::OptionalMatrixType Hvelocity) const {
  gtsam::Matrix3 Hrot;
  gtsam::Matrix3 Rvel = gtsam::I_3x3;
  gtsam::Point3 leverVelEcef;
  gtsam::Vector3 velEcef;
  if (ecefTnav_) {
    gtsam::Matrix3 Hinner;
    const gtsam::Point3 vNav = pose.rotation().rotate(leverVel_, Hinner);
    Rvel = ecefTnav_->rotation().matrix();
    leverVelEcef = ecefTnav_->rotation().rotate(vNav);
    Hrot = Rvel * Hinner;
    velEcef = Rvel * velocity;
  } else {
    leverVelEcef = pose.rotation().rotate(leverVel_, Hrot);
    velEcef = velocity;
  }
  const gtsam::Vector3 vAntenna = velEcef + gtsam::Vector3(leverVelEcef);
  const gtsam::Vector3 g(velCoeff_);

  if (Hpose) {
    gtsam::Matrix16 H = gtsam::Matrix16::Zero();
    H.block<1, 3>(0, 0) = g.transpose() * Hrot;
    *Hpose = H;
  }
  if (Hvelocity) *Hvelocity = g.transpose() * Rvel;
  return gtsam::Vector1(offset_ + g.dot(vAntenna));
}

}  // namespace gnss_fgo
