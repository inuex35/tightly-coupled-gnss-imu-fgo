#pragma once

#include <gtsam/base/Matrix.h>
#include <gtsam/base/OptionalJacobian.h>
#include <gtsam/base/Testable.h>
#include <gtsam/geometry/Point3.h>
#include <gtsam/geometry/Pose3.h>

#include <cmath>
#include <limits>
#include <optional>

namespace gnss_fgo {

inline constexpr double kCLight = 299792458.0;
inline constexpr double kOmge = 7.2921151467e-5;

inline double geodist(const gtsam::Point3& sat, const gtsam::Point3& rcv,
                      gtsam::Point3& e,
                      gtsam::OptionalJacobian<1, 3> H_rcv = {}) {
  const gtsam::Point3 dr = sat - rcv;
  const double r = dr.norm();
  const double sagnac =
      kOmge * (sat.x() * rcv.y() - sat.y() * rcv.x()) / kCLight;
  if (r < std::numeric_limits<double>::epsilon()) {
    e = gtsam::Point3::Zero();
    if (H_rcv) H_rcv->setZero();
    return sagnac;
  }
  e = dr / r;
  if (H_rcv) {
    (*H_rcv)(0, 0) = -e.x() - kOmge * sat.y() / kCLight;
    (*H_rcv)(0, 1) = -e.y() + kOmge * sat.x() / kCLight;
    (*H_rcv)(0, 2) = -e.z();
  }
  return r + sagnac;
}

struct DoubleDifferenceData {
  double rovRef = 0.0;
  double baseRef = 0.0;
  double rovTarget = 0.0;
  double baseTarget = 0.0;
  gtsam::Point3 satRefRov{0, 0, 0};
  gtsam::Point3 satTargetRov{0, 0, 0};
  gtsam::Point3 satRefBase{0, 0, 0};
  gtsam::Point3 satTargetBase{0, 0, 0};
  gtsam::Point3 basePos{0, 0, 0};

  double observed() const {
    return (rovRef - baseRef) - (rovTarget - baseTarget);
  }

  double model(const gtsam::Point3& rcv,
               gtsam::OptionalJacobian<1, 3> H_rcv = {}) const {
    gtsam::Point3 e;
    gtsam::Matrix13 H_rovRef, H_rovTarget;
    const double rRovRef =
        geodist(satRefRov, rcv, e, H_rcv ? &H_rovRef : nullptr);
    const double rRovTarget =
        geodist(satTargetRov, rcv, e, H_rcv ? &H_rovTarget : nullptr);
    const double rBaseRef = geodist(satRefBase, basePos, e);
    const double rBaseTarget = geodist(satTargetBase, basePos, e);
    if (H_rcv) *H_rcv = H_rovRef - H_rovTarget;
    return (rRovRef - rBaseRef) - (rRovTarget - rBaseTarget);
  }

  bool equals(const DoubleDifferenceData& other, double tol) const {
    return std::abs(rovRef - other.rovRef) < tol &&
           std::abs(baseRef - other.baseRef) < tol &&
           std::abs(rovTarget - other.rovTarget) < tol &&
           std::abs(baseTarget - other.baseTarget) < tol &&
           gtsam::traits<gtsam::Point3>::Equals(satRefRov, other.satRefRov,
                                                tol) &&
           gtsam::traits<gtsam::Point3>::Equals(satTargetRov,
                                                other.satTargetRov, tol) &&
           gtsam::traits<gtsam::Point3>::Equals(satRefBase, other.satRefBase,
                                                tol) &&
           gtsam::traits<gtsam::Point3>::Equals(satTargetBase,
                                                other.satTargetBase, tol) &&
           gtsam::traits<gtsam::Point3>::Equals(basePos, other.basePos, tol);
  }
};

struct LeverArm {
  gtsam::Point3 b{0, 0, 0};
  std::optional<gtsam::Pose3> ecef_T_nav;

  LeverArm() = default;
  explicit LeverArm(const gtsam::Point3& lever) : b(lever) {}
  LeverArm(const gtsam::Point3& lever, const gtsam::Pose3& ecefTnav)
      : b(lever), ecef_T_nav(ecefTnav) {}

  struct PoseFrame {
    gtsam::Matrix3 ecef_R_body;
    gtsam::Matrix6 H_compose;
    bool has_nav = false;
  };

  gtsam::Point3 antennaPosition(const gtsam::Pose3& pose,
                                PoseFrame* frame = nullptr) const {
    const bool has_nav = ecef_T_nav.has_value();
    const gtsam::Pose3 ecef_T_body =
        has_nav ? ecef_T_nav->compose(pose, {}, frame ? &frame->H_compose : nullptr)
                : pose;
    const gtsam::Matrix3 R = ecef_T_body.rotation().matrix();
    if (frame) {
      frame->ecef_R_body = R;
      frame->has_nav = has_nav;
    }
    return ecef_T_body.translation() + R * b;
  }

  gtsam::Matrix16 antennaPoseJacobian(const gtsam::Matrix13& H_antenna,
                                        const PoseFrame& frame) const {
    gtsam::Matrix16 H_ecef;
    H_ecef.block<1, 3>(0, 0) =
        H_antenna * (-frame.ecef_R_body * gtsam::skewSymmetric(b));
    H_ecef.block<1, 3>(0, 3) = H_antenna * frame.ecef_R_body;
    return frame.has_nav ? gtsam::Matrix16(H_ecef * frame.H_compose) : H_ecef;
  }

  bool equals(const LeverArm& other, double tol) const {
    if (!gtsam::traits<gtsam::Point3>::Equals(b, other.b, tol)) return false;
    if (ecef_T_nav.has_value() != other.ecef_T_nav.has_value()) return false;
    if (ecef_T_nav && !ecef_T_nav->equals(*other.ecef_T_nav, tol)) return false;
    return true;
  }
};

}  // namespace gnss_fgo
