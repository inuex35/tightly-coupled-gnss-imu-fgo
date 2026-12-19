#pragma once

#include <gtsam/geometry/Point3.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/navigation/GnssCommon.h>
#include <gtsam/navigation/GnssModels.h>
#include <gtsam/nonlinear/NoiseModelFactorN.h>

#include <cmath>
#include <iostream>
#include <memory>
#include <string>

namespace gnss_fgo {
namespace detail {

struct DdGeometry {
  gtsam::gnss::SingleDifference ref, target;
  double observed = 0.0;

  DdGeometry() = default;
  DdGeometry(double rovRef, double baseRef, double rovTgt, double baseTgt,
             const gtsam::Point3& satRefRov, const gtsam::Point3& satTgtRov,
             const gtsam::Point3& satRefBase, const gtsam::Point3& satTgtBase,
             const gtsam::Point3& basePos)
      : ref(satRefRov, satRefBase, basePos),
        target(satTgtRov, satTgtBase, basePos),
        observed((rovRef - baseRef) - (rovTgt - baseTgt)) {}

  double residual(const gtsam::Point3& rcv,
                  gtsam::OptionalJacobian<1, 3> H = {}) const {
    if (!H) return ref(rcv) - target(rcv) - observed;
    gtsam::Matrix13 Href, Htgt;
    const double val = ref(rcv, &Href) - target(rcv, &Htgt) - observed;
    *H = Href - Htgt;
    return val;
  }

  bool equals(const DdGeometry& o, double tol) const {
    return std::abs(observed - o.observed) < tol &&
           std::abs(ref.baseRange - o.ref.baseRange) < tol &&
           std::abs(target.baseRange - o.target.baseRange) < tol &&
           gtsam::traits<gtsam::Point3>::Equals(ref.satelliteAtRover,
                                                o.ref.satelliteAtRover, tol) &&
           gtsam::traits<gtsam::Point3>::Equals(
               target.satelliteAtRover, o.target.satelliteAtRover, tol);
  }
};

template <bool Arm>
double evalDd(const DdGeometry& dd, const gtsam::gnss::PositionState<Arm>& s,
              const gtsam::gnss::ArmStorage<Arm>& storage,
              gtsam::OptionalMatrixType H) {
  if constexpr (Arm) {
    gtsam::Matrix36 Dpose;
    const gtsam::Point3 ant = storage.arm_(s, H ? &Dpose : nullptr);
    gtsam::Matrix13 Hant;
    const double r = dd.residual(ant, H ? &Hant : nullptr);
    if (H) *H = Hant * Dpose;
    return r;
  } else {
    gtsam::Matrix13 Hpos;
    const double r = dd.residual(s, H ? &Hpos : nullptr);
    if (H) *H = Hpos;
    return r;
  }
}

template <bool Arm>
bool armEquals(const gtsam::gnss::ArmStorage<Arm>& a,
               const gtsam::gnss::ArmStorage<Arm>& b, double tol) {
  if constexpr (Arm) return a.arm_.equals(b.arm_, tol);
  return true;
}

}  // namespace detail

/// Two-wavelength DDCP factor with linear inter-frequency bias (IFB).
template <bool Arm = false>
class DoubleDifferenceCarrierPhaseIfbFactorT
    : public gtsam::NoiseModelFactorN<gtsam::gnss::PositionState<Arm>, double,
                                      double, double>,
      protected gtsam::gnss::ArmStorage<Arm> {
  using State = gtsam::gnss::PositionState<Arm>;
  using Base = gtsam::NoiseModelFactorN<State, double, double, double>;
  detail::DdGeometry dd_;
  double lamRef_ = 0.0, lamTarget_ = 0.0, deltaChannel_ = 0.0;

 public:
  using Base::evaluateError;
  using shared_ptr =
      std::shared_ptr<DoubleDifferenceCarrierPhaseIfbFactorT<Arm>>;

  DoubleDifferenceCarrierPhaseIfbFactorT() = default;
  DoubleDifferenceCarrierPhaseIfbFactorT(
      gtsam::Key stateKey, gtsam::Key ambRefKey, gtsam::Key ambTargetKey,
      gtsam::Key ifbKey, double cpRovRef, double cpBaseRef, double cpRovTgt,
      double cpBaseTgt, const gtsam::Point3& satRefRov,
      const gtsam::Point3& satTgtRov, const gtsam::Point3& satRefBase,
      const gtsam::Point3& satTgtBase, const gtsam::Point3& basePos,
      double lamRef, double lamTarget, double deltaChannel,
      const gtsam::SharedNoiseModel& model,
      const gtsam::gnss::ArmStorage<Arm>& arm = {})
      : Base(model, stateKey, ambRefKey, ambTargetKey, ifbKey),
        gtsam::gnss::ArmStorage<Arm>(arm),
        dd_(cpRovRef, cpBaseRef, cpRovTgt, cpBaseTgt, satRefRov, satTgtRov,
            satRefBase, satTgtBase, basePos),
        lamRef_(lamRef),
        lamTarget_(lamTarget),
        deltaChannel_(deltaChannel) {}

  gtsam::NonlinearFactor::shared_ptr clone() const override {
    return std::make_shared<DoubleDifferenceCarrierPhaseIfbFactorT>(*this);
  }

  void print(const std::string& s = "",
             const gtsam::KeyFormatter& kf =
                 gtsam::DefaultKeyFormatter) const override {
    std::cout << (s.empty() ? "" : s + " ")
              << (Arm ? "DoubleDifferenceCarrierPhaseIfbFactorArm\n"
                      : "DoubleDifferenceCarrierPhaseIfbFactor\n");
    Base::print("", kf);
  }

  bool equals(const gtsam::NonlinearFactor& expected,
              double tol = 1e-9) const override {
    const auto* e =
        dynamic_cast<const DoubleDifferenceCarrierPhaseIfbFactorT*>(&expected);
    return e && Base::equals(*e, tol) && dd_.equals(e->dd_, tol) &&
           std::abs(lamRef_ - e->lamRef_) < tol &&
           std::abs(lamTarget_ - e->lamTarget_) < tol &&
           std::abs(deltaChannel_ - e->deltaChannel_) < tol &&
           detail::armEquals<Arm>(*this, *e, tol);
  }

  gtsam::Vector evaluateError(
      const State& state, const double& ambRef, const double& ambTarget,
      const double& ifb, gtsam::OptionalMatrixType Hstate = nullptr,
      gtsam::OptionalMatrixType HambRef = nullptr,
      gtsam::OptionalMatrixType HambTarget = nullptr,
      gtsam::OptionalMatrixType Hifb = nullptr) const override {
    const double r = detail::evalDd<Arm>(dd_, state, *this, Hstate);
    if (HambRef) *HambRef = gtsam::Matrix11::Constant(lamRef_);
    if (HambTarget) *HambTarget = gtsam::Matrix11::Constant(-lamTarget_);
    if (Hifb) *Hifb = gtsam::Matrix11::Constant(deltaChannel_);
    return gtsam::Vector1(r + lamRef_ * ambRef - lamTarget_ * ambTarget +
                          deltaChannel_ * ifb);
  }

  double lamRef() const { return lamRef_; }
  double lamTarget() const { return lamTarget_; }
  double deltaChannel() const { return deltaChannel_; }
};

/// DDPR factor with linear inter-frequency bias (IFB).
template <bool Arm = false>
class DoubleDifferencePseudorangeIfbFactorT
    : public gtsam::NoiseModelFactorN<gtsam::gnss::PositionState<Arm>, double>,
      protected gtsam::gnss::ArmStorage<Arm> {
  using State = gtsam::gnss::PositionState<Arm>;
  using Base = gtsam::NoiseModelFactorN<State, double>;
  detail::DdGeometry dd_;
  double deltaChannel_ = 0.0;

 public:
  using Base::evaluateError;
  using shared_ptr =
      std::shared_ptr<DoubleDifferencePseudorangeIfbFactorT<Arm>>;

  DoubleDifferencePseudorangeIfbFactorT() = default;
  DoubleDifferencePseudorangeIfbFactorT(
      gtsam::Key stateKey, gtsam::Key ifbKey, double prRovRef, double prBaseRef,
      double prRovTgt, double prBaseTgt, const gtsam::Point3& satRefRov,
      const gtsam::Point3& satTgtRov, const gtsam::Point3& satRefBase,
      const gtsam::Point3& satTgtBase, const gtsam::Point3& basePos,
      double deltaChannel, const gtsam::SharedNoiseModel& model,
      const gtsam::gnss::ArmStorage<Arm>& arm = {})
      : Base(model, stateKey, ifbKey),
        gtsam::gnss::ArmStorage<Arm>(arm),
        dd_(prRovRef, prBaseRef, prRovTgt, prBaseTgt, satRefRov, satTgtRov,
            satRefBase, satTgtBase, basePos),
        deltaChannel_(deltaChannel) {}

  gtsam::NonlinearFactor::shared_ptr clone() const override {
    return std::make_shared<DoubleDifferencePseudorangeIfbFactorT>(*this);
  }

  void print(const std::string& s = "",
             const gtsam::KeyFormatter& kf =
                 gtsam::DefaultKeyFormatter) const override {
    std::cout << (s.empty() ? "" : s + " ")
              << (Arm ? "DoubleDifferencePseudorangeIfbFactorArm\n"
                      : "DoubleDifferencePseudorangeIfbFactor\n");
    Base::print("", kf);
  }

  bool equals(const gtsam::NonlinearFactor& expected,
              double tol = 1e-9) const override {
    const auto* e =
        dynamic_cast<const DoubleDifferencePseudorangeIfbFactorT*>(&expected);
    return e && Base::equals(*e, tol) && dd_.equals(e->dd_, tol) &&
           std::abs(deltaChannel_ - e->deltaChannel_) < tol &&
           detail::armEquals<Arm>(*this, *e, tol);
  }

  gtsam::Vector evaluateError(
      const State& state, const double& ifb,
      gtsam::OptionalMatrixType Hstate = nullptr,
      gtsam::OptionalMatrixType Hifb = nullptr) const override {
    const double r = detail::evalDd<Arm>(dd_, state, *this, Hstate);
    if (Hifb) *Hifb = gtsam::Matrix11::Constant(deltaChannel_);
    return gtsam::Vector1(r + deltaChannel_ * ifb);
  }

  double deltaChannel() const { return deltaChannel_; }
};

using DoubleDifferenceCarrierPhaseIfbFactor =
    DoubleDifferenceCarrierPhaseIfbFactorT<false>;
using DoubleDifferenceCarrierPhaseIfbFactorArm =
    DoubleDifferenceCarrierPhaseIfbFactorT<true>;
using DoubleDifferencePseudorangeIfbFactor =
    DoubleDifferencePseudorangeIfbFactorT<false>;
using DoubleDifferencePseudorangeIfbFactorArm =
    DoubleDifferencePseudorangeIfbFactorT<true>;

}  // namespace gnss_fgo
