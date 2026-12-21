#pragma once

#include <gtsam/geometry/Point3.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/JacobianFactor.h>
#include <gtsam/navigation/GnssCommon.h>
#include <gtsam/navigation/GnssEpoch.h>
#include <gtsam/navigation/GnssMeasurementFactor.h>
#include <gtsam/navigation/GnssModels.h>
#include <gtsam/nonlinear/NonlinearFactor.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace gnss_fgo {
namespace detail {

using gtsam::gnss::ArmStorage;
using gtsam::gnss::BatchKeySlots;
using gtsam::gnss::ClockElimination;
using gtsam::gnss::DifferencedCarrierPhase;
using gtsam::gnss::DifferencedPseudorange;
using gtsam::gnss::LeverArm;
using gtsam::gnss::PositionState;
using gtsam::gnss::projectClock;
using gtsam::gnss::sharedReferenceNoise;

struct IfbRowPr {
  DifferencedPseudorange model;
  double measured = 0.0;
  double biasScale = 0.0;
  double sigma = 1.0;

  IfbRowPr() = default;
  IfbRowPr(const gtsam::Point3& basePos, const gtsam::Point3& satAtBase,
           const gtsam::Point3& satAtRover, double measured, double biasScale,
           double sigma)
      : model(basePos, satAtBase, satAtRover),
        measured(measured),
        biasScale(biasScale),
        sigma(sigma) {}
};

struct IfbRowCp {
  DifferencedCarrierPhase model;
  double measured = 0.0;
  double biasScale = 0.0;
  double sigma = 1.0;

  IfbRowCp() = default;
  IfbRowCp(double wavelength, const gtsam::Point3& basePos,
           const gtsam::Point3& satAtBase, const gtsam::Point3& satAtRover,
           double measured, double biasScale, double sigma)
      : model(wavelength, basePos, satAtBase, satAtRover),
        measured(measured),
        biasScale(biasScale),
        sigma(sigma) {}
};

inline bool sameRange(const gtsam::gnss::detail::DifferencedRange& a,
                      const gtsam::gnss::detail::DifferencedRange& b,
                      double tol) {
  return std::abs(a.baseRange - b.baseRange) < tol &&
         gtsam::traits<gtsam::Point3>::Equals(a.satelliteAtRover,
                                              b.satelliteAtRover, tol);
}

inline bool sameRow(const IfbRowPr& a, const IfbRowPr& b, double tol) {
  return sameRange(a.model, b.model, tol) &&
         std::abs(a.measured - b.measured) < tol &&
         std::abs(a.biasScale - b.biasScale) < tol &&
         std::abs(a.sigma - b.sigma) < tol;
}

inline bool sameRow(const IfbRowCp& a, const IfbRowCp& b, double tol) {
  return sameRange(a.model.range, b.model.range, tol) &&
         std::abs(a.model.wavelength - b.model.wavelength) < tol &&
         std::abs(a.measured - b.measured) < tol &&
         std::abs(a.biasScale - b.biasScale) < tol &&
         std::abs(a.sigma - b.sigma) < tol;
}

/// Batched clock-eliminating DD factor with a shared linear bias term
/// (``biasScale * bias``) on top of GTSAM PR #3030's NoiseModelFactor +
/// BatchKeySlots architecture.
///
/// Key layout:
///   HasAmb == false: [ stateKey (Point3/Pose3), biasKey ]
///   HasAmb == true:  [ stateKey (Point3/Pose3), biasKey, amb_0, amb_1, ... ]
template <typename Derived, typename Row, bool Arm, bool HasAmb>
class ClockEliminatingIfbBatch : public gtsam::NoiseModelFactor,
                                 protected ArmStorage<Arm> {
 protected:
  using State = PositionState<Arm>;
  using Robust = gtsam::noiseModel::mEstimator::Base::shared_ptr;
  using Slots = BatchKeySlots<HasAmb ? 1 : 0>;
  static constexpr size_t kShared = 2;
  static constexpr Eigen::Index kStateDim = Arm ? 6 : 3;

  ClockElimination mode_ = ClockElimination::DoubleDifference;
  Robust robust_;
  double clockScale_ = gtsam::gnss::C_LIGHT;
  std::vector<Row> rows_;
  Slots slots_;

  void updateNoise() {
    const size_t n = rows_.size();
    if (mode_ == ClockElimination::DoubleDifference) {
      if (n < 2) {
        this->noiseModel_.reset();
        return;
      }
      gtsam::Vector targetSigmas(static_cast<Eigen::Index>(n - 1));
      for (size_t i = 1; i < n; ++i) {
        targetSigmas(static_cast<Eigen::Index>(i - 1)) = rows_[i].sigma;
      }
      this->noiseModel_ =
          sharedReferenceNoise(rows_[0].sigma, targetSigmas, robust_);
    } else {
      if (n < 1) {
        this->noiseModel_.reset();
        return;
      }
      auto unit = gtsam::noiseModel::Unit::Create(n);
      this->noiseModel_ =
          robust_ ? gtsam::noiseModel::Robust::Create(robust_, unit)
                  : gtsam::SharedNoiseModel(unit);
    }
  }

  gtsam::Point3 antenna(const State& s, gtsam::Matrix36* Dpose) const {
    if constexpr (Arm) {
      return this->arm_(s, Dpose);
    } else {
      return s;
    }
  }

  double evalRow(size_t i, const gtsam::Point3& ant, double bias,
                 const gtsam::Values& values, gtsam::Matrix13* Hant) const {
    const auto& row = rows_[i];
    if constexpr (HasAmb) {
      const double amb = values.at<double>(this->keys_[slots_.column(kShared, i, 0)]);
      return row.model(ant, amb, Hant) + row.biasScale * bias - row.measured;
    } else {
      return row.model(ant, Hant) + row.biasScale * bias - row.measured;
    }
  }

  void appendRow(const Row& row, gtsam::Key ambKey = 0) {
    if (!(row.sigma > 0.0) || !std::isfinite(row.sigma)) {
      throw std::invalid_argument("IFB observation sigma must be finite and > 0");
    }
    if constexpr (HasAmb) {
      slots_.append(this->keys_, kShared, {ambKey});
    }
    rows_.push_back(row);
    updateNoise();
  }

 public:
  using shared_ptr = std::shared_ptr<Derived>;

  ClockEliminatingIfbBatch() = default;

  ClockEliminatingIfbBatch(gtsam::Key stateKey, gtsam::Key biasKey,
                           ClockElimination mode = ClockElimination::DoubleDifference,
                           const Robust& robust = nullptr,
                           const ArmStorage<Arm>& arm = {})
      : gtsam::NoiseModelFactor(nullptr, gtsam::KeyVector{stateKey, biasKey}),
        ArmStorage<Arm>(arm),
        mode_(mode),
        robust_(robust) {}

  ClockElimination clockElimination() const { return mode_; }
  size_t numRows() const { return rows_.size(); }

  gtsam::NonlinearFactor::shared_ptr clone() const override {
    return std::make_shared<Derived>(*static_cast<const Derived*>(this));
  }

  void print(const std::string& s = "",
             const gtsam::KeyFormatter& kf =
                 gtsam::DefaultKeyFormatter) const override {
    std::cout << (s.empty() ? "" : s + " ") << Derived::kName
              << " (rows=" << rows_.size() << ")\n";
    gtsam::NoiseModelFactor::print("", kf);
  }

  bool equals(const gtsam::NonlinearFactor& expected,
              double tol = 1e-9) const override {
    const auto* e = dynamic_cast<const Derived*>(&expected);
    if (!e || !gtsam::NoiseModelFactor::equals(*e, tol) || mode_ != e->mode_ ||
        !gtsam::gnss::robustEquals(robust_, e->robust_, tol) ||
        rows_.size() != e->rows_.size()) {
      return false;
    }
    if constexpr (Arm) {
      if (!this->arm_.equals(e->arm_, tol)) return false;
    }
    if constexpr (HasAmb) {
      if (!(slots_ == e->slots_)) return false;
    }
    for (size_t i = 0; i < rows_.size(); ++i) {
      if (!sameRow(rows_[i], e->rows_[i], tol)) return false;
    }
    return true;
  }

  gtsam::Vector unwhitenedError(
      const gtsam::Values& values,
      gtsam::OptionalMatrixVecType H = nullptr) const override {
    const size_t n = rows_.size();
    const bool isDD = (mode_ == ClockElimination::DoubleDifference);
    const size_t m = isDD ? (n < 2 ? 0 : n - 1) : n;
    if (m == 0) return gtsam::Vector(0);

    const State state = values.at<State>(this->keys_[0]);
    const double bias = values.at<double>(this->keys_[1]);
    gtsam::Matrix36 Dpose;
    const gtsam::Point3 ant = antenna(state, H ? &Dpose : nullptr);

    const size_t nKeys = this->keys_.size();
    if (H) {
      H->resize(nKeys);
      for (size_t k = 0; k < nKeys; ++k) {
        (*H)[k] = gtsam::Matrix::Zero(
            static_cast<Eigen::Index>(m),
            static_cast<Eigen::Index>(k == 0 ? kStateDim : 1));
      }
    }

    gtsam::Vector err(static_cast<Eigen::Index>(m));
    if (isDD) {
      gtsam::Matrix13 Href;
      const double rRef = evalRow(0, ant, bias, values, H ? &Href : nullptr);
      const double dcRef = rows_[0].biasScale;
      for (size_t i = 1; i < n; ++i) {
        const Eigen::Index r = static_cast<Eigen::Index>(i - 1);
        gtsam::Matrix13 Htgt;
        const double rTgt = evalRow(i, ant, bias, values, H ? &Htgt : nullptr);
        err(r) = rRef - rTgt;
        if (H) {
          if constexpr (Arm) {
            (*H)[0].block<1, 6>(r, 0) = (Href - Htgt) * Dpose;
          } else {
            (*H)[0].block<1, 3>(r, 0) = Href - Htgt;
          }
          (*H)[1](r, 0) = dcRef - rows_[i].biasScale;
          if constexpr (HasAmb) {
            (*H)[slots_.column(kShared, 0, 0)](r, 0) += rows_[0].model.wavelength;
            (*H)[slots_.column(kShared, i, 0)](r, 0) -= rows_[i].model.wavelength;
          }
        }
      }
    } else {
      // Projection mode: whiten by 1/sigma_i and project out shared clock.
      gtsam::Vector invSig(static_cast<Eigen::Index>(n));
      for (size_t i = 0; i < n; ++i) {
        const Eigen::Index r = static_cast<Eigen::Index>(i);
        const double inv = 1.0 / rows_[i].sigma;
        invSig(r) = inv;
        gtsam::Matrix13 Hant;
        err(r) = inv * evalRow(i, ant, bias, values, H ? &Hant : nullptr);
        if (H) {
          if constexpr (Arm) {
            (*H)[0].block<1, 6>(r, 0) = inv * (Hant * Dpose);
          } else {
            (*H)[0].block<1, 3>(r, 0) = inv * Hant;
          }
          (*H)[1](r, 0) = inv * rows_[i].biasScale;
          if constexpr (HasAmb) {
            (*H)[slots_.column(kShared, i, 0)](r, 0) +=
                inv * rows_[i].model.wavelength;
          }
        }
      }
      projectClock(err, invSig);
      if (H) {
        for (size_t k = 0; k < nKeys; ++k) {
          projectClock((*H)[k], invSig);
        }
      }
    }
    return err;
  }
};

}  // namespace detail

/// Batched DDPR factor with shared linear bias (IFB/ISB).
template <bool Arm = false>
class DoubleDifferencePseudorangeIfbFactorT
    : public detail::ClockEliminatingIfbBatch<
          DoubleDifferencePseudorangeIfbFactorT<Arm>, detail::IfbRowPr, Arm,
          false> {
  using Base = detail::ClockEliminatingIfbBatch<
      DoubleDifferencePseudorangeIfbFactorT<Arm>, detail::IfbRowPr, Arm, false>;

 public:
  static constexpr const char* kName =
      Arm ? "DoubleDifferencePseudorangeIfbFactorArm"
          : "DoubleDifferencePseudorangeIfbFactor";

  DoubleDifferencePseudorangeIfbFactorT() = default;
  DoubleDifferencePseudorangeIfbFactorT(
      gtsam::Key stateKey, gtsam::Key biasKey,
      gtsam::gnss::ClockElimination mode =
          gtsam::gnss::ClockElimination::DoubleDifference,
      const typename Base::Robust& robust = nullptr,
      const gtsam::gnss::ArmStorage<Arm>& arm = {})
      : Base(stateKey, biasKey, mode, robust, arm) {}

  void add(const detail::IfbRowPr& row) { this->appendRow(row); }
};

/// Batched two-wavelength DDCP factor with shared linear bias (IFB/ISB)
/// and dynamic ambiguity keys via BatchKeySlots.
template <bool Arm = false>
class DoubleDifferenceCarrierPhaseIfbFactorT
    : public detail::ClockEliminatingIfbBatch<
          DoubleDifferenceCarrierPhaseIfbFactorT<Arm>, detail::IfbRowCp, Arm,
          true> {
  using Base = detail::ClockEliminatingIfbBatch<
      DoubleDifferenceCarrierPhaseIfbFactorT<Arm>, detail::IfbRowCp, Arm, true>;

 public:
  static constexpr const char* kName =
      Arm ? "DoubleDifferenceCarrierPhaseIfbFactorArm"
          : "DoubleDifferenceCarrierPhaseIfbFactor";

  DoubleDifferenceCarrierPhaseIfbFactorT() = default;
  DoubleDifferenceCarrierPhaseIfbFactorT(
      gtsam::Key stateKey, gtsam::Key biasKey,
      gtsam::gnss::ClockElimination mode =
          gtsam::gnss::ClockElimination::DoubleDifference,
      const typename Base::Robust& robust = nullptr,
      const gtsam::gnss::ArmStorage<Arm>& arm = {})
      : Base(stateKey, biasKey, mode, robust, arm) {}

  void add(gtsam::Key ambKey, const detail::IfbRowCp& row) {
    this->appendRow(row, ambKey);
  }
};

using DoubleDifferencePseudorangeIfbFactor =
    DoubleDifferencePseudorangeIfbFactorT<false>;
using DoubleDifferencePseudorangeIfbFactorArm =
    DoubleDifferencePseudorangeIfbFactorT<true>;
using DoubleDifferenceCarrierPhaseIfbFactor =
    DoubleDifferenceCarrierPhaseIfbFactorT<false>;
using DoubleDifferenceCarrierPhaseIfbFactorArm =
    DoubleDifferenceCarrierPhaseIfbFactorT<true>;

namespace detail {

/// Batched receiver-difference factor with explicit differential receiver clock
/// (in seconds, scaled by C_LIGHT to match GTSAM) and shared linear bias
/// (``biasScale * bias``). No differencing or clock elimination across rows.
///
/// Key layout:
///   HasAmb == false: [ stateKey (Point3/Pose3), clockKey, biasKey ]
///   HasAmb == true:  [ stateKey (Point3/Pose3), clockKey, biasKey, amb_0, ... ]
template <typename Derived, typename Row, bool Arm, bool HasAmb>
class ReceiverDifferenceIfbBatch : public gtsam::NoiseModelFactor,
                                   protected ArmStorage<Arm> {
 protected:
  using State = PositionState<Arm>;
  using Robust = gtsam::noiseModel::mEstimator::Base::shared_ptr;
  using Slots = BatchKeySlots<HasAmb ? 1 : 0>;
  static constexpr size_t kShared = 3;
  static constexpr Eigen::Index kStateDim = Arm ? 6 : 3;

  Robust robust_;
  double clockScale_ = gtsam::gnss::C_LIGHT;
  std::vector<Row> rows_;
  Slots slots_;

  void updateNoise() {
    const size_t n = rows_.size();
    if (n == 0) {
      this->noiseModel_.reset();
      return;
    }
    gtsam::Vector sigmas(static_cast<Eigen::Index>(n));
    for (size_t i = 0; i < n; ++i) {
      sigmas(static_cast<Eigen::Index>(i)) = rows_[i].sigma;
    }
    this->noiseModel_ = gtsam::gnss::independentNoise(sigmas, robust_);
  }

  void appendRow(const Row& row, gtsam::Key ambKey = 0) {
    if (!(row.sigma > 0.0) || !std::isfinite(row.sigma)) {
      throw std::invalid_argument("IFB observation sigma must be finite and > 0");
    }
    if constexpr (HasAmb) {
      slots_.append(this->keys_, kShared, {ambKey});
    }
    rows_.push_back(row);
    updateNoise();
  }

 public:
  using shared_ptr = std::shared_ptr<Derived>;

  ReceiverDifferenceIfbBatch() = default;

  ReceiverDifferenceIfbBatch(gtsam::Key stateKey, gtsam::Key clockKey,
                             gtsam::Key biasKey,
                             const Robust& robust = nullptr,
                             const ArmStorage<Arm>& arm = {},
                             double clockScale = gtsam::gnss::C_LIGHT)
      : gtsam::NoiseModelFactor(
            nullptr, gtsam::KeyVector{stateKey, clockKey, biasKey}),
        ArmStorage<Arm>(arm),
        robust_(robust),
        clockScale_(clockScale) {}

  size_t numRows() const { return rows_.size(); }

  gtsam::NonlinearFactor::shared_ptr clone() const override {
    return std::make_shared<Derived>(*static_cast<const Derived*>(this));
  }

  void print(const std::string& s = "",
             const gtsam::KeyFormatter& kf =
                 gtsam::DefaultKeyFormatter) const override {
    std::cout << (s.empty() ? "" : s + " ") << Derived::kName
              << " (rows=" << rows_.size() << ")\n";
    gtsam::NoiseModelFactor::print("", kf);
  }

  bool equals(const gtsam::NonlinearFactor& expected,
              double tol = 1e-9) const override {
    const auto* e = dynamic_cast<const Derived*>(&expected);
    if (!e || !gtsam::NoiseModelFactor::equals(*e, tol) ||
        !gtsam::gnss::robustEquals(robust_, e->robust_, tol) ||
        rows_.size() != e->rows_.size()) {
      return false;
    }
    if constexpr (Arm) {
      if (!this->arm_.equals(e->arm_, tol)) return false;
    }
    if constexpr (HasAmb) {
      if (!(slots_ == e->slots_)) return false;
    }
    for (size_t i = 0; i < rows_.size(); ++i) {
      if (!sameRow(rows_[i], e->rows_[i], tol)) return false;
    }
    return true;
  }

  gtsam::Vector unwhitenedError(
      const gtsam::Values& values,
      gtsam::OptionalMatrixVecType H = nullptr) const override {
    const size_t n = rows_.size();
    if (n == 0) return gtsam::Vector(0);

    const State state = values.at<State>(this->keys_[0]);
    const double clock = values.at<double>(this->keys_[1]);
    const double bias = values.at<double>(this->keys_[2]);
    gtsam::Matrix36 Dpose;
    const gtsam::Point3 ant = [&]() -> gtsam::Point3 {
      if constexpr (Arm) {
        return this->arm_(state, H ? &Dpose : nullptr);
      } else {
        return state;
      }
    }();

    const size_t nKeys = this->keys_.size();
    if (H) {
      H->resize(nKeys);
      for (size_t k = 0; k < nKeys; ++k) {
        (*H)[k] = gtsam::Matrix::Zero(
            static_cast<Eigen::Index>(n),
            static_cast<Eigen::Index>(k == 0 ? kStateDim : 1));
      }
    }

    gtsam::Vector err(static_cast<Eigen::Index>(n));
    for (size_t i = 0; i < n; ++i) {
      const Eigen::Index r = static_cast<Eigen::Index>(i);
      const auto& row = rows_[i];
      gtsam::Matrix13 Hant;
      if constexpr (HasAmb) {
        const double amb =
            values.at<double>(this->keys_[slots_.column(kShared, i, 0)]);
        err(r) = row.model(ant, amb, H ? &Hant : nullptr) +
                 clockScale_ * clock + row.biasScale * bias -
                 row.measured;
      } else {
        err(r) = row.model(ant, H ? &Hant : nullptr) +
                 clockScale_ * clock + row.biasScale * bias -
                 row.measured;
      }
      if (H) {
        if constexpr (Arm) {
          (*H)[0].block<1, 6>(r, 0) = Hant * Dpose;
        } else {
          (*H)[0].block<1, 3>(r, 0) = Hant;
        }
        (*H)[1](r, 0) = clockScale_;
        (*H)[2](r, 0) = row.biasScale;
        if constexpr (HasAmb) {
          (*H)[slots_.column(kShared, i, 0)](r, 0) += row.model.wavelength;
        }
      }
    }
    return err;
  }
};

}  // namespace detail

/// Batched receiver-difference pseudorange factor with shared IFB bias.
template <bool Arm = false>
class ReceiverDifferencePseudorangeIfbFactorT
    : public detail::ReceiverDifferenceIfbBatch<
          ReceiverDifferencePseudorangeIfbFactorT<Arm>, detail::IfbRowPr, Arm,
          false> {
  using Base = detail::ReceiverDifferenceIfbBatch<
      ReceiverDifferencePseudorangeIfbFactorT<Arm>, detail::IfbRowPr, Arm,
      false>;

 public:
  static constexpr const char* kName =
      Arm ? "ReceiverDifferencePseudorangeIfbFactorArm"
          : "ReceiverDifferencePseudorangeIfbFactor";

  ReceiverDifferencePseudorangeIfbFactorT() = default;
  ReceiverDifferencePseudorangeIfbFactorT(
      gtsam::Key stateKey, gtsam::Key clockKey, gtsam::Key biasKey,
      const typename Base::Robust& robust = nullptr,
      const gtsam::gnss::ArmStorage<Arm>& arm = {},
      double clockScale = gtsam::gnss::C_LIGHT)
      : Base(stateKey, clockKey, biasKey, robust, arm, clockScale) {}

  void add(const detail::IfbRowPr& row) { this->appendRow(row); }
};

/// Batched receiver-difference carrier-phase factor with shared IFB bias.
template <bool Arm = false>
class ReceiverDifferenceCarrierPhaseIfbFactorT
    : public detail::ReceiverDifferenceIfbBatch<
          ReceiverDifferenceCarrierPhaseIfbFactorT<Arm>, detail::IfbRowCp, Arm,
          true> {
  using Base = detail::ReceiverDifferenceIfbBatch<
      ReceiverDifferenceCarrierPhaseIfbFactorT<Arm>, detail::IfbRowCp, Arm,
      true>;

 public:
  static constexpr const char* kName =
      Arm ? "ReceiverDifferenceCarrierPhaseIfbFactorArm"
          : "ReceiverDifferenceCarrierPhaseIfbFactor";

  ReceiverDifferenceCarrierPhaseIfbFactorT() = default;
  ReceiverDifferenceCarrierPhaseIfbFactorT(
      gtsam::Key stateKey, gtsam::Key clockKey, gtsam::Key biasKey,
      const typename Base::Robust& robust = nullptr,
      const gtsam::gnss::ArmStorage<Arm>& arm = {},
      double clockScale = gtsam::gnss::C_LIGHT)
      : Base(stateKey, clockKey, biasKey, robust, arm, clockScale) {}

  void add(gtsam::Key ambKey, const detail::IfbRowCp& row) {
    this->appendRow(row, ambKey);
  }
};

using ReceiverDifferencePseudorangeIfbFactor =
    ReceiverDifferencePseudorangeIfbFactorT<false>;
using ReceiverDifferencePseudorangeIfbFactorArm =
    ReceiverDifferencePseudorangeIfbFactorT<true>;
using ReceiverDifferenceCarrierPhaseIfbFactor =
    ReceiverDifferenceCarrierPhaseIfbFactorT<false>;
using ReceiverDifferenceCarrierPhaseIfbFactorArm =
    ReceiverDifferenceCarrierPhaseIfbFactorT<true>;

}  // namespace gnss_fgo
