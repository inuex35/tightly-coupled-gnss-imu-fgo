#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "gnss_fgo/cpp/dd_ifb_factors.hpp"

namespace py = pybind11;

namespace {

using gtsam::Key;
using gtsam::Point3;
using gtsam::Pose3;
using gtsam::SharedNoiseModel;
using Arm = gtsam::gnss::ArmStorage<true>;
using gtsam::gnss::LeverArm;

template <bool HasArm>
void bindDdcp(py::module_& m, const char* name,
              const SharedNoiseModel& defaultNoise) {
  using F = gnss_fgo::DoubleDifferenceCarrierPhaseIfbFactorT<HasArm>;
  using S = gtsam::gnss::PositionState<HasArm>;
  const char* stateKey = HasArm ? "poseKey" : "positionKey";
  const char* stateArg = HasArm ? "pose" : "pos";

  auto cls =
      py::class_<F, gtsam::NoiseModelFactor, std::shared_ptr<F>>(m, name)
          .def("lamRef", &F::lamRef)
          .def("lamTarget", &F::lamTarget)
          .def("deltaChannel", &F::deltaChannel)
          .def("equals", &F::equals, py::arg("expected"), py::arg("tol") = 1e-9)
          .def(
              "evaluateError",
              [](const F& self, const S& s, double ambRef, double ambTarget,
                 double ifb) {
                return self.evaluateError(s, ambRef, ambTarget, ifb, nullptr,
                                          nullptr, nullptr, nullptr);
              },
              py::arg(stateArg), py::arg("ambRef"), py::arg("ambTarget"),
              py::arg("ifb"));

  if constexpr (HasArm) {
    cls.def(py::init([](Key k0, Key k1, Key k2, Key k3, double c0, double c1,
                        double c2, double c3, const Point3& s0,
                        const Point3& s1, const Point3& s2, const Point3& s3,
                        const Point3& base, double l0, double l1, double dc,
                        const Point3& arm, const SharedNoiseModel& model) {
              return std::make_shared<F>(k0, k1, k2, k3, c0, c1, c2, c3, s0, s1,
                                         s2, s3, base, l0, l1, dc, model,
                                         Arm{LeverArm(arm)});
            }),
            py::arg(stateKey), py::arg("ambRefKey"), py::arg("ambTargetKey"),
            py::arg("ifbKey"), py::arg("cpRovRefMeters"),
            py::arg("cpBaseRefMeters"), py::arg("cpRovTargetMeters"),
            py::arg("cpBaseTargetMeters"), py::arg("satRefRov"),
            py::arg("satTargetRov"), py::arg("satRefBase"),
            py::arg("satTargetBase"), py::arg("basePos"), py::arg("lamRef"),
            py::arg("lamTarget"), py::arg("deltaChannel"), py::arg("leverArm"),
            py::arg("model") = defaultNoise)
        .def(py::init([](Key k0, Key k1, Key k2, Key k3, double c0, double c1,
                         double c2, double c3, const Point3& s0,
                         const Point3& s1, const Point3& s2, const Point3& s3,
                         const Point3& base, double l0, double l1, double dc,
                         const Point3& arm, const Pose3& ecef_T_nav,
                         const SharedNoiseModel& model) {
               return std::make_shared<F>(k0, k1, k2, k3, c0, c1, c2, c3, s0,
                                          s1, s2, s3, base, l0, l1, dc, model,
                                          Arm{LeverArm(arm, ecef_T_nav)});
             }),
             py::arg(stateKey), py::arg("ambRefKey"), py::arg("ambTargetKey"),
             py::arg("ifbKey"), py::arg("cpRovRefMeters"),
             py::arg("cpBaseRefMeters"), py::arg("cpRovTargetMeters"),
             py::arg("cpBaseTargetMeters"), py::arg("satRefRov"),
             py::arg("satTargetRov"), py::arg("satRefBase"),
             py::arg("satTargetBase"), py::arg("basePos"), py::arg("lamRef"),
             py::arg("lamTarget"), py::arg("deltaChannel"), py::arg("leverArm"),
             py::arg("ecef_T_nav"), py::arg("model") = defaultNoise);
  } else {
    cls.def(py::init([](Key k0, Key k1, Key k2, Key k3, double c0, double c1,
                        double c2, double c3, const Point3& s0,
                        const Point3& s1, const Point3& s2, const Point3& s3,
                        const Point3& base, double l0, double l1, double dc,
                        const SharedNoiseModel& model) {
              return std::make_shared<F>(k0, k1, k2, k3, c0, c1, c2, c3, s0, s1,
                                         s2, s3, base, l0, l1, dc, model);
            }),
            py::arg(stateKey), py::arg("ambRefKey"), py::arg("ambTargetKey"),
            py::arg("ifbKey"), py::arg("cpRovRefMeters"),
            py::arg("cpBaseRefMeters"), py::arg("cpRovTargetMeters"),
            py::arg("cpBaseTargetMeters"), py::arg("satRefRov"),
            py::arg("satTargetRov"), py::arg("satRefBase"),
            py::arg("satTargetBase"), py::arg("basePos"), py::arg("lamRef"),
            py::arg("lamTarget"), py::arg("deltaChannel"),
            py::arg("model") = defaultNoise);
  }
}

template <bool HasArm>
void bindDdpr(py::module_& m, const char* name,
              const SharedNoiseModel& defaultNoise) {
  using F = gnss_fgo::DoubleDifferencePseudorangeIfbFactorT<HasArm>;
  using S = gtsam::gnss::PositionState<HasArm>;
  const char* stateKey = HasArm ? "poseKey" : "positionKey";
  const char* stateArg = HasArm ? "pose" : "pos";

  auto cls =
      py::class_<F, gtsam::NoiseModelFactor, std::shared_ptr<F>>(m, name)
          .def("deltaChannel", &F::deltaChannel)
          .def("equals", &F::equals, py::arg("expected"), py::arg("tol") = 1e-9)
          .def(
              "evaluateError",
              [](const F& self, const S& s, double ifb) {
                return self.evaluateError(s, ifb, nullptr, nullptr);
              },
              py::arg(stateArg), py::arg("ifb"));

  if constexpr (HasArm) {
    cls.def(py::init([](Key k0, Key k1, double p0, double p1, double p2,
                        double p3, const Point3& s0, const Point3& s1,
                        const Point3& s2, const Point3& s3, const Point3& base,
                        double dc, const Point3& arm,
                        const SharedNoiseModel& model) {
              return std::make_shared<F>(k0, k1, p0, p1, p2, p3, s0, s1, s2, s3,
                                         base, dc, model, Arm{LeverArm(arm)});
            }),
            py::arg(stateKey), py::arg("ifbKey"), py::arg("prRovRefMeters"),
            py::arg("prBaseRefMeters"), py::arg("prRovTargetMeters"),
            py::arg("prBaseTargetMeters"), py::arg("satRefRov"),
            py::arg("satTargetRov"), py::arg("satRefBase"),
            py::arg("satTargetBase"), py::arg("basePos"),
            py::arg("deltaChannel"), py::arg("leverArm"),
            py::arg("model") = defaultNoise)
        .def(py::init([](Key k0, Key k1, double p0, double p1, double p2,
                         double p3, const Point3& s0, const Point3& s1,
                         const Point3& s2, const Point3& s3, const Point3& base,
                         double dc, const Point3& arm, const Pose3& ecef_T_nav,
                         const SharedNoiseModel& model) {
               return std::make_shared<F>(k0, k1, p0, p1, p2, p3, s0, s1, s2,
                                          s3, base, dc, model,
                                          Arm{LeverArm(arm, ecef_T_nav)});
             }),
             py::arg(stateKey), py::arg("ifbKey"), py::arg("prRovRefMeters"),
             py::arg("prBaseRefMeters"), py::arg("prRovTargetMeters"),
             py::arg("prBaseTargetMeters"), py::arg("satRefRov"),
             py::arg("satTargetRov"), py::arg("satRefBase"),
             py::arg("satTargetBase"), py::arg("basePos"),
             py::arg("deltaChannel"), py::arg("leverArm"),
             py::arg("ecef_T_nav"), py::arg("model") = defaultNoise);
  } else {
    cls.def(py::init([](Key k0, Key k1, double p0, double p1, double p2,
                        double p3, const Point3& s0, const Point3& s1,
                        const Point3& s2, const Point3& s3, const Point3& base,
                        double dc, const SharedNoiseModel& model) {
              return std::make_shared<F>(k0, k1, p0, p1, p2, p3, s0, s1, s2, s3,
                                         base, dc, model);
            }),
            py::arg(stateKey), py::arg("ifbKey"), py::arg("prRovRefMeters"),
            py::arg("prBaseRefMeters"), py::arg("prRovTargetMeters"),
            py::arg("prBaseTargetMeters"), py::arg("satRefRov"),
            py::arg("satTargetRov"), py::arg("satRefBase"),
            py::arg("satTargetBase"), py::arg("basePos"),
            py::arg("deltaChannel"), py::arg("model") = defaultNoise);
  }
}

}  // namespace

PYBIND11_MODULE(_extra_factors, m) {
  py::module_::import("gtsam");
  const SharedNoiseModel defaultNoise = gtsam::noiseModel::Unit::Create(1);

  bindDdcp<false>(m, "DoubleDifferenceCarrierPhaseIfbFactor", defaultNoise);
  bindDdcp<true>(m, "DoubleDifferenceCarrierPhaseIfbFactorArm", defaultNoise);
  bindDdpr<false>(m, "DoubleDifferencePseudorangeIfbFactor", defaultNoise);
  bindDdpr<true>(m, "DoubleDifferencePseudorangeIfbFactorArm", defaultNoise);
}
