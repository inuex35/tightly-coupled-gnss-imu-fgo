#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "gnss_fgo/cpp/dd_ifb_factors.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_extra_factors, m) {
  py::module_::import("gtsam");

  const gtsam::SharedNoiseModel defaultNoise =
      gtsam::noiseModel::Unit::Create(1);

  py::class_<
      gnss_fgo::DoubleDifferenceCarrierPhaseIfbFactor,
      gtsam::NoiseModelFactor,
      std::shared_ptr<gnss_fgo::DoubleDifferenceCarrierPhaseIfbFactor>>(
      m, "DoubleDifferenceCarrierPhaseIfbFactor")
      .def(py::init<gtsam::Key, gtsam::Key, gtsam::Key, gtsam::Key, double,
                    double, double, double, const gtsam::Point3&,
                    const gtsam::Point3&, const gtsam::Point3&,
                    const gtsam::Point3&, const gtsam::Point3&, double, double,
                    double, const gtsam::SharedNoiseModel&>(),
           py::arg("positionKey"), py::arg("ambRefKey"),
           py::arg("ambTargetKey"), py::arg("ifbKey"),
           py::arg("cpRovRefMeters"), py::arg("cpBaseRefMeters"),
           py::arg("cpRovTargetMeters"), py::arg("cpBaseTargetMeters"),
           py::arg("satRefRov"), py::arg("satTargetRov"),
           py::arg("satRefBase"), py::arg("satTargetBase"), py::arg("basePos"),
           py::arg("lamRef"), py::arg("lamTarget"), py::arg("deltaChannel"),
           py::arg("model") = defaultNoise)
      .def("lamRef", &gnss_fgo::DoubleDifferenceCarrierPhaseIfbFactor::lamRef)
      .def("lamTarget",
           &gnss_fgo::DoubleDifferenceCarrierPhaseIfbFactor::lamTarget)
      .def("deltaChannel",
           &gnss_fgo::DoubleDifferenceCarrierPhaseIfbFactor::deltaChannel)
      .def("equals", &gnss_fgo::DoubleDifferenceCarrierPhaseIfbFactor::equals,
           py::arg("expected"), py::arg("tol") = 1e-9)
      .def(
          "evaluateError",
          [](const gnss_fgo::DoubleDifferenceCarrierPhaseIfbFactor& self,
             const gtsam::Point3& pos, double ambRef, double ambTarget,
             double ifb) {
            return self.evaluateError(pos, ambRef, ambTarget, ifb, nullptr,
                                      nullptr, nullptr, nullptr);
          },
          py::arg("pos"), py::arg("ambRef"), py::arg("ambTarget"),
          py::arg("ifb"));

  py::class_<
      gnss_fgo::DoubleDifferenceCarrierPhaseIfbFactorArm,
      gtsam::NoiseModelFactor,
      std::shared_ptr<gnss_fgo::DoubleDifferenceCarrierPhaseIfbFactorArm>>(
      m, "DoubleDifferenceCarrierPhaseIfbFactorArm")
      .def(py::init<gtsam::Key, gtsam::Key, gtsam::Key, gtsam::Key, double,
                    double, double, double, const gtsam::Point3&,
                    const gtsam::Point3&, const gtsam::Point3&,
                    const gtsam::Point3&, const gtsam::Point3&, double, double,
                    double, const gtsam::Point3&,
                    const gtsam::SharedNoiseModel&>(),
           py::arg("poseKey"), py::arg("ambRefKey"), py::arg("ambTargetKey"),
           py::arg("ifbKey"), py::arg("cpRovRefMeters"),
           py::arg("cpBaseRefMeters"), py::arg("cpRovTargetMeters"),
           py::arg("cpBaseTargetMeters"), py::arg("satRefRov"),
           py::arg("satTargetRov"), py::arg("satRefBase"),
           py::arg("satTargetBase"), py::arg("basePos"), py::arg("lamRef"),
           py::arg("lamTarget"), py::arg("deltaChannel"), py::arg("leverArm"),
           py::arg("model") = defaultNoise)
      .def(py::init<gtsam::Key, gtsam::Key, gtsam::Key, gtsam::Key, double,
                    double, double, double, const gtsam::Point3&,
                    const gtsam::Point3&, const gtsam::Point3&,
                    const gtsam::Point3&, const gtsam::Point3&, double, double,
                    double, const gtsam::Point3&, const gtsam::Pose3&,
                    const gtsam::SharedNoiseModel&>(),
           py::arg("poseKey"), py::arg("ambRefKey"), py::arg("ambTargetKey"),
           py::arg("ifbKey"), py::arg("cpRovRefMeters"),
           py::arg("cpBaseRefMeters"), py::arg("cpRovTargetMeters"),
           py::arg("cpBaseTargetMeters"), py::arg("satRefRov"),
           py::arg("satTargetRov"), py::arg("satRefBase"),
           py::arg("satTargetBase"), py::arg("basePos"), py::arg("lamRef"),
           py::arg("lamTarget"), py::arg("deltaChannel"), py::arg("leverArm"),
           py::arg("ecef_T_nav"), py::arg("model") = defaultNoise)
      .def("lamRef",
           &gnss_fgo::DoubleDifferenceCarrierPhaseIfbFactorArm::lamRef)
      .def("lamTarget",
           &gnss_fgo::DoubleDifferenceCarrierPhaseIfbFactorArm::lamTarget)
      .def("deltaChannel",
           &gnss_fgo::DoubleDifferenceCarrierPhaseIfbFactorArm::deltaChannel)
      .def("equals",
           &gnss_fgo::DoubleDifferenceCarrierPhaseIfbFactorArm::equals,
           py::arg("expected"), py::arg("tol") = 1e-9)
      .def(
          "evaluateError",
          [](const gnss_fgo::DoubleDifferenceCarrierPhaseIfbFactorArm& self,
             const gtsam::Pose3& pose, double ambRef, double ambTarget,
             double ifb) {
            return self.evaluateError(pose, ambRef, ambTarget, ifb, nullptr,
                                      nullptr, nullptr, nullptr);
          },
          py::arg("pose"), py::arg("ambRef"), py::arg("ambTarget"),
          py::arg("ifb"));

  py::class_<gnss_fgo::DoubleDifferencePseudorangeIfbFactor,
             gtsam::NoiseModelFactor,
             std::shared_ptr<gnss_fgo::DoubleDifferencePseudorangeIfbFactor>>(
      m, "DoubleDifferencePseudorangeIfbFactor")
      .def(py::init<gtsam::Key, gtsam::Key, double, double, double, double,
                    const gtsam::Point3&, const gtsam::Point3&,
                    const gtsam::Point3&, const gtsam::Point3&,
                    const gtsam::Point3&, double,
                    const gtsam::SharedNoiseModel&>(),
           py::arg("positionKey"), py::arg("ifbKey"),
           py::arg("prRovRefMeters"), py::arg("prBaseRefMeters"),
           py::arg("prRovTargetMeters"), py::arg("prBaseTargetMeters"),
           py::arg("satRefRov"), py::arg("satTargetRov"),
           py::arg("satRefBase"), py::arg("satTargetBase"),
           py::arg("basePos"), py::arg("deltaChannel"),
           py::arg("model") = defaultNoise)
      .def("deltaChannel",
           &gnss_fgo::DoubleDifferencePseudorangeIfbFactor::deltaChannel)
      .def("equals", &gnss_fgo::DoubleDifferencePseudorangeIfbFactor::equals,
           py::arg("expected"), py::arg("tol") = 1e-9)
      .def(
          "evaluateError",
          [](const gnss_fgo::DoubleDifferencePseudorangeIfbFactor& self,
             const gtsam::Point3& pos, double ifb) {
            return self.evaluateError(pos, ifb, nullptr, nullptr);
          },
          py::arg("pos"), py::arg("ifb"));

  py::class_<
      gnss_fgo::DoubleDifferencePseudorangeIfbFactorArm,
      gtsam::NoiseModelFactor,
      std::shared_ptr<gnss_fgo::DoubleDifferencePseudorangeIfbFactorArm>>(
      m, "DoubleDifferencePseudorangeIfbFactorArm")
      .def(py::init<gtsam::Key, gtsam::Key, double, double, double, double,
                    const gtsam::Point3&, const gtsam::Point3&,
                    const gtsam::Point3&, const gtsam::Point3&,
                    const gtsam::Point3&, double, const gtsam::Point3&,
                    const gtsam::SharedNoiseModel&>(),
           py::arg("poseKey"), py::arg("ifbKey"),
           py::arg("prRovRefMeters"), py::arg("prBaseRefMeters"),
           py::arg("prRovTargetMeters"), py::arg("prBaseTargetMeters"),
           py::arg("satRefRov"), py::arg("satTargetRov"),
           py::arg("satRefBase"), py::arg("satTargetBase"),
           py::arg("basePos"), py::arg("deltaChannel"), py::arg("leverArm"),
           py::arg("model") = defaultNoise)
      .def(py::init<gtsam::Key, gtsam::Key, double, double, double, double,
                    const gtsam::Point3&, const gtsam::Point3&,
                    const gtsam::Point3&, const gtsam::Point3&,
                    const gtsam::Point3&, double, const gtsam::Point3&,
                    const gtsam::Pose3&, const gtsam::SharedNoiseModel&>(),
           py::arg("poseKey"), py::arg("ifbKey"),
           py::arg("prRovRefMeters"), py::arg("prBaseRefMeters"),
           py::arg("prRovTargetMeters"), py::arg("prBaseTargetMeters"),
           py::arg("satRefRov"), py::arg("satTargetRov"),
           py::arg("satRefBase"), py::arg("satTargetBase"),
           py::arg("basePos"), py::arg("deltaChannel"), py::arg("leverArm"),
           py::arg("ecef_T_nav"), py::arg("model") = defaultNoise)
      .def("deltaChannel",
           &gnss_fgo::DoubleDifferencePseudorangeIfbFactorArm::deltaChannel)
      .def("equals",
           &gnss_fgo::DoubleDifferencePseudorangeIfbFactorArm::equals,
           py::arg("expected"), py::arg("tol") = 1e-9)
      .def(
          "evaluateError",
          [](const gnss_fgo::DoubleDifferencePseudorangeIfbFactorArm& self,
             const gtsam::Pose3& pose, double ifb) {
            return self.evaluateError(pose, ifb, nullptr, nullptr);
          },
          py::arg("pose"), py::arg("ifb"));
}
