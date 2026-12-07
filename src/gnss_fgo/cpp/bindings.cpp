#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "gnss_fgo/cpp/ddcp_factor.hpp"
#include "gnss_fgo/cpp/ddpr_factor.hpp"
#include "gnss_fgo/cpp/sd_doppler_factor.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_extra_factors, m) {
  py::module_::import("gtsam");

  const gtsam::SharedNoiseModel defaultNoise =
      gtsam::noiseModel::Unit::Create(1);

  py::class_<gnss_fgo::SingleDifferenceDopplerFactor, gtsam::NoiseModelFactor,
             std::shared_ptr<gnss_fgo::SingleDifferenceDopplerFactor>>(
      m, "SingleDifferenceDopplerFactor")
      .def(py::init<gtsam::Key, double, double, double, double,
                    const gtsam::Point3&, const gtsam::Point3&,
                    const gtsam::Point3&, const gtsam::Point3&,
                    const gtsam::Point3&, const gtsam::SharedNoiseModel&,
                    double, double>(),
           py::arg("velocityKey"), py::arg("measuredDopplerTarget"),
           py::arg("measuredDopplerRef"), py::arg("wavelengthTarget"),
           py::arg("wavelengthRef"), py::arg("satellitePosTarget"),
           py::arg("satelliteVelTarget"), py::arg("satellitePosRef"),
           py::arg("satelliteVelRef"), py::arg("receiverPosition"),
           py::arg("model") = defaultNoise,
           py::arg("satelliteClkDriftTarget") = 0.0,
           py::arg("satelliteClkDriftRef") = 0.0)
      .def("offset", &gnss_fgo::SingleDifferenceDopplerFactor::offset)
      .def("velocityCoefficient",
           &gnss_fgo::SingleDifferenceDopplerFactor::velocityCoefficient)
      .def("equals", &gnss_fgo::SingleDifferenceDopplerFactor::equals,
           py::arg("expected"), py::arg("tol") = 1e-9)
      .def(
          "evaluateError",
          [](const gnss_fgo::SingleDifferenceDopplerFactor& self,
             const gtsam::Vector3& velocity) {
            return self.evaluateError(velocity, nullptr);
          },
          py::arg("velocity"));

  py::class_<gnss_fgo::SingleDifferenceDopplerFactorArm,
             gtsam::NoiseModelFactor,
             std::shared_ptr<gnss_fgo::SingleDifferenceDopplerFactorArm>>(
      m, "SingleDifferenceDopplerFactorArm")
      .def(py::init<gtsam::Key, gtsam::Key, double, double, double, double,
                    const gtsam::Point3&, const gtsam::Point3&,
                    const gtsam::Point3&, const gtsam::Point3&,
                    const gtsam::Point3&, const gtsam::Point3&,
                    const gtsam::Point3&, const gtsam::SharedNoiseModel&,
                    double, double>(),
           py::arg("poseKey"), py::arg("velocityKey"),
           py::arg("measuredDopplerTarget"), py::arg("measuredDopplerRef"),
           py::arg("wavelengthTarget"), py::arg("wavelengthRef"),
           py::arg("satellitePosTarget"), py::arg("satelliteVelTarget"),
           py::arg("satellitePosRef"), py::arg("satelliteVelRef"),
           py::arg("receiverPosition"), py::arg("leverArm"),
           py::arg("angularVelocity"), py::arg("model") = defaultNoise,
           py::arg("satelliteClkDriftTarget") = 0.0,
           py::arg("satelliteClkDriftRef") = 0.0)
      .def(py::init<gtsam::Key, gtsam::Key, double, double, double, double,
                    const gtsam::Point3&, const gtsam::Point3&,
                    const gtsam::Point3&, const gtsam::Point3&,
                    const gtsam::Point3&, const gtsam::Point3&,
                    const gtsam::Pose3&, const gtsam::Point3&,
                    const gtsam::SharedNoiseModel&, double, double>(),
           py::arg("poseKey"), py::arg("velocityKey"),
           py::arg("measuredDopplerTarget"), py::arg("measuredDopplerRef"),
           py::arg("wavelengthTarget"), py::arg("wavelengthRef"),
           py::arg("satellitePosTarget"), py::arg("satelliteVelTarget"),
           py::arg("satellitePosRef"), py::arg("satelliteVelRef"),
           py::arg("receiverPosition"), py::arg("leverArm"),
           py::arg("ecef_T_nav"), py::arg("angularVelocity"),
           py::arg("model") = defaultNoise,
           py::arg("satelliteClkDriftTarget") = 0.0,
           py::arg("satelliteClkDriftRef") = 0.0)
      .def("offset", &gnss_fgo::SingleDifferenceDopplerFactorArm::offset)
      .def("velocityCoefficient",
           &gnss_fgo::SingleDifferenceDopplerFactorArm::velocityCoefficient)
      .def("leverArm", &gnss_fgo::SingleDifferenceDopplerFactorArm::leverArm)
      .def("ecefTnav", &gnss_fgo::SingleDifferenceDopplerFactorArm::ecefTnav)
      .def("equals", &gnss_fgo::SingleDifferenceDopplerFactorArm::equals,
           py::arg("expected"), py::arg("tol") = 1e-9)
      .def(
          "evaluateError",
          [](const gnss_fgo::SingleDifferenceDopplerFactorArm& self,
             const gtsam::Pose3& pose, const gtsam::Vector3& velocity) {
            return self.evaluateError(pose, velocity, nullptr, nullptr);
          },
          py::arg("pose"), py::arg("velocity"));

  py::class_<gnss_fgo::DoubleDifferenceCarrierPhaseFactor,
             gtsam::NoiseModelFactor,
             std::shared_ptr<gnss_fgo::DoubleDifferenceCarrierPhaseFactor>>(
      m, "DoubleDifferenceCarrierPhaseFactor")
      .def(py::init<gtsam::Key, gtsam::Key, gtsam::Key, double, double, double,
                    double, const gtsam::Point3&, const gtsam::Point3&,
                    const gtsam::Point3&, const gtsam::Point3&,
                    const gtsam::Point3&, double, double,
                    const gtsam::SharedNoiseModel&>(),
           py::arg("positionKey"), py::arg("ambRefKey"),
           py::arg("ambTargetKey"), py::arg("cpRovRefMeters"),
           py::arg("cpBaseRefMeters"), py::arg("cpRovTargetMeters"),
           py::arg("cpBaseTargetMeters"), py::arg("satRefRov"),
           py::arg("satTargetRov"), py::arg("satRefBase"),
           py::arg("satTargetBase"), py::arg("basePos"), py::arg("lamRef"),
           py::arg("lamTarget"), py::arg("model") = defaultNoise)
      .def("lamRef", &gnss_fgo::DoubleDifferenceCarrierPhaseFactor::lamRef)
      .def("lamTarget",
           &gnss_fgo::DoubleDifferenceCarrierPhaseFactor::lamTarget)
      .def("equals", &gnss_fgo::DoubleDifferenceCarrierPhaseFactor::equals,
           py::arg("expected"), py::arg("tol") = 1e-9)
      .def(
          "evaluateError",
          [](const gnss_fgo::DoubleDifferenceCarrierPhaseFactor& self,
             const gtsam::Point3& pos, double ambRef, double ambTarget) {
            return self.evaluateError(pos, ambRef, ambTarget, nullptr, nullptr,
                                      nullptr);
          },
          py::arg("pos"), py::arg("ambRef"), py::arg("ambTarget"));

  py::class_<gnss_fgo::DoubleDifferenceCarrierPhaseFactorArm,
             gtsam::NoiseModelFactor,
             std::shared_ptr<gnss_fgo::DoubleDifferenceCarrierPhaseFactorArm>>(
      m, "DoubleDifferenceCarrierPhaseFactorArm")
      .def(py::init<gtsam::Key, gtsam::Key, gtsam::Key, double, double, double,
                    double, const gtsam::Point3&, const gtsam::Point3&,
                    const gtsam::Point3&, const gtsam::Point3&,
                    const gtsam::Point3&, double, double, const gtsam::Point3&,
                    const gtsam::SharedNoiseModel&>(),
           py::arg("poseKey"), py::arg("ambRefKey"), py::arg("ambTargetKey"),
           py::arg("cpRovRefMeters"), py::arg("cpBaseRefMeters"),
           py::arg("cpRovTargetMeters"), py::arg("cpBaseTargetMeters"),
           py::arg("satRefRov"), py::arg("satTargetRov"),
           py::arg("satRefBase"), py::arg("satTargetBase"), py::arg("basePos"),
           py::arg("lamRef"), py::arg("lamTarget"), py::arg("leverArm"),
           py::arg("model") = defaultNoise)
      .def(py::init<gtsam::Key, gtsam::Key, gtsam::Key, double, double, double,
                    double, const gtsam::Point3&, const gtsam::Point3&,
                    const gtsam::Point3&, const gtsam::Point3&,
                    const gtsam::Point3&, double, double, const gtsam::Point3&,
                    const gtsam::Pose3&, const gtsam::SharedNoiseModel&>(),
           py::arg("poseKey"), py::arg("ambRefKey"), py::arg("ambTargetKey"),
           py::arg("cpRovRefMeters"), py::arg("cpBaseRefMeters"),
           py::arg("cpRovTargetMeters"), py::arg("cpBaseTargetMeters"),
           py::arg("satRefRov"), py::arg("satTargetRov"),
           py::arg("satRefBase"), py::arg("satTargetBase"), py::arg("basePos"),
           py::arg("lamRef"), py::arg("lamTarget"), py::arg("leverArm"),
           py::arg("ecef_T_nav"), py::arg("model") = defaultNoise)
      .def("lamRef", &gnss_fgo::DoubleDifferenceCarrierPhaseFactorArm::lamRef)
      .def("lamTarget",
           &gnss_fgo::DoubleDifferenceCarrierPhaseFactorArm::lamTarget)
      .def("equals", &gnss_fgo::DoubleDifferenceCarrierPhaseFactorArm::equals,
           py::arg("expected"), py::arg("tol") = 1e-9)
      .def(
          "evaluateError",
          [](const gnss_fgo::DoubleDifferenceCarrierPhaseFactorArm& self,
             const gtsam::Pose3& pose, double ambRef, double ambTarget) {
            return self.evaluateError(pose, ambRef, ambTarget, nullptr, nullptr,
                                      nullptr);
          },
          py::arg("pose"), py::arg("ambRef"), py::arg("ambTarget"));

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
