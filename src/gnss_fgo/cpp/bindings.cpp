#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "gnss_fgo/cpp/dd_ifb_factors.hpp"

namespace py = pybind11;

namespace {

using gtsam::Key;
using gtsam::Point3;
using gtsam::Pose3;
using gtsam::gnss::ArmStorage;
using gtsam::gnss::ClockElimination;
using gtsam::gnss::LeverArm;
using Robust = gtsam::noiseModel::mEstimator::Base::shared_ptr;

template <bool HasArm, typename Factor>
void bindCommon(py::class_<Factor, gtsam::NoiseModelFactor,
                           std::shared_ptr<Factor>>& cls) {
  cls.def("clockElimination", &Factor::clockElimination)
      .def("numRows", &Factor::numRows)
      .def("equals", &Factor::equals, py::arg("expected"), py::arg("tol") = 1e-9);
}

template <bool HasArm>
void bindDdprIfb(py::module_& m, const char* name) {
  using F = gnss_fgo::DoubleDifferencePseudorangeIfbFactorT<HasArm>;
  auto cls =
      py::class_<F, gtsam::NoiseModelFactor, std::shared_ptr<F>>(m, name);
  bindCommon<HasArm>(cls);
  cls.def("add", &F::add, py::arg("row"));
  if constexpr (HasArm) {
    cls.def(py::init([](Key poseKey, Key biasKey, const LeverArm& arm,
                        ClockElimination mode, const Robust& robust) {
              return std::make_shared<F>(poseKey, biasKey, mode, robust,
                                         ArmStorage<true>{arm});
            }),
            py::arg("poseKey"), py::arg("biasKey"), py::arg("arm"),
            py::arg("mode") = ClockElimination::DoubleDifference,
            py::arg("robust") = Robust());
  } else {
    cls.def(py::init([](Key posKey, Key biasKey, ClockElimination mode,
                        const Robust& robust) {
              return std::make_shared<F>(posKey, biasKey, mode, robust);
            }),
            py::arg("positionKey"), py::arg("biasKey"),
            py::arg("mode") = ClockElimination::DoubleDifference,
            py::arg("robust") = Robust());
  }
}

template <bool HasArm>
void bindDdcpIfb(py::module_& m, const char* name) {
  using F = gnss_fgo::DoubleDifferenceCarrierPhaseIfbFactorT<HasArm>;
  auto cls =
      py::class_<F, gtsam::NoiseModelFactor, std::shared_ptr<F>>(m, name);
  bindCommon<HasArm>(cls);
  cls.def("add", &F::add, py::arg("ambKey"), py::arg("row"));
  if constexpr (HasArm) {
    cls.def(py::init([](Key poseKey, Key biasKey, const LeverArm& arm,
                        ClockElimination mode, const Robust& robust) {
              return std::make_shared<F>(poseKey, biasKey, mode, robust,
                                         ArmStorage<true>{arm});
            }),
            py::arg("poseKey"), py::arg("biasKey"), py::arg("arm"),
            py::arg("mode") = ClockElimination::DoubleDifference,
            py::arg("robust") = Robust());
  } else {
    cls.def(py::init([](Key posKey, Key biasKey, ClockElimination mode,
                        const Robust& robust) {
              return std::make_shared<F>(posKey, biasKey, mode, robust);
            }),
            py::arg("positionKey"), py::arg("biasKey"),
            py::arg("mode") = ClockElimination::DoubleDifference,
            py::arg("robust") = Robust());
  }
}

}  // namespace

PYBIND11_MODULE(_extra_factors, m) {
  py::module_::import("gtsam");

  py::class_<gnss_fgo::detail::IfbRowPr>(m, "IfbRowPr")
      .def(py::init<const Point3&, const Point3&, const Point3&, double, double,
                    double>(),
           py::arg("basePos"), py::arg("satAtBase"), py::arg("satAtRover"),
           py::arg("measured"), py::arg("biasScale"), py::arg("sigma"));

  py::class_<gnss_fgo::detail::IfbRowCp>(m, "IfbRowCp")
      .def(py::init<double, const Point3&, const Point3&, const Point3&, double,
                    double, double>(),
           py::arg("wavelength"), py::arg("basePos"), py::arg("satAtBase"),
           py::arg("satAtRover"), py::arg("measured"), py::arg("biasScale"),
           py::arg("sigma"));

  bindDdprIfb<false>(m, "DoubleDifferencePseudorangeIfbFactor");
  bindDdprIfb<true>(m, "DoubleDifferencePseudorangeIfbFactorArm");
  bindDdcpIfb<false>(m, "DoubleDifferenceCarrierPhaseIfbFactor");
  bindDdcpIfb<true>(m, "DoubleDifferenceCarrierPhaseIfbFactorArm");
}
