#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "cssrlib/core/mlambda.hpp"
#include "cssrlib/domain/enums.hpp"
#include "cssrlib/domain/sat.hpp"
#include "cssrlib/domain/signal.hpp"
#include "cssrlib/domain/structs.hpp"
#include "cssrlib/domain/timescale.hpp"
#include "cssrlib/engine/rtk.hpp"
#include "cssrlib/fileio/reader.hpp"
#include "cssrlib/fileio/sync.hpp"
#include "cssrlib/models/ephemeris.hpp"

#include <Eigen/Dense>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
using namespace cssrlib::core;
using namespace cssrlib::domain;
using namespace cssrlib::engine;
using namespace cssrlib::fileio;
using namespace cssrlib::models;

namespace {

SigTab parse_sig_tab(const py::dict& sig_dict) {
    SigTab tab;
    for (auto item : sig_dict) {
        const uGNSS sys = static_cast<uGNSS>(item.first.cast<int>());
        py::dict by_typ = item.second.cast<py::dict>();
        for (auto t_item : by_typ) {
            const uTYP typ = static_cast<uTYP>(t_item.first.cast<int>());
            py::list sigs = t_item.second.cast<py::list>();
            std::vector<rSigRnx> vec;
            vec.reserve(sigs.size());
            for (auto s_obj : sigs) {
                const uGNSS s_sys = static_cast<uGNSS>(s_obj.attr("sys").cast<int>());
                const uTYP s_typ = static_cast<uTYP>(s_obj.attr("typ").cast<int>());
                const uSIG s_sig = static_cast<uSIG>(s_obj.attr("sig").cast<int>());
                vec.emplace_back(s_sys, s_typ, s_sig);
            }
            tab[sys][typ] = std::move(vec);
        }
    }
    return tab;
}

Obs py_obs_to_cpp(const py::object& py_obs, const SigTab& sig_tab) {
    Obs obs;
    const py::object t_obj = py_obs.attr("t");
    obs.t.time = t_obj.attr("time").cast<std::int64_t>();
    obs.t.sec = t_obj.attr("sec").cast<double>();
    obs.sat = py_obs.attr("sat").cast<std::vector<int>>();
    obs.P = py_obs.attr("P").cast<Eigen::MatrixXd>();
    obs.L = py_obs.attr("L").cast<Eigen::MatrixXd>();
    if (py::hasattr(py_obs, "D")) {
        auto D_arr = py_obs.attr("D").cast<Eigen::MatrixXd>();
        obs.D = std::move(D_arr);
    }
    if (py::hasattr(py_obs, "S")) {
        auto S_arr = py_obs.attr("S").cast<Eigen::MatrixXd>();
        obs.S = std::move(S_arr);
    }
    if (py::hasattr(py_obs, "lli")) {
        auto lli_arr = py_obs.attr("lli").cast<Eigen::MatrixXi>();
        obs.lli = std::move(lli_arr);
    }
    obs.sig = sig_tab;
    return obs;
}

gtime_t py_time_to_cpp(const py::object& t_obj) {
    if (t_obj.is_none()) return gtime_t();
    if (py::isinstance<py::int_>(t_obj) || py::isinstance<py::float_>(t_obj)) {
        return gtime_t();
    }
    return gtime_t{t_obj.attr("time").cast<std::int64_t>(),
                   t_obj.attr("sec").cast<double>()};
}

class CppRtkFrontend {
public:
    Nav nav;
    std::unique_ptr<rtkpos> rtk;
    SigTab cached_sig_rov;
    SigTab cached_sig_base;
    bool has_sig_rov = false;
    bool has_sig_base = false;

    CppRtkFrontend(int nf, const Eigen::Vector3d& pos0,
                   const Eigen::Vector3d& rb)
        : nav(nf) {
        nav.cfg.rb = rb;
        rtk = std::make_unique<rtkpos>(nav, pos0);
    }

    void sync_config(double elmin, double cnr_min, double cnr_min_gpy,
                     double thresslip, double maxtdiff, bool sat_band_plan,
                     const Eigen::Vector3d& rb,
                     const std::vector<int>& excl_sat) {
        nav.cfg.elmin = elmin;
        nav.cfg.cnr_min = cnr_min;
        nav.cfg.cnr_min_gpy = cnr_min_gpy;
        nav.cfg.thresslip = thresslip;
        nav.cfg.maxtdiff = maxtdiff;
        nav.cfg.sat_band_plan = sat_band_plan;
        nav.cfg.rb = rb;
        nav.cfg.excl_sat = excl_sat;
    }

    void load_nav_from_py(const py::object& py_nav) {
        nav.data.eph.clear();
        nav.data.geph.clear();
        nav.data.glo_ch.clear();

        py::list ephs = py_nav.attr("eph").cast<py::list>();
        nav.data.eph.reserve(ephs.size());
        for (auto obj : ephs) {
            Eph e(obj.attr("sat").cast<int>());
            e.iode = obj.attr("iode").cast<int>();
            e.iodc = obj.attr("iodc").cast<int>();
            e.af0 = obj.attr("af0").cast<double>();
            e.af1 = obj.attr("af1").cast<double>();
            e.af2 = obj.attr("af2").cast<double>();
            e.week = obj.attr("week").cast<int>();
            e.toc = py_time_to_cpp(obj.attr("toc"));
            e.toe = py_time_to_cpp(obj.attr("toe"));
            e.tot = py_time_to_cpp(obj.attr("tot"));
            e.crs = obj.attr("crs").cast<double>();
            e.crc = obj.attr("crc").cast<double>();
            e.cuc = obj.attr("cuc").cast<double>();
            e.cus = obj.attr("cus").cast<double>();
            e.cis = obj.attr("cis").cast<double>();
            e.cic = obj.attr("cic").cast<double>();
            e.e = obj.attr("e").cast<double>();
            e.i0 = obj.attr("i0").cast<double>();
            e.A = obj.attr("A").cast<double>();
            e.Adot = obj.attr("Adot").cast<double>();
            e.deln = obj.attr("deln").cast<double>();
            e.delnd = obj.attr("delnd").cast<double>();
            e.M0 = obj.attr("M0").cast<double>();
            e.OMG0 = obj.attr("OMG0").cast<double>();
            e.OMGd = obj.attr("OMGd").cast<double>();
            e.omg = obj.attr("omg").cast<double>();
            e.idot = obj.attr("idot").cast<double>();
            e.tgd = obj.attr("tgd").cast<double>();
            e.sva = obj.attr("sva").cast<int>();
            e.svh = obj.attr("svh").cast<int>();
            e.toes = obj.attr("toes").cast<double>();
            e.mode = obj.attr("mode").cast<int>();
            nav.data.eph.push_back(std::move(e));
        }

        py::list gephs = py_nav.attr("geph").cast<py::list>();
        nav.data.geph.reserve(gephs.size());
        for (auto obj : gephs) {
            Geph g(obj.attr("sat").cast<int>());
            g.iode = obj.attr("iode").cast<int>();
            g.frq = obj.attr("frq").cast<int>();
            g.svh = obj.attr("svh").cast<int>();
            g.sva = obj.attr("sva").cast<int>();
            g.taun = obj.attr("taun").cast<double>();
            g.gamn = obj.attr("gamn").cast<double>();
            g.dtaun = obj.attr("dtaun").cast<double>();
            g.mode = obj.attr("mode").cast<int>();
            g.toe = py_time_to_cpp(obj.attr("toe"));
            g.tof = py_time_to_cpp(obj.attr("tof"));
            g.pos = obj.attr("pos").cast<Eigen::Vector3d>();
            g.vel = obj.attr("vel").cast<Eigen::Vector3d>();
            g.acc = obj.attr("acc").cast<Eigen::Vector3d>();
            nav.data.geph.push_back(std::move(g));
        }

        py::dict gch = py_nav.attr("glo_ch").cast<py::dict>();
        for (auto item : gch) {
            nav.data.glo_ch[item.first.cast<int>()] = item.second.cast<int>();
        }
    }

    py::object prepare_dd(const py::object& py_obs, const py::object& py_obsb,
                          const Eigen::Vector3d& pos_pred) {
        if (!has_sig_rov) {
            cached_sig_rov = parse_sig_tab(py_obs.attr("sig").cast<py::dict>());
            has_sig_rov = true;
        }
        if (!has_sig_base) {
            cached_sig_base = parse_sig_tab(py_obsb.attr("sig").cast<py::dict>());
            has_sig_base = true;
        }

        Obs obs = py_obs_to_cpp(py_obs, cached_sig_rov);
        Obs obsb = py_obs_to_cpp(py_obsb, cached_sig_base);
        nav.flt.x.head<3>() = pos_pred;

        auto dd = rtk->prepare_double_difference_measurements(obs, obsb, &pos_pred);
        if (!dd.has_value()) return py::none();

        py::dict out;
        out["rs"] = dd->rs;
        out["vs"] = dd->vs;
        out["dts"] = dd->dts;
        out["svh"] = dd->svh;
        out["rsb"] = dd->rsb;
        out["vsb"] = dd->vsb;
        out["dtsb"] = dd->dtsb;
        out["svhb"] = dd->svhb;
        out["iu"] = dd->iu;
        out["ir"] = dd->ir;
        out["sat"] = dd->sat;
        out["el"] = dd->el;
        out["obs_sd_L"] = dd->obs_sd.L;
        out["obs_sd_P"] = dd->obs_sd.P;
        out["obs_sd_S"] = dd->obs_sd.S;
        out["obs_sd_D"] = dd->obs_sd.D;
        out["obs_sd_lli"] = dd->obs_sd.lli;
        out["slip"] = nav.rcv.slip;
        out["glo_ch"] = nav.data.glo_ch;
        return out;
    }

    py::tuple satposs_py(const py::object& py_obs) {
        if (!has_sig_rov) {
            cached_sig_rov = parse_sig_tab(py_obs.attr("sig").cast<py::dict>());
            has_sig_rov = true;
        }
        Obs obs = py_obs_to_cpp(py_obs, cached_sig_rov);
        auto sp = satposs(obs, nav);
        return py::make_tuple(sp.rs, sp.vs, sp.dts, sp.svh, sp.nsat);
    }
};

class CppRnxDec {
public:
    rnxdec dec;

    int decode_obsh(const std::string& path) { return dec.decode_obsh(path); }

    Eigen::Vector3d pos() const { return dec.pos; }
    std::unordered_map<int, int> glo_ch() const { return dec.glo_ch; }

    void set_signals_from_codes(const std::vector<std::string>& codes) {
        std::vector<rSigRnx> sigs;
        sigs.reserve(codes.size());
        for (const auto& c : codes) sigs.emplace_back(c);
        dec.setSignals(sigs);
    }

    py::object decode_obs() {
        Obs obs = dec.decode_obs();
        if (obs_is_eof(obs)) return py::none();
        py::dict d;
        d["time"] = obs.t.time;
        d["sec"] = obs.t.sec;
        d["sat"] = obs.sat;
        d["P"] = obs.P;
        d["L"] = obs.L;
        d["D"] = obs.D;
        d["S"] = obs.S;
        d["lli"] = obs.lli;
        return d;
    }
};

}  // namespace

PYBIND11_MODULE(_cpp_frontend, m) {
    m.doc() = "C++20 accelerated GNSS frontend and MLAMBDA for gnss_fgo";

    py::register_exception<LambdaError>(m, "LambdaError", PyExc_RuntimeError);

    m.def(
        "ldldecom",
        [](const Eigen::MatrixXd& Q) {
            auto [L, d] = ldldecom(Q);
            return py::make_tuple(L, d);
        },
        py::arg("Q"));

    m.def(
        "reduction",
        [](const Eigen::MatrixXd& L, const Eigen::VectorXd& d) {
            auto [Lr, dr, Z] = reduction(L, d);
            return py::make_tuple(Lr, dr, Z);
        },
        py::arg("L"), py::arg("d"));

    m.def("sr_boost", &sr_boost, py::arg("d"));

    m.def(
        "estimILS",
        [](const Eigen::MatrixXd& L, const Eigen::VectorXd& d,
           const Eigen::VectorXd& ahat, int ncands) {
            auto [af, sq] = estimILS(L, d, ahat, ncands);
            return py::make_tuple(af, sq);
        },
        py::arg("L"), py::arg("d"), py::arg("ahat"), py::arg("ncands") = 2);

    m.def(
        "mlambda",
        [](const Eigen::VectorXd& ahat, const Eigen::MatrixXd& Qahat,
           int ncands, int parmode, double P0) {
            auto res = mlambda(ahat, Qahat, ncands, parmode, P0);
            return py::make_tuple(res.afix, res.sqnorm, res.nfix, res.Ps);
        },
        py::arg("ahat"), py::arg("Qahat"), py::arg("ncands") = 2,
        py::arg("parmode") = 1, py::arg("P0") = 0.995);

    py::class_<CppRtkFrontend>(m, "CppRtkFrontend")
        .def(py::init<int, const Eigen::Vector3d&, const Eigen::Vector3d&>(),
             py::arg("nf"), py::arg("pos0"), py::arg("rb"))
        .def("sync_config", &CppRtkFrontend::sync_config)
        .def("load_nav_from_py", &CppRtkFrontend::load_nav_from_py)
        .def("prepare_dd", &CppRtkFrontend::prepare_dd)
        .def("satposs", &CppRtkFrontend::satposs_py);

    py::class_<CppRnxDec>(m, "CppRnxDec")
        .def(py::init<>())
        .def("decode_obsh", &CppRnxDec::decode_obsh)
        .def("pos", &CppRnxDec::pos)
        .def("glo_ch", &CppRnxDec::glo_ch)
        .def("set_signals_from_codes", &CppRnxDec::set_signals_from_codes)
        .def("decode_obs", &CppRnxDec::decode_obs);
}
