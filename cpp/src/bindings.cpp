// Python bindings: pipe_routing._core
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "pipe_routing/router.hpp"
#ifdef PR_WITH_CUDA
#include "pipe_routing/field_cuda.hpp"
#endif

namespace py = pybind11;
using namespace pr;

namespace {

using Grid = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;
using FGrid = py::array_t<float, py::array::c_style | py::array::forcecast>;
using Tup = std::tuple<int, int, int>;

Dims dims_of(const Grid& a) {
    if (a.ndim() != 3) throw std::invalid_argument("expected a 3D array indexed [x, y, z]");
    return {int(a.shape(0)), int(a.shape(1)), int(a.shape(2))};
}

std::vector<uint8_t> to_vec(const Grid& a) { return std::vector<uint8_t>(a.data(), a.data() + a.size()); }

Vec3 v3(const Tup& t) { return {std::get<0>(t), std::get<1>(t), std::get<2>(t)}; }
Tup tup(Dims d, int i) {
    Vec3 p = d.coord(i);
    return {p.x, p.y, p.z};
}

// A reusable search workspace for one grid size.
class PyRouter {
public:
    PyRouter(const Tup& shape) : dims_{std::get<0>(shape), std::get<1>(shape), std::get<2>(shape)}, astar_(dims_, 0) {}

    py::object route(const Grid& blocked, const std::vector<Tup>& starts, const Tup& goal, float step, float bend,
                     int max_bends, const std::vector<Tup>& forbid, std::optional<FGrid> dist_to_goal) {
        const Dims d = dims_of(blocked);
        const float* field = nullptr;
        if (dist_to_goal) {
            if (dist_to_goal->size() != blocked.size()) throw std::invalid_argument("dist_to_goal shape differs");
            field = dist_to_goal->data();
        }
        if (d.nx != dims_.nx || d.ny != dims_.ny || d.nz != dims_.nz)
            throw std::invalid_argument("grid shape differs from the router's");
        for (const auto& s : starts)
            if (!d.inside(v3(s))) throw std::invalid_argument("start outside the grid");
        if (!d.inside(v3(goal))) throw std::invalid_argument("goal outside the grid");
        std::vector<int> s, f;
        for (auto& t : starts) s.push_back(d.index(v3(t)));
        for (auto& t : forbid) f.push_back(d.index(v3(t)));
        const int64_t before = astar_.stats().expanded;
        std::optional<Route> r;
        {
            py::gil_scoped_release release;
            r = astar_.search(blocked.data(), nullptr, s, d.index(v3(goal)), Costs{step, bend, max_bends}, f, {},
                              field);
        }
        return to_py(d, r, astar_.stats().expanded - before);
    }

    static py::object to_py(Dims d, const std::optional<Route>& r, int64_t expanded);

private:
    Dims dims_;
    AStar astar_;
};

py::object astar_route(const Grid& blocked, const std::vector<Tup>& starts, const Tup& goal, float step, float bend,
                       int max_bends, const std::vector<Tup>& forbid) {
    const Dims d = dims_of(blocked);
    PyRouter router({d.nx, d.ny, d.nz});
    return router.route(blocked, starts, goal, step, bend, max_bends, forbid, std::nullopt);
}

py::object PyRouter::to_py(Dims d, const std::optional<Route>& r, int64_t expanded) {
    if (!r) return py::none();
    py::dict out;
    std::vector<Tup> cells;
    for (int c : r->cells) cells.push_back(tup(d, c));
    out["cells"] = cells;
    out["length"] = r->length;
    out["bends"] = r->bends;
    out["cost"] = r->cost;
    out["expanded"] = expanded;
    return out;
}

std::vector<NetSpec> specs_of(const py::list& nets) {
    std::vector<NetSpec> specs;
    for (auto item : nets) {
        auto n = item.cast<py::dict>();
        NetSpec s;
        s.name = n["name"].cast<std::string>();
        s.source = v3(n["source"].cast<Tup>());
        for (auto& o : n["outlets"].cast<std::vector<Tup>>()) s.outlets.push_back(v3(o));
        s.radius = n.contains("radius") ? n["radius"].cast<int>() : 0;
        specs.push_back(std::move(s));
    }
    return specs;
}

py::list hard_blocked_py(const Grid& obstacles, const Grid& keep_out, const py::list& nets) {
    const Dims d = dims_of(obstacles);
    auto grids = hard_blocked(d, to_vec(obstacles), to_vec(keep_out), specs_of(nets));
    py::list out;
    for (auto& g : grids) {
        py::array_t<bool> a({d.nx, d.ny, d.nz});
        std::copy(g.begin(), g.end(), reinterpret_cast<uint8_t*>(a.mutable_data()));
        out.append(a);
    }
    return out;
}

py::dict solve_py(const Grid& obstacles, const Grid& keep_out, const py::list& nets, bool negotiated,
                  bool improve, float step, float bend, int max_bends, int max_iters, float pres_fac_first,
                  float pres_fac_mult, float hist_fac, std::optional<std::vector<FGrid>> fields) {
    const Dims d = dims_of(obstacles);
    const Dims dk = dims_of(keep_out);
    if (d.nx != dk.nx || d.ny != dk.ny || d.nz != dk.nz) throw std::invalid_argument("obstacles and keep_out differ");
    std::vector<NetSpec> specs = specs_of(nets);
    SolveParams p;
    if (fields) {  // one float32 array [n_outlets, nx, ny, nz] per network; kept alive by `fields` during solve
        if (fields->size() != specs.size()) throw std::invalid_argument("need one field array per network");
        for (size_t k = 0; k < specs.size(); ++k) {
            const auto& f = (*fields)[k];
            if (f.ndim() != 4 || size_t(f.shape(0)) != specs[k].outlets.size() || f.shape(1) != d.nx ||
                f.shape(2) != d.ny || f.shape(3) != d.nz)
                throw std::invalid_argument("field array must be [n_outlets, nx, ny, nz]");
            std::vector<const float*> ptrs;
            for (size_t j = 0; j < specs[k].outlets.size(); ++j) ptrs.push_back(f.data() + j * d.cells());
            p.fields.push_back(std::move(ptrs));
        }
    }
    p.costs = {step, bend, max_bends};
    p.negotiated = negotiated;
    p.improve_trees = improve;
    p.max_iters = max_iters;
    p.pres_fac_first = pres_fac_first;
    p.pres_fac_mult = pres_fac_mult;
    p.hist_fac = hist_fac;

    const auto obs = to_vec(obstacles), ko = to_vec(keep_out);
    SolveResult r;
    Violations v;
    {
        py::gil_scoped_release release;
        r = solve(d, obs, ko, specs, p);
        v = check(d, obs, ko, specs, r);
    }

    py::list out_nets;
    for (auto& n : r.nets) {
        py::dict nd;
        nd["name"] = n.name;
        nd["routed"] = n.routed;
        nd["length"] = n.length;
        nd["elbows"] = n.elbows;
        nd["tees"] = n.tees;
        nd["cost"] = n.cost;
        std::vector<Tup> cells;
        for (int c : n.cells) cells.push_back(tup(d, c));
        std::vector<std::pair<Tup, Tup>> edges;
        for (auto& e : n.edges) edges.push_back({tup(d, e.first), tup(d, e.second)});
        nd["cells"] = cells;
        nd["edges"] = edges;
        out_nets.append(nd);
    }
    py::list log;
    for (auto& l : r.log) log.append(py::make_tuple(l.iteration, l.overused_cells, l.total_cost));
    py::dict viol;
    viol["in_obstacle"] = v.in_obstacle;
    viol["clearance"] = v.clearance;
    viol["in_keep_out"] = v.in_keep_out;
    viol["overlap"] = v.overlap;
    viol["disconnected"] = v.disconnected;
    viol["total"] = v.total();

    py::dict out;
    out["nets"] = out_nets;
    out["log"] = log;
    out["feasible"] = r.feasible;
    out["expanded"] = r.expanded;
    out["seconds"] = r.seconds;
    out["violations"] = viol;
    return out;
}

}  // namespace

py::array_t<float> distance_field_py(const Grid& blocked, const std::vector<Tup>& goals) {
    const Dims d = dims_of(blocked);
    py::array_t<float> out({py::ssize_t(goals.size()), py::ssize_t(d.nx), py::ssize_t(d.ny), py::ssize_t(d.nz)});
    float* o = out.mutable_data();
    std::vector<int> gi;
    for (auto& g : goals) gi.push_back(d.index(v3(g)));
    {
        py::gil_scoped_release release;
        for (size_t i = 0; i < gi.size(); ++i) distance_field(d, blocked.data(), gi[i], o + i * d.cells());
    }
    return out;
}

#ifdef PR_WITH_CUDA
py::tuple distance_field_cuda_py(const Grid& blocked, const std::vector<Tup>& goals, const std::string& method) {
    const Dims d = dims_of(blocked);
    cuda::FieldMethod m;
    if (method == "bfs")
        m = cuda::FieldMethod::Bfs;
    else if (method == "wavefront")
        m = cuda::FieldMethod::Wavefront;
    else
        throw std::invalid_argument("method must be 'bfs' or 'wavefront'");
    py::array_t<float> out({py::ssize_t(goals.size()), py::ssize_t(d.nx), py::ssize_t(d.ny), py::ssize_t(d.nz)});
    std::vector<int> gi;
    for (auto& g : goals) {
        if (!d.inside(v3(g))) throw std::invalid_argument("goal outside the grid");
        gi.push_back(d.index(v3(g)));
    }
    cuda::FieldStats st;
    {
        py::gil_scoped_release release;
        st = cuda::distance_fields(d, blocked.data(), gi, m, out.mutable_data());
    }
    py::dict info;
    info["steps"] = st.steps;
    info["compute_ms"] = st.compute_ms;
    info["total_ms"] = st.total_ms;
    return py::make_tuple(out, info);
}
#endif

PYBIND11_MODULE(_core, m) {
    m.doc() = "C++ core of pipe_routing: bend-aware A*, Steiner trees, negotiated congestion";
    py::class_<PyRouter>(m, "Router", "Reusable A* workspace for one grid shape (allocate once, search many times).")
        .def(py::init<const Tup&>(), py::arg("shape"))
        .def("route", &PyRouter::route, py::arg("blocked"), py::arg("starts"), py::arg("goal"), py::arg("step") = 1.0f,
             py::arg("bend") = 4.0f, py::arg("max_bends") = -1, py::arg("forbid") = std::vector<Tup>{},
             py::arg("dist_to_goal") = std::nullopt);
    m.def("distance_field", &distance_field_py, py::arg("blocked"), py::arg("goals"),
          "CPU BFS distance fields [n_goals, nx, ny, nz]; the baseline for pipe_routing.gpu.distance_fields.");
#ifdef PR_WITH_CUDA
    m.attr("has_cuda") = cuda::available();
    m.def("cuda_device", &cuda::device_name, "Name of the CUDA device the fields run on.");
    m.def("distance_field_cuda", &distance_field_cuda_py, py::arg("blocked"), py::arg("goals"),
          py::arg("method") = "bfs",
          "Distance fields written in CUDA: method 'bfs' (frontier, atomics, O(cells) work) or 'wavefront'. "
          "Returns (float32 [n_goals, nx, ny, nz], {steps, compute_ms, total_ms}); same values as distance_field.");
#else
    m.attr("has_cuda") = false;
#endif
    m.def("hard_blocked", &hard_blocked_py, py::arg("obstacles"), py::arg("keep_out"), py::arg("nets"),
          "The grid each network routes on (bool arrays), e.g. to compute distance fields on the GPU.");
    m.def("astar_route", &astar_route, py::arg("blocked"), py::arg("starts"), py::arg("goal"),
          py::arg("step") = 1.0f, py::arg("bend") = 4.0f, py::arg("max_bends") = -1,
          py::arg("forbid") = std::vector<Tup>{},
          "One connection. starts leave in any direction at cost 0. Returns None if unreachable.");
    m.def("solve", &solve_py, py::arg("obstacles"), py::arg("keep_out"), py::arg("nets"),
          py::arg("negotiated") = true, py::arg("improve") = true, py::arg("step") = 1.0f, py::arg("bend") = 4.0f,
          py::arg("max_bends") = -1, py::arg("max_iters") = 40, py::arg("pres_fac_first") = 0.5f,
          py::arg("pres_fac_mult") = 1.6f, py::arg("hist_fac") = 1.0f, py::arg("fields") = std::nullopt,
          "Route several networks. nets: list of dicts {name, source, outlets, radius}.");
}
