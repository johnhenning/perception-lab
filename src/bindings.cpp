#include <cstring>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "perception_lab/occupancy.hpp"
#include "perception_lab/tracking.hpp"

namespace py = pybind11;
using namespace pybind11::literals;
using namespace perception_lab;

namespace {
template <typename T>
T integer(py::handle value) {
    if (!PyLong_CheckExact(value.ptr())) throw py::value_error("Expected an integer");
    try {
        return py::cast<T>(value);
    } catch (const py::cast_error&) {
        throw py::value_error("Integer out of range");
    }
}

// Copy native double arrays in bulk without requiring NumPy for iterable input.
std::vector<Point> points(py::iterable source) {
    if (py::isinstance<py::buffer>(source)) {
        const auto b = py::reinterpret_borrow<py::buffer>(source).request();
        if (b.ndim != 2 || b.shape[1] != 2)
            throw py::value_error("Expected N by 2 coordinates");
        if (b.format == "d" && b.strides[0] == 16 && b.strides[1] == 8) {
            static_assert(sizeof(Point) == 16);
            std::vector<Point> result(b.shape[0]);
            if (!result.empty()) std::memcpy(result.data(), b.ptr, result.size() * sizeof(Point));
            return result;
        }
    }
    std::vector<Point> result;
    try {
        for (auto p : source) result.push_back(py::cast<Point>(p));
    } catch (const py::cast_error&) {
        throw py::value_error("Expected iterable of XY coordinates");
    }
    return result;
}

Segmenter configuration(const py::object& settings) {
    if (settings.is_none()) return {};
    return {settings.attr("gap_m").cast<double>(), integer<int>(settings.attr("min_hits")),
            settings.attr("max_extent_m").cast<double>(), settings.attr("beam_factor").cast<double>(),
            settings.attr("noise_m").cast<double>()};
}

py::tuple point(Point p) { return py::make_tuple(p[0], p[1]); }
}  // namespace

PYBIND11_MODULE(native, m) {
    auto track = py::module_::import("perception_lab.tracking").attr("Track");
    py::class_<ScanTracker>(m, "ScanTracker")
        .def(py::init([](py::object segmenter, double gate, py::object ttl, double tau) {
            return ScanTracker(configuration(segmenter), gate, integer<Stamp>(ttl), tau);
        }), py::kw_only(), "segmenter"_a=py::none(), "gate_m"_a=0.5,
            "ttl_ns"_a=500000000, "velocity_tau_s"_a=0.15)
        .def("update", [track](ScanTracker& tracker, py::object stamp, py::iterable scan,
                               Pose pose, py::object now) {
            std::optional<Stamp> delivery;
            if (!now.is_none()) delivery = integer<Stamp>(now);
            auto hits = tracker.update(integer<Stamp>(stamp), points(scan), pose, delivery);
            py::tuple observations(hits.size());
            for (std::size_t i = 0; i < hits.size(); ++i) {
                const auto& t = hits[i];
                py::object velocity = py::none();
                if (t.velocity) velocity = point(*t.velocity);
                observations[i] = track(t.track_id, t.stamp_ns, point(t.position),
                                        velocity, t.radius, t.hits);
            }
            return observations;
        }, "stamp_ns"_a, "points"_a, "pose"_a=Pose{}, py::kw_only(), "now_ns"_a=py::none());

    py::class_<OccupancyGrid>(m, "OccupancyGrid")
        .def(py::init([](py::object w, py::object h, double resolution, Point origin, double decay) {
            return OccupancyGrid(integer<int>(w), integer<int>(h), resolution, origin, decay);
        }), py::kw_only(), "width"_a=52, "height"_a=27, "resolution"_a=0.2,
            "origin"_a=Point{-0.2, -2.7}, "decay"_a=0.96)
        .def("update", [](OccupancyGrid& grid, Point sensor, py::iterable endpoints) {
            grid.update(sensor, points(endpoints));
        }, "sensor"_a, "endpoints"_a)
        .def("probability", &OccupancyGrid::probability, "point"_a)
        .def("occupied", &OccupancyGrid::occupied, "threshold"_a=0.7);
}
