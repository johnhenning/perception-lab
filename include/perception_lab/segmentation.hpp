#pragma once

#include "planar.hpp"
#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

namespace perception_lab {
struct Cluster {
    Point position;
    double radius;
    std::size_t hits;
};

struct Segmenter {
    double gap_m = 0.35;
    int min_hits = 3;
    double max_extent_m = 1.5;
    double beam_factor = 1.4;
    double noise_m = 0.02;

    void validate() const {
        if (min_hits < 1 || !std::isfinite(noise_m) || noise_m < 0)
            throw std::invalid_argument("Invalid segmentation hit count or noise");
        for (double v : {gap_m, max_extent_m, beam_factor})
            if (!std::isfinite(v) || v <= 0)
                throw std::invalid_argument("Expected positive finite segmentation distances");
    }

    // Test gaps in the sensor frame, but measure visible extents in world axes.
    std::vector<Cluster> segment(std::span<const Point> points, Pose pose = {}) const {
        validate();
        const auto [ox, oy, yaw] = pose;
        check({ox, oy});
        if (!std::isfinite(yaw)) throw std::invalid_argument("Invalid yaw");
        const double c = std::cos(yaw), s = std::sin(yaw);
        std::vector<Point> group;
        std::vector<Cluster> clusters;
        Point previous{};
        for (Point p : points) {
            Point world{ox + c * p[0] - s * p[1], oy + s * p[0] + c * p[1]};
            check(world);
            if (!group.empty() && split(previous, p)) {
                compact(group, clusters);
                group.clear();
            }
            group.push_back(world);
            previous = p;
        }
        compact(group, clusters);
        return clusters;
    }

private:
    bool split(Point a, Point b) const {
        const double gap = distance(a, b);
        if (gap > gap_m) return true;
        const double ra = std::hypot(a[0], a[1]), rb = std::hypot(b[0], b[1]);
        if (!ra || !rb) return gap > noise_m;
        const double chord = std::min(ra, rb) *
            distance({a[0] / ra, a[1] / ra}, {b[0] / rb, b[1] / rb});
        return gap > noise_m + beam_factor * chord;
    }

    void compact(std::span<const Point> group, std::vector<Cluster>& clusters) const {
        if (group.size() < static_cast<std::size_t>(min_hits)) return;
        Point lo = group.front(), hi = lo;
        for (Point p : group) {
            for (int axis = 0; axis < 2; ++axis) {
                lo[axis] = std::min(lo[axis], p[axis]);
                hi[axis] = std::max(hi[axis], p[axis]);
            }
        }
        if (distance(lo, hi) > max_extent_m) return;
        Point center{lo[0] + (hi[0] - lo[0]) / 2, lo[1] + (hi[1] - lo[1]) / 2};
        double radius = 0;
        for (auto p : group) radius = std::max(radius, distance(center, p));
        clusters.push_back({center, radius, group.size()});
    }
};
}  // namespace perception_lab
