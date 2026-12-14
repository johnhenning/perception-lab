#pragma once

#include <array>
#include <cmath>
#include <stdexcept>

namespace perception_lab {
using Point = std::array<double, 2>;
using Pose = std::array<double, 3>;

inline void check(Point p) {
    if (!std::isfinite(p[0]) || !std::isfinite(p[1]))
        throw std::invalid_argument("Expected finite XY coordinates");
}

inline double distance(Point a, Point b) {
    return std::hypot(a[0] - b[0], a[1] - b[1]);
}
}  // namespace perception_lab
