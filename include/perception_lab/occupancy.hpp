#pragma once

#include "planar.hpp"
#include <algorithm>
#include <limits>
#include <span>
#include <tuple>
#include <vector>

namespace perception_lab {
class OccupancyGrid {
    int width_, height_;
    double resolution_, decay_;
    Point origin_;
    std::vector<double> odds_;

    Point grid(Point p) const {
        Point cell{(p[0] - origin_[0]) / resolution_, (p[1] - origin_[1]) / resolution_};
        check(cell);
        return cell;
    }

    std::size_t index(Point cell) const {
        if (cell[0] < 0 || cell[0] >= width_ || cell[1] < 0 || cell[1] >= height_)
            throw std::invalid_argument("Outside map");
        return static_cast<std::size_t>(cell[1]) * width_ + static_cast<std::size_t>(cell[0]);
    }

    enum Evidence : unsigned char { unknown, free_cell, hit };

    void trace(Point start, Point end, std::vector<Evidence>& sweep) const {
        // Keep out-of-map targets as doubles to avoid overflowing integer conversion.
        const auto [u, v] = start;
        const double tx = std::floor(end[0]), ty = std::floor(end[1]);
        const double dx = end[0] - u, dy = end[1] - v;
        int x = static_cast<int>(u), y = static_cast<int>(v);
        constexpr auto inf = std::numeric_limits<double>::infinity();
        const double step_x = dx ? 1 / std::abs(dx) : inf;
        const double step_y = dy ? 1 / std::abs(dy) : inf;
        double next_x = dx ? (x + (dx > 0) - u) / dx : inf;
        double next_y = dy ? (y + (dy > 0) - v) / dy : inf;
        while (x >= 0 && x < width_ && y >= 0 && y < height_) {
            auto& cell = sweep[static_cast<std::size_t>(y) * width_ + x];
            if (x == tx && y == ty) {
                cell = hit;
                break;
            }
            if (cell != hit) cell = free_cell;
            // Advance both axes at corners, without stepping past the target.
            const bool move_x = x != tx && (y == ty || next_x <= next_y);
            if (y != ty && (x == tx || next_y <= next_x)) {
                y += dy > 0 ? 1 : -1;
                next_y += step_y;
            }
            if (move_x) {
                x += dx > 0 ? 1 : -1;
                next_x += step_x;
            }
        }
    }

public:
    OccupancyGrid(int width = 52, int height = 27, double resolution = 0.2,
                  Point origin = {-0.2, -2.7}, double decay = 0.96)
        : width_(width), height_(height), resolution_(resolution), decay_(decay), origin_(origin) {
        check(origin_);
        if (width <= 0 || height <= 0 || !std::isfinite(resolution) || resolution <= 0 ||
            !(decay >= 0 && decay <= 1) ||
            static_cast<std::size_t>(width) > odds_.max_size() / height)
            throw std::invalid_argument("Invalid grid dimensions, resolution or decay");
        odds_.resize(static_cast<std::size_t>(width) * height);
    }

    void update(Point sensor, std::span<const Point> endpoints) {
        const auto start = grid(sensor);
        index(start);
        std::vector<Evidence> sweep(odds_.size());
        for (auto p : endpoints) trace(start, grid(p), sweep);
        for (std::size_t i = 0; i < odds_.size(); ++i) {
            auto& value = odds_[i];
            value *= decay_;
            if (sweep[i] == hit) value = std::min(4., value + 1);
            if (sweep[i] == free_cell) value = std::max(-4., value - 0.4);
        }
    }

    double probability(Point point) const {
        return 1 / (1 + std::exp(-odds_[index(grid(point))]));
    }

    std::vector<std::tuple<double, double, double>> occupied(double threshold = 0.7) const {
        if (!(threshold >= 0 && threshold <= 1))
            throw std::invalid_argument("Threshold must be in [0, 1]");
        std::vector<std::tuple<double, double, double>> result;
        for (std::size_t i = 0; i < odds_.size(); ++i) {
            const double p = 1 / (1 + std::exp(-odds_[i]));
            if (p >= threshold)
                result.emplace_back(origin_[0] + (i % width_ + 0.5) * resolution_,
                                    origin_[1] + (i / width_ + 0.5) * resolution_, p);
        }
        return result;
    }
};
}  // namespace perception_lab
