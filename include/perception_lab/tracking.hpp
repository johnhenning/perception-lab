#pragma once

#include "segmentation.hpp"
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <tuple>
#include <utility>

namespace perception_lab {
using Stamp = std::int64_t;
using Id = std::uint64_t;

struct Track {
    Id track_id;
    Stamp stamp_ns;
    Point position;
    std::optional<Point> velocity;
    double radius;
    std::size_t hits;
};

class ScanTracker {
    Segmenter segmenter_;
    double gate_, tau_;
    Stamp ttl_, last_ = -1;
    Id next_ = 1;
    std::map<Id, Track> tracks_;

public:
    explicit ScanTracker(Segmenter segmenter = {}, double gate_m = 0.5,
                         Stamp ttl_ns = 500000000, double velocity_tau_s = 0.15)
        : segmenter_(segmenter), gate_(gate_m), tau_(velocity_tau_s), ttl_(ttl_ns) {
        segmenter_.validate();
        if (!std::isfinite(gate_) || gate_ <= 0 || !std::isfinite(tau_) || tau_ < 0 || ttl_ <= 0)
            throw std::invalid_argument("Invalid tracker gate, lifetime or filter constant");
    }

    std::vector<Track> update(Stamp ns, std::span<const Point> points, Pose pose = {},
                              std::optional<Stamp> now = {}) {
        if (ns <= last_ || (now && (*now < ns || *now - ns > ttl_)))
            throw std::invalid_argument("Expected fresh scan with increasing acquisition time");
        const auto clusters = segmenter_.segment(points, pose);
        // Lexicographic sorting preserves the ID and then cluster order on ties.
        std::map<Id, Track> active;
        std::vector<std::tuple<double, Id, std::size_t>> pairs;
        for (const auto& [id, t] : tracks_) {
            if (ns - t.stamp_ns > ttl_) continue;
            active.emplace(id, t);
            const double dt = (ns - t.stamp_ns) * 1e-9;
            auto position = t.position;
            if (t.velocity)
                for (int axis = 0; axis < 2; ++axis)
                    position[axis] += (*t.velocity)[axis] * dt;
            for (std::size_t i = 0; i < clusters.size(); ++i) {
                const double error = distance(position, clusters[i].position);
                if (error <= gate_) pairs.emplace_back(error, id, i);
            }
        }
        std::sort(pairs.begin(), pairs.end());
        std::set<Id> used;
        std::vector<Id> matches(clusters.size());
        for (auto [error, id, i] : pairs)
            if (!matches[i] && used.insert(id).second) matches[i] = id;

        std::vector<Track> observations;
        auto next = next_;
        for (std::size_t i = 0; i < clusters.size(); ++i) {
            auto id = matches[i];
            std::optional<Point> velocity;
            const auto& c = clusters[i];
            if (id) {
                const auto& old = active.at(id);
                const double dt = (ns - old.stamp_ns) * 1e-9;
                Point v{};
                for (int axis = 0; axis < 2; ++axis) {
                    v[axis] = (c.position[axis] - old.position[axis]) / dt;
                    if (old.velocity && tau_) {
                        const double prior = (*old.velocity)[axis];
                        v[axis] = prior - std::expm1(-dt / tau_) * (v[axis] - prior);
                    }
                }
                check(v);
                velocity = v;
            } else {
                id = next++;
            }
            observations.push_back({id, ns, c.position, velocity, c.radius, c.hits});
            active[id] = observations.back();
        }
        tracks_ = std::move(active);
        next_ = next;
        last_ = ns;
        return observations;
    }
};
}  // namespace perception_lab
