#include <cassert>
#include "perception_lab/occupancy.hpp"
#include "perception_lab/tracking.hpp"

int main() {
    using namespace perception_lab;
    std::vector<Point> points{{2, -0.1}, {2, 0}, {2, 0.1}};
    ScanTracker tracker;
    auto first = tracker.update(0, points);
    assert(first.size() == 1 && !first.front().velocity);
    auto moved = tracker.update(100000000, points, {0.25, 0, 0});
    assert(moved.front().track_id == first.front().track_id);
    assert(std::abs(moved.front().velocity->at(0) - 2.5) < 1e-12);
    OccupancyGrid grid;
    grid.update({0, 0}, points);
    assert(grid.probability({2, 0}) > 0.7 && grid.probability({1, 0}) < 0.5);
}
