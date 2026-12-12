#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace testlib {

struct Check {
    const char* name;
    bool passed;
};

inline std::vector<Check>& registry() {
    static std::vector<Check> checks;
    return checks;
}

inline int report() {
    int failed = 0;
    for (const Check& check : registry()) {
        std::printf("[%s] %s\n", check.passed ? "PASS" : "FAIL", check.name);
        if (!check.passed) ++failed;
    }
    std::printf("\n%zu checks, %d failed\n", registry().size(), failed);
    return failed == 0 ? 0 : 1;
}

inline void record(const char* name, bool condition) {
    registry().push_back({name, condition});
}

inline bool nearly_equal(double a, double b, double tolerance) {
    return std::fabs(a - b) <= tolerance * std::max(1.0, std::fabs(b));
}

}  // namespace testlib

#define CHECK(name, condition) testlib::record(name, static_cast<bool>(condition))
