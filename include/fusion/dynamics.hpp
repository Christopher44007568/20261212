#pragma once

#include <array>
#include <cstddef>
#include <algorithm>

namespace fusion {

// State layout: [x, vx, y, vy] with direct position measurements [x, y].
template <typename Real>
struct ConstantVelocity2D {
    static constexpr std::size_t StateDim = 4;
    static constexpr std::size_t MeasureDim = 2;

    static void transition(Real dt, Real* F) {
        F[0] = Real(1); F[1] = dt;        F[2] = Real(0); F[3] = Real(0);
        F[4] = Real(0); F[5] = Real(1);   F[6] = Real(0); F[7] = Real(0);
        F[8] = Real(0); F[9] = Real(0);   F[10] = Real(1); F[11] = dt;
        F[12] = Real(0); F[13] = Real(0); F[14] = Real(0); F[15] = Real(1);
    }

    // White-noise acceleration process noise with noise density q.
    static void process_noise(Real dt, Real q, Real* Q) {
        const Real dt2 = dt * dt;
        const Real dt3 = dt2 * dt / Real(2);
        const Real dt4 = dt2 * dt2 / Real(3);
        for (std::size_t i = 0; i < 16; ++i) Q[i] = Real(0);
        Q[0] = q * dt4;  Q[1] = q * dt3;
        Q[4] = q * dt3;  Q[5] = q * dt2;
        Q[10] = q * dt4; Q[11] = q * dt3;
        Q[14] = q * dt3; Q[15] = q * dt2;
    }

    static void measurement(Real* H) {
        H[0] = Real(1); H[1] = Real(0); H[2] = Real(0); H[3] = Real(0);
        H[4] = Real(0); H[5] = Real(0); H[6] = Real(1); H[7] = Real(0);
    }

    static void clamp_dt(Real& dt) {
        dt = std::max(dt, Real(0));
    }
};

}  // namespace fusion
