#pragma once

#include <array>
#include <cstddef>
#include <cmath>

namespace fusion {

template <std::size_t N, std::size_t M, typename Real>
class KalmanCore {
public:
    void reset(Real initial_variance) {
        state_.fill(Real(0));
        covariance_.fill(Real(0));
        for (std::size_t i = 0; i < N; ++i) {
            covariance_[i * N + i] = initial_variance;
        }
        initialized_ = false;
    }

    void initialize(const Real* initial_state, const Real* initial_covariance) {
        for (std::size_t i = 0; i < N; ++i) state_[i] = initial_state[i];
        for (std::size_t i = 0; i < N * N; ++i) covariance_[i] = initial_covariance[i];
        initialized_ = true;
    }

    void predict(const Real* F, const Real* Q) {
        std::array<Real, N> next_state{};
        for (std::size_t i = 0; i < N; ++i) {
            Real value = Real(0);
            for (std::size_t j = 0; j < N; ++j) {
                value += F[i * N + j] * state_[j];
            }
            next_state[i] = value;
        }

        std::array<Real, N * N> fp{};
        for (std::size_t i = 0; i < N; ++i) {
            for (std::size_t j = 0; j < N; ++j) {
                Real value = Real(0);
                for (std::size_t k = 0; k < N; ++k) {
                    value += F[i * N + k] * covariance_[k * N + j];
                }
                fp[i * N + j] = value;
            }
        }
        for (std::size_t i = 0; i < N; ++i) {
            for (std::size_t j = 0; j < N; ++j) {
                Real value = Q[i * N + j];
                for (std::size_t k = 0; k < N; ++k) {
                    value += fp[i * N + k] * F[j * N + k];
                }
                covariance_[i * N + j] = value;
            }
        }
        state_ = next_state;
    }

    // Returns false when the innovation covariance is singular.
    bool update(const Real* H, const Real* R, const Real* z, Real* innovation_out) {
        std::array<Real, M> predicted{};
        for (std::size_t i = 0; i < M; ++i) {
            Real value = Real(0);
            for (std::size_t j = 0; j < N; ++j) {
                value += H[i * N + j] * state_[j];
            }
            predicted[i] = value;
            innovation_out[i] = z[i] - predicted[i];
        }

        std::array<Real, M * M> S{};
        for (std::size_t i = 0; i < M; ++i) {
            for (std::size_t j = 0; j < M; ++j) {
                Real value = R[i * M + j];
                for (std::size_t k = 0; k < N; ++k) {
                    for (std::size_t l = 0; l < N; ++l) {
                        value += H[i * N + k] * covariance_[k * N + l] * H[j * N + l];
                    }
                }
                S[i * M + j] = value;
            }
        }

        std::array<Real, M * M> Sinv{};
        if (!invert(S.data(), Sinv.data())) {
            return false;
        }

        std::array<Real, N * M> K{};
        for (std::size_t i = 0; i < N; ++i) {
            for (std::size_t j = 0; j < M; ++j) {
                Real value = Real(0);
                for (std::size_t k = 0; k < N; ++k) {
                    for (std::size_t l = 0; l < M; ++l) {
                        value += covariance_[i * N + k] * H[j * N + k] * Sinv[l * M + j];
                    }
                }
                K[i * M + j] = value;
            }
        }

        for (std::size_t i = 0; i < N; ++i) {
            Real value = Real(0);
            for (std::size_t j = 0; j < M; ++j) {
                value += K[i * M + j] * innovation_out[j];
            }
            state_[i] += value;
        }

        std::array<Real, N * N> ih{};
        for (std::size_t i = 0; i < N; ++i) {
            for (std::size_t j = 0; j < N; ++j) {
                Real value = (i == j) ? Real(1) : Real(0);
                for (std::size_t k = 0; k < M; ++k) {
                    value -= K[i * M + k] * H[k * N + j];
                }
                ih[i * N + j] = value;
            }
        }
        std::array<Real, N * N> next_covariance{};
        for (std::size_t i = 0; i < N; ++i) {
            for (std::size_t j = 0; j < N; ++j) {
                Real value = Real(0);
                for (std::size_t k = 0; k < N; ++k) {
                    for (std::size_t l = 0; l < N; ++l) {
                        value += ih[i * N + k] * covariance_[k * N + l] * ih[j * N + l];
                    }
                }
                for (std::size_t k = 0; k < M; ++k) {
                    for (std::size_t l = 0; l < M; ++l) {
                        value += K[i * M + k] * R[k * M + l] * K[j * M + l];
                    }
                }
                next_covariance[i * N + j] = value;
            }
        }
        covariance_ = next_covariance;
        initialized_ = true;
        return true;
    }

    const Real* state() const { return state_.data(); }
    const Real* covariance() const { return covariance_.data(); }
    bool initialized() const { return initialized_; }

private:
    static bool invert(const Real* input, Real* output) {
        std::array<Real, M * M * 2> aug{};
        for (std::size_t i = 0; i < M; ++i) {
            for (std::size_t j = 0; j < M; ++j) {
                aug[i * (2 * M) + j] = input[i * M + j];
                aug[i * (2 * M) + M + j] = (i == j) ? Real(1) : Real(0);
            }
        }
        for (std::size_t col = 0; col < M; ++col) {
            std::size_t pivot = col;
            Real best = std::abs(aug[col * 2 * M + col]);
            for (std::size_t row = col + 1; row < M; ++row) {
                Real candidate = std::abs(aug[row * 2 * M + col]);
                if (candidate > best) {
                    best = candidate;
                    pivot = row;
                }
            }
            if (best <= Real(1e-30)) {
                return false;
            }
            if (pivot != col) {
                for (std::size_t j = 0; j < 2 * M; ++j) {
                    Real tmp = aug[col * 2 * M + j];
                    aug[col * 2 * M + j] = aug[pivot * 2 * M + j];
                    aug[pivot * 2 * M + j] = tmp;
                }
            }
            Real divisor = aug[col * 2 * M + col];
            for (std::size_t j = 0; j < 2 * M; ++j) {
                aug[col * 2 * M + j] /= divisor;
            }
            for (std::size_t row = 0; row < M; ++row) {
                if (row == col) continue;
                Real factor = aug[row * 2 * M + col];
                if (factor == Real(0)) continue;
                for (std::size_t j = 0; j < 2 * M; ++j) {
                    aug[row * 2 * M + j] -= factor * aug[col * 2 * M + j];
                }
            }
        }
        for (std::size_t i = 0; i < M; ++i) {
            for (std::size_t j = 0; j < M; ++j) {
                output[i * M + j] = aug[i * 2 * M + M + j];
            }
        }
        return true;
    }

    std::array<Real, N> state_{};
    std::array<Real, N * N> covariance_{};
    bool initialized_ = false;
};

}  // namespace fusion
