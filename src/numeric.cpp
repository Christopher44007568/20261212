#include "poisson_stream/poisson.hpp"

#include <cerrno>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>

namespace poisson_stream {
namespace {

std::uint64_t fnv1a(std::uint64_t hash, const unsigned char* data,
                    std::size_t size) {
    for (std::size_t i = 0; i < size; ++i) {
        hash ^= static_cast<std::uint64_t>(data[i]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

std::uint64_t mix64(std::uint64_t value) {
    value ^= value >> 30;
    value *= 0xbf58476d1ce4e5b9ULL;
    value ^= value >> 27;
    value *= 0x94d049bb133111ebULL;
    value ^= value >> 31;
    return value;
}

void hash_real(std::uint64_t& hash, Real value) {
    if (std::isnan(value)) {
        const unsigned char marker = 0xfe;
        hash = fnv1a(hash, &marker, 1);
        return;
    }
    int exponent = 0;
    const Real fraction = std::frexp(value, &exponent);
    const Real scaled = std::ldexp(fraction, 64);
    const std::uint64_t mantissa =
        static_cast<std::uint64_t>(std::fabs(scaled));
    const std::uint32_t exponent_bits =
        static_cast<std::uint32_t>(exponent + 16384);
    const unsigned char marker = value < 0.0L ? 1 : 0;
    hash = fnv1a(hash, &marker, 1);
    hash = fnv1a(hash,
                 reinterpret_cast<const unsigned char*>(&mantissa),
                 sizeof(mantissa));
    hash = fnv1a(hash,
                 reinterpret_cast<const unsigned char*>(&exponent_bits),
                 sizeof(exponent_bits));
}

}  // namespace

Model::Model(std::size_t dim) : beta(dim, 0.0L) {}

Model::Model(std::vector<Real> beta_values) : beta(std::move(beta_values)) {}

std::string format_real(Real value) {
    if (std::isnan(value)) return "null";
    if (std::isinf(value)) return value > 0 ? "1e9999" : "-1e9999";
    std::ostringstream stream;
    stream.imbue(std::locale::classic());
    stream << std::setprecision(std::numeric_limits<Real>::max_digits10)
           << value;
    return stream.str();
}

Real parse_real(const std::string& text) {
    if (text.empty()) {
        throw PoissonError("missing numeric value");
    }
    errno = 0;
    char* end = nullptr;
    const Real value = std::strtold(text.c_str(), &end);
    if (end == text.c_str() || *end != '\0') {
        throw PoissonError("invalid numeric value: " + text);
    }
    if (errno == ERANGE && std::isinf(value)) {
        throw PoissonError("numeric value out of range: " + text);
    }
    return value;
}

std::uint64_t observation_offset_hash(const Observation& observation) {
    std::uint64_t hash = 1469598103934665603ULL;
    hash = fnv1a(hash,
                 reinterpret_cast<const unsigned char*>(observation.id.data()),
                 observation.id.size());
    const unsigned char separator = 0xff;
    hash = fnv1a(hash, &separator, 1);

    hash_real(hash, observation.exposure);
    if (observation.has_offset) {
        const unsigned char marker = 0xfd;
        hash = fnv1a(hash, &marker, 1);
        hash_real(hash, observation.offset);
    }
    return mix64(hash);
}

std::string offset_fingerprint_combine(
    const std::vector<std::uint64_t>& hashes) {
    std::uint64_t sum = 0;
    std::uint64_t xored = 0;
    for (const std::uint64_t hash : hashes) {
        sum += hash;
        xored ^= hash;
    }
    std::ostringstream stream;
    stream.imbue(std::locale::classic());
    const std::uint64_t mixed_xor = mix64(xored);
    const std::uint64_t rotated = (mixed_xor << 17) | (mixed_xor >> 47);
    stream << std::hex << std::setw(16) << std::setfill('0')
           << mix64(sum ^ rotated);
    return stream.str();
}

}  // namespace poisson_stream
