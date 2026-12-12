#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace addrnorm {

// The three address families required by the task.  IPv4-mapped IPv6
// addresses are kept as a distinct family even though their wire bytes are
// inside the IPv6 address space.
enum class Family : std::uint8_t {
    Unknown = 0,
    IPv4 = 1,
    IPv6 = 2,
    IPv4Mapped = 3,
};

enum class ErrorCode : std::uint16_t {
    None = 0,
    EmptyInput,
    UnexpectedCharacter,
    IPv4LeadingZero,
    IPv4InvalidCharacter,
    IPv4EmptyField,
    IPv4OctetOutOfRange,
    IPv4TooShort,
    IPv4TooLong,
    IPv6EmptyGroup,
    IPv6GroupTooLong,
    IPv6InvalidHex,
    IPv6TooManyGroups,
    IPv6MissingGroups,
    IPv6MultipleCompression,
    IPv6CompressionEmpty,
    IPv6EmbeddedIPv4Position,
    ZoneEmpty,
};

struct ParseError {
    ErrorCode code = ErrorCode::None;
    const char* code_name = "ok";
    const char* message = "";
    std::size_t offset = 0;
};

const char* error_code_name(ErrorCode code) noexcept;

// Fixed-size parsed representation.  The parser does not allocate.  Zone and
// raw text are views into the caller-owned input and remain valid until the
// caller formats or serializes the record.
struct ParsedAddress {
    Family family = Family::Unknown;

    // For Family::IPv4 this stores the four decimal octets.  For IPv6 and
    // IPv4Mapped this stores the eight RFC 5952 16-bit groups in order.
    std::uint16_t groups[8]{};
    std::uint8_t ipv4_octets[4]{};

    bool has_zone = false;
    std::size_t zone_begin = 0;
    std::size_t zone_end = 0;
    std::string_view zone_text;

    ParseError error;
};

// Parse one address.  Returns true exactly for a supported IPv4, IPv6 or
// IPv4-mapped address.  On failure ParsedAddress::error describes the stable
// category and a byte offset in the input.
bool parse_address(std::string_view input, ParsedAddress& result);

// Append the RFC 5952 / Go netip-compatible canonical text, including the
// preserved non-empty zone suffix when present.
void append_canonical(const ParsedAddress& address, std::string& output);

// Convenience wrapper used by tests and the Python-facing examples.
std::string canonical_text(const ParsedAddress& address);

const char* family_name(Family family) noexcept;
const char* family_zh_name(Family family) noexcept;
std::uint8_t family_code(Family family) noexcept;
bool is_ipv4_mapped(const ParsedAddress& address) noexcept;

// Build the family-qualified binary identity.  The tag prevents an IPv4
// address and an IPv4-mapped IPv6 address from sharing an identity.
// Returns the number of bytes written (5 for IPv4, 17 for IPv6/mapped).
std::size_t write_identity_key(const ParsedAddress& address,
                               std::uint8_t key[17]) noexcept;

void append_json_escaped(std::string& output, std::string_view text);

// Stable one-record JSON serializer used by the CLI.  It writes directly into
// output so the hot CLI path can reuse one string buffer across records.
void append_record_json(std::string& output,
                        std::size_t index,
                        std::string_view input,
                        const ParsedAddress& address,
                        bool include_input);

struct CoreScratchInfo {
    std::size_t parsed_address_bytes;
    std::size_t per_call_heap_bytes;
};

struct FastOutcome {
    Family family = Family::Unknown;
    ErrorCode code = ErrorCode::None;
    std::size_t offset = 0;
};

// High-throughput canonicalization path used by batch benchmarks and the
// canonical line mode.  On success it appends exactly the canonical text (no
// newline) to output and returns code == None.  On failure output is left
// unchanged and outcome carries the stable error category.  The fast path
// implements the same strict IPv4/IPv6/mapped rules as parse_address; zone
// suffixes use the fully general parser/formatter.
bool normalize_canonical_fast(std::string_view input,
                              std::string& output,
                              FastOutcome& outcome);

// The normalization kernel is intentionally stateless and allocation-free
// apart from the caller's output text buffer.
CoreScratchInfo core_scratch_info() noexcept;

}  // namespace addrnorm
