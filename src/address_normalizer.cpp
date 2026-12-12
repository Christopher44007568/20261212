#include "addrnorm/address_normalizer.hpp"

#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>

namespace addrnorm {

namespace {

void set_error(ParsedAddress& address,
               ErrorCode code,
               std::size_t offset,
               const char* message) {
    address.family = Family::Unknown;
    address.error.code = code;
    address.error.code_name = error_code_name(code);
    address.error.message = message;
    address.error.offset = offset;
}

bool is_ascii_digit(char c) noexcept {
    return c >= '0' && c <= '9';
}

bool is_hex_digit(char c) noexcept {
    return is_ascii_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

int hex_value(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return c - 'A' + 10;
}

void append_decimal(std::string& output, std::uint32_t value) {
    char digits[12];
    std::size_t count = 0;
    do {
        digits[count++] = static_cast<char>('0' + value % 10);
        value /= 10;
    } while (value != 0 && count < sizeof(digits));
    while (count > 0) {
        output.push_back(digits[--count]);
    }
}

void append_hex_group(std::string& output, std::uint16_t group) {
    static constexpr char kHex[] = "0123456789abcdef";
    char digits[4];
    std::size_t count = 0;
    if (group == 0) {
        output.push_back('0');
        return;
    }
    while (group != 0 && count < sizeof(digits)) {
        digits[count++] = kHex[group & 0x0F];
        group = static_cast<std::uint16_t>(group >> 4);
    }
    while (count > 0) {
        output.push_back(digits[--count]);
    }
}

// Parses one strict decimal IPv4 octet.  IPv4 octets never accept leading
// zeroes, octal prefixes, hexadecimal prefixes, signs or whitespace.
bool parse_octet(std::string_view field,
                 std::size_t offset,
                 std::uint8_t& value,
                 ParsedAddress& address) {
    if (field.empty()) {
        set_error(address, ErrorCode::IPv4EmptyField, offset,
                  "IPv4 field must have at least one digit");
        return false;
    }

    for (std::size_t i = 0; i < field.size(); ++i) {
        if (!is_ascii_digit(field[i])) {
            set_error(address, ErrorCode::IPv4InvalidCharacter, offset + i,
                      "IPv4 octet contains a non-decimal character");
            return false;
        }
    }

    if (field.size() > 1 && field[0] == '0') {
        set_error(address, ErrorCode::IPv4LeadingZero, offset,
                  "IPv4 field has an octet with a leading zero");
        return false;
    }

    std::uint32_t numeric = 0;
    for (char c : field) {
        numeric = numeric * 10 + static_cast<std::uint32_t>(c - '0');
        if (numeric > 255) {
            set_error(address, ErrorCode::IPv4OctetOutOfRange, offset,
                      "IPv4 octet value is greater than 255");
            return false;
        }
    }
    value = static_cast<std::uint8_t>(numeric);
    return true;
}

bool parse_ipv4(std::string_view text,
                std::size_t base_offset,
                std::uint8_t octets[4],
                ParsedAddress& address) {
    std::size_t field_start = 0;
    int field_count = 0;

    for (std::size_t i = 0; i <= text.size(); ++i) {
        const bool at_end = (i == text.size());
        if (!at_end && text[i] != '.') continue;

        std::string_view field = text.substr(field_start, i - field_start);
        if (field_count >= 4) {
            if (field.empty()) {
                set_error(address, ErrorCode::IPv4EmptyField,
                          base_offset + field_start,
                          "IPv4 address has an empty trailing field");
            } else {
                set_error(address, ErrorCode::IPv4TooLong,
                          base_offset + field_start,
                          "IPv4 address has more than four fields");
            }
            return false;
        }

        if (!parse_octet(field, base_offset + field_start,
                         octets[field_count], address)) {
            return false;
        }
        ++field_count;

        if (at_end) break;
        field_start = i + 1;
    }

    if (field_count < 4) {
        set_error(address, ErrorCode::IPv4TooShort,
                  base_offset + text.size(),
                  "IPv4 address must contain exactly four octets");
        return false;
    }
    return true;
}

bool parse_hex_group(std::string_view field,
                     std::size_t offset,
                     std::uint16_t& value,
                     ParsedAddress& address) {
    if (field.empty()) {
        set_error(address, ErrorCode::IPv6EmptyGroup, offset,
                  "IPv6 colon-separated group is empty");
        return false;
    }
    if (field.size() > 4) {
        set_error(address, ErrorCode::IPv6GroupTooLong, offset,
                  "IPv6 group must contain at most four hexadecimal digits");
        return false;
    }

    std::uint32_t numeric = 0;
    for (std::size_t i = 0; i < field.size(); ++i) {
        if (!is_hex_digit(field[i])) {
            set_error(address, ErrorCode::IPv6InvalidHex, offset + i,
                      "IPv6 group contains a non-hexadecimal character");
            return false;
        }
        numeric = (numeric << 4) | static_cast<std::uint32_t>(hex_value(field[i]));
    }
    value = static_cast<std::uint16_t>(numeric);
    return true;
}

struct GroupToken {
    std::string_view text;
    std::size_t offset;
};

// Parses one non-compressed colon list.  The final token may be an embedded
// IPv4 address, which occupies two 16-bit groups.
bool parse_group_list(std::string_view text,
                      std::size_t base_offset,
                      bool final_may_be_ipv4,
                      std::uint16_t groups[8],
                      int& equivalent_groups,
                      ParsedAddress& address) {
    constexpr std::size_t kMaxTokens = 9;
    GroupToken tokens[kMaxTokens];
    std::size_t token_count = 0;
    std::size_t token_start = 0;

    for (std::size_t i = 0; i <= text.size(); ++i) {
        const bool at_end = (i == text.size());
        if (!at_end && text[i] != ':') continue;

        if (token_count == kMaxTokens) {
            set_error(address, ErrorCode::IPv6TooManyGroups,
                      base_offset + i, "IPv6 address has too many groups");
            return false;
        }
        tokens[token_count++] = {
            text.substr(token_start, i - token_start),
            base_offset + token_start,
        };
        if (at_end) break;
        token_start = i + 1;
    }

    equivalent_groups = 0;
    for (std::size_t token_index = 0; token_index < token_count; ++token_index) {
        const GroupToken& token = tokens[token_index];
        const bool is_final_token = (token_index + 1 == token_count);
        const bool contains_dot = token.text.find('.') != std::string_view::npos;

        if (contains_dot) {
            if (!is_final_token || !final_may_be_ipv4) {
                set_error(address, ErrorCode::IPv6EmbeddedIPv4Position,
                          token.offset,
                          "embedded IPv4 text must be the final IPv6 suffix");
                return false;
            }
            if (equivalent_groups + 2 > 8) {
                set_error(address, ErrorCode::IPv6TooManyGroups, token.offset,
                         "embedded IPv4 suffix expands beyond eight groups");
                return false;
            }
            std::uint8_t octets[4]{};
            if (!parse_ipv4(token.text, token.offset, octets, address)) {
                return false;
            }
            groups[equivalent_groups++] =
                static_cast<std::uint16_t>((octets[0] << 8) | octets[1]);
            groups[equivalent_groups++] =
                static_cast<std::uint16_t>((octets[2] << 8) | octets[3]);
            continue;
        }

        if (equivalent_groups >= 8) {
            set_error(address, ErrorCode::IPv6TooManyGroups, token.offset,
                      "IPv6 address has more than eight 16-bit groups");
            return false;
        }
        std::uint16_t group = 0;
        if (!parse_hex_group(token.text, token.offset, group, address)) {
            return false;
        }
        groups[equivalent_groups++] = group;
    }

    return true;
}

bool parse_ipv6(std::string_view text,
                ParsedAddress& address) {
    if (text.find(":::") != std::string_view::npos) {
        set_error(address, ErrorCode::IPv6EmptyGroup,
                  text.find(":::"), "IPv6 colon group is empty");
        return false;
    }

    int compression_count = 0;
    std::size_t first_compression = 0;
    std::size_t second_compression = 0;

    for (std::size_t i = 0; i + 1 < text.size(); ++i) {
        if (text[i] == ':' && text[i + 1] == ':') {
            ++compression_count;
            if (compression_count == 1) {
                first_compression = i;
            } else if (compression_count == 2) {
                second_compression = i;
            }
        }
    }

    if (compression_count > 1) {
        set_error(address, ErrorCode::IPv6MultipleCompression,
                  second_compression, "IPv6 address contains multiple '::'");
        return false;
    }

    std::uint16_t groups[8]{};

    if (compression_count == 0) {
        int equivalent_count = 0;
        if (!parse_group_list(text, 0, true, groups,
                              equivalent_count, address)) {
            return false;
        }
        if (equivalent_count < 8) {
            set_error(address, ErrorCode::IPv6MissingGroups, text.size(),
                      "IPv6 address must contain eight groups unless '::' is used");
            return false;
        }
        if (equivalent_count > 8) {
            set_error(address, ErrorCode::IPv6TooManyGroups, text.size(),
                      "IPv6 address contains more than eight groups");
            return false;
        }
        std::memcpy(address.groups, groups, sizeof(groups));
        return true;
    }

    const std::size_t compression = first_compression;
    const std::string_view prefix = text.substr(0, compression);
    const std::string_view suffix = text.substr(compression + 2);

    std::uint16_t prefix_groups[8]{};
    std::uint16_t suffix_groups[8]{};
    int prefix_count = 0;
    int suffix_count = 0;

    if (!prefix.empty() &&
        !parse_group_list(prefix, 0, false, prefix_groups,
                           prefix_count, address)) {
        return false;
    }
    if (!suffix.empty() &&
        !parse_group_list(suffix, compression + 2, true, suffix_groups,
                           suffix_count, address)) {
        return false;
    }

    const int explicit_count = prefix_count + suffix_count;
    if (explicit_count > 8) {
        set_error(address, ErrorCode::IPv6TooManyGroups, compression,
                  "compressed IPv6 address contains too many explicit groups");
        return false;
    }

    const int zero_count = 8 - explicit_count;
    if (zero_count < 1) {
        set_error(address, ErrorCode::IPv6CompressionEmpty, compression,
                  "'::' must expand to at least one zero group");
        return false;
    }

    int output_index = 0;
    for (int i = 0; i < prefix_count; ++i) {
        address.groups[output_index++] = prefix_groups[i];
    }
    for (int i = 0; i < zero_count; ++i) {
        address.groups[output_index++] = 0;
    }
    for (int i = 0; i < suffix_count; ++i) {
        address.groups[output_index++] = suffix_groups[i];
    }
    return output_index == 8;
}

}  // namespace

const char* error_code_name(ErrorCode code) noexcept {
    switch (code) {
        case ErrorCode::None: return "ok";
        case ErrorCode::EmptyInput: return "empty_input";
        case ErrorCode::UnexpectedCharacter: return "unexpected_character";
        case ErrorCode::IPv4LeadingZero: return "ipv4_leading_zero";
        case ErrorCode::IPv4InvalidCharacter: return "ipv4_invalid_character";
        case ErrorCode::IPv4EmptyField: return "ipv4_empty_field";
        case ErrorCode::IPv4OctetOutOfRange: return "ipv4_octet_out_of_range";
        case ErrorCode::IPv4TooShort: return "ipv4_too_short";
        case ErrorCode::IPv4TooLong: return "ipv4_too_long";
        case ErrorCode::IPv6EmptyGroup: return "ipv6_empty_group";
        case ErrorCode::IPv6GroupTooLong: return "ipv6_group_too_long";
        case ErrorCode::IPv6InvalidHex: return "ipv6_invalid_hex";
        case ErrorCode::IPv6TooManyGroups: return "ipv6_too_many_groups";
        case ErrorCode::IPv6MissingGroups: return "ipv6_missing_groups";
        case ErrorCode::IPv6MultipleCompression: return "ipv6_multiple_compression";
        case ErrorCode::IPv6CompressionEmpty: return "ipv6_compression_empty";
        case ErrorCode::IPv6EmbeddedIPv4Position: return "ipv6_embedded_ipv4_position";
        case ErrorCode::ZoneEmpty: return "zone_empty";
    }
    return "unknown_error";
}

const char* family_name(Family family) noexcept {
    switch (family) {
        case Family::IPv4: return "ipv4";
        case Family::IPv6: return "ipv6";
        case Family::IPv4Mapped: return "ipv4_mapped";
        case Family::Unknown: return "unknown";
    }
    return "unknown";
}

const char* family_zh_name(Family family) noexcept {
    switch (family) {
        case Family::IPv4: return "IPv4";
        case Family::IPv6: return "IPv6";
        case Family::IPv4Mapped: return "IPv4映射";
        case Family::Unknown: return "未知";
    }
    return "未知";
}

std::uint8_t family_code(Family family) noexcept {
    return static_cast<std::uint8_t>(family);
}

bool is_ipv4_mapped(const ParsedAddress& address) noexcept {
    return address.family == Family::IPv4Mapped;
}

bool parse_address(std::string_view input, ParsedAddress& result) {
    result = ParsedAddress{};

    if (input.empty()) {
        set_error(result, ErrorCode::EmptyInput, 0, "address is empty");
        return false;
    }

    std::string_view address_text = input;
    const std::size_t percent = input.find('%');
    if (percent != std::string_view::npos) {
        if (percent + 1 == input.size()) {
            set_error(result, ErrorCode::ZoneEmpty, percent + 1,
                      "IPv6 zone identifier must be non-empty");
            return false;
        }
        result.has_zone = true;
        result.zone_begin = percent + 1;
        result.zone_end = input.size();
        result.zone_text = input.substr(percent + 1);
        address_text = input.substr(0, percent);

        if (address_text.find(':') == std::string_view::npos) {
            set_error(result, ErrorCode::UnexpectedCharacter, percent,
                      "zone suffix is only valid for IPv6 addresses");
            return false;
        }
    }

    if (address_text.find(':') == std::string_view::npos) {
        result.family = Family::IPv4;
        if (!parse_ipv4(address_text, 0, result.ipv4_octets, result)) {
            return false;
        }
        return true;
    }

    result.family = Family::IPv6;
    if (!parse_ipv6(address_text, result)) {
        return false;
    }

    bool mapped = true;
    for (int i = 0; i < 5; ++i) {
        if (result.groups[i] != 0) mapped = false;
    }
    if (mapped && result.groups[5] == 0xFFFF) {
        result.family = Family::IPv4Mapped;
    }
    return true;
}

void append_canonical(const ParsedAddress& address, std::string& output) {
    if (address.family == Family::IPv4) {
        for (int i = 0; i < 4; ++i) {
            if (i != 0) output.push_back('.');
            append_decimal(output, address.ipv4_octets[i]);
        }
    } else if (address.family == Family::IPv4Mapped) {
        output += "::ffff:";
        const std::uint8_t octets[4] = {
            static_cast<std::uint8_t>(address.groups[6] >> 8),
            static_cast<std::uint8_t>(address.groups[6] & 0x00FF),
            static_cast<std::uint8_t>(address.groups[7] >> 8),
            static_cast<std::uint8_t>(address.groups[7] & 0x00FF),
        };
        for (int i = 0; i < 4; ++i) {
            if (i != 0) output.push_back('.');
            append_decimal(output, octets[i]);
        }
    } else if (address.family == Family::IPv6) {
        std::size_t best_start = 0;
        std::size_t best_length = 0;
        std::size_t run_start = 0;

        for (std::size_t i = 0; i <= 8; ++i) {
            if (i < 8 && address.groups[i] == 0) {
                if (i == 0 || address.groups[i - 1] != 0) run_start = i;
                continue;
            }
            const std::size_t run_length = i - run_start;
            if (run_length >= 2 && run_length > best_length) {
                best_start = run_start;
                best_length = run_length;
            }
            run_start = i;
        }

        const bool compress = best_length >= 2;
        const std::size_t compressed_end = best_start + best_length;
        for (std::size_t i = 0; i < 8; ++i) {
            if (compress && i >= best_start && i < compressed_end) {
                if (i == best_start) output += "::";
                continue;
            }
            if (!output.empty() && output.back() != ':') output.push_back(':');
            append_hex_group(output, address.groups[i]);
        }
    }

    if (address.has_zone && !address.zone_text.empty()) {
        output.push_back('%');
        output.append(address.zone_text);
    }
}

std::string canonical_text(const ParsedAddress& address) {
    std::string result;
    append_canonical(address, result);
    return result;
}

std::size_t write_identity_key(const ParsedAddress& address,
                               std::uint8_t key[17]) noexcept {
    if (address.family == Family::IPv4) {
        key[0] = family_code(Family::IPv4);
        std::memcpy(key + 1, address.ipv4_octets, 4);
        return 5;
    }
    if (address.family == Family::IPv6 || address.family == Family::IPv4Mapped) {
        key[0] = family_code(address.family);
        for (int i = 0; i < 8; ++i) {
            key[1 + i * 2] = static_cast<std::uint8_t>(address.groups[i] >> 8);
            key[2 + i * 2] = static_cast<std::uint8_t>(address.groups[i] & 0xFF);
        }
        return 17;
    }
    return 0;
}

void append_json_escaped(std::string& output, std::string_view text) {
    output.push_back('"');
    for (unsigned char c : text) {
        switch (c) {
            case '"': output += "\\\""; break;
            case '\\': output += "\\\\"; break;
            case '\b': output += "\\b"; break;
            case '\f': output += "\\f"; break;
            case '\n': output += "\\n"; break;
            case '\r': output += "\\r"; break;
            case '\t': output += "\\t"; break;
            default:
                if (c < 0x20) {
                    static constexpr char kHex[] = "0123456789abcdef";
                    output += "\\u00";
                    output.push_back(kHex[c >> 4]);
                    output.push_back(kHex[c & 0x0F]);
                } else {
                    output.push_back(static_cast<char>(c));
                }
        }
    }
    output.push_back('"');
}

void append_record_json(std::string& output,
                        std::size_t index,
                        std::string_view input,
                        const ParsedAddress& address,
                        bool include_input) {
    const bool valid = address.error.code == ErrorCode::None;
    std::string canonical;
    if (valid) append_canonical(address, canonical);

    std::uint8_t key[17]{};
    const std::size_t key_length = valid ? write_identity_key(address, key) : 0;
    std::string identity_hex;
    if (key_length != 0) {
        static constexpr char kHex[] = "0123456789abcdef";
        identity_hex.reserve(key_length * 2);
        for (std::size_t i = 0; i < key_length; ++i) {
            identity_hex.push_back(kHex[key[i] >> 4]);
            identity_hex.push_back(kHex[key[i] & 0x0F]);
        }
    }

    output += '{';
    output += "\"index\":";
    output += std::to_string(index);
    output += ",\"ok\":";
    output += valid ? "true" : "false";
    output += ",\"family\":";
    append_json_escaped(output, family_name(address.family));
    output += ",\"address_family\":";
    append_json_escaped(output, family_name(address.family));
    output += ",\"family_zh\":";
    append_json_escaped(output, family_zh_name(address.family));
    output += ",\"family_code\":";
    output += std::to_string(family_code(address.family));

    if (address.family == Family::IPv4) {
        output += ",\"ip_version\":4";
    } else if (address.family == Family::IPv6 ||
               address.family == Family::IPv4Mapped) {
        output += ",\"ip_version\":6";
    } else {
        output += ",\"ip_version\":null";
    }

    output += ",\"canonical\":";
    if (valid) append_json_escaped(output, canonical);
    else output += "null";
    output += ",\"canonical_text\":";
    if (valid) append_json_escaped(output, canonical);
    else output += "null";

    output += ",\"identity_key_hex\":";
    if (!identity_hex.empty()) append_json_escaped(output, identity_hex);
    else output += "null";

    output += ",\"identity\":";
    if (valid) {
        output.push_back('"');
        output.append(family_name(address.family));
        output.push_back(':');
        output.append(canonical);
        output.push_back('"');
    } else {
        output += "null";
    }

    output += ",\"identity_status\":";
    append_json_escaped(output, valid ? "resolved" : "invalid");

    output += ",\"canonicalization_status\":";
    if (!valid) {
        append_json_escaped(output, "none");
    } else if (canonical == input) {
        append_json_escaped(output, "canonical");
    } else {
        append_json_escaped(output, "normalized");
    }

    output += ",\"ipv4_mapped\":";
    output += (address.family == Family::IPv4Mapped) ? "true" : "false";

    output += ",\"zone\":";
    if (address.has_zone) append_json_escaped(output, address.zone_text);
    else output += "null";

    output += ",\"parse_error\":";
    if (valid) {
        output += "null";
    } else {
        output += '{';
        output += "\"code\":";
        append_json_escaped(output, address.error.code_name);
        output += ",\"message\":";
        append_json_escaped(output, address.error.message);
        output += ",\"offset\":";
        output += std::to_string(address.error.offset);
        output += '}';
    }

    if (include_input) {
        output += ",\"input\":";
        append_json_escaped(output, input);
    }
    output += '}';
}

CoreScratchInfo core_scratch_info() noexcept {
    return {sizeof(ParsedAddress), 0};
}

namespace {

struct CanonicalStackBuffer {
    char data[64]{};
    std::size_t length = 0;

    void put(char c) { data[length++] = c; }

    void append_literal(const char* text) {
        while (*text != '\0') put(*text++);
    }

    void append_decimal(std::uint32_t value) {
        char digits[12];
        std::size_t count = 0;
        do {
            digits[count++] = static_cast<char>('0' + value % 10);
            value /= 10;
        } while (value != 0);
        while (count > 0) put(digits[--count]);
    }

    void append_hex_group(std::uint16_t group) {
        static constexpr char kHex[] = "0123456789abcdef";
        if (group == 0) {
            put('0');
            return;
        }
        char digits[4];
        std::size_t count = 0;
        while (group != 0) {
            digits[count++] = kHex[group & 0x0F];
            group = static_cast<std::uint16_t>(group >> 4);
        }
        while (count > 0) put(digits[--count]);
    }
};

[[maybe_unused]] bool parse_fast_colon_list(std::string_view text,
                           std::size_t base_offset,
                           bool final_may_be_ipv4,
                           std::uint16_t groups[8],
                           int& equivalent_count,
                           FastOutcome& outcome) {
    std::size_t token_start = 0;
    for (std::size_t i = 0; i <= text.size(); ++i) {
        if (i < text.size() && text[i] != ':') continue;

        std::string_view token = text.substr(token_start, i - token_start);
        const std::size_t token_offset = base_offset + token_start;
        if (token.empty()) {
            outcome.family = Family::Unknown;
            outcome.code = ErrorCode::IPv6EmptyGroup;
            outcome.offset = token_offset;
            return false;
        }

        if (token.find('.') != std::string_view::npos) {
            if (!final_may_be_ipv4 || i != text.size()) {
                outcome.family = Family::Unknown;
                outcome.code = ErrorCode::IPv6EmbeddedIPv4Position;
                outcome.offset = token_offset;
                return false;
            }
            ParsedAddress error_sink;
            std::uint8_t octets[4]{};
            if (!parse_ipv4(token, token_offset, octets, error_sink)) {
                outcome.family = Family::Unknown;
                outcome.code = error_sink.error.code;
                outcome.offset = error_sink.error.offset;
                return false;
            }
            if (equivalent_count + 2 > 8) {
                outcome.code = ErrorCode::IPv6TooManyGroups;
                outcome.offset = token_offset;
                return false;
            }
            groups[equivalent_count++] =
                static_cast<std::uint16_t>((octets[0] << 8) | octets[1]);
            groups[equivalent_count++] =
                static_cast<std::uint16_t>((octets[2] << 8) | octets[3]);
        } else {
            if (token.size() > 4) {
                outcome.code = ErrorCode::IPv6GroupTooLong;
                outcome.offset = token_offset;
                return false;
            }
            std::uint32_t numeric = 0;
            for (std::size_t j = 0; j < token.size(); ++j) {
                if (!is_hex_digit(token[j])) {
                    outcome.code = ErrorCode::IPv6InvalidHex;
                    outcome.offset = token_offset + j;
                    return false;
                }
                numeric = (numeric << 4) | static_cast<std::uint32_t>(hex_value(token[j]));
            }
            if (equivalent_count >= 8) {
                outcome.code = ErrorCode::IPv6TooManyGroups;
                outcome.offset = token_offset;
                return false;
            }
            groups[equivalent_count++] = static_cast<std::uint16_t>(numeric);
        }

        if (i == text.size()) break;
        token_start = i + 1;
    }
    return true;
}

void render_fast_ipv6(const std::uint16_t groups[8],
                      Family family,
                      CanonicalStackBuffer& buffer) {
    if (family == Family::IPv4Mapped) {
        buffer.append_literal("::ffff:");
        const std::uint8_t octets[4] = {
            static_cast<std::uint8_t>(groups[6] >> 8),
            static_cast<std::uint8_t>(groups[6] & 0x00FF),
            static_cast<std::uint8_t>(groups[7] >> 8),
            static_cast<std::uint8_t>(groups[7] & 0x00FF),
        };
        for (int i = 0; i < 4; ++i) {
            if (i != 0) buffer.put('.');
            buffer.append_decimal(octets[i]);
        }
        return;
    }

    std::size_t best_start = 0;
    std::size_t best_length = 0;
    std::size_t run_start = 0;
    for (std::size_t i = 0; i <= 8; ++i) {
        if (i < 8 && groups[i] == 0) {
            if (i == 0 || groups[i - 1] != 0) run_start = i;
            continue;
        }
        const std::size_t run_length = i - run_start;
        if (run_length >= 2 && run_length > best_length) {
            best_start = run_start;
            best_length = run_length;
        }
        run_start = i;
    }

    const bool compress = best_length >= 2;
    const std::size_t compressed_end = best_start + best_length;
    for (std::size_t i = 0; i < 8; ++i) {
        if (compress && i >= best_start && i < compressed_end) {
            if (i == best_start) buffer.append_literal("::");
            continue;
        }
        if (buffer.length != 0 && buffer.data[buffer.length - 1] != ':') {
            buffer.put(':');
        }
        buffer.append_hex_group(groups[i]);
    }
}

// Single-pass strict IPv6 decoder used by the throughput path.  It stores
// explicit groups in encounter order and records where '::' occurred so the
// zero expansion can be placed after the complete address is scanned.
bool parse_fast_ipv6_online(std::string_view input,
                             std::uint16_t groups[8],
                             FastOutcome& outcome) {
    const char* text = input.data();
    const std::size_t size = input.size();
    std::uint16_t explicit_groups[8]{};
    int explicit_count = 0;
    int compression_at = -1;
    int compression_count = 0;
    std::size_t compression_offset = 0;
    std::size_t position = 0;

    while (position <= size) {
        const std::size_t token_start = position;
        std::size_t token_end = position;
        while (token_end < size && text[token_end] != ':') ++token_end;
        std::string_view token(text + token_start, token_end - token_start);

        if (!token.empty()) {
            if (token.find('.') != std::string_view::npos) {
                if (token_end != size) {
                    outcome.code = ErrorCode::IPv6EmbeddedIPv4Position;
                    outcome.offset = token_start;
                    return false;
                }
                ParsedAddress error_sink;
                std::uint8_t octets[4]{};
                if (!parse_ipv4(token, token_start, octets, error_sink)) {
                    outcome.code = error_sink.error.code;
                    outcome.offset = error_sink.error.offset;
                    return false;
                }
                if (explicit_count + 2 > 8) {
                    outcome.code = ErrorCode::IPv6TooManyGroups;
                    outcome.offset = token_start;
                    return false;
                }
                explicit_groups[explicit_count++] =
                    static_cast<std::uint16_t>((octets[0] << 8) | octets[1]);
                explicit_groups[explicit_count++] =
                    static_cast<std::uint16_t>((octets[2] << 8) | octets[3]);
            } else {
                if (token.size() > 4) {
                    outcome.code = ErrorCode::IPv6GroupTooLong;
                    outcome.offset = token_start;
                    return false;
                }
                std::uint32_t numeric = 0;
                for (std::size_t i = 0; i < token.size(); ++i) {
                    if (!is_hex_digit(token[i])) {
                        outcome.code = ErrorCode::IPv6InvalidHex;
                        outcome.offset = token_start + i;
                        return false;
                    }
                    numeric = (numeric << 4) |
                              static_cast<std::uint32_t>(hex_value(token[i]));
                }
                if (explicit_count >= 8) {
                    outcome.code = ErrorCode::IPv6TooManyGroups;
                    outcome.offset = token_start;
                    return false;
                }
                explicit_groups[explicit_count++] =
                    static_cast<std::uint16_t>(numeric);
            }
        }

        if (token_end == size) break;

        std::size_t run_end = token_end;
        while (run_end < size && text[run_end] == ':') ++run_end;
        const std::size_t run_length = run_end - token_end;
        if (run_length >= 3) {
            outcome.code = ErrorCode::IPv6EmptyGroup;
            outcome.offset = token_end;
            return false;
        }

        if (run_length == 2) {
            ++compression_count;
            if (compression_count > 1) {
                outcome.code = ErrorCode::IPv6MultipleCompression;
                outcome.offset = token_end;
                return false;
            }
            compression_at = explicit_count;
            compression_offset = token_end;
            position = run_end;
            if (position == size) break;
            continue;
        }

        if (token.empty()) {
            outcome.code = ErrorCode::IPv6EmptyGroup;
            outcome.offset = token_start;
            return false;
        }
        position = run_end;
        if (position == size) {
            outcome.code = ErrorCode::IPv6EmptyGroup;
            outcome.offset = size;
            return false;
        }
    }

    if (compression_count == 0) {
        if (explicit_count != 8) {
            outcome.code = ErrorCode::IPv6MissingGroups;
            outcome.offset = size;
            return false;
        }
        std::memcpy(groups, explicit_groups, sizeof(explicit_groups));
        return true;
    }

    const int zero_count = 8 - explicit_count;
    if (zero_count < 1) {
        outcome.code = ErrorCode::IPv6CompressionEmpty;
        outcome.offset = compression_offset;
        return false;
    }

    int output_index = 0;
    for (int i = 0; i < compression_at; ++i) {
        groups[output_index++] = explicit_groups[i];
    }
    for (int i = 0; i < zero_count; ++i) groups[output_index++] = 0;
    for (int i = compression_at; i < explicit_count; ++i) {
        groups[output_index++] = explicit_groups[i];
    }
    return output_index == 8;
}

}  // namespace

bool normalize_canonical_fast(std::string_view input,
                              std::string& output,
                              FastOutcome& outcome) {
    outcome = FastOutcome{};
    if (input.empty()) {
        outcome.code = ErrorCode::EmptyInput;
        return false;
    }

    // Zone syntax is rare in the throughput corpus.  The general parser has
    // the complete zone semantics and is already differentially checked.
    if (std::memchr(input.data(), '%', input.size()) != nullptr) {
        ParsedAddress address;
        if (!parse_address(input, address)) {
            outcome.family = address.family;
            outcome.code = address.error.code;
            outcome.offset = address.error.offset;
            return false;
        }
        append_canonical(address, output);
        outcome.family = address.family;
        return true;
    }

    if (std::memchr(input.data(), ':', input.size()) == nullptr) {
        ParsedAddress error_sink;
        std::uint8_t octets[4]{};
        if (!parse_ipv4(input, 0, octets, error_sink)) {
            outcome.code = error_sink.error.code;
            outcome.offset = error_sink.error.offset;
            return false;
        }
        CanonicalStackBuffer buffer;
        for (int i = 0; i < 4; ++i) {
            if (i != 0) buffer.put('.');
            buffer.append_decimal(octets[i]);
        }
        output.append(buffer.data, buffer.length);
        outcome.family = Family::IPv4;
        return true;
    }

    std::uint16_t groups[8]{};
    Family family = Family::IPv6;
    if (!parse_fast_ipv6_online(input, groups, outcome)) {
        return false;
    }

    bool mapped = true;
    for (int i = 0; i < 5; ++i) {
        if (groups[i] != 0) mapped = false;
    }
    if (mapped && groups[5] == 0xFFFF) family = Family::IPv4Mapped;

    CanonicalStackBuffer buffer;
    render_fast_ipv6(groups, family, buffer);
    output.append(buffer.data, buffer.length);
    outcome.family = family;
    return true;
}

}  // namespace addrnorm
