#include "addrnorm/address_normalizer.hpp"

#include <cstdint>
#include <iostream>
#include <string>
#include <string_view>

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool condition, const std::string& message) {
    ++g_checks;
    if (!condition) {
        ++g_failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

using addrnorm::ErrorCode;
using addrnorm::Family;
using addrnorm::ParsedAddress;

ParsedAddress parse(const std::string& input) {
    ParsedAddress address;
    addrnorm::parse_address(input, address);
    return address;
}

void expect_valid(const std::string& input,
                  Family expected_family,
                  const std::string& expected_canonical) {
    ParsedAddress address = parse(input);
    check(address.error.code == ErrorCode::None,
          "expected valid " + input + " but got " + address.error.code_name +
              ": " + address.error.message);
    check(address.family == expected_family,
          input + " family=" + addrnorm::family_name(address.family) +
              " expected " + addrnorm::family_name(expected_family));
    const std::string canonical = addrnorm::canonical_text(address);
    check(canonical == expected_canonical,
          input + " canonical=" + canonical + " expected " + expected_canonical);
}

void expect_error(const std::string& input, ErrorCode expected_code) {
    ParsedAddress address = parse(input);
    check(address.error.code == expected_code,
          input + " error=" + address.error.code_name +
              " expected " + addrnorm::error_code_name(expected_code));
    check(address.family == Family::Unknown, input + " invalid address family stays unknown");
}

void expect_same_identity(const std::string& first, const std::string& second) {
    ParsedAddress a = parse(first);
    ParsedAddress b = parse(second);
    std::uint8_t ka[17]{};
    std::uint8_t kb[17]{};
    const std::size_t la = addrnorm::write_identity_key(a, ka);
    const std::size_t lb = addrnorm::write_identity_key(b, kb);
    check(la == lb && std::string_view(reinterpret_cast<const char*>(ka), la) ==
                          std::string_view(reinterpret_cast<const char*>(kb), lb),
          first + " and " + second + " must share identity");
}

void expect_different_identity(const std::string& first, const std::string& second) {
    ParsedAddress a = parse(first);
    ParsedAddress b = parse(second);
    std::uint8_t ka[17]{};
    std::uint8_t kb[17]{};
    const std::size_t la = addrnorm::write_identity_key(a, ka);
    const std::size_t lb = addrnorm::write_identity_key(b, kb);
    check(la != lb ||
              std::string_view(reinterpret_cast<const char*>(ka), la) !=
                  std::string_view(reinterpret_cast<const char*>(kb), lb),
          first + " and " + second + " must have distinct identities");
}

void test_ipv4() {
    expect_valid("127.0.0.1", Family::IPv4, "127.0.0.1");
    expect_valid("0.0.0.0", Family::IPv4, "0.0.0.0");
    expect_valid("255.255.255.255", Family::IPv4, "255.255.255.255");
    expect_valid("192.0.2.1", Family::IPv4, "192.0.2.1");

    expect_error("", ErrorCode::EmptyInput);
    expect_error("192.168.001.1", ErrorCode::IPv4LeadingZero);
    expect_error("0177.0.0.1", ErrorCode::IPv4LeadingZero);
    expect_error("00.0.0.1", ErrorCode::IPv4LeadingZero);
    expect_error("0x7f.0.0.1", ErrorCode::IPv4InvalidCharacter);
    expect_error("192.168.1.256", ErrorCode::IPv4OctetOutOfRange);
    expect_error("256.0.0.1", ErrorCode::IPv4OctetOutOfRange);
    expect_error("192.168.1", ErrorCode::IPv4TooShort);
    expect_error("1", ErrorCode::IPv4TooShort);
    expect_error("192.168..1", ErrorCode::IPv4EmptyField);
    expect_error("192.168.1.", ErrorCode::IPv4EmptyField);
    expect_error("192.168.1.2.3", ErrorCode::IPv4TooLong);
    expect_error(" 1.2.3.4", ErrorCode::IPv4InvalidCharacter);
    expect_error("1.2.3.4 ", ErrorCode::IPv4InvalidCharacter);
    expect_error("1.2.3.4\n", ErrorCode::IPv4InvalidCharacter);
    expect_error("1.2.3.4/", ErrorCode::IPv4InvalidCharacter);
}

void test_ipv6_canonical() {
    expect_valid("2001:db8:0:0:0:0:0:1", Family::IPv6, "2001:db8::1");
    expect_valid("2001:db8::1", Family::IPv6, "2001:db8::1");
    expect_valid("2001:db8::", Family::IPv6, "2001:db8::");
    expect_valid("::", Family::IPv6, "::");
    expect_valid("0:0:0:0:0:0:0:1", Family::IPv6, "::1");
    expect_valid("::1", Family::IPv6, "::1");
    expect_valid("1:2:3:4:5:6:7:8", Family::IPv6, "1:2:3:4:5:6:7:8");
    expect_valid("2001:DB8::ABCD", Family::IPv6, "2001:db8::abcd");
    expect_valid("2001:0db8:0000:0000:0000:0000:0000:0001",
                 Family::IPv6, "2001:db8::1");
    expect_valid("1:0:0:0:0:0:0:1", Family::IPv6, "1::1");
    expect_valid("1:0:0:0:0:0:1:0", Family::IPv6, "1::1:0");
    expect_valid("1:0:0:0:0:1:0:0", Family::IPv6, "1::1:0:0");
    expect_valid("0:0:1:0:0:0:0:1", Family::IPv6, "0:0:1::1");
    expect_valid("0:0:0:1:0:0:0:1", Family::IPv6, "::1:0:0:0:1");
    expect_valid("1:1:0:0:0:0:0:1", Family::IPv6, "1:1::1");
    expect_valid("0:0:0:0:0:0:1:1", Family::IPv6, "::1:1");
    expect_valid("2001:db8:0:0:1:0:0:1", Family::IPv6, "2001:db8::1:0:0:1");
}

void test_ipv6_errors() {
    expect_error("1:2:3:4:5:6:7:8:9", ErrorCode::IPv6TooManyGroups);
    expect_error("1::2:3:4:5:6:7:8", ErrorCode::IPv6CompressionEmpty);
    expect_error("1:2:3:4:5:6:7:8::", ErrorCode::IPv6CompressionEmpty);
    expect_error("1::2::3", ErrorCode::IPv6MultipleCompression);
    expect_error(":::1", ErrorCode::IPv6EmptyGroup);
    expect_error("1:::2", ErrorCode::IPv6EmptyGroup);
    expect_error("2001:db8::10000", ErrorCode::IPv6GroupTooLong);
    expect_error("2001:db8::gggg", ErrorCode::IPv6InvalidHex);
    expect_error("12345::1", ErrorCode::IPv6GroupTooLong);
    expect_error("2001:db8::/32", ErrorCode::IPv6InvalidHex);
    expect_error("[::1]:80", ErrorCode::IPv6InvalidHex);
    expect_error("::1%", ErrorCode::ZoneEmpty);
    expect_error("%eth0", ErrorCode::UnexpectedCharacter);
}

void test_mapped_and_embedded() {
    expect_valid("::ffff:192.0.2.1", Family::IPv4Mapped, "::ffff:192.0.2.1");
    expect_valid("::ffff:c000:201", Family::IPv4Mapped, "::ffff:192.0.2.1");
    expect_valid("::FFFF:192.0.2.1", Family::IPv4Mapped, "::ffff:192.0.2.1");
    expect_valid("0:0:0:0:0:ffff:192.0.2.1", Family::IPv4Mapped,
                 "::ffff:192.0.2.1");
    expect_valid("::ffff:0:0", Family::IPv4Mapped, "::ffff:0.0.0.0");
    expect_valid("::ffff:0.0.0.0", Family::IPv4Mapped, "::ffff:0.0.0.0");
    expect_valid("0:0:0:0:0:ffff:0:0", Family::IPv4Mapped,
                 "::ffff:0.0.0.0");
    expect_valid("::ffff:255.255.255.255", Family::IPv4Mapped,
                 "::ffff:255.255.255.255");

    // IPv4-compatible and other embedded IPv4 suffixes are ordinary IPv6.
    expect_valid("::192.0.2.1", Family::IPv6, "::c000:201");
    expect_valid("2001:db8::192.0.2.1", Family::IPv6, "2001:db8::c000:201");
    expect_valid("::ffff:0:192.0.2.1", Family::IPv6, "::ffff:0:c000:201");

    expect_error("::ffff:192.0.2.256", ErrorCode::IPv4OctetOutOfRange);
    expect_error("::ffff:1.2.3", ErrorCode::IPv4TooShort);
    expect_error("::ffff:1.2.3.4.5", ErrorCode::IPv4TooLong);
    expect_error("::ffff:001.2.3.4", ErrorCode::IPv4LeadingZero);
}

void test_zones() {
    expect_valid("fe80::1%eth0", Family::IPv6, "fe80::1%eth0");
    expect_valid("fe80::1%ETH0", Family::IPv6, "fe80::1%ETH0");
    expect_valid("fe80::%eth0", Family::IPv6, "fe80::%eth0");
    expect_valid("::%eth0", Family::IPv6, "::%eth0");
    expect_valid("::ffff:192.0.2.1%eth0", Family::IPv4Mapped,
                 "::ffff:192.0.2.1%eth0");

    std::string zone0 = "fe80::1%eth0";
    std::string zone1 = "fe80::1%eth1";
    ParsedAddress a;
    ParsedAddress b;
    addrnorm::parse_address(zone0, a);
    addrnorm::parse_address(zone1, b);
    check(a.has_zone && a.zone_text == "eth0", "zone view is preserved");
    check(b.zone_text == "eth1", "second parse does not reuse zone state");
    check(addrnorm::canonical_text(a) != addrnorm::canonical_text(b),
          "zones participate in canonical identity text");
    expect_same_identity("fe80::1%eth0", "FE80:0:0:0:0:0:0:1%eth0");
}

void test_identity_is_family_aware() {
    expect_same_identity("2001:db8:0:0:0:0:0:1", "2001:db8::1");
    expect_same_identity("::ffff:c000:201", "::ffff:192.0.2.1");
    expect_different_identity("192.0.2.1", "::ffff:192.0.2.1");
    expect_different_identity("::192.0.2.1", "::ffff:192.0.2.1");
    expect_different_identity("2001:db8::1", "2001:db8::2");

    ParsedAddress ipv4 = parse("192.0.2.1");
    ParsedAddress mapped = parse("::ffff:192.0.2.1");
    std::uint8_t key4[17]{};
    std::uint8_t keym[17]{};
    check(addrnorm::write_identity_key(ipv4, key4) == 5, "IPv4 key length is 5");
    check(addrnorm::write_identity_key(mapped, keym) == 17, "IPv6 key length is 17");
    check(key4[0] == static_cast<std::uint8_t>(Family::IPv4), "IPv4 key tag");
    check(keym[0] == static_cast<std::uint8_t>(Family::IPv4Mapped), "mapped key tag");
    check(key4[1] == 192 && key4[4] == 1, "IPv4 key bytes");
    check(keym[15] == 2 && keym[16] == 1, "mapped key final bytes");
}

void test_consecutive_calls_and_json() {
    const std::string inputs[] = {
        "192.168.1.1",
        "2001:0db8:0:0:0:0:0:1",
        "::ffff:10.0.0.1",
        "bad:::address",
        "10.0.0.1",
        "2001:db8::abcd",
    };
    const std::string expected[] = {
        "192.168.1.1",
        "2001:db8::1",
        "::ffff:10.0.0.1",
        "",
        "10.0.0.1",
        "2001:db8::abcd",
    };
    for (std::size_t i = 0; i < std::size(inputs); ++i) {
        ParsedAddress address = parse(inputs[i]);
        if (i == 3) {
            check(address.error.code != ErrorCode::None, "alternating invalid call stays invalid");
        } else {
            check(addrnorm::canonical_text(address) == expected[i],
                  "consecutive call " + inputs[i] + " result matches per-item reference");
        }
    }

    ParsedAddress address = parse("2001:DB8::0001");
    std::string json;
    addrnorm::append_record_json(json, 7, "2001:DB8::0001", address, true);
    check(json.find("\"index\":7") != std::string::npos, "json index");
    check(json.find("\"family\":\"ipv6\"") != std::string::npos, "json family");
    check(json.find("\"family_zh\":\"IPv6\"") != std::string::npos, "json Chinese family");
    check(json.find("\"canonical\":\"2001:db8::1\"") != std::string::npos, "json canonical");
    check(json.find("\"identity_status\":\"resolved\"") != std::string::npos,
          "json identity status");
    check(json.find("\"canonicalization_status\":\"normalized\"") != std::string::npos,
          "json normalization status");
    check(json.find("\"parse_error\":null") != std::string::npos, "json null error");
    check(json.find("\"input\":\"2001:DB8::0001\"") != std::string::npos, "json raw input");

    ParsedAddress bad = parse("192.168.1.256");
    std::string bad_json;
    addrnorm::append_record_json(bad_json, 9, "192.168.1.256", bad, false);
    check(bad_json.find("\"ok\":false") != std::string::npos, "invalid json ok");
    check(bad_json.find("\"family\":\"unknown\"") != std::string::npos, "invalid json family");
    check(bad_json.find("\"canonical\":null") != std::string::npos, "invalid canonical null");
    check(bad_json.find("\"identity_status\":\"invalid\"") != std::string::npos,
          "invalid identity status");
    check(bad_json.find("\"code\":\"ipv4_octet_out_of_range\"") != std::string::npos,
          "stable error code in json");
    check(bad_json.find("\"offset\":10") != std::string::npos, "error offset");
}

}  // namespace

int main() {
    test_ipv4();
    test_ipv6_canonical();
    test_ipv6_errors();
    test_mapped_and_embedded();
    test_zones();
    test_identity_is_family_aware();
    test_consecutive_calls_and_json();

    std::cout << "addrnorm tests: " << g_checks << " checks, " << g_failures
              << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
