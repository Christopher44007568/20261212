#include "cidr_rules.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using cidr::Diagnostic;
using cidr::FastMatch;
using cidr::parse_ipv4;
using cidr::QueryResult;
using cidr::RuleSet;
using cidr::RuleSpec;
using cidr::UpdateSpec;

namespace {

int checks = 0;

void check(bool condition, const std::string& message) {
    ++checks;
    if (!condition) {
        std::fprintf(stderr, "CHECK FAILED: %s\n", message.c_str());
        std::abort();
    }
}

uint32_t mask_for(int length) {
    return length == 0 ? 0u : UINT32_MAX << (32 - length);
}

std::string ip_text(uint32_t value) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%u.%u.%u.%u",
                  (value >> 24) & 0xffu, (value >> 16) & 0xffu,
                  (value >> 8) & 0xffu, value & 0xffu);
    return buffer;
}

uint32_t ipv4_value(const std::string& text) {
    uint32_t value = 0;
    std::string code;
    std::string message;
    check(parse_ipv4(text, value, code, message), "test address parses: " + text);
    return value;
}

RuleSpec make_rule(const std::string& id, const std::string& prefix, int64_t version = 1) {
    RuleSpec spec;
    spec.id = id;
    spec.prefix = prefix;
    spec.version = version;
    return spec;
}

struct ReferenceRule {
    std::string id;
    uint32_t network;
    int length;
    int64_t version;
    uint64_t sequence;
};

bool reference_better(const ReferenceRule& left, const ReferenceRule& right) {
    if (left.length != right.length) return left.length > right.length;
    if (left.version != right.version) return left.version > right.version;
    return left.sequence > right.sequence;
}

int reference_lookup(const std::vector<ReferenceRule>& rules, uint32_t address) {
    int best = -1;
    for (int i = 0; i < static_cast<int>(rules.size()); ++i) {
        const ReferenceRule& rule = rules[i];
        if ((address & mask_for(rule.length)) != rule.network) continue;
        if (best < 0 || reference_better(rules[i], rules[best])) best = i;
    }
    return best;
}

void test_boundaries_and_priority() {
    RuleSet ruleset({
        make_rule("default", "0.0.0.0/0", 1),
        make_rule("eight", "10.0.0.0/8", 1),
        make_rule("sixteen", "10.1.0.0/16", 2),
        make_rule("twentyfour", "192.168.1.0/24", 1),
        make_rule("host", "192.168.1.7/32", 4),
        make_rule("host-bits", "1.2.3.4/0", 2),
        make_rule("empty", "", 1),
        make_rule("bad-length", "10.0.0.0/33", 1),
    });

    std::vector<Diagnostic> errors;
    RuleSet diagnosed;
    std::vector<RuleSpec> specs = {
        make_rule("good", "0.0.0.0/0"),
        make_rule("empty", ""),
        make_rule("bad", "10.0.0.0/99"),
    };
    diagnosed.replace_rules(std::move(specs), &errors);
    check(errors.size() == 2, "two invalid rules are diagnosed");
    check(diagnosed.stats().valid_rule_count == 1, "only valid rules count");

    struct Expected { std::string address; std::string id; int length; int64_t version; };
    const Expected expected[] = {
        {"0.0.0.0", "host-bits", 0, 2},
        {"255.255.255.255", "host-bits", 0, 2},
        {"8.8.8.8", "host-bits", 0, 2},
        {"10.2.3.4", "eight", 8, 1},
        {"10.1.2.3", "sixteen", 16, 2},
        {"192.168.1.1", "twentyfour", 24, 1},
        {"192.168.1.7", "host", 32, 4},
        {"192.168.1.8", "twentyfour", 24, 1},
    };

    for (const Expected& item : expected) {
        QueryResult result = ruleset.query(item.address);
        check(result.match.matched, "expected match for " + item.address);
        check(result.match.rule_id == item.id,
              item.address + " winner " + result.match.rule_id + " != " + item.id);
        check(result.match.prefix_length == item.length, "prefix length for " + item.address);
        check(result.match.rule_version == item.version, "version for " + item.address);
    }

    for (const std::string bad : {"", "256.1.1.1", "1.2.3", "1.2.3.4.5", "10.0.0.0/8"}) {
        QueryResult result = ruleset.query(bad);
        check(!result.valid_address && !result.error.code.empty(), "invalid query: " + bad);
    }
}

void test_order_independence_and_updates() {
    std::vector<RuleSpec> forward = {
        make_rule("a32", "203.0.113.9/32", 1),
        make_rule("a24", "203.0.113.0/24", 1),
        make_rule("a16", "203.0.0.0/16", 1),
        make_rule("a8", "203.0.0.0/8", 1),
        make_rule("a0", "0.0.0.0/0", 1),
    };
    std::vector<RuleSpec> reversed(forward.rbegin(), forward.rend());
    RuleSet first(forward);
    RuleSet second(reversed);

    for (uint32_t address : {ipv4_value("203.0.113.9"), ipv4_value("203.0.113.10"),
                             ipv4_value("203.1.2.3"), ipv4_value("8.8.8.8")}) {
        FastMatch left;
        FastMatch right;
        check(first.lookup_fast(address, left), "forward match");
        check(second.lookup_fast(address, right), "reverse match");
        check(left.rule_id != nullptr && right.rule_id != nullptr &&
                  *left.rule_id == *right.rule_id,
              "order-independent winner");
        check(left.prefix_length == right.prefix_length, "order-independent length");
    }

    RuleSet ruleset({
        make_rule("id-1", "0.0.0.0/0", 1),
        make_rule("id-2", "10.0.0.0/8", 1),
        make_rule("id-3", "10.1.0.0/16", 1),
    });
    const uint64_t version_before_empty = ruleset.store_version();
    const size_t count_before_empty = ruleset.rule_count();
    check(ruleset.query_batch({}).empty(), "empty query batch returns no results");
    check(ruleset.store_version() == version_before_empty, "empty query does not bump version");
    check(ruleset.rule_count() == count_before_empty, "empty query does not change count");

    UpdateSpec upsert;
    upsert.operation = UpdateSpec::Operation::Upsert;
    upsert.rule = make_rule("id-3", "10.1.2.0/24", 5);
    ruleset.apply_updates({upsert});
    QueryResult updated = ruleset.query("10.1.2.9");
    check(updated.match.rule_id == "id-3" && updated.match.prefix_length == 24 &&
              updated.match.rule_version == 5,
          "same identity update replaces old prefix/version");

    UpdateSpec delete_3;
    delete_3.operation = UpdateSpec::Operation::Delete;
    delete_3.id = "id-3";
    ruleset.apply_updates({delete_3});
    QueryResult after_delete = ruleset.query("10.1.2.9");
    check(after_delete.match.rule_id == "id-2" && after_delete.match.prefix_length == 8,
          "deleted longer rule does not resurrect");

    std::vector<UpdateSpec> empty_updates;
    ruleset.apply_updates(empty_updates);
    check(ruleset.store_version() == 3, "actual update batches advance version once");

    UpdateSpec delete_missing;
    delete_missing.operation = UpdateSpec::Operation::Delete;
    delete_missing.id = "never-existed";
    const uint64_t version_before_missing_delete = ruleset.store_version();
    ruleset.apply_updates({delete_missing});
    check(ruleset.store_version() == version_before_missing_delete,
          "deleting a missing id is a no-op state transition");

    // Re-adding a deleted identity is an explicit new current rule, not a stale index entry.
    UpdateSpec readd;
    readd.operation = UpdateSpec::Operation::Upsert;
    readd.rule = make_rule("id-3", "10.1.2.0/24", 6);
    ruleset.apply_updates({readd});
    QueryResult readded = ruleset.query("10.1.2.9");
    check(readded.match.rule_id == "id-3" && readded.match.rule_version == 6,
          "explicit re-add uses the new version");
}

void test_random_differential() {
    std::mt19937_64 rng(50059);
    for (int seed = 0; seed < 8; ++seed) {
        std::vector<RuleSpec> specs;
        std::vector<ReferenceRule> reference;
        const int rule_count = 600;
        for (int i = 0; i < rule_count; ++i) {
            const int length = static_cast<int>(rng() % 33);
            const uint32_t address = static_cast<uint32_t>(rng());
            const uint32_t network = address & mask_for(length);
            const std::string id = "rule-" + std::to_string(seed) + "-" + std::to_string(i);
            const int64_t version = static_cast<int64_t>((rng() % 5) + 1);
            specs.push_back(make_rule(id, ip_text(network) + "/" + std::to_string(length), version));
            reference.push_back({id, network, length, version, static_cast<uint64_t>(i + 1)});
        }
        RuleSet ruleset(specs);
        for (int query = 0; query < 3000; ++query) {
            const uint32_t address = static_cast<uint32_t>(rng());
            const int expected = reference_lookup(reference, address);
            FastMatch actual;
            const bool hit = ruleset.lookup_fast(address, actual);
            check(hit == (expected >= 0), "random hit presence");
            if (expected < 0) continue;
            const ReferenceRule& expected_rule = reference[expected];
            check(actual.rule_id != nullptr && *actual.rule_id == expected_rule.id,
                  "random rule identity");
            check(actual.prefix_length == expected_rule.length, "random prefix length");
            check(actual.rule_version == expected_rule.version, "random rule version");
        }
    }
}

}  // namespace

int main() {
    test_boundaries_and_priority();
    test_order_independence_and_updates();
    test_random_differential();
    std::printf("All C++ tests passed: %d checks\n", checks);
    return 0;
}
