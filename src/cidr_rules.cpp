#include "cidr_rules.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <limits>
#include <sstream>
#include <utility>

namespace cidr {

namespace {

bool is_decimal_token(const std::string& token) {
    if (token.empty()) return false;
    return std::all_of(token.begin(), token.end(), [](unsigned char ch) {
        return ch >= '0' && ch <= '9';
    });
}

bool parse_u8(const std::string& token, int& value) {
    if (!is_decimal_token(token) || token.size() > 3) return false;
    if (token.size() > 1 && token[0] == '0') return false;
    int parsed = 0;
    for (char ch : token) parsed = parsed * 10 + (ch - '0');
    if (parsed > 255) return false;
    value = parsed;
    return true;
}

uint32_t ipv4_mask(int prefix_length) {
    if (prefix_length == 0) return 0;
    return UINT32_MAX << (32 - prefix_length);
}

uint16_t local_mask(int local_depth) {
    if (local_depth == 0) return 0;
    return static_cast<uint16_t>(0xffffu << (16 - local_depth));
}

}  // namespace

std::string trim_text(const std::string& text) {
    size_t begin = 0;
    while (begin < text.size() &&
           std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
        ++begin;
    }
    size_t end = text.size();
    while (end > begin &&
           std::isspace(static_cast<unsigned char>(text[end - 1])) != 0) {
        --end;
    }
    return text.substr(begin, end - begin);
}

bool parse_ipv4(const std::string& raw_text, uint32_t& address,
                 std::string& error_code, std::string& error_message) {
    const std::string text = trim_text(raw_text);
    if (text.empty()) {
        error_code = "empty_address";
        error_message = "IPv4 address is empty";
        return false;
    }

    std::array<int, 4> octets{};
    size_t start = 0;
    for (int part = 0; part < 4; ++part) {
        size_t dot = text.find('.', start);
        std::string token;
        if (part == 3) {
            token = text.substr(start);
            if (dot != std::string::npos) {
                error_code = "invalid_address";
                error_message = "IPv4 address has too many octets";
                return false;
            }
        } else {
            if (dot == std::string::npos) {
                error_code = "invalid_address";
                error_message = "IPv4 address must contain four dotted octets";
                return false;
            }
            token = text.substr(start, dot - start);
            start = dot + 1;
        }
        if (!parse_u8(token, octets[part])) {
            error_code = "invalid_address";
            error_message = "IPv4 octet is not a decimal integer in 0..255";
            return false;
        }
    }

    if (text.find('.', start) != std::string::npos ||
        text.find('/') != std::string::npos) {
        error_code = "invalid_address";
        error_message = "A query must be a plain IPv4 address without a prefix length";
        return false;
    }

    address = (static_cast<uint32_t>(octets[0]) << 24) |
              (static_cast<uint32_t>(octets[1]) << 16) |
              (static_cast<uint32_t>(octets[2]) << 8) |
              static_cast<uint32_t>(octets[3]);
    error_code.clear();
    error_message.clear();
    return true;
}

bool parse_cidr4(const std::string& raw_text, uint32_t& network, int& prefix_length,
                std::string& error_code, std::string& error_message) {
    const std::string text = trim_text(raw_text);
    if (text.empty()) {
        error_code = "empty_prefix";
        error_message = "CIDR prefix is empty";
        return false;
    }

    const size_t slash = text.find('/');
    if (slash == std::string::npos || text.find('/', slash + 1) != std::string::npos) {
        error_code = "invalid_cidr";
        error_message = "CIDR must contain exactly one '/'";
        return false;
    }

    const std::string address_text = trim_text(text.substr(0, slash));
    const std::string length_text = trim_text(text.substr(slash + 1));
    uint32_t address = 0;
    if (!parse_ipv4(address_text, address, error_code, error_message)) {
        if (error_code == "empty_address") error_code = "empty_prefix_address";
        return false;
    }
    if (length_text.empty() || !is_decimal_token(length_text) || length_text.size() > 2) {
        error_code = "invalid_prefix_length";
        error_message = "Prefix length must be a decimal integer from 0 to 32";
        return false;
    }

    prefix_length = 0;
    for (char ch : length_text) prefix_length = prefix_length * 10 + (ch - '0');
    if (prefix_length < 0 || prefix_length > 32) {
        error_code = "prefix_length_out_of_range";
        error_message = "IPv4 prefix length must be in 0..32";
        return false;
    }

    network = address & ipv4_mask(prefix_length);
    error_code.clear();
    error_message.clear();
    return true;
}

RuleSet::RuleSet() : index_(std::make_unique<PrefixIndex>()) {
    index_->root.assign(65536, RootEntry{});
}

RuleSet::RuleSet(std::vector<RuleSpec> rules) {
    replace_rules(std::move(rules));
}

bool RuleSet::better_rule(const ActiveRule& left, const ActiveRule& right) {
    if (left.prefix_length != right.prefix_length) {
        return left.prefix_length > right.prefix_length;
    }
    if (left.version != right.version) return left.version > right.version;
    return left.sequence > right.sequence;
}

bool RuleSet::upsert_spec(RuleSpec spec, std::vector<Diagnostic>* diagnostics,
                          size_t source_index) {
    if (trim_text(spec.id).empty()) {
        if (diagnostics != nullptr) {
            diagnostics->push_back({source_index, std::string(), spec.prefix,
                                     "empty_rule_id", "Rule identity must not be empty"});
        }
        return false;
    }

    uint32_t network = 0;
    int prefix_length = 0;
    std::string code;
    std::string message;
    if (!parse_cidr4(spec.prefix, network, prefix_length, code, message)) {
        if (diagnostics != nullptr) {
            diagnostics->push_back({source_index, spec.id, spec.prefix, code, message});
        }
        return false;
    }

    const std::string id = trim_text(spec.id);
    ActiveRule rule;
    rule.id = id;
    rule.id_is_numeric = spec.id_is_numeric;
    rule.network = network;
    rule.prefix_length = prefix_length;
    rule.version = spec.version;
    rule.sequence = ++next_sequence_;
    rule.prefix_text = trim_text(spec.prefix);

    auto found = rule_ids_.find(id);
    if (found == rule_ids_.end()) {
        rule_ids_.emplace(id, rules_.size());
        rules_.push_back(std::move(rule));
    } else {
        rules_[found->second] = std::move(rule);
    }
    return true;
}

void RuleSet::replace_rules(std::vector<RuleSpec> rules,
                            std::vector<Diagnostic>* diagnostics) {
    rules_.clear();
    rule_ids_.clear();
    next_sequence_ = 0;

    for (size_t i = 0; i < rules.size(); ++i) {
        RuleSpec spec = std::move(rules[i]);
        spec.source_index = i;
        upsert_spec(std::move(spec), diagnostics, i);
    }

    ++store_version_;
    rebuild_index();
}

void RuleSet::apply_updates(const std::vector<UpdateSpec>& updates,
                            std::vector<Diagnostic>* diagnostics) {
    bool changed = false;

    for (size_t i = 0; i < updates.size(); ++i) {
        const UpdateSpec& update = updates[i];
        if (update.operation == UpdateSpec::Operation::Delete) {
            const std::string id = trim_text(update.id);
            if (id.empty()) {
                if (diagnostics != nullptr) {
                    diagnostics->push_back({i, std::string(), update.id,
                                             "empty_rule_id", "Delete operation needs a rule id"});
                }
                continue;
            }
            auto found = rule_ids_.find(id);
            if (found != rule_ids_.end()) {
                const size_t position = found->second;
                rules_.erase(rules_.begin() + static_cast<std::ptrdiff_t>(position));
                rule_ids_.clear();
                for (size_t j = 0; j < rules_.size(); ++j) {
                    rule_ids_.emplace(rules_[j].id, j);
                }
                changed = true;
            }
            continue;
        }

        RuleSpec spec = update.rule;
        spec.source_index = i;
        if (upsert_spec(std::move(spec), diagnostics, i)) changed = true;
    }

    if (changed) {
        ++store_version_;
        rebuild_index();
    }
}

void RuleSet::rebuild_index() {
    auto index = std::make_unique<PrefixIndex>();
    index->rules = &rules_;
    index->root.assign(65536, RootEntry{});

    std::vector<int> root_best(65536, -1);
    index->nodes.reserve(std::min<size_t>(3 * rules_.size() + 1, 1'000'000));

    for (int rule_index = 0; rule_index < static_cast<int>(rules_.size()); ++rule_index) {
        const ActiveRule& rule = rules_[rule_index];
        if (rule.prefix_length <= 16) {
            const uint32_t mask = ipv4_mask(rule.prefix_length);
            const uint32_t start = rule.network & mask;
            const uint32_t block_count = 1u << (16 - rule.prefix_length);
            const uint32_t first_root = start >> 16;
            for (uint32_t offset = 0; offset < block_count; ++offset) {
                const uint32_t root_index = first_root + offset;
                const int current = root_best[root_index];
                if (current < 0 ||
                    better_rule(rule, rules_[current])) {
                    root_best[root_index] = rule_index;
                }
            }
        } else {
            const uint32_t root_index = rule.network >> 16;
            if (index->root[root_index].tail_root == UINT32_MAX) {
                const uint32_t group_root = index->new_node(0, 0, -1);
                index->root[root_index].tail_root = group_root;
            }
            index->insert_tail(index->root[root_index].tail_root,
                               static_cast<uint16_t>(rule.network & 0xffffu),
                               rule.prefix_length - 16, rule_index);
        }
    }

    for (size_t i = 0; i < root_best.size(); ++i) {
        index->root[i].best_rule = root_best[i];
    }
    index->nodes.shrink_to_fit();
    index_ = std::move(index);
}

uint32_t RuleSet::PrefixIndex::new_node(uint16_t key, int depth, int rule_index) {
    TailNode node;
    node.initialize(key, depth, rule_index);
    nodes.push_back(node);
    return static_cast<uint32_t>(nodes.size() - 1);
}

void RuleSet::PrefixIndex::insert_tail(uint32_t root_node, uint16_t local_key,
                                       int local_length, int rule_index) {
    uint32_t current = root_node;

    while (true) {
        const int node_depth = nodes[current].depth();
        if (local_length == node_depth) {
            const int existing = nodes[current].rule;
            if (existing < 0 ||
                RuleSet::better_rule((*rules)[rule_index], (*rules)[existing])) {
                nodes[current].rule = rule_index;
            }
            return;
        }

        const int bit = (local_key >> (15 - node_depth)) & 1;
        const uint32_t child = nodes[current].child[bit];
        if (child == UINT32_MAX) {
            const uint16_t key = static_cast<uint16_t>(
                local_key & local_mask(local_length));
            const uint32_t leaf = new_node(key, local_length, rule_index);
            nodes[current].child[bit] = leaf;
            return;
        }

        const uint16_t child_key = nodes[child].key();
        const int child_depth = nodes[child].depth();
        int common = 0;
        const int compare_limit = std::min(local_length, child_depth);
        while (common < compare_limit) {
            const int left_bit = (local_key >> (15 - common)) & 1;
            const int right_bit = (child_key >> (15 - common)) & 1;
            if (left_bit != right_bit) break;
            ++common;
        }

        if (common == child_depth && child_depth <= local_length) {
            current = child;
            continue;
        }

        const int split_bit = (local_key >> (15 - common)) & 1;
        const int old_bit = (child_key >> (15 - common)) & 1;
        const uint16_t split_key = static_cast<uint16_t>(local_key & local_mask(common));

        if (common == local_length) {
            // The new prefix ends at the split point and becomes a terminal
            // compressed node above the existing deeper subtree.
            const uint32_t terminal = new_node(split_key, common, rule_index);
            nodes[terminal].child[old_bit] = child;
            nodes[current].child[bit] = terminal;
            return;
        }

        const uint32_t branch = new_node(split_key, common, -1);
        nodes[branch].child[old_bit] = child;

        const uint16_t leaf_key = static_cast<uint16_t>(
            local_key & local_mask(local_length));
        const uint32_t leaf = new_node(leaf_key, local_length, rule_index);
        nodes[branch].child[split_bit] = leaf;
        nodes[current].child[bit] = branch;
        return;
    }
}

int RuleSet::PrefixIndex::lookup_rule(uint32_t address) const {
    const uint32_t root_index = address >> 16;
    int best = root[root_index].best_rule;
    uint32_t current = root[root_index].tail_root;
    if (current == UINT32_MAX) return best;

    const uint16_t query_key = static_cast<uint16_t>(address & 0xffffu);
    while (true) {
        const TailNode& node = nodes[current];
        if (node.rule >= 0) {
            const int candidate = node.rule;
            if (best < 0 || RuleSet::better_rule((*rules)[candidate], (*rules)[best])) {
                best = candidate;
            }
        }
        if (node.depth() == 16) break;

        const int bit = (query_key >> (15 - node.depth())) & 1;
        const uint32_t child = node.child[bit];
        if (child == UINT32_MAX) break;

        const TailNode& child_node = nodes[child];
        const uint16_t compare_mask = local_mask(child_node.depth());
        if (((query_key ^ child_node.key()) & compare_mask) != 0) break;
        current = child;
    }
    return best;
}

bool RuleSet::lookup_ipv4(uint32_t address, Match& match) const {
    FastMatch fast;
    if (!lookup_fast(address, fast)) {
        match = Match{};
        return false;
    }
    const ActiveRule& rule = rules_[fast.rule_index];
    match.matched = true;
    match.rule_id = rule.id;
    match.rule_id_is_numeric = rule.id_is_numeric;
    match.prefix_length = rule.prefix_length;
    match.rule_version = rule.version;
    return true;
}

bool RuleSet::lookup_fast(uint32_t address, FastMatch& match) const {
    match = FastMatch{};
    if (!index_) return false;
    const int rule_index = index_->lookup_rule(address);
    if (rule_index < 0 || rule_index >= static_cast<int>(rules_.size())) return false;
    const ActiveRule& rule = rules_[rule_index];
    match.matched = true;
    match.rule_index = rule_index;
    match.prefix_length = rule.prefix_length;
    match.rule_version = rule.version;
    match.rule_id = &rule.id;
    match.rule_id_is_numeric = rule.id_is_numeric;
    return true;
}

QueryResult RuleSet::query(const std::string& address, size_t index) const {
    QueryResult result;
    result.index = index;
    result.input = address;

    uint32_t parsed = 0;
    std::string code;
    std::string message;
    if (!parse_ipv4(address, parsed, code, message)) {
        result.valid_address = false;
        result.error = {index, std::string(), address, code, message};
        return result;
    }

    Match match;
    if (lookup_ipv4(parsed, match)) result.match = std::move(match);
    return result;
}

std::vector<QueryResult> RuleSet::query_batch(const std::vector<std::string>& addresses) const {
    std::vector<QueryResult> results;
    results.reserve(addresses.size());
    for (size_t i = 0; i < addresses.size(); ++i) {
        results.push_back(query(addresses[i], i));
    }
    return results;
}

RuleSetStats RuleSet::stats() const {
    RuleSetStats result;
    result.store_version = store_version_;
    result.valid_rule_count = rules_.size();
    if (index_) {
        result.index_bytes = index_->live_bytes();
        result.index_capacity_bytes = index_->capacity_bytes();
    }
    return result;
}

}  // namespace cidr
