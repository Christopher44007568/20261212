#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace cidr {

struct RuleSpec {
    std::string id;
    std::string prefix;
    int64_t version = 1;
    bool id_is_numeric = false;
    size_t source_index = 0;
};

struct UpdateSpec {
    enum class Operation { Upsert, Delete };

    Operation operation = Operation::Upsert;
    size_t source_index = 0;
    std::string id;
    RuleSpec rule;
};

struct Diagnostic {
    size_t index = 0;
    std::string id;
    std::string input;
    std::string code;
    std::string message;
};

struct Match {
    bool matched = false;
    std::string rule_id;
    bool rule_id_is_numeric = false;
    int prefix_length = 0;
    int64_t rule_version = 0;
};

struct FastMatch {
    bool matched = false;
    int rule_index = -1;
    int prefix_length = 0;
    int64_t rule_version = 0;
    const std::string* rule_id = nullptr;
    bool rule_id_is_numeric = false;
};

struct QueryResult {
    size_t index = 0;
    std::string input;
    bool valid_address = true;
    Match match;
    Diagnostic error;
};

struct RuleSetStats {
    uint64_t store_version = 0;
    size_t valid_rule_count = 0;
    size_t index_bytes = 0;
    size_t index_capacity_bytes = 0;
};

std::string trim_text(const std::string& text);
bool parse_ipv4(const std::string& text, uint32_t& address, std::string& error_code,
                std::string& error_message);
bool parse_cidr4(const std::string& text, uint32_t& network, int& prefix_length,
                 std::string& error_code, std::string& error_message);

class RuleSet {
public:
    RuleSet();
    explicit RuleSet(std::vector<RuleSpec> rules);

    void replace_rules(std::vector<RuleSpec> rules, std::vector<Diagnostic>* diagnostics = nullptr);
    void apply_updates(const std::vector<UpdateSpec>& updates,
                        std::vector<Diagnostic>* diagnostics = nullptr);

    QueryResult query(const std::string& address, size_t index = 0) const;
    std::vector<QueryResult> query_batch(const std::vector<std::string>& addresses) const;
    bool lookup_ipv4(uint32_t address, Match& match) const;
    bool lookup_fast(uint32_t address, FastMatch& match) const;

    RuleSetStats stats() const;
    uint64_t store_version() const { return store_version_; }
    size_t rule_count() const { return rules_.size(); }

private:
    struct ActiveRule {
        std::string id;
        bool id_is_numeric = false;
        uint32_t network = 0;
        int prefix_length = 0;
        int64_t version = 1;
        uint64_t sequence = 0;
        std::string prefix_text;
    };

    struct RootEntry {
        int32_t best_rule = -1;
        uint32_t tail_root = UINT32_MAX;
    };

    struct TailNode {
        uint32_t key_depth = 0;
        int32_t rule = -1;
        uint32_t child[2] = {UINT32_MAX, UINT32_MAX};

        uint16_t key() const { return static_cast<uint16_t>(key_depth & 0xffffu); }
        int depth() const { return static_cast<int>((key_depth >> 16) & 31u); }
        void initialize(uint16_t node_key, int node_depth, int rule_index) {
            key_depth = static_cast<uint32_t>(node_key) |
                        (static_cast<uint32_t>(node_depth) << 16);
            rule = rule_index;
            child[0] = child[1] = UINT32_MAX;
        }
    };

    struct PrefixIndex {
        const std::vector<ActiveRule>* rules = nullptr;
        std::vector<RootEntry> root;
        std::vector<TailNode> nodes;

        size_t live_bytes() const {
            return root.size() * sizeof(RootEntry) + nodes.size() * sizeof(TailNode);
        }
        size_t capacity_bytes() const {
            return root.capacity() * sizeof(RootEntry) +
                   nodes.capacity() * sizeof(TailNode);
        }
        int lookup_rule(uint32_t address) const;
        uint32_t new_node(uint16_t key, int depth, int rule_index);
        void insert_tail(uint32_t root_node, uint16_t local_key, int local_length,
                         int rule_index);
    };

    std::vector<ActiveRule> rules_;
    std::unordered_map<std::string, size_t> rule_ids_;
    uint64_t next_sequence_ = 0;
    uint64_t store_version_ = 0;
    std::unique_ptr<PrefixIndex> index_;

    void rebuild_index();
    bool upsert_spec(RuleSpec spec, std::vector<Diagnostic>* diagnostics, size_t source_index);
    static bool better_rule(const ActiveRule& left, const ActiveRule& right);
};

}  // namespace cidr
