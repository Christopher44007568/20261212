#ifndef ORDINAL_AGREEMENT_H
#define ORDINAL_AGREEMENT_H

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

class StringInterner {
public:
    std::uint64_t get(std::string_view value);
    std::uint64_t find(std::string_view value) const;
    void reserve(std::uint64_t count);
    const std::string& at(std::uint64_t id) const;
    std::uint64_t size() const;

private:
    struct StringViewHash {
        std::size_t operator()(std::string_view value) const noexcept {
            return std::hash<std::string_view>{}(value);
        }

        std::size_t operator()(const std::string& value) const noexcept {
            return std::hash<std::string_view>{}(value);
        }
    };

    struct StringViewEqual {
        bool operator()(std::string_view left,
                        std::string_view right) const noexcept {
            return left == right;
        }
    };

    std::unordered_map<std::string, std::uint64_t, StringViewHash,
                       StringViewEqual>
        ids_;
    std::vector<std::string> values_;
};

struct ItemRaterKey {
    std::uint64_t item_id;
    std::uint64_t rater_id;

    bool operator==(const ItemRaterKey& other) const noexcept {
        return item_id == other.item_id && rater_id == other.rater_id;
    }
};

struct ItemRaterKeyHash {
    std::size_t operator()(const ItemRaterKey& key) const noexcept {
        std::uint64_t value = key.item_id;
        value ^= key.rater_id + 0x9e3779b97f4a7c15ULL +
                 (value << 6U) + (value >> 2U);
        return static_cast<std::size_t>(value);
    }
};

struct CellKey {
    std::uint64_t row_category;
    std::uint64_t column_category;

    bool operator==(const CellKey& other) const noexcept {
        return row_category == other.row_category &&
               column_category == other.column_category;
    }
};

struct CellKeyHash {
    std::size_t operator()(const CellKey& key) const noexcept {
        std::uint64_t value = key.row_category;
        value ^= key.column_category + 0x9e3779b97f4a7c15ULL +
                 (value << 6U) + (value >> 2U);
        return static_cast<std::size_t>(value);
    }
};

struct ConfusionCell {
    std::uint64_t row_category;
    std::uint64_t column_category;
    std::uint64_t count;
};

struct AgreementResult {
    std::string weight_identity;
    long double observed_agreement = 0.0L;
    long double expected_agreement = 0.0L;
    long double observed_distance = 0.0L;
    long double expected_distance = 0.0L;
    bool has_coefficient = false;
    long double coefficient = 0.0L;
    std::string status;
    std::uint64_t processed_records = 0;
    std::uint64_t missing_ratings = 0;
    std::uint64_t unique_tickets = 0;
    std::uint64_t duplicate_vote_submissions = 0;
    std::uint64_t effective_paired_items = 0;
    std::vector<std::string> categories;
    std::vector<std::uint64_t> row_margins;
    std::vector<std::uint64_t> column_margins;
    std::vector<ConfusionCell> matrix;
    std::vector<std::pair<std::string, std::uint64_t>>
        effective_rater_mapping;
};

class OrdinalAgreement {
public:
    explicit OrdinalAgreement(std::string weight_identity = "quadratic");
    void reserve(std::uint64_t item_count, std::uint64_t rater_count,
                 std::uint64_t ticket_count, std::uint64_t category_count);

    bool add_missing_rating(std::string_view item, std::string_view rater,
                            std::string_view ticket, std::string& error);
    bool add_rating(std::string_view item, std::string_view rater,
                    std::string_view category, std::string_view ticket,
                    std::string& error);
    AgreementResult snapshot() const;

    std::uint64_t processed_records() const noexcept;
    std::uint64_t missing_ratings() const noexcept;
    std::uint64_t unique_tickets() const noexcept;
    std::uint64_t duplicate_vote_submissions() const noexcept;
    std::uint64_t effective_paired_items() const noexcept;

private:
    ItemRaterKey make_owner(std::uint64_t item_id,
                            std::uint64_t rater_id) const;
    bool intern_ticket(std::string_view ticket, const ItemRaterKey& owner,
                       std::string& error);
    void finalize_pair(std::uint64_t first_category,
                       std::uint64_t second_category,
                       std::uint64_t first_rater,
                       std::uint64_t second_rater);

    std::string weight_identity_;
    std::uint64_t processed_records_ = 0;
    std::uint64_t missing_ratings_ = 0;
    std::uint64_t duplicate_vote_submissions_ = 0;
    std::uint64_t effective_paired_items_ = 0;

    StringInterner items_;
    StringInterner raters_;
    StringInterner tickets_;
    StringInterner categories_;

    std::unordered_map<std::uint64_t, ItemRaterKey> ticket_owner_by_ticket_;
    std::unordered_map<ItemRaterKey, std::uint64_t, ItemRaterKeyHash>
        effective_votes_;
    std::unordered_map<std::uint64_t,
                       std::pair<std::uint64_t, std::uint64_t>>
        open_items_;
    std::unordered_map<std::uint64_t, std::uint64_t> item_rater_counts_;
    std::unordered_map<CellKey, std::uint64_t, CellKeyHash> cell_counts_;
    std::vector<CellKey> observed_cell_keys_;
    std::vector<std::uint64_t> row_margins_;
    std::vector<std::uint64_t> column_margins_;
    std::unordered_map<std::uint64_t, std::uint64_t> rater_counts_;
    std::vector<std::uint64_t> rater_order_;
};

#endif
