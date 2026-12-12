#include "ordinal_agreement.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {

class KahanAccumulator {
public:
    void add(long double value) noexcept {
        long double adjusted = value - compensation_;
        long double total = sum_ + adjusted;
        compensation_ = (total - sum_) - adjusted;
        sum_ = total;
    }

    long double value() const noexcept { return sum_; }

private:
    long double sum_ = 0.0L;
    long double compensation_ = 0.0L;
};

long double distance_weight(std::uint64_t row, std::uint64_t column,
                            std::uint64_t category_count,
                            const std::string& weight_identity) {
    if (category_count <= 1) {
        return 0.0L;
    }

    long double difference =
        static_cast<long double>(row) - static_cast<long double>(column);
    long double span = static_cast<long double>(category_count - 1U);
    long double normalized = std::fabs(difference) / span;

    if (weight_identity == "linear") {
        return normalized;
    }
    return normalized * normalized;
}

}  // namespace

std::uint64_t StringInterner::get(std::string_view value) {
    std::string key(value);
    auto found = ids_.find(key);
    if (found != ids_.end()) {
        return found->second;
    }

    std::uint64_t id = values_.size();
    auto inserted = ids_.emplace(key, id);
    values_.push_back(std::move(key));
    if (!inserted.second) {
        return inserted.first->second;
    }
    return id;
}

const std::string& StringInterner::at(std::uint64_t id) const {
    return values_.at(id);
}

std::uint64_t StringInterner::find(std::string_view value) const {
    std::string key(value);
    auto found = ids_.find(key);
    if (found == ids_.end()) {
        return std::numeric_limits<std::uint64_t>::max();
    }
    return found->second;
}

void StringInterner::reserve(std::uint64_t count) {
    ids_.reserve(static_cast<std::size_t>(count));
    values_.reserve(static_cast<std::size_t>(count));
}

std::uint64_t StringInterner::size() const {
    return static_cast<std::uint64_t>(values_.size());
}

OrdinalAgreement::OrdinalAgreement(std::string weight_identity)
    : weight_identity_(std::move(weight_identity)) {
    if (weight_identity_ != "linear" && weight_identity_ != "quadratic") {
        throw std::invalid_argument(
            "weight identity must be \"linear\" or \"quadratic\"");
    }
}

void OrdinalAgreement::reserve(std::uint64_t item_count,
                               std::uint64_t rater_count,
                               std::uint64_t ticket_count,
                               std::uint64_t category_count) {
    items_.reserve(item_count);
    raters_.reserve(rater_count);
    tickets_.reserve(ticket_count);
    categories_.reserve(category_count);
    ticket_owner_by_ticket_.reserve(static_cast<std::size_t>(ticket_count));
    effective_votes_.reserve(
        static_cast<std::size_t>(item_count) *
        static_cast<std::size_t>(rater_count));
    open_items_.reserve(static_cast<std::size_t>(item_count));
    item_rater_counts_.reserve(static_cast<std::size_t>(item_count));
    cell_counts_.reserve(static_cast<std::size_t>(category_count) *
                         static_cast<std::size_t>(category_count));
    observed_cell_keys_.reserve(static_cast<std::size_t>(category_count) *
                                static_cast<std::size_t>(category_count));
    row_margins_.reserve(static_cast<std::size_t>(category_count));
    column_margins_.reserve(static_cast<std::size_t>(category_count));
    rater_counts_.reserve(static_cast<std::size_t>(rater_count));
    rater_order_.reserve(static_cast<std::size_t>(rater_count));
}

bool OrdinalAgreement::add_missing_rating(std::string_view item,
                                          std::string_view rater,
                                          std::string_view ticket,
                                          std::string& error) {
    ++processed_records_;
    ++missing_ratings_;

    std::uint64_t item_id = items_.get(item);
    std::uint64_t rater_id = raters_.get(rater);
    if (!ticket.empty()) {
        return intern_ticket(ticket, make_owner(item_id, rater_id), error);
    }
    return true;
}

bool OrdinalAgreement::add_rating(std::string_view item,
                                  std::string_view rater,
                                  std::string_view category,
                                  std::string_view ticket,
                                  std::string& error) {
    ++processed_records_;

    std::uint64_t item_id = items_.get(item);
    std::uint64_t rater_id = raters_.get(rater);
    if (!ticket.empty() &&
        !intern_ticket(ticket, make_owner(item_id, rater_id), error)) {
        return false;
    }

    ItemRaterKey owner{item_id, rater_id};
    if (effective_votes_.find(owner) != effective_votes_.end()) {
        ++duplicate_vote_submissions_;
        return true;
    }

    auto rater_count = item_rater_counts_.find(item_id);
    if (rater_count != item_rater_counts_.end() &&
        rater_count->second >= 2U) {
        error = "item has more than two distinct raters";
        return false;
    }

    auto item_found = open_items_.find(item_id);

    std::uint64_t cat_id = categories_.get(category);
    if (row_margins_.size() <= cat_id) {
        row_margins_.resize(cat_id + 1U, 0U);
        column_margins_.resize(cat_id + 1U, 0U);
    }

    if (item_found == open_items_.end()) {
        open_items_.emplace(item_id,
                            std::make_pair(rater_id, cat_id));
        effective_votes_.emplace(owner, cat_id);
        item_rater_counts_.emplace(item_id, 1U);
        return true;
    }

    std::uint64_t first_rater = item_found->second.first;
    std::uint64_t first_category = item_found->second.second;

    effective_votes_.emplace(owner, cat_id);
    ++item_rater_counts_.at(item_id);
    finalize_pair(first_category, cat_id, first_rater, rater_id);
    open_items_.erase(item_found);
    return true;
}

AgreementResult OrdinalAgreement::snapshot() const {
    AgreementResult result;
    result.weight_identity = weight_identity_;
    result.processed_records = processed_records_;
    result.missing_ratings = missing_ratings_;
    result.unique_tickets = unique_tickets();
    result.duplicate_vote_submissions = duplicate_vote_submissions_;
    result.effective_paired_items = effective_paired_items_;

    std::vector<bool> used_categories(categories_.size(), false);
    for (const auto& entry : cell_counts_) {
        used_categories.at(entry.first.row_category) = true;
        used_categories.at(entry.first.column_category) = true;
    }

    std::vector<std::uint64_t> category_ids;
    std::vector<std::string> active_category_values;
    for (std::uint64_t id = 0; id < used_categories.size(); ++id) {
        if (used_categories[id]) {
            category_ids.push_back(id);
            active_category_values.push_back(categories_.at(id));
        }
    }

    std::uint64_t category_count = category_ids.size();
    result.categories.reserve(category_count);
    result.categories = std::move(active_category_values);

    result.row_margins.assign(category_count, 0U);
    result.column_margins.assign(category_count, 0U);
    for (std::uint64_t index = 0; index < category_count; ++index) {
        std::uint64_t category = category_ids[index];
        if (category < row_margins_.size()) {
            result.row_margins[index] = row_margins_[category];
            result.column_margins[index] = column_margins_[category];
        }
    }

    result.matrix.reserve(observed_cell_keys_.size());
    for (const CellKey& key : observed_cell_keys_) {
        auto found = cell_counts_.find(key);
        auto row = std::find(category_ids.begin(), category_ids.end(),
                             key.row_category);
        auto column = std::find(category_ids.begin(), category_ids.end(),
                                key.column_category);
        result.matrix.push_back(
            ConfusionCell{static_cast<std::uint64_t>(
                              row - category_ids.begin()),
                          static_cast<std::uint64_t>(
                              column - category_ids.begin()),
                          found->second});
    }

    for (std::uint64_t rater_id : rater_order_) {
        auto found = rater_counts_.find(rater_id);
        result.effective_rater_mapping.emplace_back(
            raters_.at(rater_id), found->second);
    }

    if (effective_paired_items_ == 0U || category_count == 0U) {
        result.status = "insufficient_effective_pairs";
        return result;
    }

    KahanAccumulator observed_distance;
    for (const auto& cell : result.matrix) {
        long double weight = distance_weight(
            cell.row_category, cell.column_category, category_count,
            weight_identity_);
        observed_distance.add(
            static_cast<long double>(cell.count) * weight);
    }

    KahanAccumulator expected_distance;
    for (std::uint64_t row = 0; row < category_count; ++row) {
        for (std::uint64_t column = 0; column < category_count; ++column) {
            long double expected_count =
                static_cast<long double>(result.row_margins[row]) *
                static_cast<long double>(result.column_margins[column]);
            long double weight = distance_weight(
                row, column, category_count,
                weight_identity_);
            expected_distance.add(
                static_cast<long double>(expected_count) * weight);
        }
    }

    long double pair_count =
        static_cast<long double>(effective_paired_items_);
    long double pair_count_squared = pair_count * pair_count;
    result.observed_distance = observed_distance.value() / pair_count;
    result.expected_distance =
        expected_distance.value() / pair_count_squared;
    result.observed_agreement = 1.0L - result.observed_distance;
    result.expected_agreement = 1.0L - result.expected_distance;

    if (result.expected_distance == 0.0L) {
        result.status = "indeterminate_single_category_or_extreme_margin";
        return result;
    }

    result.has_coefficient = true;
    result.coefficient =
        (result.expected_distance - result.observed_distance) /
        result.expected_distance;
    result.status = "ok";
    return result;
}

std::uint64_t OrdinalAgreement::processed_records() const noexcept {
    return processed_records_;
}

std::uint64_t OrdinalAgreement::missing_ratings() const noexcept {
    return missing_ratings_;
}

std::uint64_t OrdinalAgreement::unique_tickets() const noexcept {
    return tickets_.size();
}

std::uint64_t OrdinalAgreement::duplicate_vote_submissions() const noexcept {
    return duplicate_vote_submissions_;
}

std::uint64_t OrdinalAgreement::effective_paired_items() const noexcept {
    return effective_paired_items_;
}

ItemRaterKey OrdinalAgreement::make_owner(
    std::uint64_t item_id, std::uint64_t rater_id) const {
    return ItemRaterKey{item_id, rater_id};
}

bool OrdinalAgreement::intern_ticket(std::string_view ticket,
                                     const ItemRaterKey& owner,
                                     std::string& error) {
    std::uint64_t existing_id = tickets_.find(ticket);
    if (existing_id != std::numeric_limits<std::uint64_t>::max()) {
        auto owner_found = ticket_owner_by_ticket_.find(existing_id);
        if (owner_found->second == owner) {
            error = "ticket was already submitted for this item and rater";
            return true;
        }
        error = "ticket was already submitted for another item or rater";
        return false;
    }

    std::uint64_t ticket_id = tickets_.get(ticket);
    ticket_owner_by_ticket_.emplace(ticket_id, owner);
    return true;
}

void OrdinalAgreement::finalize_pair(std::uint64_t first_category,
                                     std::uint64_t second_category,
                                     std::uint64_t first_rater,
                                     std::uint64_t second_rater) {
    CellKey key{first_category, second_category};
    auto cell = cell_counts_.find(key);
    if (cell == cell_counts_.end()) {
        cell_counts_.emplace(key, 1U);
        observed_cell_keys_.push_back(key);
    } else {
        ++cell->second;
    }

    ++row_margins_.at(first_category);
    ++column_margins_.at(second_category);
    ++effective_paired_items_;

    if (rater_counts_.emplace(first_rater, 1U).second) {
        rater_order_.push_back(first_rater);
    } else {
        ++rater_counts_.at(first_rater);
    }

    if (rater_counts_.emplace(second_rater, 1U).second) {
        rater_order_.push_back(second_rater);
    } else {
        ++rater_counts_.at(second_rater);
    }
}
