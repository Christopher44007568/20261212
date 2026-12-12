#include "ordinal_agreement.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <system_error>
#include <vector>

namespace {

struct RatingRow {
    std::string item;
    std::string rater;
    std::string category;
    std::string ticket;
};

constexpr std::uint64_t kItemCount = 20000;
constexpr std::uint64_t kRatingRecords = 1000000;
constexpr double kRequiredThroughput = 800000.0;

std::vector<RatingRow> make_dataset() {
    std::vector<RatingRow> rows;
    rows.reserve(kRatingRecords);
    const char* categories[] = {"poor", "fair", "good", "excellent"};

    for (std::uint64_t record = 0; record < kRatingRecords; ++record) {
        std::uint64_t sequence = record % (kItemCount * 2U);
        std::uint64_t item_index =
            sequence % 2U == 0U ? sequence / 2U
                                : kItemCount - 1U - (sequence / 2U);
        std::uint64_t round_index = record / kItemCount;
        std::uint64_t rater_index = round_index % 2U;
        std::uint64_t first_category = item_index % 4U;
        std::uint64_t second_category =
            first_category == 0U ? 2U :
            first_category == 1U ? 2U :
            first_category == 2U ? 1U : 1U;
        std::uint64_t category_index =
            rater_index == 0U ? first_category : second_category;

        rows.push_back(RatingRow{
            "item-" + std::to_string(item_index),
            "rater-" + std::to_string(rater_index),
            categories[category_index],
            "ticket-" + std::to_string(record)
        });
    }

    return rows;
}

}  // namespace

int main() {
    std::vector<RatingRow> rows = make_dataset();
    std::vector<double> durations;
    std::vector<double> throughputs;
    AgreementResult last_result;

    for (int iteration = 0; iteration < 3; ++iteration) {
        OrdinalAgreement engine("quadratic");
        engine.reserve(kItemCount, 2U, kRatingRecords, 4U);
        auto start = std::chrono::steady_clock::now();

        for (const RatingRow& row : rows) {
            std::string error;
            bool ok = engine.add_rating(row.item, row.rater, row.category,
                                        row.ticket, error);
            if (!ok) {
                std::cerr << "benchmark data error: " << error << '\n';
                return 1;
            }
        }

        auto end = std::chrono::steady_clock::now();
        last_result = engine.snapshot();
        double seconds =
            std::chrono::duration<double>(end - start).count();
        durations.push_back(seconds);
        throughputs.push_back(static_cast<double>(rows.size()) / seconds);
    }

    std::vector<double> ordered = throughputs;
    std::sort(ordered.begin(), ordered.end());
    double median = ordered[1];
    double slowest = ordered.front();
    bool passed = median >= kRequiredThroughput &&
                  slowest >= kRequiredThroughput;

    std::error_code make_dir_error;
    std::filesystem::create_directories("artifacts", make_dir_error);
    if (make_dir_error) {
        std::cerr << "cannot create artifacts directory: "
                  << make_dir_error.message() << '\n';
        return 1;
    }

    std::ofstream out("artifacts/native-benchmark-report.json");
    if (!out) {
        std::cerr << "cannot write artifacts/native-benchmark-report.json\n";
        return 1;
    }

    out << "{\n";
    out << "  \"benchmark\": \"ordinal_agreement.native_rating_ingestion\",\n";
    out << "  \"rating_records\": " << kRatingRecords << ",\n";
    out << "  \"iterations\": 3,\n";
    out << "  \"item_count\": " << kItemCount << ",\n";
    out << "  \"threshold_ratings_per_second\": 800000,\n";
    out << "  \"ingestion_seconds_each\": [";
    for (std::size_t i = 0; i < durations.size(); ++i) {
        if (i != 0U) out << ", ";
        out << durations[i];
    }
    out << "],\n";
    out << "  \"throughput_ratings_per_second_each\": [";
    for (std::size_t i = 0; i < throughputs.size(); ++i) {
        if (i != 0U) out << ", ";
        out << throughputs[i];
    }
    out << "],\n";
    out << "  \"median_throughput_ratings_per_second\": " << median << ",\n";
    out << "  \"slowest_throughput_ratings_per_second\": " << slowest
        << ",\n";
    out << "  \"passed_median\": " << (median >= kRequiredThroughput
                                          ? "true"
                                          : "false")
        << ",\n";
    out << "  \"passed_each_iteration\": " << (passed ? "true" : "false")
        << ",\n";
    out << "  \"effective_paired_items\": "
        << last_result.effective_paired_items << ",\n";
    out << "  \"duplicate_vote_submissions\": "
        << last_result.duplicate_vote_submissions << ",\n";
    out << "  \"unique_tickets\": " << last_result.unique_tickets << ",\n";
    out << "  \"coefficient\": ";
    if (last_result.has_coefficient) {
        out << last_result.coefficient;
    } else {
        out << "null";
    }
    out << ",\n  \"compiler\": \"C++17\"\n";
    out << "}\n";

    std::cout << "median throughput: " << median << " ratings/s\n";
    std::cout << "slowest throughput: " << slowest << " ratings/s\n";
    return passed ? 0 : 1;
}
