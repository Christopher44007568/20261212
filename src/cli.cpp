#include "cidr_json.h"
#include "cidr_rules.h"

#include <cctype>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <vector>

using namespace cidr;
using cidr::json::Value;
using cidr::json::escape_json_string;

namespace {

std::string read_all(const std::string& path) {
    if (path.empty() || path == "-") {
        std::stringstream buffer;
        buffer << std::cin.rdbuf();
        return buffer.str();
    }
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open input file: " + path);
    std::stringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
}

void write_all(const std::string& path, const std::string& data) {
    if (path.empty() || path == "-") {
        std::cout << data;
        return;
    }
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) throw std::runtime_error("cannot open output file: " + path);
    output << data;
}

int64_t parse_version_token(const std::string& token) {
    std::string text = trim_text(token);
    if (!text.empty() && (text[0] == 'v' || text[0] == 'V')) text.erase(text.begin());
    if (text.empty()) return 0;
    try {
        size_t used = 0;
        int64_t value = std::stoll(text, &used, 10);
        while (used < text.size() && std::isspace(static_cast<unsigned char>(text[used]))) ++used;
        return used == text.size() ? value : 0;
    } catch (...) {
        return 0;
    }
}

bool all_digits(const std::string& text) {
    if (text.empty()) return false;
    return std::all_of(text.begin(), text.end(), [](unsigned char ch) {
        return ch >= '0' && ch <= '9';
    });
}

std::vector<std::string> split_tokens(const std::string& line) {
    std::vector<std::string> tokens;
    char delimiter = '\0';
    if (line.find('\t') != std::string::npos) delimiter = '\t';
    else if (line.find(',') != std::string::npos) delimiter = ',';

    if (delimiter == '\0') {
        std::stringstream stream(line);
        std::string token;
        while (stream >> token) tokens.push_back(token);
        return tokens;
    }

    std::string current;
    for (char ch : line) {
        if (ch == delimiter) {
            tokens.push_back(trim_text(current));
            current.clear();
        } else {
            current.push_back(ch);
        }
    }
    tokens.push_back(trim_text(current));
    return tokens;
}

void rule_spec_from_json(const Value& value, RuleSpec& spec) {
    if (value.type == Value::Type::String) {
        std::vector<std::string> tokens = split_tokens(value.string_value);
        if (tokens.size() == 1) {
            spec.id = "rule";
            spec.prefix = tokens[0];
        } else if (!tokens.empty()) {
            spec.id = tokens[0];
            if (tokens.size() >= 2) spec.prefix = tokens[1];
            if (tokens.size() >= 3) spec.version = parse_version_token(tokens[2]);
            spec.id_is_numeric = all_digits(spec.id);
        }
        return;
    }

    if (value.type != Value::Type::Object) return;

    const Value* id = value.find("id");
    if (id == nullptr) id = value.find("rule_id");
    if (id != nullptr) {
        spec.id = id->as_string();
        spec.id_is_numeric = id->type == Value::Type::Number;
    }

    const Value* prefix = value.find("prefix");
    if (prefix == nullptr) prefix = value.find("cidr");
    if (prefix == nullptr) prefix = value.find("prefix_text");
    if (prefix == nullptr) prefix = value.find("network");
    if (prefix != nullptr) spec.prefix = prefix->as_string();

    const Value* version = value.find("version");
    if (version == nullptr) version = value.find("rule_version");
    if (version != nullptr) spec.version = version->as_integer(spec.version);
}

std::vector<RuleSpec> rules_from_json(const Value& root) {
    std::vector<RuleSpec> rules;
    const Value* array = root.find("rules");
    if (array == nullptr) array = root.find("rule_set");
    if (array == nullptr || array->type != Value::Type::Array) return rules;

    rules.reserve(array->array.size());
    for (size_t i = 0; i < array->array.size(); ++i) {
        RuleSpec spec;
        spec.source_index = i;
        rule_spec_from_json(array->array[i], spec);
        rules.push_back(std::move(spec));
    }
    return rules;
}

UpdateSpec update_from_json(const Value& value, size_t index) {
    UpdateSpec update;
    update.source_index = index;

    std::string operation;
    const Value* op = value.find("op");
    if (op == nullptr) op = value.find("operation");
    if (op == nullptr) op = value.find("type");
    if (op != nullptr) operation = trim_text(op->as_string());
    std::transform(operation.begin(), operation.end(), operation.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });

    const Value* id = value.find("id");
    if (id == nullptr) id = value.find("rule_id");
    if (id != nullptr) update.id = id->as_string();

    if (operation == "delete" || operation == "remove" || operation == "delete_rule") {
        update.operation = UpdateSpec::Operation::Delete;
        return update;
    }

    update.operation = UpdateSpec::Operation::Upsert;
    const Value* rule_value = value.find("rule");
    if (rule_value != nullptr && rule_value->type == Value::Type::Object) {
        rule_spec_from_json(*rule_value, update.rule);
    } else {
        rule_spec_from_json(value, update.rule);
    }
    update.rule.source_index = index;
    if (update.rule.id.empty() && !update.id.empty()) update.rule.id = update.id;
    return update;
}

std::vector<UpdateSpec> updates_from_json(const Value& root) {
    std::vector<UpdateSpec> updates;
    const Value* array = root.find("updates");
    if (array == nullptr) array = root.find("operations");
    if (array == nullptr || array->type != Value::Type::Array) return updates;
    updates.reserve(array->array.size());
    for (size_t i = 0; i < array->array.size(); ++i) {
        updates.push_back(update_from_json(array->array[i], i));
    }
    return updates;
}

std::vector<std::string> queries_from_json(const Value& root) {
    std::vector<std::string> queries;
    const Value* array = root.find("queries");
    if (array == nullptr) array = root.find("query");
    if (array == nullptr) array = root.find("addresses");
    if (array == nullptr) return queries;

    if (array->type == Value::Type::String) {
        queries.push_back(array->string_value);
        return queries;
    }
    if (array->type != Value::Type::Array) return queries;

    queries.reserve(array->array.size());
    for (const Value& item : array->array) {
        if (item.type == Value::Type::String || item.type == Value::Type::Number) {
            queries.push_back(item.as_string());
        } else if (item.type == Value::Type::Object) {
            const Value* address = item.find("address");
            if (address == nullptr) address = item.find("ip");
            if (address == nullptr) address = item.find("query");
            if (address == nullptr) address = item.find("target");
            queries.push_back(address != nullptr ? address->as_string() : "");
        } else {
            queries.push_back("");
        }
    }
    return queries;
}

Value diagnostic_json(const Diagnostic& diagnostic, const char* kind) {
    Value object = Value::object_value();
    object.object.emplace_back("kind", Value::string(kind));
    object.object.emplace_back("index", Value::integer(static_cast<int64_t>(diagnostic.index)));
    if (!diagnostic.id.empty()) {
        object.object.emplace_back("rule_id", Value::string(diagnostic.id));
    }
    if (!diagnostic.input.empty()) {
        object.object.emplace_back("input", Value::string(diagnostic.input));
    }
    object.object.emplace_back("code", Value::string(diagnostic.code));
    object.object.emplace_back("message", Value::string(diagnostic.message));
    return object;
}

Value match_json(const Match& match) {
    Value object = Value::object_value();
    object.object.emplace_back("status", Value::string("matched"));
    if (match.rule_id_is_numeric && all_digits(match.rule_id)) {
        object.object.emplace_back("rule_id", Value::integer(parse_version_token(match.rule_id)));
    } else {
        object.object.emplace_back("rule_id", Value::string(match.rule_id));
    }
    object.object.emplace_back("prefix_length", Value::integer(match.prefix_length));
    object.object.emplace_back("rule_version", Value::integer(match.rule_version));
    return object;
}

Value result_json(const QueryResult& result) {
    Value object = Value::object_value();
    object.object.emplace_back("index", Value::integer(static_cast<int64_t>(result.index)));
    object.object.emplace_back("input", Value::string(result.input));
    if (!result.valid_address || !result.error.code.empty()) {
        object.object.emplace_back("status", Value::string("error"));
        object.object.emplace_back("error", diagnostic_json(result.error, "query"));
        return object;
    }
    if (result.match.matched) {
        Value matched = match_json(result.match);
        for (auto& member : matched.object) object.object.push_back(std::move(member));
    } else {
        object.object.emplace_back("status", Value::string("no_match"));
        object.object.emplace_back("match", Value::null());
    }
    return object;
}

std::string batch_response_json(const RuleSetStats& stats,
                                const std::vector<Diagnostic>& rule_errors,
                                const std::vector<QueryResult>& results,
                                const std::string* request_id = nullptr) {
    Value response = Value::object_value();
    response.object.emplace_back("ok", Value::boolean(true));
    response.object.emplace_back("schema", Value::string("cidr-batch/v1"));
    if (request_id != nullptr) {
        response.object.emplace_back("request_id", Value::string(*request_id));
    }
    response.object.emplace_back("store_version", Value::integer(static_cast<int64_t>(stats.store_version)));
    response.object.emplace_back("valid_rule_count",
                                 Value::integer(static_cast<int64_t>(stats.valid_rule_count)));
    response.object.emplace_back("index_bytes",
                                 Value::integer(static_cast<int64_t>(stats.index_bytes)));

    size_t matched = 0;
    for (const QueryResult& result : results) if (result.match.matched) ++matched;
    response.object.emplace_back("query_count", Value::integer(static_cast<int64_t>(results.size())));
    response.object.emplace_back("matched_count", Value::integer(static_cast<int64_t>(matched)));

    Value errors = Value::array_value();
    Value rule_error_array = Value::array_value();
    for (const Diagnostic& diagnostic : rule_errors) {
        rule_error_array.array.push_back(diagnostic_json(diagnostic, "rule"));
        errors.array.push_back(diagnostic_json(diagnostic, "rule"));
    }
    for (const QueryResult& result : results) {
        if (!result.valid_address || !result.error.code.empty()) {
            errors.array.push_back(diagnostic_json(result.error, "query"));
        }
    }
    response.object.emplace_back("rule_errors", std::move(rule_error_array));
    response.object.emplace_back("errors", std::move(errors));

    Value result_array = Value::array_value();
    result_array.array.reserve(results.size());
    for (const QueryResult& result : results) {
        result_array.array.push_back(result_json(result));
    }
    response.object.emplace_back("results", std::move(result_array));
    return response.dump();
}

std::vector<RuleSpec> parse_text_rules_file(const std::string& path,
                                            std::vector<Diagnostic>& diagnostics) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open rules file: " + path);
    std::vector<RuleSpec> rules;
    std::string line;
    size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const std::string trimmed = trim_text(line);
        if (trimmed.empty() || trimmed[0] == '#') continue;

        std::vector<std::string> tokens = split_tokens(line);
        RuleSpec spec;
        spec.source_index = line_number - 1;
        if (tokens.size() == 1) {
            spec.id = "rule-" + std::to_string(line_number);
            spec.prefix = tokens[0];
        } else if (tokens.size() >= 2) {
            spec.id = tokens[0];
            spec.prefix = tokens[1];
            if (tokens.size() >= 3) spec.version = parse_version_token(tokens[2]);
            spec.id_is_numeric = all_digits(spec.id);
        } else {
            diagnostics.push_back({line_number - 1, std::string(), line,
                                   "invalid_rule_line", "Rule line is empty"});
            continue;
        }
        rules.push_back(std::move(spec));
    }
    return rules;
}

std::vector<std::string> parse_text_queries_file(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open queries file: " + path);
    std::vector<std::string> queries;
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (trim_text(line).rfind("#", 0) == 0) continue;
        queries.push_back(line);
    }
    return queries;
}

int run_batch(int argc, char** argv) {
    std::string input_path;
    std::string output_path;
    for (int i = 0; i < argc; ++i) {
        std::string argument = argv[i];
        if ((argument == "--input" || argument == "-i") && i + 1 < argc) {
            input_path = argv[++i];
        } else if ((argument == "--output" || argument == "-o") && i + 1 < argc) {
            output_path = argv[++i];
        }
    }

    std::string parse_error;
    Value root = Value::parse(read_all(input_path), &parse_error);
    if (!parse_error.empty()) {
        std::cerr << "{\"ok\":false,\"error\":{\"code\":\"invalid_json\",\"message\":\""
                  << escape_json_string(parse_error) << "\"}}\n";
        return 2;
    }

    RuleSet ruleset;
    std::vector<Diagnostic> rule_errors;
    std::vector<RuleSpec> rules = rules_from_json(root);
    const Value* rules_field = root.find("rules");
    if (rules_field == nullptr) rules_field = root.find("rule_set");
    if (!rules.empty() || rules_field != nullptr) {
        ruleset.replace_rules(std::move(rules), &rule_errors);
    }

    std::vector<UpdateSpec> updates = updates_from_json(root);
    if (!updates.empty()) ruleset.apply_updates(updates, &rule_errors);

    std::vector<std::string> queries = queries_from_json(root);
    std::vector<QueryResult> results = ruleset.query_batch(queries);
    const RuleSetStats stats = ruleset.stats();

    write_all(output_path, batch_response_json(stats, rule_errors, results));
    if (!output_path.empty() && output_path != "-") std::cout << '\n';
    return 0;
}

int run_stream() {
    RuleSet ruleset;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (trim_text(line).empty()) continue;

        std::string parse_error;
        Value command = Value::parse(line, &parse_error);
        if (!parse_error.empty()) {
            std::cout << "{\"ok\":false,\"error\":{\"code\":\"invalid_json\",\"message\":\""
                      << escape_json_string(parse_error) << "\"}}\n";
            continue;
        }

        std::string request_id;
        if (const Value* id = command.find("request_id")) request_id = id->as_string();
        std::string operation;
        const Value* op = command.find("op");
        if (op == nullptr) op = command.find("type");
        if (op != nullptr) operation = trim_text(op->as_string());
        std::transform(operation.begin(), operation.end(), operation.begin(),
                       [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });

        std::vector<Diagnostic> errors;
        std::vector<QueryResult> results;
        RuleSetStats stats = ruleset.stats();
        if (operation == "replace" || operation == "load" || operation == "rules") {
            ruleset.replace_rules(rules_from_json(command), &errors);
            stats = ruleset.stats();
        } else if (operation == "upsert" || operation == "put" || operation == "add") {
            UpdateSpec update = update_from_json(command, 0);
            std::vector<UpdateSpec> updates{std::move(update)};
            ruleset.apply_updates(updates, &errors);
            stats = ruleset.stats();
        } else if (operation == "update" || operation == "apply") {
            ruleset.apply_updates(updates_from_json(command), &errors);
            stats = ruleset.stats();
        } else if (operation == "delete" || operation == "remove") {
            UpdateSpec update = update_from_json(command, 0);
            std::vector<UpdateSpec> updates{std::move(update)};
            ruleset.apply_updates(updates, &errors);
            stats = ruleset.stats();
        } else if (operation == "query") {
            results = ruleset.query_batch(queries_from_json(command));
            stats = ruleset.stats();
        } else if (operation == "stats") {
            stats = ruleset.stats();
            Value response = Value::object_value();
            response.object.emplace_back("ok", Value::boolean(true));
            if (!request_id.empty()) response.object.emplace_back("request_id", Value::string(request_id));
            response.object.emplace_back("store_version", Value::integer(static_cast<int64_t>(stats.store_version)));
            response.object.emplace_back("valid_rule_count", Value::integer(static_cast<int64_t>(stats.valid_rule_count)));
            response.object.emplace_back("index_bytes", Value::integer(static_cast<int64_t>(stats.index_bytes)));
            std::cout << response.dump() << '\n';
            continue;
        } else if (operation == "reset") {
            ruleset = RuleSet();
            stats = ruleset.stats();
        } else {
            Value response = Value::object_value();
            response.object.emplace_back("ok", Value::boolean(false));
            response.object.emplace_back("error", Value::string("unknown stream operation: " + operation));
            std::cout << response.dump() << '\n';
            continue;
        }

        std::cout << batch_response_json(stats, errors, results,
                                         request_id.empty() ? nullptr : &request_id)
                  << '\n';
    }
    return 0;
}

int run_text(int argc, char** argv) {
    std::string rules_path;
    std::string queries_path;
    std::string output_path;
    std::vector<std::string> positional;
    for (int i = 0; i < argc; ++i) {
        std::string argument = argv[i];
        if ((argument == "--rules" || argument == "-r") && i + 1 < argc) rules_path = argv[++i];
        else if ((argument == "--queries" || argument == "-q") && i + 1 < argc) queries_path = argv[++i];
        else if ((argument == "--output" || argument == "-o") && i + 1 < argc) output_path = argv[++i];
        else if (!argument.empty() && argument[0] != '-') positional.push_back(argument);
    }
    if (rules_path.empty() && positional.size() >= 1) rules_path = positional[0];
    if (queries_path.empty() && positional.size() >= 2) queries_path = positional[1];
    if (rules_path.empty() || queries_path.empty()) {
        std::cerr << "usage: cidr-query text --rules rules.txt --queries queries.txt [--output response.json]\n";
        return 64;
    }

    std::vector<Diagnostic> rule_errors;
    std::vector<RuleSpec> rules = parse_text_rules_file(rules_path, rule_errors);
    RuleSet ruleset;
    ruleset.replace_rules(std::move(rules), &rule_errors);
    std::vector<std::string> queries = parse_text_queries_file(queries_path);
    std::vector<QueryResult> results = ruleset.query_batch(queries);
    write_all(output_path, batch_response_json(ruleset.stats(), rule_errors, results));
    if (!output_path.empty() && output_path != "-") std::cout << '\n';
    return 0;
}

void print_usage() {
    std::cerr <<
        "cidr-query batch [--input request.json] [--output response.json]\n"
        "cidr-query stream\n"
        "cidr-query text --rules rules.txt --queries queries.txt [--output response.json]\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 2) {
            std::string command = argv[1];
            if (command == "batch") return run_batch(argc - 2, argv + 2);
            if (command == "stream") return run_stream();
            if (command == "text") return run_text(argc - 2, argv + 2);
            if (command == "--help" || command == "-h" || command == "help") {
                print_usage();
                return 0;
            }
        }
        return run_batch(argc - 1, argv + 1);
    } catch (const std::exception& error) {
        std::cerr << "{\"ok\":false,\"error\":{\"code\":\"internal_error\",\"message\":\""
                  << escape_json_string(error.what()) << "\"}}\n";
        return 1;
    }
}
