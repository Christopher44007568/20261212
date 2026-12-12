#pragma once

#include <cstdint>
#include <cctype>
#include <string>
#include <utility>
#include <vector>

namespace cidr::json {

class Value {
public:
    enum class Type { Null, Boolean, Number, String, Array, Object };

    Type type = Type::Null;
    bool bool_value = false;
    int64_t int_value = 0;
    double number_value = 0.0;
    std::string string_value;
    std::vector<Value> array;
    std::vector<std::pair<std::string, Value>> object;

    static Value null() { return Value{}; }
    static Value boolean(bool value) {
        Value result;
        result.type = Type::Boolean;
        result.bool_value = value;
        return result;
    }
    static Value integer(int64_t value) {
        Value result;
        result.type = Type::Number;
        result.int_value = value;
        result.number_value = static_cast<double>(value);
        return result;
    }
    static Value number(double value) {
        Value result;
        result.type = Type::Number;
        result.number_value = value;
        result.int_value = static_cast<int64_t>(value);
        return result;
    }
    static Value string(std::string value) {
        Value result;
        result.type = Type::String;
        result.string_value = std::move(value);
        return result;
    }
    static Value array_value() {
        Value result;
        result.type = Type::Array;
        return result;
    }
    static Value object_value() {
        Value result;
        result.type = Type::Object;
        return result;
    }

    const Value* find(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        for (const auto& member : object) {
            if (member.first == key) return &member.second;
        }
        return nullptr;
    }

    const Value& at(const std::string& key) const {
        const Value* value = find(key);
        if (value == nullptr) return null_value();
        return *value;
    }

    std::string as_string(const std::string& fallback = "") const {
        if (type == Type::String) return string_value;
        if (type == Type::Number) return std::to_string(int_value);
        if (type == Type::Boolean) return bool_value ? "true" : "false";
        return fallback;
    }

    int64_t as_integer(int64_t fallback = 0) const {
        if (type == Type::Number) return int_value;
        if (type == Type::String) {
            try {
                size_t used = 0;
                int64_t parsed = std::stoll(string_value, &used, 10);
                while (used < string_value.size() &&
                       std::isspace(static_cast<unsigned char>(string_value[used]))) {
                    ++used;
                }
                return used == string_value.size() ? parsed : fallback;
            } catch (...) {
                return fallback;
            }
        }
        return fallback;
    }

    bool as_boolean(bool fallback = false) const {
        if (type == Type::Boolean) return bool_value;
        if (type == Type::String) return string_value == "true" || string_value == "1";
        if (type == Type::Number) return int_value != 0;
        return fallback;
    }

    std::string dump() const;
    static Value parse(const std::string& text, std::string* error = nullptr);

private:
    static const Value& null_value() {
        static const Value value;
        return value;
    }
};

std::string escape_json_string(const std::string& text);

}  // namespace cidr::json
