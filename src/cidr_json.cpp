#include "cidr_json.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>

namespace cidr::json {

std::string escape_json_string(const std::string& text) {
    std::string output;
    output.reserve(text.size() + 8);
    for (unsigned char ch : text) {
        switch (ch) {
            case '"': output += "\\\""; break;
            case '\\': output += "\\\\"; break;
            case '\b': output += "\\b"; break;
            case '\f': output += "\\f"; break;
            case '\n': output += "\\n"; break;
            case '\r': output += "\\r"; break;
            case '\t': output += "\\t"; break;
            default:
                if (ch < 0x20) {
                    char buffer[7];
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x", ch);
                    output += buffer;
                } else {
                    output.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return output;
}

std::string Value::dump() const {
    switch (type) {
        case Type::Null:
            return "null";
        case Type::Boolean:
            return bool_value ? "true" : "false";
        case Type::Number: {
            if (int_value == number_value && std::isfinite(number_value)) {
                return std::to_string(int_value);
            }
            std::ostringstream stream;
            stream.precision(17);
            stream << number_value;
            return stream.str();
        }
        case Type::String:
            return "\"" + escape_json_string(string_value) + "\"";
        case Type::Array: {
            std::string output = "[";
            for (size_t i = 0; i < array.size(); ++i) {
                if (i != 0) output += ",";
                output += array[i].dump();
            }
            output += "]";
            return output;
        }
        case Type::Object: {
            std::string output = "{";
            for (size_t i = 0; i < object.size(); ++i) {
                if (i != 0) output += ",";
                output += "\"" + escape_json_string(object[i].first) + "\":";
                output += object[i].second.dump();
            }
            output += "}";
            return output;
        }
    }
    return "null";
}

namespace {

class Parser {
public:
    explicit Parser(const std::string& source) : source_(source) {}

    Value parse(std::string* error) {
        skip_whitespace();
        Value value = parse_value();
        if (!error_.empty()) {
            if (error) *error = error_;
            return Value::null();
        }
        skip_whitespace();
        if (position_ != source_.size()) {
            fail("unexpected trailing characters");
            if (error) *error = error_;
            return Value::null();
        }
        return value;
    }

private:
    const std::string& source_;
    size_t position_ = 0;
    std::string error_;

    void fail(const std::string& message) {
        if (error_.empty()) {
            error_ = message + " at byte " + std::to_string(position_);
        }
    }

    char peek() const {
        return position_ < source_.size() ? source_[position_] : '\0';
    }

    char consume() {
        return source_[position_++];
    }

    bool consume_literal(const char* literal) {
        size_t length = std::string(literal).size();
        if (source_.compare(position_, length, literal) != 0) return false;
        position_ += length;
        return true;
    }

    void skip_whitespace() {
        while (position_ < source_.size()) {
            char ch = source_[position_];
            if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') ++position_;
            else break;
        }
    }

    static int hex_value(char ch) {
        if (ch >= '0' && ch <= '9') return ch - '0';
        if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
        if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
        return -1;
    }

    void append_utf8(std::string& output, uint32_t codepoint) {
        if (codepoint <= 0x7f) {
            output.push_back(static_cast<char>(codepoint));
        } else if (codepoint <= 0x7ff) {
            output.push_back(static_cast<char>(0xc0 | (codepoint >> 6)));
            output.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
        } else if (codepoint <= 0xffff) {
            output.push_back(static_cast<char>(0xe0 | (codepoint >> 12)));
            output.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
            output.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
        } else {
            output.push_back(static_cast<char>(0xf0 | (codepoint >> 18)));
            output.push_back(static_cast<char>(0x80 | ((codepoint >> 12) & 0x3f)));
            output.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
            output.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
        }
    }

    std::string parse_string() {
        consume();  // opening quote
        std::string output;
        while (position_ < source_.size()) {
            char ch = consume();
            if (ch == '"') return output;
            if (ch != '\\') {
                output.push_back(ch);
                continue;
            }
            if (position_ >= source_.size()) break;
            char escaped = consume();
            switch (escaped) {
                case '"': output.push_back('"'); break;
                case '\\': output.push_back('\\'); break;
                case '/': output.push_back('/'); break;
                case 'b': output.push_back('\b'); break;
                case 'f': output.push_back('\f'); break;
                case 'n': output.push_back('\n'); break;
                case 'r': output.push_back('\r'); break;
                case 't': output.push_back('\t'); break;
                case 'u': {
                    uint32_t codepoint = 0;
                    for (int i = 0; i < 4; ++i) {
                        if (position_ >= source_.size()) {
                            fail("invalid unicode escape");
                            return output;
                        }
                        int digit = hex_value(consume());
                        if (digit < 0) {
                            fail("invalid unicode hex digit");
                            return output;
                        }
                        codepoint = codepoint * 16 + static_cast<uint32_t>(digit);
                    }
                    if (codepoint >= 0xd800 && codepoint <= 0xdbff &&
                        position_ + 6 <= source_.size() && source_[position_] == '\\' &&
                        source_[position_ + 1] == 'u') {
                        position_ += 2;
                        uint32_t low = 0;
                        for (int i = 0; i < 4; ++i) {
                            int digit = hex_value(consume());
                            if (digit < 0) {
                                fail("invalid low surrogate");
                                return output;
                            }
                            low = low * 16 + static_cast<uint32_t>(digit);
                        }
                        codepoint = 0x10000 + ((codepoint - 0xd800) << 10) + (low - 0xdc00);
                    }
                    append_utf8(output, codepoint);
                    break;
                }
                default:
                    fail("invalid JSON escape");
                    return output;
            }
        }
        fail("unterminated JSON string");
        return output;
    }

    Value parse_number() {
        size_t begin = position_;
        if (peek() == '-') consume();
        while (position_ < source_.size()) {
            char ch = peek();
            if ((ch >= '0' && ch <= '9') || ch == '.' || ch == 'e' || ch == 'E' ||
                ch == '+' || ch == '-') {
                consume();
            } else {
                break;
            }
        }
        std::string token = source_.substr(begin, position_ - begin);
        Value value = Value::number(std::strtod(token.c_str(), nullptr));
        if (token.find_first_of(".eE") == std::string::npos) {
            try {
                value.int_value = std::stoll(token);
                value.type = Value::Type::Number;
            } catch (...) {
                value.int_value = 0;
            }
        }
        return value;
    }

    Value parse_array() {
        consume();  // [
        Value array = Value::array_value();
        skip_whitespace();
        if (peek() == ']') {
            consume();
            return array;
        }
        while (true) {
            skip_whitespace();
            array.array.push_back(parse_value());
            if (!error_.empty()) return array;
            skip_whitespace();
            char separator = consume();
            if (separator == ',') continue;
            if (separator == ']') return array;
            fail("expected ',' or ']' in array");
            return array;
        }
    }

    Value parse_object() {
        consume();  // {
        Value object = Value::object_value();
        skip_whitespace();
        if (peek() == '}') {
            consume();
            return object;
        }
        while (true) {
            skip_whitespace();
            if (peek() != '"') {
                fail("object key must be a string");
                return object;
            }
            std::string key = parse_string();
            if (!error_.empty()) return object;
            skip_whitespace();
            if (consume() != ':') {
                fail("expected ':' after object key");
                return object;
            }
            skip_whitespace();
            Value member = parse_value();
            if (!error_.empty()) return object;
            object.object.emplace_back(std::move(key), std::move(member));
            skip_whitespace();
            char separator = consume();
            if (separator == ',') continue;
            if (separator == '}') return object;
            fail("expected ',' or '}' in object");
            return object;
        }
    }

    Value parse_value() {
        skip_whitespace();
        char ch = peek();
        if (ch == '"') return Value::string(parse_string());
        if (ch == '{') return parse_object();
        if (ch == '[') return parse_array();
        if (ch == 't') {
            if (consume_literal("true")) return Value::boolean(true);
            fail("invalid literal");
            return Value::null();
        }
        if (ch == 'f') {
            if (consume_literal("false")) return Value::boolean(false);
            fail("invalid literal");
            return Value::null();
        }
        if (ch == 'n') {
            if (consume_literal("null")) return Value::null();
            fail("invalid literal");
            return Value::null();
        }
        if (ch == '-' || (ch >= '0' && ch <= '9')) return parse_number();
        fail("unexpected JSON token");
        return Value::null();
    }
};

}  // namespace

Value Value::parse(const std::string& text, std::string* error) {
    Parser parser(text);
    return parser.parse(error);
}

}  // namespace cidr::json
