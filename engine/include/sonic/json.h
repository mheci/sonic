#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sonic::json {

class Value {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    using Array = std::vector<Value>;
    using Object = std::map<std::string, Value>;

    Value() : type_(Type::Null) {}
    Value(std::nullptr_t) : type_(Type::Null) {}
    Value(bool b) : type_(Type::Bool), b_(b) {}
    Value(int i) : type_(Type::Number), n_(static_cast<double>(i)) {}
    Value(int64_t i) : type_(Type::Number), n_(static_cast<double>(i)) {}
    Value(uint64_t i) : type_(Type::Number), n_(static_cast<double>(i)) {}
    Value(double d) : type_(Type::Number), n_(d) {}
    Value(const char* s) : type_(Type::String), s_(s ? s : "") {}
    Value(std::string s) : type_(Type::String), s_(std::move(s)) {}
    Value(Array a) : type_(Type::Array), a_(std::move(a)) {}
    Value(Object o) : type_(Type::Object), o_(std::move(o)) {}

    static Value array() { return Value(Array{}); }
    static Value object() { return Value(Object{}); }

    Type type() const { return type_; }
    bool is_null() const { return type_ == Type::Null; }
    bool is_bool() const { return type_ == Type::Bool; }
    bool is_number() const { return type_ == Type::Number; }
    bool is_string() const { return type_ == Type::String; }
    bool is_array() const { return type_ == Type::Array; }
    bool is_object() const { return type_ == Type::Object; }

    bool as_bool(bool def = false) const { return is_bool() ? b_ : def; }
    double as_double(double def = 0.0) const { return is_number() ? n_ : def; }
    int64_t as_i64(int64_t def = 0) const { return is_number() ? static_cast<int64_t>(n_) : def; }
    uint64_t as_u64(uint64_t def = 0) const { return is_number() ? static_cast<uint64_t>(n_) : def; }
    const std::string& as_string() const {
        static const std::string empty;
        return is_string() ? s_ : empty;
    }
    std::string as_string(std::string_view def) const {
        return is_string() ? s_ : std::string(def);
    }
    const Array& as_array() const {
        static const Array empty;
        return is_array() ? a_ : empty;
    }
    Array& as_array_mut() {
        if (!is_array()) { type_ = Type::Array; a_.clear(); }
        return a_;
    }
    const Object& as_object() const {
        static const Object empty;
        return is_object() ? o_ : empty;
    }
    Object& as_object_mut() {
        if (!is_object()) { type_ = Type::Object; o_.clear(); }
        return o_;
    }

    bool contains(const std::string& key) const {
        return is_object() && o_.find(key) != o_.end();
    }

    const Value& at(const std::string& key) const {
        static const Value null_v;
        if (!is_object()) return null_v;
        auto it = o_.find(key);
        return it == o_.end() ? null_v : it->second;
    }

    Value& operator[](const std::string& key) {
        return as_object_mut()[key];
    }

    void push_back(Value v) {
        as_array_mut().push_back(std::move(v));
    }

    std::string dump() const {
        std::string out;
        dump_into(out);
        return out;
    }

private:
    static void escape_string(const std::string& s, std::string& out) {
        out.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b";  break;
                case '\f': out += "\\f";  break;
                case '\n': out += "\\n";  break;
                case '\r': out += "\\r";  break;
                case '\t': out += "\\t";  break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
        }
        out.push_back('"');
    }

    void dump_into(std::string& out) const {
        switch (type_) {
            case Type::Null:
                out += "null";
                break;
            case Type::Bool:
                out += b_ ? "true" : "false";
                break;
            case Type::Number: {
                if (!std::isfinite(n_)) {
                    out += "null";
                } else if (std::floor(n_) == n_ && std::abs(n_) < 9007199254740992.0) {
                    char buf[64];
                    std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(n_));
                    out += buf;
                } else {
                    char buf[64];
                    std::snprintf(buf, sizeof(buf), "%.12g", n_);
                    out += buf;
                }
                break;
            }
            case Type::String:
                escape_string(s_, out);
                break;
            case Type::Array:
                out.push_back('[');
                for (size_t i = 0; i < a_.size(); ++i) {
                    if (i) out.push_back(',');
                    a_[i].dump_into(out);
                }
                out.push_back(']');
                break;
            case Type::Object:
                out.push_back('{');
                bool first = true;
                for (const auto& [k, v] : o_) {
                    if (!first) out.push_back(',');
                    first = false;
                    escape_string(k, out);
                    out.push_back(':');
                    v.dump_into(out);
                }
                out.push_back('}');
                break;
        }
    }

    Type type_ = Type::Null;
    bool b_ = false;
    double n_ = 0.0;
    std::string s_;
    Array a_;
    Object o_;
};

class Parser {
public:
    explicit Parser(std::string_view src) : src_(src), pos_(0) {}

    Value parse() {
        skip_ws();
        Value v = parse_value();
        skip_ws();
        return v;
    }

private:
    void skip_ws() {
        while (pos_ < src_.size() &&
               (src_[pos_] == ' ' || src_[pos_] == '\t' || src_[pos_] == '\r' || src_[pos_] == '\n')) {
            ++pos_;
        }
    }

    char peek() const { return pos_ < src_.size() ? src_[pos_] : '\0'; }
    char get() { return pos_ < src_.size() ? src_[pos_++] : '\0'; }

    Value parse_value() {
        skip_ws();
        char c = peek();
        if (c == '"') return Value(parse_string());
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == 't') { expect("true"); return Value(true); }
        if (c == 'f') { expect("false"); return Value(false); }
        if (c == 'n') { expect("null"); return Value(nullptr); }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw std::runtime_error(std::string("JSON parse error at offset ") + std::to_string(pos_));
    }

    void expect(std::string_view lit) {
        if (src_.substr(pos_, lit.size()) != lit) {
            throw std::runtime_error("JSON expected literal: " + std::string(lit));
        }
        pos_ += lit.size();
    }

    static void append_utf8(uint32_t cp, std::string& out) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    uint32_t parse_hex4() {
        uint32_t val = 0;
        for (int i = 0; i < 4; ++i) {
            char c = get();
            val <<= 4;
            if (c >= '0' && c <= '9') val |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') val |= static_cast<uint32_t>(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') val |= static_cast<uint32_t>(10 + c - 'A');
            else throw std::runtime_error("Invalid unicode escape in JSON");
        }
        return val;
    }

    std::string parse_string() {
        if (get() != '"') throw std::runtime_error("JSON expected '\"'");
        std::string out;
        while (pos_ < src_.size()) {
            char c = get();
            if (c == '"') return out;
            if (c == '\\') {
                char e = get();
                switch (e) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 1 < src_.size() &&
                            src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            uint32_t low = parse_hex4();
                            if (low >= 0xDC00 && low <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                            }
                        }
                        append_utf8(cp, out);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    Value parse_number() {
        size_t start = pos_;
        if (peek() == '-') ++pos_;
        while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        if (peek() == '.') {
            ++pos_;
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        if (peek() == 'e' || peek() == 'E') {
            ++pos_;
            if (peek() == '+' || peek() == '-') ++pos_;
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        std::string tmp(src_.substr(start, pos_ - start));
        return Value(std::strtod(tmp.c_str(), nullptr));
    }

    Value parse_array() {
        get(); // '['
        Value::Array arr;
        skip_ws();
        if (peek() == ']') { get(); return Value(std::move(arr)); }
        while (true) {
            arr.push_back(parse_value());
            skip_ws();
            char c = get();
            if (c == ']') break;
            if (c != ',') throw std::runtime_error("JSON expected ',' or ']'");
        }
        return Value(std::move(arr));
    }

    Value parse_object() {
        get(); // '{'
        Value::Object obj;
        skip_ws();
        if (peek() == '}') { get(); return Value(std::move(obj)); }
        while (true) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            if (get() != ':') throw std::runtime_error("JSON expected ':'");
            Value val = parse_value();
            obj.emplace(std::move(key), std::move(val));
            skip_ws();
            char c = get();
            if (c == '}') break;
            if (c != ',') throw std::runtime_error("JSON expected ',' or '}'");
        }
        return Value(std::move(obj));
    }

    std::string_view src_;
    size_t pos_ = 0;
};

inline Value parse(std::string_view src) {
    return Parser(src).parse();
}

} // namespace sonic::json
