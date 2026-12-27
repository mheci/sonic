#pragma once

#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sonic::json {

namespace detail {

inline constexpr std::array<uint8_t, 256> make_escape_table() {
    std::array<uint8_t, 256> t{};
    for (int i = 0; i < 0x20; ++i) t[static_cast<size_t>(i)] = 1;
    t[static_cast<size_t>('"')]  = '"';
    t[static_cast<size_t>('\\')] = '\\';
    t[static_cast<size_t>('\b')] = 'b';
    t[static_cast<size_t>('\f')] = 'f';
    t[static_cast<size_t>('\n')] = 'n';
    t[static_cast<size_t>('\r')] = 'r';
    t[static_cast<size_t>('\t')] = 't';
    return t;
}

inline constexpr std::array<uint8_t, 256> kEscapeTable = make_escape_table();

inline constexpr std::array<uint8_t, 256> make_ws_table() {
    std::array<uint8_t, 256> t{};
    t[static_cast<size_t>(' ')]  = 1;
    t[static_cast<size_t>('\t')] = 1;
    t[static_cast<size_t>('\r')] = 1;
    t[static_cast<size_t>('\n')] = 1;
    return t;
}

inline constexpr std::array<uint8_t, 256> kWsTable = make_ws_table();

inline constexpr std::array<int8_t, 256> make_hex_table() {
    std::array<int8_t, 256> t{};
    for (int i = 0; i < 256; ++i) t[static_cast<size_t>(i)] = -1;
    for (int c = '0'; c <= '9'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - '0');
    for (int c = 'a'; c <= 'f'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(10 + c - 'a');
    for (int c = 'A'; c <= 'F'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(10 + c - 'A');
    return t;
}

inline constexpr std::array<int8_t, 256> kHexTable = make_hex_table();
inline constexpr char kHexDigits[16] = {
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'
};

inline constexpr double kPow10Pos[23] = {
    1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,
    1e8,  1e9,  1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
    1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22
};

inline constexpr char kDigitPairs[201] =
    "00010203040506070809"
    "10111213141516171819"
    "20212223242526272829"
    "30313233343536373839"
    "40414243444546474849"
    "50515253545556575859"
    "60616263646566676869"
    "70717273747576777879"
    "80818283848586878889"
    "90919293949596979899";

inline void append_i64(int64_t val, std::string& out) {
    char buf[24];
    char* p = buf + sizeof(buf);
    const bool neg = val < 0;
    uint64_t u = neg ? (static_cast<uint64_t>(-(val + 1)) + 1u) : static_cast<uint64_t>(val);
    while (u >= 100u) {
        const uint64_t q = u / 100u;
        const size_t r = static_cast<size_t>((u - q * 100u) * 2u);
        u = q;
        p -= 2;
        p[0] = kDigitPairs[r];
        p[1] = kDigitPairs[r + 1];
    }
    if (u >= 10u) {
        const size_t r = static_cast<size_t>(u * 2u);
        p -= 2;
        p[0] = kDigitPairs[r];
        p[1] = kDigitPairs[r + 1];
    } else {
        *--p = static_cast<char>('0' + u);
    }
    if (neg) *--p = '-';
    out.append(p, static_cast<size_t>((buf + sizeof(buf)) - p));
}

inline void escape_string_into(std::string_view s, std::string& out) {
    out.push_back('"');
    const char* data = s.data();
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const size_t start = i;
        while (i < n && kEscapeTable[static_cast<unsigned char>(data[i])] == 0) {
            ++i;
        }
        if (i > start) {
            out.append(data + start, i - start);
        }
        if (i < n) {
            const unsigned char c = static_cast<unsigned char>(data[i++]);
            const uint8_t tag = kEscapeTable[c];
            if (tag != 1) {
                char seq[2] = {'\\', static_cast<char>(tag)};
                out.append(seq, 2);
            } else {
                char seq[6] = {
                    '\\', 'u', '0', '0',
                    kHexDigits[(c >> 4) & 0xFu],
                    kHexDigits[c & 0xFu]
                };
                out.append(seq, 6);
            }
        }
    }
    out.push_back('"');
}

} // namespace detail

class Value {
public:
    enum class Type : uint8_t { Null, Bool, Number, String, Array, Object };

    using Array = std::vector<Value>;
    using Object = std::map<std::string, Value, std::less<>>;

    Value() noexcept : type_(Type::Null), b_(false) {}
    Value(std::nullptr_t) noexcept : type_(Type::Null), b_(false) {}
    Value(bool b) noexcept : type_(Type::Bool), b_(b) {}
    Value(int i) noexcept : type_(Type::Number), n_(static_cast<double>(i)) {}
    Value(int64_t i) noexcept : type_(Type::Number), n_(static_cast<double>(i)) {}
    Value(uint64_t i) noexcept : type_(Type::Number), n_(static_cast<double>(i)) {}
    Value(double d) noexcept : type_(Type::Number), n_(d) {}
    Value(const char* s) : type_(Type::String) {
        new (&s_) std::string(s ? s : "");
    }
    Value(std::string_view sv) : type_(Type::String) {
        new (&s_) std::string(sv);
    }
    Value(std::string s) noexcept : type_(Type::String) {
        new (&s_) std::string(std::move(s));
    }
    Value(Array a) : type_(Type::Array), a_(new Array(std::move(a))) {}
    Value(Object o) : type_(Type::Object), o_(new Object(std::move(o))) {}

    Value(const Value& other) : type_(other.type_) {
        switch (type_) {
            case Type::Null:   b_ = false; break;
            case Type::Bool:   b_ = other.b_; break;
            case Type::Number: n_ = other.n_; break;
            case Type::String: new (&s_) std::string(other.s_); break;
            case Type::Array:  a_ = new Array(*other.a_); break;
            case Type::Object: o_ = new Object(*other.o_); break;
        }
    }

    Value(Value&& other) noexcept : type_(other.type_) {
        switch (type_) {
            case Type::Null:   b_ = false; break;
            case Type::Bool:   b_ = other.b_; break;
            case Type::Number: n_ = other.n_; break;
            case Type::String: new (&s_) std::string(std::move(other.s_)); break;
            case Type::Array:  a_ = other.a_; other.a_ = nullptr; other.type_ = Type::Null; break;
            case Type::Object: o_ = other.o_; other.o_ = nullptr; other.type_ = Type::Null; break;
        }
    }

    Value& operator=(const Value& other) {
        if (this == &other) return *this;
        Value tmp(other);
        *this = std::move(tmp);
        return *this;
    }

    Value& operator=(Value&& other) noexcept {
        if (this == &other) return *this;
        destroy();
        type_ = other.type_;
        switch (type_) {
            case Type::Null:   b_ = false; break;
            case Type::Bool:   b_ = other.b_; break;
            case Type::Number: n_ = other.n_; break;
            case Type::String: new (&s_) std::string(std::move(other.s_)); break;
            case Type::Array:  a_ = other.a_; other.a_ = nullptr; other.type_ = Type::Null; break;
            case Type::Object: o_ = other.o_; other.o_ = nullptr; other.type_ = Type::Null; break;
        }
        return *this;
    }

    ~Value() { destroy(); }

    static Value array() { return Value(Array{}); }
    static Value object() { return Value(Object{}); }

    Type type() const noexcept { return type_; }
    bool is_null() const noexcept { return type_ == Type::Null; }
    bool is_bool() const noexcept { return type_ == Type::Bool; }
    bool is_number() const noexcept { return type_ == Type::Number; }
    bool is_string() const noexcept { return type_ == Type::String; }
    bool is_array() const noexcept { return type_ == Type::Array; }
    bool is_object() const noexcept { return type_ == Type::Object; }

    bool as_bool(bool def = false) const noexcept { return is_bool() ? b_ : def; }
    double as_double(double def = 0.0) const noexcept { return is_number() ? n_ : def; }
    int64_t as_i64(int64_t def = 0) const noexcept { return is_number() ? static_cast<int64_t>(n_) : def; }
    uint64_t as_u64(uint64_t def = 0) const noexcept { return is_number() ? static_cast<uint64_t>(n_) : def; }
    const std::string& as_string() const {
        static const std::string empty;
        return is_string() ? s_ : empty;
    }
    std::string as_string(std::string_view def) const {
        return is_string() ? s_ : std::string(def);
    }
    const Array& as_array() const {
        static const Array empty;
        return is_array() ? *a_ : empty;
    }
    Array& as_array_mut() {
        if (!is_array()) {
            destroy();
            type_ = Type::Array;
            a_ = new Array();
        }
        return *a_;
    }
    const Object& as_object() const {
        static const Object empty;
        return is_object() ? *o_ : empty;
    }
    Object& as_object_mut() {
        if (!is_object()) {
            destroy();
            type_ = Type::Object;
            o_ = new Object();
        }
        return *o_;
    }

    bool contains(std::string_view key) const {
        return is_object() && o_->find(key) != o_->end();
    }

    const Value& at(std::string_view key) const {
        static const Value null_v;
        if (!is_object()) return null_v;
        auto it = o_->find(key);
        return it == o_->end() ? null_v : it->second;
    }

    Value& operator[](const std::string& key) {
        return as_object_mut()[key];
    }

    void push_back(Value v) {
        as_array_mut().push_back(std::move(v));
    }

    size_t estimate_dump_size(int depth = 0) const noexcept {
        switch (type_) {
            case Type::Null:   return 4;
            case Type::Bool:   return b_ ? 4 : 5;
            case Type::Number: return 10;
            case Type::String: return s_.size() + 2;
            case Type::Array: {
                if (a_->empty()) return 2;
                if (depth >= 4) return a_->size() * 12 + 2;
                const size_t sample = (*a_)[0].estimate_dump_size(depth + 1) + 1;
                return a_->size() * sample + 2;
            }
            case Type::Object: {
                if (o_->empty()) return 2;
                if (depth >= 4) return o_->size() * 32 + 2;
                size_t sz = 2;
                for (const auto& [k, v] : *o_) sz += k.size() + 4 + v.estimate_dump_size(depth + 1);
                return sz;
            }
        }
        return 4;
    }

    void dump_into(std::string& out) const {
        switch (type_) {
            case Type::Null:
                out.append("null", 4);
                break;
            case Type::Bool:
                if (b_) out.append("true", 4);
                else out.append("false", 5);
                break;
            case Type::Number: {
                if (!std::isfinite(n_)) {
                    out.append("null", 4);
                } else if (n_ >= -9007199254740991.0 && n_ <= 9007199254740991.0 &&
                           static_cast<double>(static_cast<int64_t>(n_)) == n_) {
                    detail::append_i64(static_cast<int64_t>(n_), out);
                } else {
                    char buf[64];
                    auto res = std::to_chars(buf, buf + sizeof(buf), n_);
                    if (res.ec == std::errc()) {
                        out.append(buf, static_cast<size_t>(res.ptr - buf));
                    } else {
                        const int len = std::snprintf(buf, sizeof(buf), "%.12g", n_);
                        if (len > 0) out.append(buf, static_cast<size_t>(len));
                    }
                }
                break;
            }
            case Type::String:
                detail::escape_string_into(s_, out);
                break;
            case Type::Array:
                out.push_back('[');
                for (size_t i = 0; i < a_->size(); ++i) {
                    if (i) out.push_back(',');
                    (*a_)[i].dump_into(out);
                }
                out.push_back(']');
                break;
            case Type::Object:
                out.push_back('{');
                bool first = true;
                for (const auto& [k, v] : *o_) {
                    if (!first) out.push_back(',');
                    first = false;
                    detail::escape_string_into(k, out);
                    out.push_back(':');
                    v.dump_into(out);
                }
                out.push_back('}');
                break;
        }
    }

    std::string dump() const {
        std::string out;
        out.reserve(estimate_dump_size());
        dump_into(out);
        return out;
    }

private:
    void destroy() noexcept {
        switch (type_) {
            case Type::String:
                s_.~basic_string();
                break;
            case Type::Array:
                delete a_;
                break;
            case Type::Object:
                delete o_;
                break;
            default:
                break;
        }
        type_ = Type::Null;
    }

    Type type_ = Type::Null;
    union {
        bool b_;
        double n_;
        std::string s_;
        Array* a_;
        Object* o_;
    };
};

class Parser {
public:
    explicit Parser(std::string_view src) noexcept
        : base_(src.data()), p_(src.data()), end_(src.data() + src.size()) {}

    Value parse() {
        skip_ws();
        Value v = parse_value();
        skip_ws();
        return v;
    }

private:
    void skip_ws() noexcept {
        const char* p = p_;
        const char* e = end_;
        while (p < e && detail::kWsTable[static_cast<unsigned char>(*p)]) {
            ++p;
        }
        p_ = p;
    }

    char peek() const noexcept { return p_ < end_ ? *p_ : '\0'; }
    char get() noexcept { return p_ < end_ ? *p_++ : '\0'; }

    Value parse_value() {
        skip_ws();
        if (p_ >= end_) {
            throw std::runtime_error(std::string("JSON parse error at offset ") +
                                     std::to_string(static_cast<size_t>(p_ - base_)));
        }
        const char c = *p_;
        if (c == '"') return Value(parse_string());
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == 't') { expect("true", 4); return Value(true); }
        if (c == 'f') { expect("false", 5); return Value(false); }
        if (c == 'n') { expect("null", 4); return Value(nullptr); }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw std::runtime_error(std::string("JSON parse error at offset ") +
                                 std::to_string(static_cast<size_t>(p_ - base_)));
    }

    void expect(const char* lit, size_t len) {
        if (static_cast<size_t>(end_ - p_) < len || std::memcmp(p_, lit, len) != 0) {
            throw std::runtime_error("JSON expected literal: " + std::string(lit, len));
        }
        p_ += len;
    }

    static void append_utf8(uint32_t cp, std::string& out) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            char buf[2] = {
                static_cast<char>(0xC0 | (cp >> 6)),
                static_cast<char>(0x80 | (cp & 0x3F))
            };
            out.append(buf, 2);
        } else if (cp <= 0xFFFF) {
            char buf[3] = {
                static_cast<char>(0xE0 | (cp >> 12)),
                static_cast<char>(0x80 | ((cp >> 6) & 0x3F)),
                static_cast<char>(0x80 | (cp & 0x3F))
            };
            out.append(buf, 3);
        } else {
            char buf[4] = {
                static_cast<char>(0xF0 | (cp >> 18)),
                static_cast<char>(0x80 | ((cp >> 12) & 0x3F)),
                static_cast<char>(0x80 | ((cp >> 6) & 0x3F)),
                static_cast<char>(0x80 | (cp & 0x3F))
            };
            out.append(buf, 4);
        }
    }

    uint32_t parse_hex4() {
        if (end_ - p_ < 4) throw std::runtime_error("Invalid unicode escape in JSON");
        const int8_t h0 = detail::kHexTable[static_cast<unsigned char>(p_[0])];
        const int8_t h1 = detail::kHexTable[static_cast<unsigned char>(p_[1])];
        const int8_t h2 = detail::kHexTable[static_cast<unsigned char>(p_[2])];
        const int8_t h3 = detail::kHexTable[static_cast<unsigned char>(p_[3])];
        if ((h0 | h1 | h2 | h3) < 0) throw std::runtime_error("Invalid unicode escape in JSON");
        p_ += 4;
        return (static_cast<uint32_t>(h0) << 12) | (static_cast<uint32_t>(h1) << 8) |
               (static_cast<uint32_t>(h2) << 4)  | static_cast<uint32_t>(h3);
    }

    std::string parse_string() {
        if (get() != '"') throw std::runtime_error("JSON expected '\"'");
        const char* p = p_;
        const char* const e = end_;
        const char* start = p;

        // Fast path: scan unescaped string in one pass (99% of keys & values!)
        while (p < e && *p != '"' && *p != '\\') {
            ++p;
        }
        if (p < e && *p == '"') {
            p_ = p + 1;
            return std::string(start, static_cast<size_t>(p - start));
        }

        std::string out;
        out.reserve(static_cast<size_t>(p - start) + 32);
        while (p < e) {
            if (p > start) {
                out.append(start, static_cast<size_t>(p - start));
            }
            const char c = *p++;
            if (c == '"') {
                p_ = p;
                return out;
            }
            if (c == '\\') {
                if (p >= e) throw std::runtime_error("Unterminated JSON string");
                const char esc = *p++;
                switch (esc) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        p_ = p;
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF && end_ - p_ >= 6 &&
                            p_[0] == '\\' && p_[1] == 'u') {
                            p_ += 2;
                            uint32_t low = parse_hex4();
                            if (low >= 0xDC00 && low <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                            }
                        }
                        p = p_;
                        append_utf8(cp, out);
                        break;
                    }
                    default: out.push_back(esc); break;
                }
                start = p;
                while (p < e && *p != '"' && *p != '\\') {
                    ++p;
                }
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    Value parse_number() {
        const char* const start = p_;
        const char* p = start;
        const char* const e = end_;

        bool neg = false;
        if (p < e && *p == '-') {
            neg = true;
            ++p;
        }
        const char* const int_start = p;
        uint64_t mant = 0;
        while (p < e && *p >= '0' && *p <= '9') {
            mant = mant * 10u + static_cast<uint64_t>(*p - '0');
            ++p;
        }
        const ptrdiff_t int_digits = p - int_start;
        if (p >= e || (*p != '.' && *p != 'e' && *p != 'E')) {
            if (int_digits > 0 && int_digits <= 15) {
                p_ = p;
                const double d = static_cast<double>(mant);
                return Value(neg ? -d : d);
            }
        }

        ptrdiff_t frac_digits = 0;
        if (p < e && *p == '.') {
            ++p;
            const char* const frac_start = p;
            while (p < e && *p >= '0' && *p <= '9') {
                mant = mant * 10u + static_cast<uint64_t>(*p - '0');
                ++p;
            }
            frac_digits = p - frac_start;
        }

        // Clinger's fast path: exact IEEE-754 division when mantissa <= 15 digits & no exponent!
        const bool has_exp = (p < e && (*p == 'e' || *p == 'E'));
        if (!has_exp && (int_digits + frac_digits) > 0 && (int_digits + frac_digits) <= 15 &&
            frac_digits <= 22) {
            p_ = p;
            const double d = static_cast<double>(mant) / detail::kPow10Pos[frac_digits];
            return Value(neg ? -d : d);
        }

        if (has_exp) {
            ++p;
            if (p < e && (*p == '+' || *p == '-')) ++p;
            while (p < e && *p >= '0' && *p <= '9') ++p;
        }
        p_ = p;

        double val = 0.0;
        auto res = std::from_chars(start, p, val);
        if (res.ec != std::errc()) {
            std::string tmp(start, static_cast<size_t>(p - start));
            val = std::strtod(tmp.c_str(), nullptr);
        }
        return Value(val);
    }

    Value parse_array() {
        ++p_; // '['
        Value::Array arr;
        skip_ws();
        if (peek() == ']') { ++p_; return Value(std::move(arr)); }
        arr.reserve(16);
        while (true) {
            arr.push_back(parse_value());
            skip_ws();
            const char c = get();
            if (c == ']') break;
            if (c != ',') throw std::runtime_error("JSON expected ',' or ']'");
        }
        return Value(std::move(arr));
    }

    Value parse_object() {
        ++p_; // '{'
        Value::Object obj;
        skip_ws();
        if (peek() == '}') { ++p_; return Value(std::move(obj)); }
        while (true) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            if (get() != ':') throw std::runtime_error("JSON expected ':'");
            Value val = parse_value();
            // Hint end() for O(1) insertion on sorted JSON objects (e.g. round-trip / canonical schemas)
            obj.insert_or_assign(obj.end(), std::move(key), std::move(val));
            skip_ws();
            const char c = get();
            if (c == '}') break;
            if (c != ',') throw std::runtime_error("JSON expected ',' or '}'");
        }
        return Value(std::move(obj));
    }

    const char* base_ = nullptr;
    const char* p_ = nullptr;
    const char* end_ = nullptr;
};

inline Value parse(std::string_view src) {
    return Parser(src).parse();
}

} // namespace sonic::json
