#include "json.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace edge {
namespace {

class Parser {
public:
    Parser(const char* s, size_t len) : s_(s), len_(len) {}

    bool parse(JsonValue& out, std::string& err) {
        err_.clear();
        skip_ws();
        if (!parse_value(out)) {
            err = err_.empty() ? "未知解析错误" : err_;
            return false;
        }
        skip_ws();
        if (pos_ != len_) {
            err = "JSON 末尾有多余内容";
            return false;
        }
        return true;
    }

private:
    const char* s_;
    size_t len_;
    size_t pos_ = 0;
    int depth_ = 0;
    std::string err_;

    void fail(const char* msg) {
        if (err_.empty()) err_ = std::string(msg) + "（偏移 " + std::to_string(pos_) + "）";
    }

    void skip_ws() {
        while (pos_ < len_) {
            char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos_;
            else break;
        }
    }

    bool peek(char& c) {
        if (pos_ >= len_) { fail("意外到达文本末尾"); return false; }
        c = s_[pos_];
        return true;
    }

    bool parse_value(JsonValue& v) {
        if (++depth_ > 128) { fail("嵌套过深"); return false; }
        char c;
        if (!peek(c)) { --depth_; return false; }
        bool ok = false;
        switch (c) {
        case 'n': ok = parse_null(v); break;
        case 't': case 'f': ok = parse_bool(v); break;
        case '"': ok = parse_string(v.str); if (ok) { v.type = JsonValue::Type::String; } break;
        case '[': ok = parse_array(v); break;
        case '{': ok = parse_object(v); break;
        default:  ok = parse_number(v); break;
        }
        --depth_;
        return ok;
    }

    bool parse_null(JsonValue& v) {
        if (len_ - pos_ >= 4 && std::memcmp(s_ + pos_, "null", 4) == 0) {
            pos_ += 4;
            v.type = JsonValue::Type::Null;
            return true;
        }
        fail("非法字面量");
        return false;
    }

    bool parse_bool(JsonValue& v) {
        if (len_ - pos_ >= 4 && std::memcmp(s_ + pos_, "true", 4) == 0) {
            pos_ += 4; v.type = JsonValue::Type::Bool; v.boolean = true; return true;
        }
        if (len_ - pos_ >= 5 && std::memcmp(s_ + pos_, "false", 5) == 0) {
            pos_ += 5; v.type = JsonValue::Type::Bool; v.boolean = false; return true;
        }
        fail("非法字面量");
        return false;
    }

    bool parse_number(JsonValue& v) {
        char* end = nullptr;
        double d = std::strtod(s_ + pos_, &end);
        if (end == s_ + pos_) { fail("非法数字"); return false; }
        if (std::isnan(d) || std::isinf(d)) { fail("非法数字"); return false; }
        pos_ = static_cast<size_t>(end - s_);
        v.type = JsonValue::Type::Number;
        v.number = d;
        return true;
    }

    static void append_utf8(std::string& out, unsigned cp) {
        if (cp < 0x80) {
            out += static_cast<char>(cp);
        } else if (cp < 0x800) {
            out += static_cast<char>(0xC0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }

    bool parse_hex4(unsigned& cp) {
        if (len_ - pos_ < 4) { fail("\\u 转义不完整"); return false; }
        cp = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[pos_++];
            cp <<= 4;
            if (c >= '0' && c <= '9') cp |= static_cast<unsigned>(c - '0');
            else if (c >= 'a' && c <= 'f') cp |= static_cast<unsigned>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') cp |= static_cast<unsigned>(c - 'A' + 10);
            else { fail("非法 \\u 转义"); return false; }
        }
        return true;
    }

    bool parse_string(std::string& out) {
        char q;
        if (!peek(q) || q != '"') { fail("字符串必须以引号开始"); return false; }
        ++pos_;
        out.clear();
        while (pos_ < len_) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c != '\\') { out += c; continue; }
            if (pos_ >= len_) break;
            char e = s_[pos_++];
            switch (e) {
            case '"': out += '"'; break;
            case '\\': out += '\\'; break;
            case '/': out += '/'; break;
            case 'b': out += '\b'; break;
            case 'f': out += '\f'; break;
            case 'n': out += '\n'; break;
            case 'r': out += '\r'; break;
            case 't': out += '\t'; break;
            case 'u': {
                unsigned cp;
                if (!parse_hex4(cp)) return false;
                // 代理对（CJK 一般不用到，但掩膜注释类字段可能带）
                if (cp >= 0xD800 && cp <= 0xDBFF && len_ - pos_ >= 6 &&
                    s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                    pos_ += 2;
                    unsigned lo;
                    if (!parse_hex4(lo)) return false;
                    if (lo >= 0xDC00 && lo <= 0xDFFF)
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                }
                append_utf8(out, cp);
                break;
            }
            default: fail("非法转义字符"); return false;
            }
        }
        fail("字符串未闭合");
        return false;
    }

    bool parse_array(JsonValue& v) {
        ++pos_; // '['
        v.type = JsonValue::Type::Array;
        skip_ws();
        char c;
        if (!peek(c)) return false;
        if (c == ']') { ++pos_; return true; }
        for (;;) {
            JsonValue item;
            if (!parse_value(item)) return false;
            v.arr.push_back(std::move(item));
            skip_ws();
            if (!peek(c)) return false;
            if (c == ',') { ++pos_; skip_ws(); continue; }
            if (c == ']') { ++pos_; return true; }
            fail("数组元素后应为 ',' 或 ']'");
            return false;
        }
    }

    bool parse_object(JsonValue& v) {
        ++pos_; // '{'
        v.type = JsonValue::Type::Object;
        skip_ws();
        char c;
        if (!peek(c)) return false;
        if (c == '}') { ++pos_; return true; }
        for (;;) {
            std::string key;
            skip_ws();
            if (!parse_string(key)) return false;
            skip_ws();
            if (!peek(c) || c != ':') { fail("键后应为 ':'"); return false; }
            ++pos_;
            skip_ws();
            JsonValue item;
            if (!parse_value(item)) return false;
            v.obj.emplace_back(std::move(key), std::move(item));
            skip_ws();
            if (!peek(c)) return false;
            if (c == ',') { ++pos_; continue; }
            if (c == '}') { ++pos_; return true; }
            fail("对象成员后应为 ',' 或 '}'");
            return false;
        }
    }
};

} // namespace

bool json_parse(const char* text, size_t len, JsonValue& out, std::string& err) {
    Parser p(text, len);
    return p.parse(out, err);
}

} // namespace edge
