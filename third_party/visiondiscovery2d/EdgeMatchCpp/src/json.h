#pragma once
// ============================================================
// 极简 JSON 解析器 —— 只服务于「加载 C# 版保存的 模板.json」。
// C# 端用 System.Text.Json 序列化 EdgeTemplate（含掩膜 RLE），
// C++ 端要复用同一份模板才能保证 C#/C++ 对比公平，所以必须能读它。
// 递归下降解析，支持 null/bool/number/string/array/object。
// ============================================================
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace edge {

class JsonValue {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string str;
    std::vector<JsonValue> arr;
    // 用 vector<pair> 保留键顺序；模板对象键很少，线性查找足够
    std::vector<std::pair<std::string, JsonValue>> obj;

    bool is_null()   const { return type == Type::Null; }
    bool is_bool()   const { return type == Type::Bool; }
    bool is_number() const { return type == Type::Number; }
    bool is_string() const { return type == Type::String; }
    bool is_array()  const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    const JsonValue* find(const char* key) const {
        if (type != Type::Object) return nullptr;
        for (const auto& kv : obj)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }

    double num_or(double def) const { return is_number() ? number : def; }
    int int_or(int def) const { return is_number() ? static_cast<int>(number) : def; }
    const std::string& str_or(const std::string& def) const {
        return is_string() ? str : def;
    }
};

/// <summary>解析 JSON 文本。失败返回 nullptr 并设置 err。</summary>
bool json_parse(const char* text, size_t len, JsonValue& out, std::string& err);

} // namespace edge
