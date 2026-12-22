#pragma once
// ============================================================
// 匹配结果 —— 对应 C# 版 Edge-Match/MatchResult.cs
// 角度约定：图像坐标系 y 轴向下，AngleDeg 为「屏幕视觉上的顺时针角度」，
// 与 C# 端 GDI+ RotateTransform 的正角一致（画框时直接传正角）。
// ============================================================
#include <cmath>
#include <cstdio>
#include <string>

namespace edge {

struct MatchResult {
    bool Found = false;
    float X = 0.0f;
    float Y = 0.0f;
    float AngleDeg = 0.0f;
    float Score = 0.0f;
    float Width = 0.0f;
    float Height = 0.0f;
    float Scale = 1.0f;

    /// <summary>搜索净耗时（不含金字塔/梯度预处理）。</summary>
    double SearchMs = 0.0;
    /// <summary>金字塔构建 + 梯度计算耗时。</summary>
    double PreprocessMs = 0.0;
    /// <summary>末级亚像素收敛耗时。</summary>
    double SubpixelMs = 0.0;
    /// <summary>整次匹配总耗时（预处理 + 搜索 + 亚像素）。</summary>
    double TotalMs = 0.0;

    int Levels = 0;
    int TemplatePoints = 0;

    double elapsed_ms() const { return TotalMs > 0 ? TotalMs : SearchMs + PreprocessMs; }

    /// <summary>旋转后的四个角点（原图坐标系），顺序：左上、右上、右下、左下。</summary>
    void corners(float out[4][2]) const {
        float hw = Width * Scale / 2.0f;
        float hh = Height * Scale / 2.0f;
        double rad = AngleDeg * 3.14159265358979323846 / 180.0;
        float cos = static_cast<float>(std::cos(rad));
        float sin = static_cast<float>(std::sin(rad));
        const float dx[4] = { -hw, hw, hw, -hw };
        const float dy[4] = { -hh, -hh, hh, hh };
        for (int i = 0; i < 4; ++i) {
            out[i][0] = X + dx[i] * cos - dy[i] * sin;
            out[i][1] = Y + dx[i] * sin + dy[i] * cos;
        }
    }

    std::string to_string() const {
        char buf[128];
        std::snprintf(buf, sizeof(buf),
                      "X=%.2f Y=%.2f 角度=%.2f° 分数=%.3f 耗时=%.1fms",
                      X, Y, AngleDeg, Score, elapsed_ms());
        return buf;
    }
};

} // namespace edge
