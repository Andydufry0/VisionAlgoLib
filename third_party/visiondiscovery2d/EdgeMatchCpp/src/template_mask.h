#pragma once
// ============================================================
// 模板掩膜 —— 对应 C# 版 Edge-Match/TemplateMask.cs
// 标记模板 ROI 里「哪些像素参与建模、哪些忽略」。
// 为什么是建模期掩膜而不是匹配期加权：被遮住的区域里的边缘点
// 根本不进入模板点集（Halcon reduce_domain / PatMax Train-time Mask 口径），
// 匹配阶段零开销。为什么不用「把干扰区涂黑」：涂黑边界会制造一圈人为强边缘。
// 存储用 RLE（行优先游程，第一段值恒为 0=忽略，之后 1/0 交替）。
// ============================================================
#include <cstdint>
#include <string>
#include <vector>

namespace edge {

class TemplateMask {
public:
    /// <summary>掩膜尺寸（= 模板 ROI 尺寸，原图像素口径）。</summary>
    int W = 0;
    int H = 0;
    std::string Rle;     ///< 游程编码：逗号分隔的连续长度，值从 0（忽略）开始交替
    int Feather = 1;     ///< 保留区向内收缩像素数（腐蚀半径），隔离 Sobel 邻居污染

    bool is_empty() const { return W <= 0 || H <= 0 || Rle.empty(); }
    int total() const { return std::max(0, W) * std::max(0, H); }

    /// <summary>全保留掩膜（等于「没有掩膜」）。</summary>
    static TemplateMask full(int w, int h, int feather = 1);

    /// <summary>从位图构造（bits 非 0 = 保留）。</summary>
    static TemplateMask from_bits(int w, int h, const std::uint8_t* bits, int feather = 1);

    /// <summary>把位图编码成 RLE 字符串。</summary>
    static std::string encode(int w, int h, const std::uint8_t* bits);

    /// <summary>
    /// 解码成位图（1=保留，0=忽略）。容错策略：默认整张填「保留」，
    /// 只把 RLE 里明确标为忽略的段写 0 —— JSON 被手改坏时结果是「掩膜失效」
    /// 而不是「整块模板被忽略」。
    /// </summary>
    std::vector<std::uint8_t> decode() const;

    /// <summary>被忽略的像素数（从 RLE 直接算，不解出整张位图）。</summary>
    int ignored_count() const;

    /// <summary>被忽略区域占整张掩膜的比例（0~1）。</summary>
    double ignored_ratio() const;

    /// <summary>反序列化后的自检：尺寸非法 / RLE 与尺寸对不上时把掩膜整个作废。</summary>
    void sanitize();

    // ---- 位图算子（建模期一次性调用，不在匹配热路径上）----

    /// <summary>原地腐蚀「保留区」（等价于把忽略区外扩）rad 圈。</summary>
    static void erode(std::uint8_t* bits, int w, int h, int rad);

    /// <summary>掩膜跟着图像金字塔降采样一层（2×2 四个全保留才算保留，逻辑与）。</summary>
    static void downsample2(const std::uint8_t* bits, int w, int h,
                            std::vector<std::uint8_t>& dst, int& ow, int& oh);

    /// <summary>把多边形区域烧进位图（扫描线 + even-odd，按像素中心 y+0.5 判定）。</summary>
    static void fill_polygon(const std::vector<std::pair<float, float>>& pts,
                             std::uint8_t value, std::uint8_t* bits, int w, int h);

    /// <summary>把四周 margin 像素强制标为忽略（原地改 bits）。</summary>
    static void apply_margin(std::uint8_t* bits, int w, int h, int margin);
};

} // namespace edge
