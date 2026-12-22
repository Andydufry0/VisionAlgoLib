#pragma once
// ============================================================
// 搜索图金字塔 —— 对应 C# 版 Edge-Match/GrayPyramid.cs
// 每层存灰度 + 单位梯度方向（ux/uy）。
// 梯度是「惰性 + 分块」计算的：只有真正会被读到的 64×64 块才卷 Sobel。
//   · 最粗层：整层全算（只有原图的 1/256，很便宜）
//   · 细化层：只算候选周围那几个块
// 数值上与全图计算完全一致 —— 只是少算了从没被读过的像素。
// ============================================================
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace edge {

struct TileRect { int x0, y0, x1, y1; };

class GrayPyramid {
public:
    class Level {
    public:
        int W = 0, H = 0;
        const std::uint8_t* Gray = nullptr;   // 非拥有指针，调用方保证生命周期
        std::vector<float> Ux, Uy;            // 单位梯度方向

        /// <summary>打分实际读取的梯度数组：平滑开启时读平滑缓冲，否则读原始单位梯度。</summary>
        const float* px() const { return smoothed_ ? Sx_.data() : Ux.data(); }
        const float* py() const { return smoothed_ ? Sy_.data() : Uy.data(); }
        const float* px_raw() const { return Ux.data(); }  // 平滑源（幂等性用）
        const float* py_raw() const { return Uy.data(); }
        bool smoothed() const { return smoothed_; }
        int smooth_buf_len() const { return static_cast<int>(Sx_.size()); }
        void ensure_smooth_buf(size_t n) {
            if (Sx_.size() != n) { Sx_.assign(n, 0.0f); Sy_.assign(n, 0.0f); }
        }

        void reset_gradient();
        void ensure_gradient_all(float gate) { ensure_gradient(0, 0, W, H, gate); }

        /// <summary>串行预置门限：清掉「已算」标记并记下当前门限（细化并行区外调用）。</summary>
        void prepare_gate(float gate);

        /// <summary>保证 [x0,x1)×[y0,y1) 范围内的单位梯度已算好（可并发，内部串行）。</summary>
        void ensure_gradient(int x0, int y0, int x1, int y1, float gate);

        /// <summary>一次性保证多个矩形区域的梯度（细化阶段用，避免 64 次 fork/join）。</summary>
        void ensure_gradient_multi(const std::vector<TileRect>& rects, float gate);

        /// <summary>把整层的单位梯度场做一次盒式平滑，结果写独立缓冲，不覆盖原始梯度。</summary>
        void smooth_gradient(int radius);

    private:
        static constexpr int Tile = 64;

        void init_tiles();
        void collect_core(int x0, int y0, int x1, int y1, float gate);
        void run_jobs(float gate, bool parallel);
        void box_r(const float* src, float* dst, int r);

        std::vector<std::uint8_t> done_;   // 每个 tile 是否已算
        int tw_ = 0, th_ = 0;
        float gate_ = -1;

        std::mutex glock_;                 // ensure_* 受它串行保护
        std::vector<TileRect> jobs_;       // 待算 tile 列表（复用缓冲）

        std::vector<float> Sx_, Sy_;       // 平滑后的梯度（独立缓冲）
        bool smoothed_ = false;
        std::vector<float> tmp_;           // box_r 的水平中间缓冲
    };

    // Level 含 mutex（不可移动），用指针容器
    std::vector<std::unique_ptr<Level>> Levels;

    /// <summary>构建 levelCount 层金字塔（每层 2×2 降采样）。</summary>
    static GrayPyramid build(const std::uint8_t* gray, int w, int h, int levelCount);

    /// <summary>尺寸没变时复用已有缓冲重填内容，避免每帧几十 MB 的分配与 GC。</summary>
    bool reuse(const std::uint8_t* gray, int w, int h);

private:
    // 第 0 层 Gray 指向调用方缓冲；第 1 层以下的降采样灰度由这里拥有
    std::vector<std::vector<std::uint8_t>> owned_gray_;
};

} // namespace edge
