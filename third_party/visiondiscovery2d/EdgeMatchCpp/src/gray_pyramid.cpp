#include "gray_pyramid.h"
#include "img_proc.h"
#include "par.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace edge {

// ======================= Level =======================

void GrayPyramid::Level::init_tiles() {
    int tw = std::max(1, (W + Tile - 1) / Tile);
    int th = std::max(1, (H + Tile - 1) / Tile);
    // 不能只比 tw*th：2×6 和 3×4 的积都是 12，但 tw 不同，用旧 tw 算索引会错位
    if (done_.size() != static_cast<size_t>(tw) * th || tw_ != tw || th_ != th) {
        done_.assign(static_cast<size_t>(tw) * th, 0);
        tw_ = tw;
        th_ = th;
    }
}

void GrayPyramid::Level::reset_gradient() {
    init_tiles();
    std::fill(done_.begin(), done_.end(), 0);
    gate_ = -1;
    smoothed_ = false;
}

void GrayPyramid::Level::prepare_gate(float gate) {
    init_tiles();
    if (gate_ != gate) {
        std::fill(done_.begin(), done_.end(), 0);
        gate_ = gate;
    }
}

void GrayPyramid::Level::ensure_gradient(int x0, int y0, int x1, int y1, float gate) {
    x0 = std::max(0, x0); y0 = std::max(0, y0);
    x1 = std::min(W, x1); y1 = std::min(H, y1);
    if (x1 <= x0 || y1 <= y0) return;

    // 单个矩形一般不并行：一个候选的邻域只有 ~16 个 tile（6 万像素），
    // 串行只要几十微秒，而一次 fork/join 要 0.1~2.5ms。只有整层这种量才值得并行。
    int tiles = ((x1 - x0 + Tile - 1) / Tile) * ((y1 - y0 + Tile - 1) / Tile);
    std::lock_guard<std::mutex> lk(glock_);
    jobs_.clear();
    collect_core(x0, y0, x1, y1, gate);
    run_jobs(gate, tiles >= 256);
}

void GrayPyramid::Level::ensure_gradient_multi(const std::vector<TileRect>& rects, float gate) {
    if (rects.empty()) return;
    std::lock_guard<std::mutex> lk(glock_);
    jobs_.clear();
    for (const auto& r : rects) {
        int x0 = std::max(0, r.x0), y0 = std::max(0, r.y0);
        int x1 = std::min(W, r.x1), y1 = std::min(H, r.y1);
        if (x1 <= x0 || y1 <= y0) continue;
        collect_core(x0, y0, x1, y1, gate);
    }
    run_jobs(gate, static_cast<int>(jobs_.size()) >= 8);
}

void GrayPyramid::Level::collect_core(int x0, int y0, int x1, int y1, float gate) {
    init_tiles();
    if (gate_ != gate) prepare_gate(gate);

    int ty0 = y0 / Tile, ty1 = (y1 + Tile - 1) / Tile;
    int tx0 = x0 / Tile, tx1 = (x1 + Tile - 1) / Tile;

    for (int ty = ty0; ty < ty1; ++ty) {
        // 按整块算：块要么全算要么不算，避免「只算了块的一部分却标成已完成」
        int ry0 = ty * Tile, ry1 = std::min(H, (ty + 1) * Tile);

        int tx = tx0;
        while (tx < tx1) {
            if (done_[static_cast<size_t>(ty) * tw_ + tx]) { ++tx; continue; }

            int txEnd = tx;
            while (txEnd < tx1 && !done_[static_cast<size_t>(ty) * tw_ + txEnd]) ++txEnd;

            int rx0 = tx * Tile, rx1 = std::min(W, txEnd * Tile);
            jobs_.push_back({ rx0, ry0, rx1, ry1 });
            for (int t = tx; t < txEnd; ++t) done_[static_cast<size_t>(ty) * tw_ + t] = 1;

            tx = txEnd;
        }
    }
}

void GrayPyramid::Level::run_jobs(float gate, bool parallel) {
    if (jobs_.empty()) return;

    if (!parallel) {
        for (const auto& j : jobs_)
            sobel_unit_rect(Gray, W, H, Ux.data(), Uy.data(), gate, j.x0, j.y0, j.x1, j.y1);
        return;
    }
    // 各 tile 写的是互不重叠的矩形，可安全并行
    const float* dummy = nullptr;
    (void)dummy;
    std::vector<TileRect> jobs = jobs_;   // 拷贝一份避免锁内引用
    Par::parallel_dynamic(0, static_cast<int>(jobs.size()), [&](int i) {
        const auto& j = jobs[i];
        sobel_unit_rect(Gray, W, H, Ux.data(), Uy.data(), gate, j.x0, j.y0, j.x1, j.y1);
    });
}

void GrayPyramid::Level::smooth_gradient(int radius) {
    if (W < 3 || H < 3) return;
    size_t n = static_cast<size_t>(W) * H;
    ensure_smooth_buf(n);

    if (radius < 1) {
        // 半径 0 = 原样拷贝（保持幂等：源永远是原始梯度）
        std::memcpy(Sx_.data(), Ux.data(), sizeof(float) * n);
        std::memcpy(Sy_.data(), Uy.data(), sizeof(float) * n);
        smoothed_ = true;
        return;
    }
    box_r(Ux.data(), Sx_.data(), radius);
    box_r(Uy.data(), Sy_.data(), radius);

    // 平滑会让「单位向量之和」的长度降到 1/3 左右，必须重新归一化：
    // 打分是方向余弦均值，长度掉了分数就整体掉，会直接跌到粗层分数线以下
    float* sx = Sx_.data();
    float* sy = Sy_.data();
    for (size_t i = 0; i < n; ++i) {
        float x = sx[i], y = sy[i];
        float m2 = x * x + y * y;
        if (m2 < 1e-6f) { sx[i] = 0.0f; sy[i] = 0.0f; continue; }
        float inv = 1.0f / std::sqrt(m2);
        sx[i] = x * inv;
        sy[i] = y * inv;
    }
    smoothed_ = true;
}

void GrayPyramid::Level::box_r(const float* src, float* dst, int r) {
    int W = this->W, H = this->H;
    if (r < 1) { std::memcpy(dst, src, sizeof(float) * static_cast<size_t>(W) * H); return; }
    int win = 2 * r + 1;
    float inv = 1.0f / win;
    if (tmp_.size() != static_cast<size_t>(W) * H)
        tmp_.assign(static_cast<size_t>(W) * H, 0.0f);

    // 水平 + 垂直两趟（O(N·r) 而不是 O(N·r²)）并并行
    Par::parallel_for(0, H, 16, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            int row = y * W;
            for (int x = 0; x < W; ++x) {
                int x0 = std::max(0, x - r);
                int x1 = std::min(W - 1, x + r);
                float a = 0.0f;
                for (int xx = x0; xx <= x1; ++xx) a += src[row + xx];
                tmp_[row + x] = a * inv;
            }
        }
    });
    Par::parallel_for(0, H, 16, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            int row = y * W;
            int yy0 = std::max(0, y - r);
            int yy1 = std::min(H - 1, y + r);
            for (int x = 0; x < W; ++x) {
                float a = 0.0f;
                for (int yy = yy0; yy <= yy1; ++yy) a += tmp_[yy * W + x];
                dst[row + x] = a * inv;
            }
        }
    });
}

// ======================= GrayPyramid =======================

GrayPyramid GrayPyramid::build(const std::uint8_t* gray, int w, int h, int levelCount) {
    GrayPyramid p;
    p.owned_gray_.reserve(static_cast<size_t>(std::max(0, levelCount - 1)));

    const std::uint8_t* cur = gray;
    int cw = w, ch = h;
    for (int l = 0; l < levelCount; ++l) {
        auto lv = std::make_unique<Level>();
        lv->W = cw;
        lv->H = ch;
        lv->Gray = cur;
        lv->Ux.assign(static_cast<size_t>(cw) * ch, 0.0f);
        lv->Uy.assign(static_cast<size_t>(cw) * ch, 0.0f);
        p.Levels.push_back(std::move(lv));
        if (l == levelCount - 1) break;
        if (cw < 8 || ch < 8) break;

        // 下一层的灰度缓冲由金字塔自己拥有
        p.owned_gray_.emplace_back();
        std::vector<std::uint8_t>& down = p.owned_gray_.back();
        int dw = 0, dh = 0;
        downsample2(cur, cw, ch, down, dw, dh);
        cur = down.data();
        cw = dw;
        ch = dh;
    }
    return p;
}

bool GrayPyramid::reuse(const std::uint8_t* gray, int w, int h) {
    if (Levels.empty() || Levels[0]->W != w || Levels[0]->H != h) return false;
    Levels[0]->Gray = gray;
    for (size_t l = 1; l < Levels.size(); ++l) {
        downsample2_into(Levels[l - 1]->Gray, Levels[l - 1]->W, Levels[l - 1]->H,
                         owned_gray_[l - 1].data(), Levels[l]->W, Levels[l]->H);
        Levels[l]->Gray = owned_gray_[l - 1].data();
    }
    // 内容换了，之前算好的梯度全部作废
    for (auto& lv : Levels) lv->reset_gradient();
    return true;
}

} // namespace edge
