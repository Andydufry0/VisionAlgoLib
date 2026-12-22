#include "img_proc.h"
#include "par.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <intrin.h>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_AMD64))
#define EDGE_X64 1
#include <immintrin.h>
#else
#define EDGE_X64 0
#endif

namespace edge {
namespace {

#if EDGE_X64

bool detect_avx2() {
    int regs[4] = { 0 };
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;          // 最高 CPUID 叶子 < 7，没有 leaf 7
    // leaf 1: OSXSAVE(27) + AVX(28)
    __cpuidex(regs, 1, 0);
    if ((regs[2] & (1u << 27)) == 0 || (regs[2] & (1u << 28)) == 0) return false;
    // leaf 7: AVX2 = EBX bit 5
    __cpuidex(regs, 7, 0);
    if ((regs[1] & (1u << 5)) == 0) return false;
    // OS 已启用 YMM 状态保存（XGETBV）
    unsigned long long xcr = _xgetbv(_XCR_XFEATURE_ENABLED_MASK);
    return (xcr & 0x6) == 0x6;              // XMM(1) + YMM(2)
}

// 每次 16 个像素。与 C# Load16 语义一致：取 16 个连续字节扩成 16 个 short
// （C# 虽然读 32 字节，但只使用低 16 个字节 widened 的结果）。
inline __m256i load16(const std::uint8_t* p) {
    return _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}

// 把 8 个 int 型的 dx/dy 归一化成单位梯度写回（低于门限的写 0）。
// 与 C# Emit8 一致：sqrt + 倒数近似代替 sqrt + 两次除法
// （vdivps 每 8 像素 ~10 周期，rcpps 只要 ~5 周期且误差 ~1.5e-3，
//   对 800 点求均值的方向余弦完全无影响）。
inline void emit8(float* ux, float* uy, int idx, __m256i dxv, __m256i dyv, __m256 gate2v) {
    __m256 fx = _mm256_cvtepi32_ps(dxv);
    __m256 fy = _mm256_cvtepi32_ps(dyv);
    __m256 sq = _mm256_add_ps(_mm256_mul_ps(fx, fx), _mm256_mul_ps(fy, fy));
    __m256 mask = _mm256_cmp_ps(sq, gate2v, _CMP_GE_OQ);
    __m256 mag = _mm256_sqrt_ps(sq);
    __m256 inv = _mm256_rcp_ps(mag);
    __m256 z = _mm256_setzero_ps();
    // mag 为 0 的通道会得到 inf/NaN，但被 mask 选成 0，不影响结果
    __m256 uxv = _mm256_blendv_ps(z, _mm256_mul_ps(fx, inv), mask);
    __m256 uyv = _mm256_blendv_ps(z, _mm256_mul_ps(fy, inv), mask);
    _mm256_storeu_ps(ux + idx, uxv);
    _mm256_storeu_ps(uy + idx, uyv);
}

#endif // EDGE_X64

} // namespace

bool have_avx2() {
#if EDGE_X64
    static const bool cached = detect_avx2();
    return cached;
#else
    return false;
#endif
}

void downsample2(const std::uint8_t* src, int w, int h,
                 std::vector<std::uint8_t>& dst, int& dw, int& dh) {
    int ow = std::max(1, w >> 1);
    int oh = std::max(1, h >> 1);
    dw = ow;
    dh = oh;
    dst.assign(static_cast<size_t>(ow) * oh, 0);
    downsample2_into(src, w, h, dst.data(), ow, oh);
}

void downsample2_into(const std::uint8_t* src, int w, int h,
                      std::uint8_t* dst, int ow, int oh) {
    if (src == nullptr || dst == nullptr || w <= 0 || h <= 0 || ow <= 0 || oh <= 0) return;

    // 与 C# 一致：按行块切分并行（grain 由 ow 推出）
    int grain = std::max(1, 64 / std::max(1, ow / 256));
    Par::parallel_for(0, oh, grain, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            int y0p = y * 2;
            int r0 = y0p * w;
            int r1 = r0 + w;
            bool hasR1 = y0p + 1 < h;
            int di = y * ow;
            for (int x = 0; x < ow; ++x) {
                int x0 = x * 2;
                bool hasX1 = x0 + 1 < w;
                int sum = src[r0 + x0];
                int cnt = 1;
                if (hasX1) { sum += src[r0 + x0 + 1]; ++cnt; }
                if (hasR1) {
                    sum += src[r1 + x0]; ++cnt;
                    if (hasX1) { sum += src[r1 + x0 + 1]; ++cnt; }
                }
                dst[di + x] = static_cast<std::uint8_t>(sum / cnt);
            }
        }
    });
}

void sobel_full(const std::uint8_t* g, int w, int h,
                std::vector<float>& gx, std::vector<float>& gy,
                std::vector<float>& mag) {
    const size_t n = static_cast<size_t>(w) * h;
    gx.assign(n, 0.0f);
    gy.assign(n, 0.0f);
    mag.assign(n, 0.0f);

    // 边长 < 3 时没有内点可卷（1x1/2x2 的模板 ROI），返回全 0 即可
    if (w < 3 || h < 3) return;

    Par::parallel_for(1, h - 1, 32, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            int r0 = (y - 1) * w, r1 = y * w, r2 = (y + 1) * w;
            for (int x = 1; x < w - 1; ++x) {
                float a = static_cast<float>(g[r0 + x - 1]);
                float b = static_cast<float>(g[r0 + x]);
                float c = static_cast<float>(g[r0 + x + 1]);
                float d = static_cast<float>(g[r1 + x - 1]);
                float e = static_cast<float>(g[r1 + x + 1]);
                float f = static_cast<float>(g[r2 + x - 1]);
                float m = static_cast<float>(g[r2 + x]);
                float nn = static_cast<float>(g[r2 + x + 1]);

                float dx = (c + 2.0f * e + nn) - (a + 2.0f * d + f);
                float dy = (f + 2.0f * m + nn) - (a + 2.0f * b + c);
                int i = r1 + x;
                gx[i] = dx;
                gy[i] = dy;
                mag[i] = std::sqrt(dx * dx + dy * dy);
            }
        }
    });
}

void sobel_unit_rect(const std::uint8_t* g, int w, int h,
                     float* ux, float* uy, float minMag,
                     int x0, int y0, int x1, int y1) {
    if (g == nullptr || ux == nullptr || uy == nullptr) return;
    x0 = std::max(0, x0); y0 = std::max(0, y0);
    x1 = std::min(w, x1); y1 = std::min(h, y1);
    if (x1 <= x0 || y1 <= y0 || w < 3 || h < 3) return;

    // 缓冲区跨帧复用：卷积覆盖不到的只有整幅图最外一圈（行 0 / 行 h-1 / 列 0 / 列 w-1），
    // 内部块边界都落在覆盖区里。所以只清这一圈，不清整块矩形
    // （64×64 的块从 4096 次清零降到 256 次）。
    if (y0 == 0) {
        std::memset(ux + x0, 0, sizeof(float) * static_cast<size_t>(x1 - x0));
        std::memset(uy + x0, 0, sizeof(float) * static_cast<size_t>(x1 - x0));
    }
    if (y1 == h) {
        size_t rl = static_cast<size_t>(h - 1) * w;
        std::memset(ux + rl + x0, 0, sizeof(float) * static_cast<size_t>(x1 - x0));
        std::memset(uy + rl + x0, 0, sizeof(float) * static_cast<size_t>(x1 - x0));
    }
    if (x0 == 0) {
        for (int y = y0; y < y1; ++y) { ux[y * w] = 0.0f; uy[y * w] = 0.0f; }
    }
    if (x1 == w) {
        for (int y = y0; y < y1; ++y) { ux[y * w + w - 1] = 0.0f; uy[y * w + w - 1] = 0.0f; }
    }

    const float gate2 = minMag * minMag;
    const int iy0 = std::max(1, y0), iy1 = std::min(h - 1, y1);
    const int ix0 = std::max(1, x0), ix1 = std::min(w - 1, x1);

#if EDGE_X64
    const bool simd = have_avx2();
    const __m256 gate2v = _mm256_set1_ps(gate2);
#else
    const bool simd = false;
#endif

    for (int y = iy0; y < iy1; ++y) {
        const int r0 = (y - 1) * w, r1 = y * w, r2 = (y + 1) * w;
        int x = ix0;

#if EDGE_X64
        if (simd) {
            // 每次 16 个像素；各 load 读 16 字节，最右从 x+1 起读 16 字节，
            // 要求 x+1+16 <= w，即 x <= w-17
            const int simdEnd = std::min(ix1 - 16, w - 17);
            for (; x <= simdEnd; x += 16) {
                __m256i At = load16(g + r0 + x - 1);
                __m256i Bt = load16(g + r0 + x);
                __m256i Ct = load16(g + r0 + x + 1);
                __m256i Am = load16(g + r1 + x - 1);
                __m256i Cm = load16(g + r1 + x + 1);
                __m256i Ab = load16(g + r2 + x - 1);
                __m256i Bb = load16(g + r2 + x);
                __m256i Cb = load16(g + r2 + x + 1);

                // |dx|<=1020，short 足够，不会溢出
                // dx = (c + 2e + n) - (a + 2d + f)
                __m256i dxv = _mm256_sub_epi16(
                    _mm256_add_epi16(_mm256_add_epi16(Ct, _mm256_add_epi16(Cm, Cm)), Cb),
                    _mm256_add_epi16(_mm256_add_epi16(At, _mm256_add_epi16(Am, Am)), Ab));
                // dy = (f + 2m + n) - (a + 2b + c)
                __m256i dyv = _mm256_sub_epi16(
                    _mm256_add_epi16(_mm256_add_epi16(Ab, _mm256_add_epi16(Bb, Bb)), Cb),
                    _mm256_add_epi16(_mm256_add_epi16(At, _mm256_add_epi16(Bt, Bt)), Ct));

                // widen short → int（16 个分上下两半）
                emit8(ux, uy, r1 + x,
                      _mm256_cvtepi16_epi32(_mm256_castsi256_si128(dxv)),
                      _mm256_cvtepi16_epi32(_mm256_castsi256_si128(dyv)), gate2v);
                emit8(ux, uy, r1 + x + 8,
                      _mm256_cvtepi16_epi32(_mm256_extracti128_si256(dxv, 1)),
                      _mm256_cvtepi16_epi32(_mm256_extracti128_si256(dyv, 1)), gate2v);
            }
        }
#endif

        // 标量尾段。低于门限必须**写 0**，不能 continue 跳过：
        // 缓冲跨帧复用，跳过就等于把上一帧这个像素的梯度留在原地，
        // 上一帧强边缘、这一帧平坦区时残留向量会被当成真边缘参与打分。
        for (; x < ix1; ++x) {
            float a = static_cast<float>(g[r0 + x - 1]);
            float b = static_cast<float>(g[r0 + x]);
            float c = static_cast<float>(g[r0 + x + 1]);
            float d = static_cast<float>(g[r1 + x - 1]);
            float e = static_cast<float>(g[r1 + x + 1]);
            float f = static_cast<float>(g[r2 + x - 1]);
            float m = static_cast<float>(g[r2 + x]);
            float nn = static_cast<float>(g[r2 + x + 1]);

            float dx = (c + 2.0f * e + nn) - (a + 2.0f * d + f);
            float dy = (f + 2.0f * m + nn) - (a + 2.0f * b + c);

            int i = r1 + x;
            float sq = dx * dx + dy * dy;
            if (sq < gate2) { ux[i] = 0.0f; uy[i] = 0.0f; continue; }
            float mg = std::sqrt(sq);
            ux[i] = dx / mg;
            uy[i] = dy / mg;
        }
    }
}

std::vector<std::uint8_t> non_max_suppress(const float* gx, const float* gy,
                                           const float* mag, int w, int h,
                                           float thresh) {
    const size_t n = static_cast<size_t>(w) * h;
    std::vector<std::uint8_t> mask(n, 0);
    if (w <= 0 || h <= 0) return mask;

    constexpr float Tan225 = 0.41421356f;   // tan(22.5°)
    constexpr float Tan675 = 2.41421356f;   // tan(67.5°)

    for (int y = 1; y < h - 1; ++y) {
        int r = y * w;
        for (int x = 1; x < w - 1; ++x) {
            int i = r + x;
            float mg = mag[i];
            if (mg < thresh) continue;

            float dx = gx[i], dy = gy[i];
            float ax = std::fabs(dx), ay = std::fabs(dy);
            int sx = dx >= 0 ? 1 : -1;
            int sy = dy >= 0 ? 1 : -1;

            int bx, by;
            if (ay > ax * Tan675) { bx = 0; by = sy; }
            else { bx = sx; by = ay > ax * Tan225 ? sy : 0; }

            float m1 = mag[i - by * w + bx];
            float m2 = mag[i + by * w - bx];
            if (mg >= m1 && mg >= m2) mask[i] = 1;
        }
    }
    return mask;
}

} // namespace edge
