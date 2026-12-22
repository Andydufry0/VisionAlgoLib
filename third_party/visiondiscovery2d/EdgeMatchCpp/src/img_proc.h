#pragma once
// ============================================================
// 底层图像算子 —— 对应 C# 版 Edge-Match/ImgProc.cs
//   · downsample2 / downsample2_into : 2×2 盒式平均降采样（金字塔下一层）
//   · sobel_full                     : Sobel 3×3，输出 gx/gy/幅值（建模板用）
//   · sobel_unit_rect                : Sobel 后直接输出「单位梯度方向」，
//                                      只算矩形块（惰性梯度用），AVX2 加速
//   · non_max_suppress               : 沿梯度方向的非极大值抑制
// 按「行块」切分并行（而不是一行一个任务），与 C# 版相同。
// ============================================================
#include <cstdint>
#include <vector>

namespace edge {

/// <summary>2×2 盒式平均降采样，返回结果（金字塔向下建层用）。</summary>
void downsample2(const std::uint8_t* src, int w, int h,
                 std::vector<std::uint8_t>& dst, int& dw, int& dh);

/// <summary>同上，但写入调用方缓冲区（跨帧复用，省掉大数组分配）。</summary>
void downsample2_into(const std::uint8_t* src, int w, int h,
                      std::uint8_t* dst, int ow, int oh);

/// <summary>Sobel 3×3，输出 gx/gy/幅值。边界一圈置 0。</summary>
void sobel_full(const std::uint8_t* g, int w, int h,
                std::vector<float>& gx, std::vector<float>& gy,
                std::vector<float>& mag);

/// <summary>
/// Sobel 后直接输出「单位梯度方向」ux/uy，但只算 [x0,x1)×[y0,y1) 这一块。
/// 幅值低于 minMag 的位置写 0 —— 打分时自然贡献 0，且缓冲跨帧复用必须显式写 0。
/// </summary>
void sobel_unit_rect(const std::uint8_t* g, int w, int h,
                     float* ux, float* uy, float minMag,
                     int x0, int y0, int x1, int y1);

/// <summary>
/// 非极大值抑制：沿梯度方向比较前后两点，只保留局部极大，把边缘细化到 1 像素。
/// 返回掩码，并同时施加幅值阈值。
/// </summary>
std::vector<std::uint8_t> non_max_suppress(const float* gx, const float* gy,
                                           const float* mag, int w, int h,
                                           float thresh);

/// <summary>CPU 是否支持 AVX2（运行时检测，决定 sobel_unit_rect 走哪条路径）。</summary>
bool have_avx2();

} // namespace edge
