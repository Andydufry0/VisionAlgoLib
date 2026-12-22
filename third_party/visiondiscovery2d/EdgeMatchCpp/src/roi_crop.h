#pragma once
// ============================================================
// 旋转矩形 ROI 裁剪 —— 对应 C# 版 Edge-Match/RoiCrop.cs（OpenCV 实现）
// 建模板（CropRotated）与画掩膜（CropRotatedPadded）必须逐像素同一套口径。
// ============================================================
#include <cstdint>
#include <vector>

namespace edge {

/// <summary>裁出旋转矩形区域并转正（无外扩）。返回行连续灰度字节；失败返回 false。</summary>
bool crop_rotated(const std::uint8_t* gray, int w, int h,
                  float cx, float cy, int rw, int rh, float angleDeg,
                  std::vector<std::uint8_t>& out, int& outW, int& outH);

/// <summary>同上，但输出图四周多留 pad 像素上下文；rx/ry 返回 ROI 在输出图中的偏移。</summary>
bool crop_rotated_padded(const std::uint8_t* gray, int w, int h,
                         float cx, float cy, int rw, int rh, float angleDeg, int pad,
                         std::vector<std::uint8_t>& out, int& outW, int& outH,
                         int& rx, int& ry, int& roiW, int& roiH);

} // namespace edge
