#include "roi_crop.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace edge {
namespace {

bool crop(const std::uint8_t* gray, int w, int h,
          float cx, float cy, int rw, int rh, float angleDeg, int pad,
          std::vector<std::uint8_t>& out, int& outW, int& outH,
          int& rx, int& ry, int& roiW, int& roiH) {
    out.clear();
    outW = 0; outH = 0; rx = 0; ry = 0; roiW = 0; roiH = 0;
    if (gray == nullptr || w <= 0 || h <= 0) return false;

    cv::Mat src(h, w, CV_8UC1, const_cast<std::uint8_t*>(gray));

    int w0 = std::max(4, rw), h0 = std::max(4, rh);
    if (pad < 0) pad = 0;

    // OpenCV 的 getRotationMatrix2D(center, +angle) 可把方向角为 angle 的边转成水平。
    // BorderTypes.Replicate：旋转后原图外的那一角用边缘像素补
    cv::Mat M = cv::getRotationMatrix2D(cv::Point2f(cx, cy), angleDeg, 1.0);
    cv::Mat rotated;
    cv::warpAffine(src, rotated, M, cv::Size(w, h),
                   cv::INTER_LINEAR, cv::BORDER_REPLICATE);

    const cv::Rect full(0, 0, rotated.cols, rotated.rows);
    cv::Rect roi(
        static_cast<int>(std::lround(cx - w0 / 2.0)),
        static_cast<int>(std::lround(cy - h0 / 2.0)),
        w0, h0);
    // C++ 版 cv::Rect & 是原地修改（C# 的 Intersect 返回新矩形，两者语义一致）
    roi &= full;
    if (roi.width < 4 || roi.height < 4) return false;

    roiW = roi.width;
    roiH = roi.height;

    cv::Rect rect(roi.x - pad, roi.y - pad, roi.width + 2 * pad, roi.height + 2 * pad);
    rect &= full;
    if (rect.width < roi.width || rect.height < roi.height) return false;

    // ROI 是原图视图、行不连续，必须 Clone 成独立连续 Mat 再拷字节
    cv::Mat cropped = rotated(rect).clone();
    out.resize(static_cast<size_t>(cropped.rows) * cropped.cols);
    if (cropped.isContinuous()) {
        std::memcpy(out.data(), cropped.data, out.size());
    } else {
        for (int y = 0; y < cropped.rows; ++y)
            std::memcpy(out.data() + static_cast<size_t>(y) * cropped.cols,
                        cropped.ptr<std::uint8_t>(y), static_cast<size_t>(cropped.cols));
    }

    outW = cropped.cols;
    outH = cropped.rows;
    rx = roi.x - rect.x;
    ry = roi.y - rect.y;
    return true;
}

} // namespace

bool crop_rotated(const std::uint8_t* gray, int w, int h,
                  float cx, float cy, int rw, int rh, float angleDeg,
                  std::vector<std::uint8_t>& out, int& outW, int& outH) {
    int rx, ry, roiW, roiH;
    return crop(gray, w, h, cx, cy, rw, rh, angleDeg, 0,
                out, outW, outH, rx, ry, roiW, roiH);
}

bool crop_rotated_padded(const std::uint8_t* gray, int w, int h,
                         float cx, float cy, int rw, int rh, float angleDeg, int pad,
                         std::vector<std::uint8_t>& out, int& outW, int& outH,
                         int& rx, int& ry, int& roiW, int& roiH) {
    return crop(gray, w, h, cx, cy, rw, rh, angleDeg, pad,
                out, outW, outH, rx, ry, roiW, roiH);
}

} // namespace edge
