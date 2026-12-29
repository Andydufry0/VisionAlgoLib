/*
 * VisionDiscover_AI_reg_morph_erode_rect.cpp — 区域腐蚀/膨胀 (矩形与圆形结构元)
 * (对齐 Halcon erosion_rectangle1 / dilation_rectangle1 / erosion_circle / dilation_circle)
 * 边界语义对齐 Halcon 区域形态学: 结构元覆盖范围外视为空集,
 * 腐蚀在掩码边界处收缩, 膨胀向外生长 (通过零填充捕获生长区域)。
 */
#include "VisionDiscover_AI_core.h"
#include <opencv2/imgproc.hpp>
#include <memory>
#include <algorithm>
#include <climits>
#include <vector>

namespace {
/* 圆盘结构元: 像素中心到中心距离 <= radius, 核尺寸取紧致包围 (减少膨胀遍历开销) */
cv::Mat disk_kernel(double radius) {
    const int r = std::max(0, static_cast<int>(std::sqrt(radius * radius + 0.5 + 1e-9)));
    const int size = 2 * r + 1;
    cv::Mat k(size, size, CV_8UC1);
    const double rr = radius * radius;
    for (int i = 0; i < size; ++i)
        for (int j = 0; j < size; ++j) {
            const double dy = i - r, dx = j - r;
            k.at<uchar>(i, j) = (dy * dy + dx * dx <= rr + 1e-9) ? 255 : 0;
        }
    return k;
}

cv::Mat rect_kernel(int mh, int mw) {
    return cv::Mat(mh, mw, CV_8UC1, cv::Scalar(255));
}

/* 膨胀: 零填充后膨胀, 输出裁剪到非零包围盒 */
void dilate_region(const VISIONDISCOVER_AI_RegionItem& it, const cv::Mat& kernel, VISIONDISCOVER_AI_RegionItem& out) {
    const int mky = kernel.rows / 2, mkx = kernel.cols / 2;
    cv::Mat pad(it.mask.rows + 2 * mky, it.mask.cols + 2 * mkx, CV_8UC1, cv::Scalar(0));
    it.mask.copyTo(pad(cv::Rect(mkx, mky, it.mask.cols, it.mask.rows)));
    cv::Mat dil;
    cv::dilate(pad, dil, kernel, cv::Point(-1, -1), 1, 0, cv::Scalar::all(0));
    /* 裁剪到非零区域 */
    const cv::Rect bbox = cv::boundingRect(dil);
    if (bbox.width == 0) { out = VISIONDISCOVER_AI_RegionItem(); return; }
    out.r0 = it.r0 - mky + bbox.y;
    out.c0 = it.c0 - mkx + bbox.x;
    dil(bbox).copyTo(out.mask);
}

void erode_region(const VISIONDISCOVER_AI_RegionItem& it, const cv::Mat& kernel, VISIONDISCOVER_AI_RegionItem& out) {
    cv::Mat ero;
    cv::erode(it.mask, ero, kernel, cv::Point(-1, -1), 1, 0, cv::Scalar::all(0));
    /* 裁剪到非零包围盒 */
    const cv::Rect bbox = cv::boundingRect(ero);
    if (bbox.width == 0) { out = VISIONDISCOVER_AI_RegionItem(); return; }
    out.r0 = it.r0 + bbox.y;
    out.c0 = it.c0 + bbox.x;
    ero(bbox).copyTo(out.mask);
}

int morphology_op(VISIONDISCOVER_AI_REG region, int mh, int mw, double radius, bool use_circle,
                  int op /* 0=erode 1=dilate */, VISIONDISCOVER_AI_REG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(region);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    if (use_circle) {
        VISIONDISCOVER_AI_REQUIRE(radius >= 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "结构元半径必须 >= 0");
    } else {
        VISIONDISCOVER_AI_REQUIRE(mh >= 1 && mw >= 1, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "结构元尺寸必须 >= 1");
    }
    try {
        cv::Mat kernel = use_circle ? disk_kernel(radius) : rect_kernel(mh, mw);
        std::unique_ptr<VISIONDISCOVER_AI_Region_> res(new VISIONDISCOVER_AI_Region_());
        res->items.reserve(region->items.size());
        /* 多区域元组: 按元素并行形态学 (各区域掩码独立, 结果按原索引顺序收集) */
        std::vector<int> valid;
        valid.reserve(region->items.size());
        for (int i = 0; i < static_cast<int>(region->items.size()); ++i)
            if (!region->items[i].mask.empty()) valid.push_back(i);
        std::vector<VISIONDISCOVER_AI_RegionItem> outs(valid.size());
        auto work = [&](int k) {
            const VISIONDISCOVER_AI_RegionItem& it = region->items[valid[k]];
            if (op == 0) erode_region(it, kernel, outs[k]);
            else dilate_region(it, kernel, outs[k]);
        };
        if (valid.size() <= 1) {
            for (int k = 0; k < static_cast<int>(valid.size()); ++k) work(k);
        } else {
            cv::parallel_for_(cv::Range(0, static_cast<int>(valid.size())), [&](const cv::Range& rg) {
                for (int k = rg.start; k < rg.end; ++k) work(k);
            });
        }
        for (auto& o : outs)
            if (!o.mask.empty()) res->items.push_back(std::move(o));
        *out = res.release();
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
} /* namespace */

VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_morph_erode_rect(VISIONDISCOVER_AI_REG region, int mask_width, int mask_height, VISIONDISCOVER_AI_REG* out) {
    return morphology_op(region, mask_height, mask_width, 0, false, 0, out);
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_morph_dilate_rect(VISIONDISCOVER_AI_REG region, int mask_width, int mask_height, VISIONDISCOVER_AI_REG* out) {
    return morphology_op(region, mask_height, mask_width, 0, false, 1, out);
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_morph_erode_cir(VISIONDISCOVER_AI_REG region, double radius, VISIONDISCOVER_AI_REG* out) {
    return morphology_op(region, 0, 0, radius, true, 0, out);
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_morph_dilate_cir(VISIONDISCOVER_AI_REG region, double radius, VISIONDISCOVER_AI_REG* out) {
    return morphology_op(region, 0, 0, radius, true, 1, out);
}
