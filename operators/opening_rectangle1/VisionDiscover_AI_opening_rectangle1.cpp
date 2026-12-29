/*
 * VisionDiscover_AI_reg_morph_open_rect.cpp — 区域开/闭运算 (矩形与圆形结构元)
 * (对齐 Halcon opening_rectangle1 / closing_rectangle1 / opening_circle / closing_circle)
 * 开 = 先腐蚀后膨胀; 闭 = 先膨胀后腐蚀; 边界语义对齐 Halcon 区域形态学 (外部视为空集)。
 */
#include "VisionDiscover_AI_core.h"
#include <opencv2/imgproc.hpp>
#include <memory>
#include <algorithm>
#include <climits>
#include <vector>

namespace {
cv::Mat disk_kernel(double radius) {
    const int r = std::max(0, static_cast<int>(std::ceil(radius)));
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

void erode(const cv::Mat& in, cv::Mat& out, const cv::Mat& k) {
    cv::erode(in, out, k, cv::Point(-1, -1), 1, 0, cv::Scalar::all(0));
}
void dilate(const cv::Mat& in, cv::Mat& out, const cv::Mat& k) {
    cv::dilate(in, out, k, cv::Point(-1, -1), 1, 0, cv::Scalar::all(0));
}

/* 在带余量的画布上执行开/闭, 保证膨胀生长不被画布裁剪。
 * 性能: 腐蚀边界外视为空集, 与余量画布腐蚀等价, 故开运算直接腐蚀原掩码、
 * 仅对腐蚀结果垫余量做膨胀; 闭运算保持膨胀垫余量、腐蚀不垫;
 * 非零包围盒用 cv::boundingRect 直算 (替代 findNonZero 全点收集)。 */
void open_close(const VISIONDISCOVER_AI_RegionItem& it, const cv::Mat& kernel, bool closing, VISIONDISCOVER_AI_RegionItem& out) {
    const int mky = kernel.rows / 2, mkx = kernel.cols / 2;
    cv::Mat tmp;
    if (closing) {
        /* 性能: 先裁到非零包围盒再垫余量 — 膨胀/腐蚀只依赖局部邻域,
         * 非零包围盒外全零, 裁剪画布与全图垫余量画布的膨胀/腐蚀结果逐位一致;
         * 结果坐标加 bbox 偏移 (小 ROI 可达数倍提速, 全图区域无变化) */
        const cv::Rect mbb = cv::boundingRect(it.mask);
        if (mbb.width == 0) { out = VISIONDISCOVER_AI_RegionItem(); return; }
        cv::Mat mcrop;
        it.mask(mbb).copyTo(mcrop);
        cv::Mat pad(mcrop.rows + 2 * mky, mcrop.cols + 2 * mkx, CV_8UC1, cv::Scalar(0));
        mcrop.copyTo(pad(cv::Rect(mkx, mky, mcrop.cols, mcrop.rows)));
        dilate(pad, tmp, kernel);
        erode(tmp, tmp, kernel);
        const cv::Rect bbox2 = cv::boundingRect(tmp);
        if (bbox2.width == 0) { out = VISIONDISCOVER_AI_RegionItem(); return; }
        out.r0 = it.r0 + mbb.y - mky + bbox2.y;
        out.c0 = it.c0 + mbb.x - mkx + bbox2.x;
        tmp(bbox2).copyTo(out.mask);
        return;
    } else {
        erode(it.mask, tmp, kernel);
        cv::Rect eroBox = cv::boundingRect(tmp);
        if (eroBox.width == 0) { out = VISIONDISCOVER_AI_RegionItem(); return; }
        cv::Mat eroCrop;
        tmp(eroBox).copyTo(eroCrop);
        cv::Mat pad(eroCrop.rows + 2 * mky, eroCrop.cols + 2 * mkx, CV_8UC1, cv::Scalar(0));
        eroCrop.copyTo(pad(cv::Rect(mkx, mky, eroCrop.cols, eroCrop.rows)));
        dilate(pad, tmp, kernel);
        /* 腐蚀裁剪后整体左上角平移 eroBox, 结果仍在以 mask 原点为基准的坐标框架 */
        const cv::Rect bbox = cv::boundingRect(tmp);
        out.r0 = it.r0 + eroBox.y - mky + bbox.y;
        out.c0 = it.c0 + eroBox.x - mkx + bbox.x;
        tmp(bbox).copyTo(out.mask);
        return;
    }
    const cv::Rect bbox = cv::boundingRect(tmp);
    if (bbox.width == 0) { out = VISIONDISCOVER_AI_RegionItem(); return; }
    out.r0 = it.r0 - mky + bbox.y;
    out.c0 = it.c0 - mkx + bbox.x;
    tmp(bbox).copyTo(out.mask);
}

int open_close_op(VISIONDISCOVER_AI_REG region, int mh, int mw, double radius, bool use_circle, bool closing, VISIONDISCOVER_AI_REG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(region);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    if (use_circle) {
        VISIONDISCOVER_AI_REQUIRE(radius >= 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "结构元半径必须 >= 0");
    } else {
        VISIONDISCOVER_AI_REQUIRE(mh >= 1 && mw >= 1, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "结构元尺寸必须 >= 1");
    }
    try {
        cv::Mat kernel = use_circle ? disk_kernel(radius)
                                    : cv::Mat(mh, mw, CV_8UC1, cv::Scalar(255));
        std::unique_ptr<VISIONDISCOVER_AI_Region_> res(new VISIONDISCOVER_AI_Region_());
        res->items.reserve(region->items.size());
        /* 多区域元组: 按元素并行开/闭运算 (各区域掩码独立, 结果按原索引顺序收集) */
        std::vector<int> valid;
        valid.reserve(region->items.size());
        for (int i = 0; i < static_cast<int>(region->items.size()); ++i)
            if (!region->items[i].mask.empty()) valid.push_back(i);
        std::vector<VISIONDISCOVER_AI_RegionItem> outs(valid.size());
        auto work = [&](int k) { open_close(region->items[valid[k]], kernel, closing, outs[k]); };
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

VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_morph_open_rect(VISIONDISCOVER_AI_REG region, int mask_width, int mask_height, VISIONDISCOVER_AI_REG* out) {
    return open_close_op(region, mask_height, mask_width, 0, false, false, out);
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_morph_close_rect(VISIONDISCOVER_AI_REG region, int mask_width, int mask_height, VISIONDISCOVER_AI_REG* out) {
    return open_close_op(region, mask_height, mask_width, 0, false, true, out);
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_morph_open_cir(VISIONDISCOVER_AI_REG region, double radius, VISIONDISCOVER_AI_REG* out) {
    return open_close_op(region, 0, 0, radius, true, false, out);
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_morph_close_cir(VISIONDISCOVER_AI_REG region, double radius, VISIONDISCOVER_AI_REG* out) {
    return open_close_op(region, 0, 0, radius, true, true, out);
}
