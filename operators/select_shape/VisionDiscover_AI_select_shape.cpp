/*
 * VisionDiscover_AI_reg_shape_filter.cpp — 区域特征筛选 (对齐 Halcon select_shape, 单特征 'and' 语义)
 * 特征定义:
 *   area        像素数
 *   width/height 包围盒宽/高 (col2-col1+1 / row2-row1+1)
 *   row/column   包围盒中心 (对齐 Halcon: 最小外接正矩形中心)
 *   row1/column1/row2/column2 包围盒边界
 *   ra/rb        惯性椭圆半轴 ra=2*sqrt(λmax), rb=2*sqrt(λmin)
 *   circularity  F / (max(Rin,Rout)² · π), 圆=1
 */
#include "VisionDiscover_AI_core.h"
#include <opencv2/imgproc.hpp>
#include <memory>
#include <cmath>
#include <algorithm>

namespace {
bool feature_value(const VISIONDISCOVER_AI_RegionItem& it, const char* feature, double& v) {
    int row1, col1, row2, col2;
    if (!dd::region_item_bbox(it, row1, col1, row2, col2)) {
        v = 0;
        return true; /* 空区域特征为 0, 永不入选 */
    }
    /* 性能: 所有逐像素特征只在非零包围盒内统计 (bbox 外恒为 0, 不改变计数/矩和/最大值) */
    const int br0 = row1 - it.r0, bc0 = col1 - it.c0;
    const int br1 = row2 - it.r0, bc1 = col2 - it.c0;
    const cv::Mat sub = it.mask(cv::Rect(bc0, br0, bc1 - bc0 + 1, br1 - br0 + 1));
    if (dd::str_eq(feature, "area")) { v = cv::countNonZero(sub); return true; }
    if (dd::str_eq(feature, "width"))  { v = col2 - col1 + 1; return true; }
    if (dd::str_eq(feature, "height")) { v = row2 - row1 + 1; return true; }
    if (dd::str_eq(feature, "row1"))  { v = row1; return true; }
    if (dd::str_eq(feature, "column1")) { v = col1; return true; }
    if (dd::str_eq(feature, "row2"))  { v = row2; return true; }
    if (dd::str_eq(feature, "column2")) { v = col2; return true; }
    if (dd::str_eq(feature, "row"))    { v = (row1 + row2) / 2.0; return true; }
    if (dd::str_eq(feature, "column")) { v = (col1 + col2) / 2.0; return true; }
    if (dd::str_eq(feature, "ra") || dd::str_eq(feature, "rb")) {
        /* 二阶中心矩特征值 -> 惯性椭圆半轴 */
        const double area = cv::countNonZero(sub);
        if (area <= 0) { v = 0; return true; }
        double sr = 0, sc = 0, srr = 0, scc = 0, src_ = 0;
        for (int r = br0; r <= br1; ++r) {
            const uchar* p = it.mask.ptr<uchar>(r);
            const double gr = static_cast<double>(it.r0 + r);
            for (int c = bc0; c <= bc1; ++c) {
                if (p[c]) {
                    const double gc = static_cast<double>(it.c0 + c);
                    sr += gr; sc += gc;
                    srr += gr * gr; scc += gc * gc; src_ += gr * gc;
                }
            }
        }
        const double mr = sr / area, mc = sc / area;
        const double mu11 = srr / area - mr * mr;
        const double mu22 = scc / area - mc * mc;
        const double mu12 = src_ / area - mr * mc;
        const double tr = mu11 + mu22, d = mu11 - mu22;
        const double lam1 = (tr + std::sqrt(d * d + 4 * mu12 * mu12)) / 2.0;
        const double lam2 = (tr - std::sqrt(d * d + 4 * mu12 * mu12)) / 2.0;
        v = dd::str_eq(feature, "ra") ? 2.0 * std::sqrt(std::max(lam1, 0.0))
                                      : 2.0 * std::sqrt(std::max(lam2, 0.0));
        return true;
    }
    if (dd::str_eq(feature, "circularity")) {
        const double area = cv::countNonZero(sub);
        if (area <= 0) { v = 0; return true; }
        double sr = 0, sc = 0;
        long long cnt = 0;
        for (int r = br0; r <= br1; ++r) {
            const uchar* p = it.mask.ptr<uchar>(r);
            const double gr = static_cast<double>(r);
            for (int c = bc0; c <= bc1; ++c) {
                if (p[c]) { ++cnt; sr += gr; sc += static_cast<double>(c); }
            }
        }
        if (cnt <= 0) { v = 0; return true; }
        const double m00 = 255.0 * static_cast<double>(cnt);
        const double cr = it.r0 + (255.0 * sr) / m00;
        const double cc = it.c0 + (255.0 * sc) / m00;
        double rout2 = 0;
        for (int r = br0; r <= br1; ++r) {
            const uchar* p = it.mask.ptr<uchar>(r);
            for (int c = bc0; c <= bc1; ++c) {
                if (p[c]) {
                    const double dr = it.r0 + r - cr, dcl = it.c0 + c - cc;
                    const double d2 = dr * dr + dcl * dcl;
                    if (d2 > rout2) rout2 = d2;
                }
            }
        }
        const double rout = std::sqrt(rout2);
        /* Rin: 距离变换最大值 (包围盒裁剪 + 1 像素零边, 与整幅画布距离值一致) */
        cv::Mat pad, dt;
        cv::copyMakeBorder(sub, pad, 1, 1, 1, 1, cv::BORDER_CONSTANT, cv::Scalar(0));
        cv::distanceTransform(pad, dt, cv::DIST_L2, cv::DIST_MASK_5);
        double rin = 0;
        cv::minMaxLoc(dt, nullptr, &rin, nullptr, nullptr);
        const double rmax = std::max(rin, rout);
        v = (rmax > 0) ? area / (rmax * rmax * 3.14159265358979323846) : 0.0;
        return true;
    }
    return false;
}
} /* namespace */

VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_shape_filter(VISIONDISCOVER_AI_REG region, const char* feature, double min_v, double max_v, VISIONDISCOVER_AI_REG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(region);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(feature);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    try {
        std::unique_ptr<VISIONDISCOVER_AI_Region_> res(new VISIONDISCOVER_AI_Region_());
        res->items.reserve(region->items.size());
        for (const VISIONDISCOVER_AI_RegionItem& it : region->items) {
            double v = 0;
            VISIONDISCOVER_AI_REQUIRE(feature_value(it, feature, v), VISIONDISCOVER_AI_ERR_INVALID_PARAM,
                       std::string("非法特征 '") + feature + "'");
            if (v >= min_v && v <= max_v)
                res->items.push_back(it);
        }
        *out = res.release();
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
