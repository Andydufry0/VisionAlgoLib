/*
 * VisionDiscover_AI_reg_shape_trans.cpp — 区域形状变换与孔洞填充
 * (对齐 Halcon shape_trans / fill_up)
 * shape ∈ {'rectangle1','rectangle2','convex','inner_circle','outer_circle'}
 * 说明: convex/rectangle2/inner_circle/outer_circle 采用几何栅格化, 边界 ±1 像素差异。
 */
#include "VisionDiscover_AI_core.h"
#include <opencv2/imgproc.hpp>
#include <memory>
#include <algorithm>
#include <climits>

namespace {
/* 区域特征点集: 大掩码取外轮廓边界点 (凸包/包围圆/旋转矩形等凸特征与全点集
 * 数学等价, 极值点必为边界像素), 小掩码保留 findNonZero 全点集路径 */
std::vector<cv::Point> region_feature_pts(const VISIONDISCOVER_AI_RegionItem& it) {
    std::vector<cv::Point> pts;
    if (it.mask.empty()) return pts;
    if (it.mask.rows * it.mask.cols > 4096) {
        std::vector<std::vector<cv::Point> > contours;
        cv::findContours(it.mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        for (size_t k = 0; k < contours.size(); ++k)
            pts.insert(pts.end(), contours[k].begin(), contours[k].end());
    } else {
        cv::findNonZero(it.mask, pts);
    }
    return pts;
}

void fill_circle_mask(VISIONDISCOVER_AI_RegionItem& it, double crow, double ccol, double radius) {
    const int r1 = static_cast<int>(std::floor(crow - radius));
    const int r2 = static_cast<int>(std::ceil(crow + radius));
    const int c1 = static_cast<int>(std::floor(ccol - radius));
    const int c2 = static_cast<int>(std::ceil(ccol + radius));
    it.r0 = r1; it.c0 = c1;
    it.mask.create(r2 - r1 + 1, c2 - c1 + 1, CV_8UC1);
    it.mask.setTo(0);
    const double rr = radius * radius;
    for (int r = r1; r <= r2; ++r) {
        const double dr = r - crow;
        const double lim = rr - dr * dr;
        if (lim < 0) continue;
        const double sq = std::sqrt(lim);
        const int cA = static_cast<int>(std::ceil(ccol - sq));
        const int cB = static_cast<int>(std::floor(ccol + sq));
        if (cB < cA) continue;
        uchar* p = it.mask.ptr<uchar>(r - r1);
        std::memset(p + (cA - c1), 255, static_cast<size_t>(cB - cA + 1));
    }
}
} /* namespace */

VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_shape_trans(VISIONDISCOVER_AI_REG region, const char* shape, VISIONDISCOVER_AI_REG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(region);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(shape);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    const bool isR1 = dd::str_eq(shape, "rectangle1");
    const bool isR2 = dd::str_eq(shape, "rectangle2");
    const bool isCx = dd::str_eq(shape, "convex");
    const bool isIC = dd::str_eq(shape, "inner_circle");
    const bool isOC = dd::str_eq(shape, "outer_circle");
    VISIONDISCOVER_AI_REQUIRE(isR1 || isR2 || isCx || isIC || isOC, VISIONDISCOVER_AI_ERR_INVALID_PARAM,
               "VisionDiscover_AI_reg_shape_trans shape 仅支持 'rectangle1'/'rectangle2'/'convex'/'inner_circle'/'outer_circle'");
    try {
        std::unique_ptr<VISIONDISCOVER_AI_Region_> res(new VISIONDISCOVER_AI_Region_());
        res->items.reserve(region->items.size());
        for (const VISIONDISCOVER_AI_RegionItem& it : region->items) {
            int row1, col1, row2, col2;
            if (!dd::region_item_bbox(it, row1, col1, row2, col2)) continue;
            VISIONDISCOVER_AI_RegionItem o;
            if (isR1) {
                o.r0 = row1; o.c0 = col1;
                o.mask.create(row2 - row1 + 1, col2 - col1 + 1, CV_8UC1);
                o.mask.setTo(255);
            } else if (isIC) {
                /* 最大内切圆: 距离变换最大值 */
                cv::Mat dt;
                cv::distanceTransform(it.mask, dt, cv::DIST_L2, cv::DIST_MASK_5);
                double maxV = 0;
                cv::Point maxPt;
                cv::minMaxLoc(dt, nullptr, &maxV, nullptr, &maxPt);
                fill_circle_mask(o, it.r0 + maxPt.y, it.c0 + maxPt.x, maxV);
            } else if (isOC) {
                /* 最小包围圆 */
                std::vector<cv::Point> pts = region_feature_pts(it);
                for (auto& p : pts) p += cv::Point(it.c0, it.r0);
                if (pts.empty()) continue;
                cv::Point2f cc;
                float rad = 0;
                cv::minEnclosingCircle(pts, cc, rad);
                fill_circle_mask(o, cc.y, cc.x, rad);
            } else {
                /* rectangle2 / convex: 凸包 + 填充 */
                std::vector<cv::Point> pts = region_feature_pts(it);
                if (pts.empty()) continue;
                for (auto& p : pts) p -= cv::Point(it.c0, it.r0);
                if (isR2) {
                    cv::RotatedRect rrect = cv::minAreaRect(pts);
                    cv::Point2f box[4];
                    rrect.points(box);
                    int minR = INT_MAX, maxR = INT_MIN, minC = INT_MAX, maxC = INT_MIN;
                    std::vector<cv::Point> poly;
                    for (int i = 0; i < 4; ++i) {
                        cv::Point p(dd::iround(box[i].x), dd::iround(box[i].y));
                        poly.push_back(p);
                        minR = std::min(minR, p.y); maxR = std::max(maxR, p.y);
                        minC = std::min(minC, p.x); maxC = std::max(maxC, p.x);
                    }
                    o.r0 = minR; o.c0 = minC;
                    o.mask.create(maxR - minR + 1, maxC - minC + 1, CV_8UC1);
                    o.mask.setTo(0);
                    for (auto& p : poly) p -= cv::Point(minC, minR);
                    std::vector<std::vector<cv::Point>> polyv(1, poly);
                    cv::fillPoly(o.mask, polyv, 255);
                } else {
                    std::vector<cv::Point> hull;
                    cv::convexHull(pts, hull, false, true);
                    int minR = INT_MAX, maxR = INT_MIN, minC = INT_MAX, maxC = INT_MIN;
                    for (const auto& p : hull) {
                        minR = std::min(minR, p.y); maxR = std::max(maxR, p.y);
                        minC = std::min(minC, p.x); maxC = std::max(maxC, p.x);
                    }
                    o.r0 = it.r0 + minR; o.c0 = it.c0 + minC;
                    o.mask.create(maxR - minR + 1, maxC - minC + 1, CV_8UC1);
                    o.mask.setTo(0);
                    for (auto& p : hull) p -= cv::Point(minC, minR);
                    std::vector<std::vector<cv::Point>> polyv(1, hull);
                    cv::fillPoly(o.mask, polyv, 255);
                }
            }
            res->items.push_back(std::move(o));
        }
        *out = res.release();
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_fill_up(VISIONDISCOVER_AI_REG region, VISIONDISCOVER_AI_REG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(region);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    try {
        std::unique_ptr<VISIONDISCOVER_AI_Region_> res(new VISIONDISCOVER_AI_Region_());
        res->items.reserve(region->items.size());
        for (const VISIONDISCOVER_AI_RegionItem& it : region->items) {
            if (it.mask.empty()) continue;
            /* 区域外扩 2 像素作为图像, 从角落洪泛外部背景;
             * FLOODFILL_MASK_ONLY: 独立掩码记录被淹没的外部背景, 未淹没的背景即孔洞 */
            cv::Mat imgpad(it.mask.rows + 2, it.mask.cols + 2, CV_8UC1, cv::Scalar(0));
            it.mask.copyTo(imgpad(cv::Rect(1, 1, it.mask.cols, it.mask.rows)));
            cv::Mat fmask(it.mask.rows + 4, it.mask.cols + 4, CV_8UC1, cv::Scalar(0));
            cv::floodFill(imgpad, fmask, cv::Point(0, 0), 0, nullptr, 0, 0,
                          4 | cv::FLOODFILL_MASK_ONLY | (255 << 8));
            /* fmask(255)=外部连通背景, fmask(0)=前景或孔洞背景
             * it.mask(r,c) ↔ fmask(r+2, c+2) */
            VISIONDISCOVER_AI_RegionItem o = it;
            o.mask = it.mask.clone();
            for (int r = 0; r < it.mask.rows; ++r) {
                const uchar* fp = fmask.ptr<uchar>(r + 2);
                uchar* mp = o.mask.ptr<uchar>(r);
                for (int c = 0; c < it.mask.cols; ++c)
                    if (fp[c + 2] == 0 && mp[c] == 0) mp[c] = 255;
            }
            res->items.push_back(std::move(o));
        }
        *out = res.release();
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
