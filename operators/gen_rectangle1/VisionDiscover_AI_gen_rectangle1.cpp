/*
 * VisionDiscover_AI_crt_reg_rect.cpp — 区域生成
 * (对齐 Halcon gen_rectangle1 / gen_rectangle2 / gen_circle / gen_region_points)
 * 说明: 区域为独立像素集合, 不受图像尺寸约束 (对齐 Halcon 区域语义);
 *       gen_rectangle2/gen_circle 采用几何栅格化, 边界像素可能有 ±1 像素差异。
 */
#include "VisionDiscover_AI_core.h"
#include <cmath>
#include <cstring>

VISIONDISCOVER_AI_API int VisionDiscover_AI_crt_reg_rect(int row1, int col1, int row2, int col2, VISIONDISCOVER_AI_REG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(row1 <= row2 && col1 <= col2, VISIONDISCOVER_AI_ERR_INVALID_PARAM,
               "矩形参数须满足 row1<=row2 且 col1<=col2");
    try {
        VISIONDISCOVER_AI_RegionItem it;
        const int h = row2 - row1 + 1, w = col2 - col1 + 1;
        it.mask.create(h, w, CV_8UC1);
        if (size_t(h) * size_t(w) >= (size_t(4) << 20)) {
            /* 大区域逐行并行填充, 小区域保留 setTo 避免并行调度开销 */
            cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& rg) {
                for (int r = rg.start; r < rg.end; ++r) std::memset(it.mask.ptr<uchar>(r), 255, size_t(w));
            });
        } else {
            it.mask.setTo(255);
        }
        it.r0 = row1;
        it.c0 = col1;
        *out = new VISIONDISCOVER_AI_Region_{ { it } };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_crt_reg_rrect(double row, double col, double phi, double length1, double length2, VISIONDISCOVER_AI_REG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(length1 >= 0 && length2 >= 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "矩形半长/半宽必须 >= 0");
    try {
        const double dr = std::sin(phi), dc = std::cos(phi);
        const double vr = std::cos(phi), vc = -std::sin(phi);
        cv::Point2f pts[4] = {
            { static_cast<float>(col + length1 * dc + length2 * vc), static_cast<float>(row + length1 * dr + length2 * vr) },
            { static_cast<float>(col - length1 * dc + length2 * vc), static_cast<float>(row - length1 * dr + length2 * vr) },
            { static_cast<float>(col - length1 * dc - length2 * vc), static_cast<float>(row - length1 * dr - length2 * vr) },
            { static_cast<float>(col + length1 * dc - length2 * vc), static_cast<float>(row + length1 * dr - length2 * vr) }
        };
        cv::Point ip[4];
        for (int i = 0; i < 4; ++i) ip[i] = cv::Point(dd::iround(pts[i].x), dd::iround(pts[i].y));
        int minR = ip[0].y, maxR = ip[0].y, minC = ip[0].x, maxC = ip[0].x;
        for (int i = 1; i < 4; ++i) {
            minR = std::min(minR, ip[i].y); maxR = std::max(maxR, ip[i].y);
            minC = std::min(minC, ip[i].x); maxC = std::max(maxC, ip[i].x);
        }
        VISIONDISCOVER_AI_RegionItem it;
        it.r0 = minR; it.c0 = minC;
        it.mask.create(maxR - minR + 1, maxC - minC + 1, CV_8UC1);
        it.mask.setTo(0);
        std::vector<std::vector<cv::Point>> poly(1);
        poly[0].reserve(4);
        for (int i = 0; i < 4; ++i) poly[0].push_back(ip[i] - cv::Point(minC, minR));
        cv::fillPoly(it.mask, poly, 255);
        *out = new VISIONDISCOVER_AI_Region_{ { it } };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_crt_reg_cir(double row, double col, double radius, VISIONDISCOVER_AI_REG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(radius >= 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "半径必须 >= 0");
    try {
        const int r1 = static_cast<int>(std::floor(row - radius));
        const int r2 = static_cast<int>(std::ceil(row + radius));
        const int c1 = static_cast<int>(std::floor(col - radius));
        const int c2 = static_cast<int>(std::ceil(col + radius));
        const double rr = radius * radius;
        VISIONDISCOVER_AI_RegionItem it;
        it.r0 = r1; it.c0 = c1;
        it.mask.create(r2 - r1 + 1, c2 - c1 + 1, CV_8UC1);
        it.mask.setTo(0);
        for (int r = r1; r <= r2; ++r) {
            const double dr = r - row;
            const double lim = rr - dr * dr;
            if (lim < 0) continue;
            const double sq = std::sqrt(lim);
            const int cA = static_cast<int>(std::ceil(col - sq));
            const int cB = static_cast<int>(std::floor(col + sq));
            if (cB < cA) continue;
            uchar* p = it.mask.ptr<uchar>(r - r1);
            std::memset(p + (cA - c1), 255, static_cast<size_t>(cB - cA + 1));
        }
        *out = new VISIONDISCOVER_AI_Region_{ { it } };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_crt_reg_pts(const int* rows, const int* cols, int count, VISIONDISCOVER_AI_REG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(count >= 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "count 必须 >= 0");
    VISIONDISCOVER_AI_REQUIRE(count == 0 || (rows != nullptr && cols != nullptr), VISIONDISCOVER_AI_ERR_NULL_POINTER,
               "rows/cols 为 NULL");
    try {
        std::vector<cv::Point> pts;
        pts.reserve(count);
        for (int i = 0; i < count; ++i)
            pts.emplace_back(cols[i], rows[i]); /* Point(x=col, y=row) */
        VISIONDISCOVER_AI_RegionItem it;
        dd::points_to_item(pts, it);
        if (it.mask.empty()) {
            *out = new VISIONDISCOVER_AI_Region_(); /* 空点集 → 空区域元组 (对齐 Halcon) */
        } else {
            *out = new VISIONDISCOVER_AI_Region_{ { it } };
        }
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
