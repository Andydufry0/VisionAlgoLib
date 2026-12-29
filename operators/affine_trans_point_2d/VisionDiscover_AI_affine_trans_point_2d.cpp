/*
 * VisionDiscover_AI_pt_warp_aff.cpp — 应用 2D 变换: 点 / 图像 / 区域 / 轮廓
 * (对齐 Halcon affine_trans_point_2d / projective_trans_point_2d /
 *  affine_trans_image / projective_trans_image / affine_trans_region /
 *  affine_trans_contour_xld)
 * 图像变换: 输出与输入同尺寸, 边界填 0, 双线性插值。
 * 区域变换: 最近邻重采样, 输出掩码覆盖变换后包围盒。
 */
#include "VisionDiscover_AI_core.h"
#include <opencv2/imgproc.hpp>
#include <memory>
#include <algorithm>
#include <atomic>

namespace {
int check_handle(VISIONDISCOVER_AI_HMAT2D h) {
    if (h == nullptr) return dd::set_error(VISIONDISCOVER_AI_ERR_INVALID_HANDLE, "矩阵句柄无效");
    return VISIONDISCOVER_AI_OK;
}
} /* namespace */

VISIONDISCOVER_AI_API int VisionDiscover_AI_pt_warp_aff(VISIONDISCOVER_AI_HMAT2D h, double row, double col, double* row_t, double* col_t) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(row_t);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(col_t);
    int rc = check_handle(h);
    if (rc != VISIONDISCOVER_AI_OK) return rc;
    *row_t = h->at(0, 0) * row + h->at(0, 1) * col + h->at(0, 2);
    *col_t = h->at(1, 0) * row + h->at(1, 1) * col + h->at(1, 2);
    return VISIONDISCOVER_AI_OK;
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_pt_warp_proj(VISIONDISCOVER_AI_HMAT2D h, double row, double col, double* row_t, double* col_t) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(row_t);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(col_t);
    int rc = check_handle(h);
    if (rc != VISIONDISCOVER_AI_OK) return rc;
    const double w = h->at(2, 0) * row + h->at(2, 1) * col + h->at(2, 2);
    VISIONDISCOVER_AI_REQUIRE(std::fabs(w) > 1e-15, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "投影变换齐次权重为 0");
    *row_t = (h->at(0, 0) * row + h->at(0, 1) * col + h->at(0, 2)) / w;
    *col_t = (h->at(1, 0) * row + h->at(1, 1) * col + h->at(1, 2)) / w;
    return VISIONDISCOVER_AI_OK;
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_warp_aff(VISIONDISCOVER_AI_HMAT2D h, VISIONDISCOVER_AI_IMG img, VISIONDISCOVER_AI_IMG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    int rc = check_handle(h);
    if (rc != VISIONDISCOVER_AI_OK) return rc;
    try {
        const cv::Matx23d m = dd::to_cv_affine(*h);
        cv::Mat dst;
        cv::warpAffine(img->mat, dst, m, img->mat.size(),
                       cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar::all(0));
        *out = new VISIONDISCOVER_AI_Image_{ dst };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_warp_proj(VISIONDISCOVER_AI_HMAT2D h, VISIONDISCOVER_AI_IMG img, VISIONDISCOVER_AI_IMG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    int rc = check_handle(h);
    if (rc != VISIONDISCOVER_AI_OK) return rc;
    try {
        const cv::Matx33d m = dd::to_cv_projective(*h);
        cv::Mat dst;
        cv::warpPerspective(img->mat, dst, m, img->mat.size(),
                            cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar::all(0));
        *out = new VISIONDISCOVER_AI_Image_{ dst };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_warp_aff(VISIONDISCOVER_AI_HMAT2D h, VISIONDISCOVER_AI_REG region, VISIONDISCOVER_AI_REG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(region);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    int rc = check_handle(h);
    if (rc != VISIONDISCOVER_AI_OK) return rc;
    try {
        const cv::Matx23d fwd = dd::to_cv_affine(*h);
        const double a00 = h->at(0, 0), a01 = h->at(0, 1), a02 = h->at(0, 2);
        const double a10 = h->at(1, 0), a11 = h->at(1, 1), a12 = h->at(1, 2);
        std::unique_ptr<VISIONDISCOVER_AI_Region_> res(new VISIONDISCOVER_AI_Region_());
        res->items.reserve(region->items.size());
        for (const VISIONDISCOVER_AI_RegionItem& it : region->items) {
            if (it.mask.empty()) continue;
            /* 变换后包围盒: 变换原包围盒 4 角 */
            const double r0 = it.r0, c0 = it.c0;
            const double r1 = it.r0 + it.mask.rows - 1, c1 = it.c0 + it.mask.cols - 1;
            const double corners[4][2] = { { r0, c0 }, { r0, c1 }, { r1, c0 }, { r1, c1 } };
            double minR = 1e300, maxR = -1e300, minC = 1e300, maxC = -1e300;
            for (int i = 0; i < 4; ++i) {
                const double tr = a00 * corners[i][0] + a01 * corners[i][1] + a02;
                const double tc = a10 * corners[i][0] + a11 * corners[i][1] + a12;
                minR = std::min(minR, tr); maxR = std::max(maxR, tr);
                minC = std::min(minC, tc); maxC = std::max(maxC, tc);
            }
            const int or0 = static_cast<int>(std::floor(minR));
            const int oc0 = static_cast<int>(std::floor(minC));
            const int or1 = static_cast<int>(std::ceil(maxR));
            const int oc1 = static_cast<int>(std::ceil(maxC));
            const int dh = std::max(1, or1 - or0 + 1);
            const int dw = std::max(1, oc1 - oc0 + 1);
            /* warpAffine 默认对传入矩阵求逆后采样 (dst<-src)。
             * dst 画布原点在全局 (oc0, or0): 全局 dst = 画布 + (oc0, or0)。
             * 传入正向矩阵 = T(-off) · H_xy: 线性部分不变, 平移列减去偏移 */
            const cv::Matx23d mShift(fwd(0, 0), fwd(0, 1), fwd(0, 2) - oc0,
                                     fwd(1, 0), fwd(1, 1), fwd(1, 2) - or0);
            cv::Mat dst(dh, dw, CV_8UC1, cv::Scalar(0));
            cv::warpAffine(it.mask, dst, mShift, cv::Size(dw, dh),
                           cv::INTER_NEAREST, cv::BORDER_CONSTANT, cv::Scalar::all(0));
            /* 性能: boundingRect 直算非零包围盒 (替代 findNonZero 全点收集) */
            const cv::Rect bbox = cv::boundingRect(dst);
            if (bbox.width == 0) continue;
            VISIONDISCOVER_AI_RegionItem o;
            o.r0 = or0 + bbox.y;
            o.c0 = oc0 + bbox.x;
            dst(cv::Rect(bbox.x, bbox.y, dst.cols - bbox.x, dst.rows - bbox.y)).copyTo(o.mask);
            res->items.push_back(std::move(o));
        }
        *out = res.release();
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_cnt_warp_aff(VISIONDISCOVER_AI_HMAT2D h, VISIONDISCOVER_AI_CNT xld, VISIONDISCOVER_AI_CNT* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(xld);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    int rc = check_handle(h);
    if (rc != VISIONDISCOVER_AI_OK) return rc;
    try {
        /* 性能: 矩阵系数提到循环外, 预分配输出直接写指针 (原每点 6 次 h->at() + push_back) */
        const double a00 = h->at(0, 0), a01 = h->at(0, 1), a02 = h->at(0, 2);
        const double a10 = h->at(1, 0), a11 = h->at(1, 1), a12 = h->at(1, 2);
        VISIONDISCOVER_AI_Cnt_ res;
        const int nc = static_cast<int>(xld->contours.size());
        res.contours.resize(nc);
        /* 性能: 逐轮廓并行变换 (每个轮廓的两次 vector 分配落在各自线程堆缓存) */
        cv::parallel_for_(cv::Range(0, nc), [&](const cv::Range& rg) {
            for (int k = rg.start; k < rg.end; ++k) {
                const auto& c = xld->contours[k];
                auto& o = res.contours[k];
                const size_t n = c.rows.size();
                o.rows.resize(n);
                o.cols.resize(n);
                const double* pr = c.rows.data();
                const double* pc = c.cols.data();
                double* orow = o.rows.data();
                double* ocol = o.cols.data();
                for (size_t i = 0; i < n; ++i) {
                    const double r = pr[i], col = pc[i];
                    orow[i] = a00 * r + a01 * col + a02;
                    ocol[i] = a10 * r + a11 * col + a12;
                }
            }
        });
        *out = new VISIONDISCOVER_AI_Cnt_(std::move(res));
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_warp_proj(VISIONDISCOVER_AI_HMAT2D h, VISIONDISCOVER_AI_REG region, VISIONDISCOVER_AI_REG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(region);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    int rc = check_handle(h);
    if (rc != VISIONDISCOVER_AI_OK) return rc;
    try {
        const cv::Matx33d fwd = dd::to_cv_projective(*h);
        const double a00 = h->at(0, 0), a01 = h->at(0, 1), a02 = h->at(0, 2);
        const double a10 = h->at(1, 0), a11 = h->at(1, 1), a12 = h->at(1, 2);
        const double a20 = h->at(2, 0), a21 = h->at(2, 1), a22 = h->at(2, 2);
        std::unique_ptr<VISIONDISCOVER_AI_Region_> res(new VISIONDISCOVER_AI_Region_());
        res->items.reserve(region->items.size());
        for (const VISIONDISCOVER_AI_RegionItem& it : region->items) {
            if (it.mask.empty()) continue;
            /* 变换后包围盒: 投影变换原包围盒 4 角 (带齐次除) */
            const double r0 = it.r0, c0 = it.c0;
            const double r1 = it.r0 + it.mask.rows - 1, c1 = it.c0 + it.mask.cols - 1;
            const double corners[4][2] = { { r0, c0 }, { r0, c1 }, { r1, c0 }, { r1, c1 } };
            double minR = 1e300, maxR = -1e300, minC = 1e300, maxC = -1e300;
            for (int i = 0; i < 4; ++i) {
                const double w = a20 * corners[i][0] + a21 * corners[i][1] + a22;
                VISIONDISCOVER_AI_REQUIRE(std::fabs(w) > 1e-15, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "投影变换齐次权重为 0");
                const double tr = (a00 * corners[i][0] + a01 * corners[i][1] + a02) / w;
                const double tc = (a10 * corners[i][0] + a11 * corners[i][1] + a12) / w;
                minR = std::min(minR, tr); maxR = std::max(maxR, tr);
                minC = std::min(minC, tc); maxC = std::max(maxC, tc);
            }
            const int or0 = static_cast<int>(std::floor(minR));
            const int oc0 = static_cast<int>(std::floor(minC));
            const int or1 = static_cast<int>(std::ceil(maxR));
            const int oc1 = static_cast<int>(std::ceil(maxC));
            const int dh = std::max(1, or1 - or0 + 1);
            const int dw = std::max(1, oc1 - oc0 + 1);
            /* warpPerspective 默认对传入矩阵求逆后采样 (dst<-src);
             * 画布坐标 = 全局坐标 - (oc0, or0), 齐次下为 D·F,
             * D = [[1,0,-oc0],[0,1,-or0],[0,0,1]]: 前两行减去 偏移×第三行 */
            const cv::Matx33d mShift(fwd(0, 0) - oc0 * fwd(2, 0), fwd(0, 1) - oc0 * fwd(2, 1), fwd(0, 2) - oc0 * fwd(2, 2),
                                     fwd(1, 0) - or0 * fwd(2, 0), fwd(1, 1) - or0 * fwd(2, 1), fwd(1, 2) - or0 * fwd(2, 2),
                                     fwd(2, 0), fwd(2, 1), fwd(2, 2));
            cv::Mat dst(dh, dw, CV_8UC1, cv::Scalar(0));
            cv::warpPerspective(it.mask, dst, mShift, cv::Size(dw, dh),
                                cv::INTER_NEAREST, cv::BORDER_CONSTANT, cv::Scalar::all(0));
            /* 性能: boundingRect 直算非零包围盒 (替代 findNonZero 全点收集) */
            const cv::Rect bbox = cv::boundingRect(dst);
            if (bbox.width == 0) continue;
            VISIONDISCOVER_AI_RegionItem o;
            o.r0 = or0 + bbox.y;
            o.c0 = oc0 + bbox.x;
            dst(cv::Rect(bbox.x, bbox.y, dst.cols - bbox.x, dst.rows - bbox.y)).copyTo(o.mask);
            res->items.push_back(std::move(o));
        }
        *out = res.release();
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_cnt_warp_proj(VISIONDISCOVER_AI_HMAT2D h, VISIONDISCOVER_AI_CNT cnt, VISIONDISCOVER_AI_CNT* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(cnt);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    int rc = check_handle(h);
    if (rc != VISIONDISCOVER_AI_OK) return rc;
    try {
        /* 性能: 矩阵系数提到循环外, 预分配输出直接写指针 */
        const double a00 = h->at(0, 0), a01 = h->at(0, 1), a02 = h->at(0, 2);
        const double a10 = h->at(1, 0), a11 = h->at(1, 1), a12 = h->at(1, 2);
        const double a20 = h->at(2, 0), a21 = h->at(2, 1), a22 = h->at(2, 2);
        VISIONDISCOVER_AI_Cnt_ res;
        const int nc = static_cast<int>(cnt->contours.size());
        res.contours.resize(nc);
        std::atomic<int> badW{ 0 };
        /* 性能: 逐轮廓并行变换; 齐次权重为 0 的非法点通过原子标志统一返回错误 */
        cv::parallel_for_(cv::Range(0, nc), [&](const cv::Range& rg) {
            for (int k = rg.start; k < rg.end; ++k) {
                const auto& c = cnt->contours[k];
                auto& o = res.contours[k];
                const size_t n = c.rows.size();
                o.rows.resize(n);
                o.cols.resize(n);
                const double* pr = c.rows.data();
                const double* pc = c.cols.data();
                double* orow = o.rows.data();
                double* ocol = o.cols.data();
                for (size_t i = 0; i < n; ++i) {
                    const double r = pr[i], col = pc[i];
                    const double w = a20 * r + a21 * col + a22;
                    if (std::fabs(w) <= 1e-15) { badW.store(1); continue; }
                    orow[i] = (a00 * r + a01 * col + a02) / w;
                    ocol[i] = (a10 * r + a11 * col + a12) / w;
                }
            }
        });
        VISIONDISCOVER_AI_REQUIRE(!badW.load(), VISIONDISCOVER_AI_ERR_INVALID_PARAM, "投影变换齐次权重为 0");
        *out = new VISIONDISCOVER_AI_Cnt_(std::move(res));
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
