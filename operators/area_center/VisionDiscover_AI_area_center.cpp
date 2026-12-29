/*
 * VisionDiscover_AI_reg_cal_ac.cpp — 区域特征输出与绘制
 * (对齐 Halcon area_center / smallest_rectangle1 / smallest_rectangle2 / paint_region)
 * 说明:
 *   area_center: 质心为区域像素坐标均值 (亚像素), 空区域面积 0、质心输出 0;
 *   smallest_rectangle2: 面积最小外接旋转矩形, length1>=length2, phi ∈ (-π/2, π/2];
 *   paint_region: margin 为 4 邻域边界 (区域内至少一个 4 邻域像素不在区域中)。
 */
#include "VisionDiscover_AI_core.h"
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <cstring>
#include <algorithm>

VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_cal_ac(VISIONDISCOVER_AI_REG region, double* areas, double* rows, double* cols, int capacity, int* out_count) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(region);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out_count);
    const int n = static_cast<int>(region->items.size());
    *out_count = n;
    if (capacity == 0 && areas == nullptr && rows == nullptr && cols == nullptr) return VISIONDISCOVER_AI_OK;
    VISIONDISCOVER_AI_REQUIRE(capacity >= n, VISIONDISCOVER_AI_ERR_CAPACITY_TOO_SMALL, "输出缓冲区容量不足, 先调用 VisionDiscover_AI_reg_obj_cnt");
    /* 安全: capacity>0 且将写入输出时逐个校验输出指针 (areas=null 返回错误) */
    if (n > 0) {
        VISIONDISCOVER_AI_REQUIRE(areas != nullptr && rows != nullptr && cols != nullptr,
                   VISIONDISCOVER_AI_ERR_NULL_POINTER, "输出指针 areas/rows/cols 存在 NULL");
    }
    try {
        for (int i = 0; i < n; ++i) {
            const VISIONDISCOVER_AI_RegionItem& it = region->items[i];
            if (it.mask.empty()) { areas[i] = 0; rows[i] = 0; cols[i] = 0; continue; }
            /* 性能: 仅扫描非零包围盒 (不再对整幅画布做 moments), 行优先累加与 cv::moments
             * 完全相同的整数和 (m00=255*count, m01=255*Σr, m10=255*Σc),
             * 面积与质心除法操作数逐位一致。 */
            int r1, c1, r2, c2;
            if (!dd::region_item_bbox(it, r1, c1, r2, c2)) { areas[i] = 0; rows[i] = 0; cols[i] = 0; continue; }
            const int br0 = r1 - it.r0, bc0 = c1 - it.c0;
            const int br1 = r2 - it.r0, bc1 = c2 - it.c0;
            double sr = 0.0, sc = 0.0;
            long long cnt = 0;
            for (int r = br0; r <= br1; ++r) {
                const uchar* p = it.mask.ptr<uchar>(r);
                const double gr = static_cast<double>(r);
                for (int c = bc0; c <= bc1; ++c) {
                    if (p[c]) { ++cnt; sr += gr; sc += static_cast<double>(c); }
                }
            }
            if (cnt <= 0) { areas[i] = 0; rows[i] = 0; cols[i] = 0; continue; }
            const double m00 = 255.0 * static_cast<double>(cnt);
            areas[i] = m00 / 255.0;
            rows[i] = it.r0 + (255.0 * sr) / m00;
            cols[i] = it.c0 + (255.0 * sc) / m00;
        }
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_rect1(VISIONDISCOVER_AI_REG region, double* row1, double* col1, double* row2, double* col2, int capacity, int* out_count) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(region);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out_count);
    const int n = static_cast<int>(region->items.size());
    *out_count = n;
    if (capacity == 0 && row1 == nullptr) return VISIONDISCOVER_AI_OK;
    VISIONDISCOVER_AI_REQUIRE(capacity >= n, VISIONDISCOVER_AI_ERR_CAPACITY_TOO_SMALL, "输出缓冲区容量不足, 先调用 VisionDiscover_AI_reg_obj_cnt");
    if (n > 0) {
        VISIONDISCOVER_AI_REQUIRE(row1 != nullptr && col1 != nullptr && row2 != nullptr && col2 != nullptr,
                   VISIONDISCOVER_AI_ERR_NULL_POINTER, "输出指针 row1/col1/row2/col2 存在 NULL");
    }
    for (int i = 0; i < n; ++i) {
        int r1, c1, r2, c2;
        if (!dd::region_item_bbox(region->items[i], r1, c1, r2, c2)) {
            row1[i] = col1[i] = row2[i] = col2[i] = -1;
        } else {
            row1[i] = r1; col1[i] = c1; row2[i] = r2; col2[i] = c2;
        }
    }
    return VISIONDISCOVER_AI_OK;
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_rect2(VISIONDISCOVER_AI_REG region, double* row, double* col, double* phi, double* length1, double* length2, int capacity, int* out_count) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(region);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out_count);
    const int n = static_cast<int>(region->items.size());
    *out_count = n;
    if (capacity == 0 && row == nullptr) return VISIONDISCOVER_AI_OK;
    VISIONDISCOVER_AI_REQUIRE(capacity >= n, VISIONDISCOVER_AI_ERR_CAPACITY_TOO_SMALL, "输出缓冲区容量不足, 先调用 VisionDiscover_AI_reg_obj_cnt");
    if (n > 0) {
        VISIONDISCOVER_AI_REQUIRE(row != nullptr && col != nullptr && phi != nullptr && length1 != nullptr && length2 != nullptr,
                   VISIONDISCOVER_AI_ERR_NULL_POINTER, "输出指针 row/col/phi/length1/length2 存在 NULL");
    }
    try {
        for (int i = 0; i < n; ++i) {
            const VISIONDISCOVER_AI_RegionItem& it = region->items[i];
            std::vector<cv::Point> pts;
            int offR = it.r0, offC = it.c0;
            if (!it.mask.empty()) {
                /* 性能: 仅在非零包围盒内取点, 避免整幅画布 findContours/findNonZero;
                 * 点集为原绝对坐标 (偏移 = 包围盒原点), minAreaRect 输入逐点一致。 */
                int r1, c1, r2, c2;
                if (dd::region_item_bbox(it, r1, c1, r2, c2)) {
                    const cv::Rect rel(c1 - it.c0, r1 - it.r0, c2 - c1 + 1, r2 - r1 + 1);
                    const cv::Mat sub = it.mask(rel);
                    offR = r1; offC = c1;
                    if (sub.rows * sub.cols > 4096) {
                        std::vector<std::vector<cv::Point> > contours;
                        cv::findContours(sub, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
                        for (size_t k = 0; k < contours.size(); ++k)
                            pts.insert(pts.end(), contours[k].begin(), contours[k].end());
                    } else {
                        cv::findNonZero(sub, pts);
                    }
                }
            }
            if (pts.size() < 2) {
                row[i] = col[i] = phi[i] = length1[i] = length2[i] = 0;
                continue;
            }
            for (auto& p : pts) p += cv::Point(offC, offR);
            cv::RotatedRect rrect = cv::minAreaRect(pts);
            cv::Point2f box[4];
            rrect.points(box);
            /* 主轴 = 较长边方向 */
            cv::Point2f e0 = box[1] - box[0];
            cv::Point2f e1 = box[2] - box[1];
            const double lenA = std::hypot(e0.x, e0.y); /* box[0]->box[1] 边 */
            const double lenB = std::hypot(e1.x, e1.y);
            double dRow, dCol, l1, l2;
            if (lenA >= lenB) {
                dRow = e0.y; dCol = e0.x; l1 = lenA; l2 = lenB;
            } else {
                dRow = e1.y; dCol = e1.x; l1 = lenB; l2 = lenA;
            }
            /* 对齐 Halcon: phi ∈ (-π/2, π/2], 主轴方向向量 (sin φ, cos φ) */
            double p = dd::angle_from_dir(dRow, dCol);
            p = dd::normalize_phi_half(p);
            row[i] = rrect.center.y;
            col[i] = rrect.center.x;
            phi[i] = p;
            length1[i] = l1 / 2.0;
            length2[i] = l2 / 2.0;
        }
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_paint(VISIONDISCOVER_AI_REG region, VISIONDISCOVER_AI_IMG img, double gray_value, const char* type, VISIONDISCOVER_AI_IMG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(region);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(type);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(dd::str_eq(type, "fill") || dd::str_eq(type, "margin"),
               VISIONDISCOVER_AI_ERR_INVALID_PARAM, "VisionDiscover_AI_reg_paint type 仅支持 'fill'/'margin'");
    try {
        const bool margin = dd::str_eq(type, "margin");
        const cv::Mat& src = img->mat;
        cv::Mat dst = src.clone();
        const int dh = dst.rows, dw = dst.cols;
        const cv::Scalar val(gray_value);
        /* 性能: 掩膜裁剪到图像交集后用 Mat::setTo(掩膜) 批量写 (内部按类型饱和转换,
         * 与原逐像素 saturate_cast 一致); margin 用 3x3 十字核腐蚀 (边界常量 0) 得
         * 4 邻域边界 = mask - erode, 与原逐像素 4 邻域判定等价。 */
        static const cv::Mat kCross = (cv::Mat_<uchar>(3, 3) << 0, 1, 0, 1, 1, 1, 0, 1, 0);
        for (const VISIONDISCOVER_AI_RegionItem& it : region->items) {
            if (it.mask.empty()) continue;
            const int h = it.mask.rows, w = it.mask.cols;
            const int dr0 = std::max(0, -it.r0), dc0 = std::max(0, -it.c0);
            const int dr1 = std::min(h, dh - it.r0), dc1 = std::min(w, dw - it.c0);
            if (dr0 >= dr1 || dc0 >= dc1) continue;
            const cv::Rect mroi(dc0, dr0, dc1 - dc0, dr1 - dr0);
            const cv::Rect droi(it.c0 + dc0, it.r0 + dr0, dc1 - dc0, dr1 - dr0);
            if (!margin) {
                dst(droi).setTo(val, it.mask(mroi));
            } else {
                cv::Mat ero, mrg;
                cv::erode(it.mask, ero, kCross, cv::Point(-1, -1), 1, cv::BORDER_CONSTANT, cv::Scalar(0));
                cv::subtract(it.mask, ero, mrg);
                dst(droi).setTo(val, mrg(mroi));
            }
        }
        *out = new VISIONDISCOVER_AI_Image_{ dst };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
