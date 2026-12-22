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
    /* 安全: capacity>0 且将写入输出时逐个校验输出指针 (原实现 areas=null 直接写 → 崩溃) */
    if (n > 0) {
        VISIONDISCOVER_AI_REQUIRE(areas != nullptr && rows != nullptr && cols != nullptr,
                   VISIONDISCOVER_AI_ERR_NULL_POINTER, "输出指针 areas/rows/cols 存在 NULL");
    }
    try {
        for (int i = 0; i < n; ++i) {
            const VISIONDISCOVER_AI_RegionItem& it = region->items[i];
            if (it.mask.empty()) { areas[i] = 0; rows[i] = 0; cols[i] = 0; continue; }
            /* 性能: 单次 cv::moments 同时得到面积与质心 (原: countNonZero + moments 两趟)。
             * 逐位一致论证: 内部掩码恒为 0/255, m00 = 255*count 在 double 内精确
             * (count < 2^53/255), 除法结果为精确整数, 与 countNonZero 逐位相等;
             * 质心除法操作数 m01/m10/m00 与旧路径完全一致。 */
            const cv::Moments mo = cv::moments(it.mask, false);
            const double area = mo.m00 / 255.0;
            areas[i] = area;
            if (area > 0) {
                rows[i] = it.r0 + mo.m01 / mo.m00;
                cols[i] = it.c0 + mo.m10 / mo.m00;
            } else {
                rows[i] = 0;
                cols[i] = 0;
            }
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
            if (!it.mask.empty()) {
                if (it.mask.rows * it.mask.cols > 4096) {
                    /* 性能: 大掩码仅取外轮廓边界点。
                     * 最小外接旋转矩形只取决于点集凸包, 而凸包顶点必为边界像素
                     * (内部点与孔洞边界点不可能成为凸包极值点, 孔内岛屿包含于
                     * 外轮廓包围区), 故边界点集与全点集的 minAreaRect 结果一致,
                     * 避免 findNonZero 收集数十万级点的开销。小掩码保留原路径。 */
                    std::vector<std::vector<cv::Point> > contours;
                    cv::findContours(it.mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
                    for (size_t k = 0; k < contours.size(); ++k)
                        pts.insert(pts.end(), contours[k].begin(), contours[k].end());
                } else {
                    cv::findNonZero(it.mask, pts);
                }
            }
            if (pts.size() < 2) {
                row[i] = col[i] = phi[i] = length1[i] = length2[i] = 0;
                continue;
            }
            for (auto& p : pts) p += cv::Point(it.c0, it.r0);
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
        const int depth = src.depth();
        /* 性能: 饱和值只算一次; 寻址与 Mat::at<T>(r,c) 字节偏移完全一致 */
        const uchar  v8   = cv::saturate_cast<uchar>(gray_value);
        const ushort v16u = cv::saturate_cast<ushort>(gray_value);
        const short  v16s = cv::saturate_cast<short>(gray_value);
        const float  v32  = static_cast<float>(gray_value);
        const int dh = dst.rows, dwcols = dst.cols;
        const size_t step = dst.step;
        uchar* dbase = dst.ptr<uchar>(0);
        /* 逐像素写: switch 内 memcpy 常量尺寸可被编译器内联为单条 mov,
         * 字节语义与非对齐类型化写完全一致, 消除 C++ 对齐 UB */
        auto set_px = [&](int r, int c) {
            if (r < 0 || r >= dh || c < 0 || c >= dwcols) return;
            uchar* rp = dbase + (size_t)r * step;
            switch (depth) {
            case CV_8U:  rp[(size_t)c] = v8; break;
            case CV_16U: { void* q = rp + (size_t)c * sizeof(ushort); std::memcpy(q, &v16u, 2); } break;
            case CV_16S: { void* q = rp + (size_t)c * sizeof(short);  std::memcpy(q, &v16s, 2); } break;
            default:     { void* q = rp + (size_t)c * sizeof(float);  std::memcpy(q, &v32, 4); } break;
            }
        };
        for (const VISIONDISCOVER_AI_RegionItem& it : region->items) {
            if (it.mask.empty()) continue;
            const int h = it.mask.rows, w = it.mask.cols;
            auto inside = [&](int r, int c) -> bool {
                if (r < 0 || r >= h || c < 0 || c >= w) return false;
                return it.mask.ptr<uchar>(r)[c] != 0;
            };
            for (int r = 0; r < h; ++r) {
                const int tr = it.r0 + r;
                if (tr < 0 || tr >= dh) continue; /* 行级预判, 跳过整行越界 */
                const uchar* mp = it.mask.ptr<uchar>(r);
                for (int c = 0; c < w; ++c) {
                    if (!mp[c]) continue;
                    if (!margin) {
                        set_px(tr, it.c0 + c);
                    } else {
                        if (!inside(r - 1, c) || !inside(r + 1, c) || !inside(r, c - 1) || !inside(r, c + 1))
                            set_px(tr, it.c0 + c);
                    }
                }
            }
        }
        *out = new VISIONDISCOVER_AI_Image_{ dst };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
