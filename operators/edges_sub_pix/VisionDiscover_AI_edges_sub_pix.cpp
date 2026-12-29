/*
 * VisionDiscover_AI_img_ext_cnt.cpp — 边缘轮廓提取 (对齐 Halcon edges_sub_pix, filter='canny')
 * 直接使用 OpenCV 标准组合: GaussianBlur(sigma) -> Canny(low=threshold, high=2.5*threshold)
 * -> findContours(RETR_LIST, CHAIN_APPROX_SIMPLE) 输出像素级轮廓 (row=y, col=x)。
 * 非 byte 灰度先按类型范围线性映射到 byte，阈值同步缩放；全部深度统一走 OpenCV 路径。
 */
#include "VisionDiscover_AI_core.h"
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <vector>
#include <memory>
#include <algorithm>

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_ext_cnt(VISIONDISCOVER_AI_IMG img, const char* filter, double sigma, double threshold, VISIONDISCOVER_AI_CNT* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(filter);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(dd::str_eq(filter, "canny"), VISIONDISCOVER_AI_ERR_INVALID_PARAM,
               "VisionDiscover_AI_img_ext_cnt filter 当前仅支持 'canny'");
    VISIONDISCOVER_AI_REQUIRE(sigma > 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "sigma 必须 > 0");
    try {
        const char* err = dd::check_gray(img->mat);
        VISIONDISCOVER_AI_REQUIRE(err == nullptr, VISIONDISCOVER_AI_ERR_CHANNELS_UNSUPPORTED, err);
        const cv::Mat& src = img->mat;

        cv::Mat gray8;
        double tscale = 1.0;
        if (src.depth() == CV_8U) {
            gray8 = src;
        } else if (src.depth() == CV_16U) {
            tscale = 255.0 / 65535.0;
            src.convertTo(gray8, CV_8U, tscale);
        } else if (src.depth() == CV_16S) {
            tscale = 255.0 / 65535.0;
            src.convertTo(gray8, CV_8U, tscale, 127.5);
        } else { /* CV_32F: real 约定范围 [0,1] */
            tscale = 255.0;
            src.convertTo(gray8, CV_8U, tscale);
        }

        cv::Mat smooth, edges;
        const int ksize = std::max(3, static_cast<int>(std::ceil(sigma * 3)) | 1);
        cv::GaussianBlur(gray8, smooth, cv::Size(ksize, ksize), sigma, sigma, cv::BORDER_REFLECT);
        const double low = threshold * tscale;
        cv::Canny(smooth, edges, low, 2.5 * low, 3, true);

        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(edges, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
        std::unique_ptr<VISIONDISCOVER_AI_Cnt_> res(new VISIONDISCOVER_AI_Cnt_());
        res->contours.reserve(contours.size());
        for (const auto& c : contours) {
            if (c.empty()) continue;
            VISIONDISCOVER_AI_Contour_ cc;
            const size_t n = c.size();
            cc.rows.resize(n);
            cc.cols.resize(n);
            for (size_t i = 0; i < n; ++i) {
                cc.rows[i] = static_cast<double>(c[i].y);
                cc.cols[i] = static_cast<double>(c[i].x);
            }
            res->contours.push_back(std::move(cc));
        }
        *out = res.release();
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_cnt_get_num(VISIONDISCOVER_AI_CNT xld, int* count) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(xld);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(count);
    *count = static_cast<int>(xld->contours.size());
    return VISIONDISCOVER_AI_OK;
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_cnt_get_pts(VISIONDISCOVER_AI_CNT xld, int index, double* rows, double* cols, int capacity, int* out_count) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(xld);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out_count);
    VISIONDISCOVER_AI_REQUIRE(index >= 0 && index < static_cast<int>(xld->contours.size()),
               VISIONDISCOVER_AI_ERR_INVALID_PARAM, "VisionDiscover_AI_cnt_get_pts 索引越界");
    const auto& c = xld->contours[index];
    const int n = static_cast<int>(c.rows.size());
    *out_count = n;
    if (capacity == 0 && rows == nullptr) return VISIONDISCOVER_AI_OK;
    VISIONDISCOVER_AI_REQUIRE(capacity >= n, VISIONDISCOVER_AI_ERR_CAPACITY_TOO_SMALL, "输出缓冲区容量不足");
    if (n > 0) {
        VISIONDISCOVER_AI_REQUIRE(rows != nullptr && cols != nullptr,
                   VISIONDISCOVER_AI_ERR_NULL_POINTER, "输出指针 rows/cols 存在 NULL");
    }
    for (int i = 0; i < n; ++i) {
        rows[i] = c.rows[i];
        cols[i] = c.cols[i];
    }
    return VISIONDISCOVER_AI_OK;
}
