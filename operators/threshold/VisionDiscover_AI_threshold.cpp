/*
 * VisionDiscover_AI_img_thr_range.cpp — 阈值分割 / 动态阈值 / 直方图均衡化
 * (对齐 Halcon threshold / dyn_threshold / equ_histo_image)
 */
#include "VisionDiscover_AI_core.h"
#include <cmath>

namespace {
/* 全图范围掩码 -> 单元素区域 (对齐 Halcon: threshold 输出区域为像素集合整体) */
void mask_to_region(const cv::Mat& mask, VISIONDISCOVER_AI_REG* out) {
    VISIONDISCOVER_AI_RegionItem it;
    it.mask = mask;
    it.r0 = 0;
    it.c0 = 0;
    *out = new VISIONDISCOVER_AI_Region_{ { it } };
}
} /* namespace */

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_thr_range(VISIONDISCOVER_AI_IMG img, double min_gray, double max_gray, VISIONDISCOVER_AI_REG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    try {
        const char* err = dd::check_gray(img->mat);
        VISIONDISCOVER_AI_REQUIRE(err == nullptr, VISIONDISCOVER_AI_ERR_CHANNELS_UNSUPPORTED, err);
        cv::Mat mask;
        /* inRange 含两端闭区间, 对齐 Halcon [min, max]; byte 传 255 上限自动包含最大值 */
        cv::inRange(img->mat, cv::Scalar(min_gray), cv::Scalar(max_gray), mask);
        mask_to_region(mask, out);
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_thr_local(VISIONDISCOVER_AI_IMG orig, VISIONDISCOVER_AI_IMG thresh_img, double offset, const char* light_dark, VISIONDISCOVER_AI_REG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(orig);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(thresh_img);
    VISIONDISCOVER_AI_REQUIRE(!orig->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "原图像为空");
    VISIONDISCOVER_AI_REQUIRE(!thresh_img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "阈值图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(light_dark);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(orig->mat.size() == thresh_img->mat.size(), VISIONDISCOVER_AI_ERR_INVALID_PARAM, "两图像尺寸必须一致");
    VISIONDISCOVER_AI_REQUIRE(orig->mat.type() == thresh_img->mat.type(), VISIONDISCOVER_AI_ERR_TYPE_UNSUPPORTED, "两图像类型必须一致");
    try {
        const char* err = dd::check_gray(orig->mat);
        VISIONDISCOVER_AI_REQUIRE(err == nullptr, VISIONDISCOVER_AI_ERR_CHANNELS_UNSUPPORTED, err);
        /* byte 输入: 16S 整数域快路径 (4 趟全图操作 -> 2 趟, 数值严格等价)。
         * d = orig - thresh ∈ [-255,255] 在 16S 内精确; d 为整数, 与实数 off 比较等价于:
         *   d >  off  ⇔ d  >  floor(off)  ⇔ d ∈ [floor+1, INT16_MAX]
         *   d < -off  ⇔ d <= -(floor+1)   ⇔ d ∈ [INT16_MIN, -(floor+1)]
         *   |d| <= off ⇔ |d| <= floor(off) ⇔ |d| ∈ [0, floor]
         *   |d| >  off ⇔ |d| >= floor+1   ⇔ |d| ∈ [floor+1, 255]
         * off 为小数/负数时同样严格成立 (整数 d 与实数区间的精确映射) */
        if (orig->mat.depth() == CV_8U) {
            cv::Mat mask;
            /* 对齐旧 float 路径的 offset 精度: 先按 float 舍入再取 floor */
            const double fl = std::floor(static_cast<double>(static_cast<float>(offset)));
            if (dd::str_eq(light_dark, "light")) {
                cv::Mat d16;
                cv::subtract(orig->mat, thresh_img->mat, d16, cv::noArray(), CV_16S);
                cv::inRange(d16, cv::Scalar(fl + 1.0), cv::Scalar(32767.0), mask);
                mask_to_region(mask, out);
                return VISIONDISCOVER_AI_OK;
            }
            if (dd::str_eq(light_dark, "dark")) {
                cv::Mat d16;
                cv::subtract(orig->mat, thresh_img->mat, d16, cv::noArray(), CV_16S);
                cv::inRange(d16, cv::Scalar(-32768.0), cv::Scalar(-(fl + 1.0)), mask);
                mask_to_region(mask, out);
                return VISIONDISCOVER_AI_OK;
            }
            if (dd::str_eq(light_dark, "equal")) {
                cv::Mat abs8;
                cv::absdiff(orig->mat, thresh_img->mat, abs8);
                cv::inRange(abs8, cv::Scalar(0.0), cv::Scalar(fl), mask);
                mask_to_region(mask, out);
                return VISIONDISCOVER_AI_OK;
            }
            if (dd::str_eq(light_dark, "not_equal")) {
                cv::Mat abs8;
                cv::absdiff(orig->mat, thresh_img->mat, abs8);
                cv::inRange(abs8, cv::Scalar(fl + 1.0), cv::Scalar(255.0), mask);
                mask_to_region(mask, out);
                return VISIONDISCOVER_AI_OK;
            }
        }
        cv::Mat fo, ft, diff;
        orig->mat.convertTo(fo, CV_32F);
        thresh_img->mat.convertTo(ft, CV_32F);
        diff = fo - ft;
        const float off = static_cast<float>(offset);
        cv::Mat mask2(orig->mat.rows, orig->mat.cols, CV_8UC1);
        if (dd::str_eq(light_dark, "light")) {
            cv::compare(diff, off, mask2, cv::CMP_GT);
        } else if (dd::str_eq(light_dark, "dark")) {
            cv::compare(diff, -off, mask2, cv::CMP_LT);
        } else if (dd::str_eq(light_dark, "equal")) {
            cv::compare(cv::abs(diff), off, mask2, cv::CMP_LE);
        } else if (dd::str_eq(light_dark, "not_equal")) {
            cv::compare(cv::abs(diff), off, mask2, cv::CMP_GT);
        } else {
            return dd::set_error(VISIONDISCOVER_AI_ERR_INVALID_PARAM,
                "VisionDiscover_AI_img_thr_local light_dark 仅支持 'light'/'dark'/'equal'/'not_equal'");
        }
        mask_to_region(mask2, out);
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_eqhist(VISIONDISCOVER_AI_IMG img, VISIONDISCOVER_AI_IMG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    try {
        VISIONDISCOVER_AI_REQUIRE(img->mat.type() == CV_8UC1, VISIONDISCOVER_AI_ERR_TYPE_UNSUPPORTED,
                   "VisionDiscover_AI_img_eqhist 仅支持 byte 单通道图像");
        /* 对齐 Halcon: LUT[g] = round(cdf(g) * 255 / N), 不减 cdf_min
         * (OpenCV equalizeHist 会减去最小非零累积值, 与 Halcon 结果不同) */
        const cv::Mat& src = img->mat;
        const int N = src.rows * src.cols;
        int hist[256] = { 0 };
        for (int r = 0; r < src.rows; ++r) {
            const uchar* p = src.ptr<uchar>(r);
            for (int c = 0; c < src.cols; ++c) ++hist[p[c]];
        }
        uchar lut[256];
        int cum = 0;
        for (int g = 0; g < 256; ++g) {
            cum += hist[g];
            lut[g] = cv::saturate_cast<uchar>(static_cast<int>(std::floor(cum * 255.0 / N + 0.5)));
        }
        cv::Mat dst;
        cv::LUT(src, cv::Mat(1, 256, CV_8UC1, lut), dst);
        *out = new VISIONDISCOVER_AI_Image_{ dst };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
