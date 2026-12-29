/*
 * VisionDiscover_AI_img_thr_range.cpp — 阈值分割 / 动态阈值 / 直方图均衡化
 * (对齐 Halcon threshold / dyn_threshold / equ_histo_image; 直方图均衡直接使用 OpenCV equalizeHist)
 */
#include "VisionDiscover_AI_core.h"
#include <cmath>
#include <algorithm>

namespace {
inline int clamp_int(double v, int lo, int hi) {
    if (!(v == v)) return lo; /* NaN: 与 saturate_cast 一致取低端 */
    if (v < lo) return lo;
    if (v > hi) return hi;
    return static_cast<int>(v);
}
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
        int mode = -1;
        if (dd::str_eq(light_dark, "light")) mode = 0;
        else if (dd::str_eq(light_dark, "dark")) mode = 1;
        else if (dd::str_eq(light_dark, "equal")) mode = 2;
        else if (dd::str_eq(light_dark, "not_equal")) mode = 3;
        if (mode < 0) {
            return dd::set_error(VISIONDISCOVER_AI_ERR_INVALID_PARAM,
                "VisionDiscover_AI_img_thr_local light_dark 仅支持 'light'/'dark'/'equal'/'not_equal'");
        }
        /* 性能: 单趟融合 (读两图 -> 差值/比较 -> 写掩膜), 逐行并行, 省掉中间全图缓冲与多趟遍历。
         * 数值语义与 16S/float 参考路径严格等价 (见下方整数区间推导)。 */
        const int h = orig->mat.rows, w = orig->mat.cols;
        cv::Mat mask(h, w, CV_8UC1);
        if (orig->mat.depth() == CV_8U && std::isfinite(offset)) {
            /* byte 路径: offset 按 float 精度舍入后取 floor */
            const double fl = std::floor(static_cast<double>(static_cast<float>(offset)));
            const cv::Mat& A = orig->mat;
            const cv::Mat& B = thresh_img->mat;
            /* equal/not_equal: OpenCV absdiff + inRange 向量化 */
            if (mode == 2 || mode == 3) {
                cv::Mat ad;
                cv::absdiff(A, B, ad);
                if (mode == 2) cv::inRange(ad, cv::Scalar(0.0), cv::Scalar(fl), mask);
                else cv::inRange(ad, cv::Scalar(fl + 1.0), cv::Scalar(255.0), mask);
                mask_to_region(mask, out);
                return VISIONDISCOVER_AI_OK;
            }
            /* light/dark: 单趟融合整数差比较 (原 16S 减法 + inRange 两趟),
             * 标量阈值按 16S 深度饱和转换 */
            const int th = (mode == 0) ? clamp_int(fl + 1.0, -32768, 32767)
                                       : clamp_int(-(fl + 1.0), -32768, 32767);
            auto run = [&](auto&& pred) {
                cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& rg) {
                    for (int r = rg.start; r < rg.end; ++r) {
                        const uchar* pa = A.ptr<uchar>(r);
                        const uchar* pb = B.ptr<uchar>(r);
                        uchar* pm = mask.ptr<uchar>(r);
                        for (int c = 0; c < w; ++c) {
                            const int d = static_cast<int>(pa[c]) - static_cast<int>(pb[c]);
                            pm[c] = pred(d) ? 255 : 0;
                        }
                    }
                });
            };
            if (mode == 0) run([th](int d) { return d >= th; });
            else run([th](int d) { return d <= th; });
            mask_to_region(mask, out);
            return VISIONDISCOVER_AI_OK;
        }
        {
            const float off = static_cast<float>(offset);
            const cv::Mat& A = orig->mat;
            const cv::Mat& B = thresh_img->mat;
            cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& rg) {
                for (int r = rg.start; r < rg.end; ++r) {
                    uchar* pm = mask.ptr<uchar>(r);
                    if (A.depth() == CV_32F) {
                        const float* pa = A.ptr<float>(r);
                        const float* pb = B.ptr<float>(r);
                        for (int c = 0; c < w; ++c) {
                            const float d = pa[c] - pb[c];
                            bool hit;
                            if (mode == 0) hit = d > off;
                            else if (mode == 1) hit = d < -off;
                            else if (mode == 2) hit = std::fabs(d) <= off;
                            else hit = std::fabs(d) > off;
                            pm[c] = hit ? 255 : 0;
                        }
                    } else if (A.depth() == CV_16U) {
                        const ushort* pa = A.ptr<ushort>(r);
                        const ushort* pb = B.ptr<ushort>(r);
                        for (int c = 0; c < w; ++c) {
                            const float d = static_cast<float>(pa[c]) - static_cast<float>(pb[c]);
                            bool hit;
                            if (mode == 0) hit = d > off;
                            else if (mode == 1) hit = d < -off;
                            else if (mode == 2) hit = std::fabs(d) <= off;
                            else hit = std::fabs(d) > off;
                            pm[c] = hit ? 255 : 0;
                        }
                    } else {
                        const short* pa = A.ptr<short>(r);
                        const short* pb = B.ptr<short>(r);
                        for (int c = 0; c < w; ++c) {
                            const float d = static_cast<float>(pa[c]) - static_cast<float>(pb[c]);
                            bool hit;
                            if (mode == 0) hit = d > off;
                            else if (mode == 1) hit = d < -off;
                            else if (mode == 2) hit = std::fabs(d) <= off;
                            else hit = std::fabs(d) > off;
                            pm[c] = hit ? 255 : 0;
                        }
                    }
                }
            });
            mask_to_region(mask, out);
            return VISIONDISCOVER_AI_OK;
        }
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
        /* 直接使用 OpenCV equalizeHist */
        cv::Mat dst;
        cv::equalizeHist(img->mat, dst);
        *out = new VISIONDISCOVER_AI_Image_{ dst };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
