/*
 * VisionDiscover_AI_img_add.cpp — 图像算术运算 (对齐 Halcon add_image/sub_image/mult_image/abs_diff_image/min_image/max_image)
 * 公式:
 *   add_image : g' = (g1 + g2) * mult + add
 *   sub_image : g' = (g1 - g2) * mult + sub
 *   mult_image: g' = g1 * g2 * mult + add
 * add/sub/mul: 单趟 float 运算后舍入饱和; scale: 直接 OpenCV convertTo; real 不饱和。
 */
#include "VisionDiscover_AI_core.h"
#include <cmath>
#include <limits>
#include <type_traits>

namespace {
/* 性能: 单趟融合 float 运算 + 舍入 + 饱和, 行分块并行, 避免整幅 convertTo 与多个中间 Mat。
 * 运算次序: (a+b)*p1+p2 / (a-b)*p1+p2 / (a*b)*p1+p2。 */
template <int OP, typename T>
void arith_rows(const cv::Mat& a, const cv::Mat& b, cv::Mat& dst, float p1f, float p2f) {
    cv::parallel_for_(cv::Range(0, a.rows), [&](const cv::Range& rg) {
        for (int r = rg.start; r < rg.end; ++r) {
            const T* pa = a.ptr<T>(r);
            const T* pb = b.ptr<T>(r);
            if constexpr (std::is_same<T, float>::value) {
                float* pd = dst.ptr<float>(r);
                for (int c = 0; c < a.cols; ++c) {
                    float v;
                    if (OP == 0) v = (pa[c] + pb[c]) * p1f + p2f;
                    else if (OP == 1) v = (pa[c] - pb[c]) * p1f + p2f;
                    else v = (pa[c] * pb[c]) * p1f + p2f;
                    pd[c] = v;
                }
            } else {
                T* pd = dst.ptr<T>(r);
                for (int c = 0; c < a.cols; ++c) {
                    const float va = static_cast<float>(pa[c]);
                    const float vb = static_cast<float>(pb[c]);
                    float v;
                    if (OP == 0) v = (va + vb) * p1f + p2f;
                    else if (OP == 1) v = (va - vb) * p1f + p2f;
                    else v = (va * vb) * p1f + p2f;
                    if constexpr (std::is_same<T, short>::value) {
                        pd[c] = cv::saturate_cast<short>(static_cast<int>(std::floor(static_cast<double>(v) + 0.5)));
                    } else {
                        /* 无符号输出: 纯位运算 clamp [0,kMax], 避免负差值 sub 路径分支误预测 */
                        int q = static_cast<int>(v + 0.5f);
                        q &= ~(q >> 31);
                        constexpr int kMax = static_cast<int>(std::numeric_limits<T>::max());
                        const int d = kMax - q;
                        q = kMax - (d & ~(d >> 31));
                        pd[c] = static_cast<T>(q);
                    }
                }
            }
        }
    });
}

template <typename T>
void arith_dispatch_op(const cv::Mat& a, const cv::Mat& b, cv::Mat& dst, int op, float p1f, float p2f) {
    if (op == 0) arith_rows<0, T>(a, b, dst, p1f, p2f);
    else if (op == 1) arith_rows<1, T>(a, b, dst, p1f, p2f);
    else arith_rows<2, T>(a, b, dst, p1f, p2f);
}

/* 通用路径: float 中间量计算 + 四舍五入饱和输出 */
int arithmetic_op(VISIONDISCOVER_AI_IMG img1, VISIONDISCOVER_AI_IMG img2, double p1, double p2, int op, VISIONDISCOVER_AI_IMG* out) {
    /* op: 0=add 1=sub 2=mult */
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img1);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img2);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(!img1->mat.empty() && !img2->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    const cv::Mat& a = img1->mat;
    const cv::Mat& b = img2->mat;
    VISIONDISCOVER_AI_REQUIRE(a.size() == b.size(), VISIONDISCOVER_AI_ERR_INVALID_PARAM, "两图像尺寸必须一致");
    VISIONDISCOVER_AI_REQUIRE(a.type() == b.type(), VISIONDISCOVER_AI_ERR_TYPE_UNSUPPORTED, "两图像类型必须一致");
    VISIONDISCOVER_AI_REQUIRE(a.channels() == 1, VISIONDISCOVER_AI_ERR_CHANNELS_UNSUPPORTED, "算术算子仅支持单通道灰度图像");
    try {
        cv::Mat dst;
        /* 快速路径: mult=1 且偏移=0 时用 OpenCV 原生饱和运算, 避免浮点中间量 */
        if ((op == 0 || op == 1 || op == 2 || op == 3) && p1 == 1.0 && p2 == 0.0) {
            switch (op) {
            case 0: cv::add(a, b, dst); break;
            case 1: cv::subtract(a, b, dst); break;
            case 2: cv::multiply(a, b, dst); break;
            }
            *out = new VISIONDISCOVER_AI_Image_{ dst };
            return VISIONDISCOVER_AI_OK;
        }
        const float p1f = static_cast<float>(p1);
        const float p2f = static_cast<float>(p2);
        dst.create(a.rows, a.cols, a.depth());
        switch (a.depth()) {
        case CV_8U:  arith_dispatch_op<uchar>(a, b, dst, op, p1f, p2f); break;
        case CV_16U: arith_dispatch_op<ushort>(a, b, dst, op, p1f, p2f); break;
        case CV_16S: arith_dispatch_op<short>(a, b, dst, op, p1f, p2f); break;
        case CV_32F: arith_dispatch_op<float>(a, b, dst, op, p1f, p2f); break;
        default: return dd::set_error(VISIONDISCOVER_AI_ERR_TYPE_UNSUPPORTED, "图像类型不支持");
        }
        *out = new VISIONDISCOVER_AI_Image_{ dst };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
} /* namespace */

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_add(VISIONDISCOVER_AI_IMG img1, VISIONDISCOVER_AI_IMG img2, double mult, double add, VISIONDISCOVER_AI_IMG* out) {
    return arithmetic_op(img1, img2, mult, add, 0, out);
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_sub(VISIONDISCOVER_AI_IMG img1, VISIONDISCOVER_AI_IMG img2, double mult, double sub, VISIONDISCOVER_AI_IMG* out) {
    return arithmetic_op(img1, img2, mult, sub, 1, out);
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_mul(VISIONDISCOVER_AI_IMG img1, VISIONDISCOVER_AI_IMG img2, double mult, double add, VISIONDISCOVER_AI_IMG* out) {
    return arithmetic_op(img1, img2, mult, add, 2, out);
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_absdiff(VISIONDISCOVER_AI_IMG img1, VISIONDISCOVER_AI_IMG img2, VISIONDISCOVER_AI_IMG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img1);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img2);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(!img1->mat.empty() && !img2->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    const cv::Mat& a = img1->mat;
    const cv::Mat& b = img2->mat;
    VISIONDISCOVER_AI_REQUIRE(a.size() == b.size(), VISIONDISCOVER_AI_ERR_INVALID_PARAM, "两图像尺寸必须一致");
    VISIONDISCOVER_AI_REQUIRE(a.type() == b.type(), VISIONDISCOVER_AI_ERR_TYPE_UNSUPPORTED, "两图像类型必须一致");
    VISIONDISCOVER_AI_REQUIRE(a.channels() == 1, VISIONDISCOVER_AI_ERR_CHANNELS_UNSUPPORTED, "算术算子仅支持单通道灰度图像");
    try {
        cv::Mat dst;
        cv::absdiff(a, b, dst);
        *out = new VISIONDISCOVER_AI_Image_{ dst };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_min(VISIONDISCOVER_AI_IMG img1, VISIONDISCOVER_AI_IMG img2, VISIONDISCOVER_AI_IMG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img1);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img2);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(!img1->mat.empty() && !img2->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    const cv::Mat& a = img1->mat;
    const cv::Mat& b = img2->mat;
    VISIONDISCOVER_AI_REQUIRE(a.size() == b.size(), VISIONDISCOVER_AI_ERR_INVALID_PARAM, "两图像尺寸必须一致");
    VISIONDISCOVER_AI_REQUIRE(a.type() == b.type(), VISIONDISCOVER_AI_ERR_TYPE_UNSUPPORTED, "两图像类型必须一致");
    VISIONDISCOVER_AI_REQUIRE(a.channels() == 1, VISIONDISCOVER_AI_ERR_CHANNELS_UNSUPPORTED, "算术算子仅支持单通道灰度图像");
    try {
        cv::Mat dst;
        cv::min(a, b, dst);
        *out = new VISIONDISCOVER_AI_Image_{ dst };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_max(VISIONDISCOVER_AI_IMG img1, VISIONDISCOVER_AI_IMG img2, VISIONDISCOVER_AI_IMG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img1);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img2);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(!img1->mat.empty() && !img2->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    const cv::Mat& a = img1->mat;
    const cv::Mat& b = img2->mat;
    VISIONDISCOVER_AI_REQUIRE(a.size() == b.size(), VISIONDISCOVER_AI_ERR_INVALID_PARAM, "两图像尺寸必须一致");
    VISIONDISCOVER_AI_REQUIRE(a.type() == b.type(), VISIONDISCOVER_AI_ERR_TYPE_UNSUPPORTED, "两图像类型必须一致");
    VISIONDISCOVER_AI_REQUIRE(a.channels() == 1, VISIONDISCOVER_AI_ERR_CHANNELS_UNSUPPORTED, "算术算子仅支持单通道灰度图像");
    try {
        cv::Mat dst;
        cv::max(a, b, dst);
        *out = new VISIONDISCOVER_AI_Image_{ dst };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_inv(VISIONDISCOVER_AI_IMG img, VISIONDISCOVER_AI_IMG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(img->mat.channels() == 1, VISIONDISCOVER_AI_ERR_CHANNELS_UNSUPPORTED, "算子仅支持单通道灰度图像");
    try {
        cv::Mat dst;
        switch (img->mat.depth()) {
        case CV_8U:  cv::bitwise_not(img->mat, dst); break;                     /* 255 - g */
        case CV_16U: cv::subtract(cv::Scalar(65535.0), img->mat, dst); break;   /* 65535 - g */
        case CV_16S: cv::subtract(cv::Scalar(32767.0), img->mat, dst); break;   /* 32767 - g */
        case CV_32F: dst = 1.0f - img->mat; break;                              /* 1.0 - g */
        default: return dd::set_error(VISIONDISCOVER_AI_ERR_TYPE_UNSUPPORTED, "图像类型不支持");
        }
        *out = new VISIONDISCOVER_AI_Image_{ dst };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_scale(VISIONDISCOVER_AI_IMG img, double mult, double add, VISIONDISCOVER_AI_IMG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(img->mat.channels() == 1, VISIONDISCOVER_AI_ERR_CHANNELS_UNSUPPORTED, "算子仅支持单通道灰度图像");
    try {
        const cv::Mat& src = img->mat;
        cv::Mat dst;
        /* 直接使用 OpenCV convertTo 计算 g*mult+add 并饱和 */
        src.convertTo(dst, src.depth(), mult, add);
        *out = new VISIONDISCOVER_AI_Image_{ dst };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
