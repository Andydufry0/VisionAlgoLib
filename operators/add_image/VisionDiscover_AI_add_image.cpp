/*
 * VisionDiscover_AI_img_add.cpp — 图像算术运算 (对齐 Halcon add_image/sub_image/mult_image/abs_diff_image/min_image/max_image)
 * 公式:
 *   add_image : g' = (g1 + g2) * mult + add
 *   sub_image : g' = (g1 - g2) * mult + sub
 *   mult_image: g' = g1 * g2 * mult + add
 * 整型结果四舍五入 (half away from zero) 并饱和; real 不饱和。
 */
#include "VisionDiscover_AI_core.h"
#include <cmath>

namespace {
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
        cv::Mat fa, fb, fr;
        if (a.depth() == CV_32F) fa = a; else a.convertTo(fa, CV_32F);
        if (b.depth() == CV_32F) fb = b; else b.convertTo(fb, CV_32F);
        switch (op) {
        case 0: fr = (fa + fb) * static_cast<float>(p1) + static_cast<float>(p2); break;
        case 1: fr = (fa - fb) * static_cast<float>(p1) + static_cast<float>(p2); break;
        case 2: fr = fa.mul(fb) * static_cast<float>(p1) + static_cast<float>(p2); break;
        }
        if (a.depth() == CV_32F) {
            dst = fr;
        } else {
            /* 8U/16U: v>=0 时 (int)(v+0.5) == floor(v+0.5) (half-away); v<0 两种都饱和到 0。
             * 16S 负值需精确 floor, 单独路径。截断指令 cvttss2si 远快于 std::floor。 */
            dst.create(a.rows, a.cols, a.depth());
            const int n = fr.rows * fr.cols;
            const float* sp = fr.ptr<float>();
            if (a.depth() == CV_8U) {
                uchar* dp = dst.ptr<uchar>();
                for (int i = 0; i < n; ++i)
                    dp[i] = cv::saturate_cast<uchar>(static_cast<int>(sp[i] + 0.5f));
            } else if (a.depth() == CV_16U) {
                ushort* dp = dst.ptr<ushort>();
                for (int i = 0; i < n; ++i)
                    dp[i] = cv::saturate_cast<ushort>(static_cast<int>(sp[i] + 0.5f));
            } else {
                short* dp = dst.ptr<short>();
                for (int i = 0; i < n; ++i)
                    dp[i] = cv::saturate_cast<short>(static_cast<int>(std::floor(sp[i] + 0.5)));
            }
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
        if (src.depth() == CV_32F) {
            dst = src * static_cast<float>(mult) + static_cast<float>(add);
        } else {
            /* 整型: 四舍五入 + 饱和 (8U/16U 用截断 +0.5 快路径, 16S 精确 floor) */
            cv::Mat f;
            src.convertTo(f, CV_32F);
            f = f * static_cast<float>(mult) + static_cast<float>(add);
            dst.create(src.rows, src.cols, src.depth());
            const int n = f.rows * f.cols;
            const float* sp = f.ptr<float>();
            if (src.depth() == CV_8U) {
                uchar* dp = dst.ptr<uchar>();
                for (int i = 0; i < n; ++i)
                    dp[i] = cv::saturate_cast<uchar>(static_cast<int>(sp[i] + 0.5f));
            } else if (src.depth() == CV_16U) {
                ushort* dp = dst.ptr<ushort>();
                for (int i = 0; i < n; ++i)
                    dp[i] = cv::saturate_cast<ushort>(static_cast<int>(sp[i] + 0.5f));
            } else {
                short* dp = dst.ptr<short>();
                for (int i = 0; i < n; ++i)
                    dp[i] = cv::saturate_cast<short>(static_cast<int>(std::floor(sp[i] + 0.5)));
            }
        }
        *out = new VISIONDISCOVER_AI_Image_{ dst };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
