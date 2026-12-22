/*
 * VisionDiscover_AI_img_conv_type.cpp — 像素类型转换 (对齐 Halcon convert_image_type)
 * 整型接收: 四舍五入 (half away from zero) 并饱和; real 参与运算按浮点保留
 */
#include "VisionDiscover_AI_core.h"

namespace {
/* 对齐 Halcon: 半值远离零取整 */
inline double round_half_away(double v) {
    return v >= 0.0 ? std::floor(v + 0.5) : std::ceil(v - 0.5);
}
void round_real_to_int(const cv::Mat& src, cv::Mat& dst, int depth) {
    dst.create(src.rows, src.cols, depth);
    const int n = src.rows * src.cols;
    const float* sp = src.ptr<float>();
    if (depth == CV_8U) {
        uchar* dp = dst.ptr<uchar>();
        for (int i = 0; i < n; ++i)
            dp[i] = cv::saturate_cast<uchar>(static_cast<int>(round_half_away(sp[i])));
    } else if (depth == CV_16U) {
        ushort* dp = dst.ptr<ushort>();
        for (int i = 0; i < n; ++i)
            dp[i] = cv::saturate_cast<ushort>(static_cast<int>(round_half_away(sp[i])));
    } else if (depth == CV_16S) {
        short* dp = dst.ptr<short>();
        for (int i = 0; i < n; ++i)
            dp[i] = cv::saturate_cast<short>(static_cast<int>(round_half_away(sp[i])));
    }
}
} /* namespace */

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_conv_type(VISIONDISCOVER_AI_IMG img, const char* type, VISIONDISCOVER_AI_IMG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(type);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(img->mat.channels() == 1, VISIONDISCOVER_AI_ERR_CHANNELS_UNSUPPORTED, "VisionDiscover_AI_img_conv_type 仅支持单通道图像");
    const int dst_depth = dd::type_to_depth(type);
    VISIONDISCOVER_AI_REQUIRE(dst_depth >= 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM,
               std::string("非法图像类型 '") + type + "', 可选: byte/uint2/int2/real");
    try {
        const cv::Mat& src = img->mat;
        const int src_depth = src.depth();
        cv::Mat dst;
        if (src_depth == dst_depth) {
            dst = src.clone();
        } else if (src_depth == CV_32F) {
            /* real -> 整型: 四舍五入 + 饱和; real -> real 不会进入此分支 */
            round_real_to_int(src, dst, dst_depth);
        } else if (dst_depth == CV_32F) {
            /* 整型 -> real: 精确转换 */
            src.convertTo(dst, CV_32F);
        } else {
            /* 整型 -> 整型: 饱和转换 */
            src.convertTo(dst, dst_depth);
        }
        *out = new VISIONDISCOVER_AI_Image_{ dst };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
