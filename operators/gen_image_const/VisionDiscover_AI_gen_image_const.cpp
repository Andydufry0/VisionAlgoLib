/*
 * VisionDiscover_AI_crt_img_const.cpp — 生成常量图像 (对齐 Halcon gen_image_const / gen_image_proto)
 */
#include "VisionDiscover_AI_core.h"

VISIONDISCOVER_AI_API int VisionDiscover_AI_crt_img_const(const char* type, int width, int height, VISIONDISCOVER_AI_IMG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(type);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    const int depth = dd::type_to_depth(type);
    VISIONDISCOVER_AI_REQUIRE(depth >= 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM,
               std::string("非法图像类型 '") + type + "', 可选: byte/uint2/int2/real");
    VISIONDISCOVER_AI_REQUIRE(width > 0 && height > 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "图像尺寸必须 > 0");
    try {
        *out = new VISIONDISCOVER_AI_Image_{ cv::Mat::zeros(height, width, depth) };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_crt_img_like(const char* type, int width, int height, double gray_value, VISIONDISCOVER_AI_IMG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(type);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    const int depth = dd::type_to_depth(type);
    VISIONDISCOVER_AI_REQUIRE(depth >= 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM,
               std::string("非法图像类型 '") + type + "', 可选: byte/uint2/int2/real");
    VISIONDISCOVER_AI_REQUIRE(width > 0 && height > 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "图像尺寸必须 > 0");
    try {
        const double v = dd::clamp_gray(gray_value, depth);
        cv::Mat m(height, width, depth);
        if (depth == CV_8U)         m.setTo(cv::Scalar(static_cast<uchar>(v)));
        else if (depth == CV_16U)   m.setTo(cv::Scalar(static_cast<ushort>(v)));
        else if (depth == CV_16S)   m.setTo(cv::Scalar(static_cast<short>(v)));
        else                        m.setTo(cv::Scalar(static_cast<float>(gray_value))); /* real 不饱和 */
        *out = new VISIONDISCOVER_AI_Image_{ m };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
