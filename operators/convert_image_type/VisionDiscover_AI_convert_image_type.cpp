/*
 * VisionDiscover_AI_img_conv_type.cpp — 像素类型转换 (对齐 Halcon convert_image_type)
 * 直接使用 OpenCV convertTo: 由 OpenCV 完成舍入与饱和; real 保持浮点。
 */
#include "VisionDiscover_AI_core.h"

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
        cv::Mat dst;
        /* 直接使用 OpenCV convertTo (内部完成舍入与饱和) */
        if (src.depth() == dst_depth) dst = src.clone();
        else src.convertTo(dst, dst_depth);
        *out = new VISIONDISCOVER_AI_Image_{ dst };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
