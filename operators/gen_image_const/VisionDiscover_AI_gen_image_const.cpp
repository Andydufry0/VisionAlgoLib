/*
 * VisionDiscover_AI_crt_img_const.cpp — 生成常量图像 (对齐 Halcon gen_image_const / gen_image_proto)
 */
#include "VisionDiscover_AI_core.h"
#include <cstring>

VISIONDISCOVER_AI_API int VisionDiscover_AI_crt_img_const(const char* type, int width, int height, VISIONDISCOVER_AI_IMG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(type);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    const int depth = dd::type_to_depth(type);
    VISIONDISCOVER_AI_REQUIRE(depth >= 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM,
               std::string("非法图像类型 '") + type + "', 可选: byte/uint2/int2/real");
    VISIONDISCOVER_AI_REQUIRE(width > 0 && height > 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "图像尺寸必须 > 0");
    try {
        cv::Mat m;
        if (size_t(width) * size_t(height) < (size_t(1) << 20)) {
            m = cv::Mat::zeros(height, width, depth);
        } else {
            /* 性能: 大图逐行并行清零 (原 Mat::zeros 单线程 memset); 小图避免并行调度开销 */
            m.create(height, width, depth);
            const size_t rowBytes = size_t(width) * m.elemSize();
            cv::parallel_for_(cv::Range(0, height), [&](const cv::Range& rg) {
                for (int r = rg.start; r < rg.end; ++r) std::memset(m.ptr<uchar>(r), 0, rowBytes);
            });
        }
        *out = new VISIONDISCOVER_AI_Image_{ m };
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
        cv::Mat m;
        if (size_t(width) * size_t(height) < (size_t(1) << 20)) {
            m.create(height, width, depth);
            if (depth == CV_8U)         m.setTo(cv::Scalar(static_cast<uchar>(v)));
            else if (depth == CV_16U)   m.setTo(cv::Scalar(static_cast<ushort>(v)));
            else if (depth == CV_16S)   m.setTo(cv::Scalar(static_cast<short>(v)));
            else                        m.setTo(cv::Scalar(static_cast<float>(gray_value))); /* real 不饱和 */
        } else {
            /* 性能: 大图逐行并行填充 (原 Mat::setTo 单线程); 小图避免并行调度开销 */
            m.create(height, width, depth);
            cv::parallel_for_(cv::Range(0, height), [&](const cv::Range& rg) {
                for (int r = rg.start; r < rg.end; ++r) {
                    if (depth == CV_8U) {
                        std::memset(m.ptr<uchar>(r), static_cast<int>(static_cast<uchar>(v)), size_t(width));
                    } else if (depth == CV_16U) {
                        ushort* p = m.ptr<ushort>(r);
                        const ushort sv = static_cast<ushort>(v);
                        for (int c = 0; c < width; ++c) p[c] = sv;
                    } else if (depth == CV_16S) {
                        short* p = m.ptr<short>(r);
                        const short sv = static_cast<short>(v);
                        for (int c = 0; c < width; ++c) p[c] = sv;
                    } else {
                        float* p = m.ptr<float>(r);
                        const float fv = static_cast<float>(gray_value); /* real 不饱和 */
                        for (int c = 0; c < width; ++c) p[c] = fv;
                    }
                }
            });
        }
        *out = new VISIONDISCOVER_AI_Image_{ m };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
