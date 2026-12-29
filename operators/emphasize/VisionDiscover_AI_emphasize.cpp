/*
 * VisionDiscover_AI_img_emphasize.cpp — 图像增强 (对齐 Halcon emphasize)
 * g' = g + factor * (g - mean(mask_w × mask_h)), 整型四舍五入饱和。
 */
#include "VisionDiscover_AI_core.h"
#include <opencv2/core.hpp>
#include <cmath>

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_emphasize(VISIONDISCOVER_AI_IMG img, int mask_width, int mask_height, double factor, VISIONDISCOVER_AI_IMG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(mask_width >= 1 && mask_height >= 1, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "掩码尺寸必须 >= 1");
    try {
        const char* err = dd::check_gray(img->mat);
        VISIONDISCOVER_AI_REQUIRE(err == nullptr, VISIONDISCOVER_AI_ERR_CHANNELS_UNSUPPORTED, err);
        const cv::Mat& src = img->mat;
        cv::Mat mean;
        cv::boxFilter(src, mean, CV_32F, cv::Size(mask_width, mask_height),
                      cv::Point(-1, -1), true, cv::BORDER_REFLECT);
        cv::Mat dst;
        dst.create(src.rows, src.cols, src.depth());
        /* 性能: 单趟并行融合计算 (读 src+mean -> 饱和输出),
         * 逐元素: v = f + (f - mean)*factor (float), 输出 floor(v + 0.5) 饱和 */
        const float factorf = static_cast<float>(factor);
        const int rows = src.rows;
        if (src.depth() == CV_32F) {
            cv::parallel_for_(cv::Range(0, rows), [&](const cv::Range& rg) {
                for (int r = rg.start; r < rg.end; ++r) {
                    const float* sp = src.ptr<float>(r);
                    const float* mp = mean.ptr<float>(r);
                    float* dp = dst.ptr<float>(r);
                    for (int c = 0; c < src.cols; ++c)
                        dp[c] = sp[c] + factorf * (sp[c] - mp[c]);
                }
            });
        } else if (src.depth() == CV_8U) {
            cv::parallel_for_(cv::Range(0, rows), [&](const cv::Range& rg) {
                for (int r = rg.start; r < rg.end; ++r) {
                    const uchar* sp = src.ptr<uchar>(r);
                    const float* mp = mean.ptr<float>(r);
                    uchar* dp = dst.ptr<uchar>(r);
                    for (int c = 0; c < src.cols; ++c) {
                        const float fv = static_cast<float>(sp[c]);
                        const float v = fv + factorf * (fv - mp[c]);
                        /* 无符号输出: 纯位运算 clamp [0,255], 避免负值/超限分支误预测 */
                        int q = static_cast<int>(v + 0.5f);
                        q &= ~(q >> 31);
                        const int d = 255 - q;
                        q = 255 - (d & ~(d >> 31));
                        dp[c] = static_cast<uchar>(q);
                    }
                }
            });
        } else if (src.depth() == CV_16U) {
            cv::parallel_for_(cv::Range(0, rows), [&](const cv::Range& rg) {
                for (int r = rg.start; r < rg.end; ++r) {
                    const ushort* sp = src.ptr<ushort>(r);
                    const float* mp = mean.ptr<float>(r);
                    ushort* dp = dst.ptr<ushort>(r);
                    for (int c = 0; c < src.cols; ++c) {
                        const float fv = static_cast<float>(sp[c]);
                        const float v = fv + factorf * (fv - mp[c]);
                        int q = static_cast<int>(v + 0.5f);
                        q &= ~(q >> 31);
                        const int d = 65535 - q;
                        q = 65535 - (d & ~(d >> 31));
                        dp[c] = static_cast<ushort>(q);
                    }
                }
            });
        } else {
            cv::parallel_for_(cv::Range(0, rows), [&](const cv::Range& rg) {
                for (int r = rg.start; r < rg.end; ++r) {
                    const short* sp = src.ptr<short>(r);
                    const float* mp = mean.ptr<float>(r);
                    short* dp = dst.ptr<short>(r);
                    for (int c = 0; c < src.cols; ++c) {
                        const float fv = static_cast<float>(sp[c]);
                        float x = fv + factorf * (fv - mp[c]) + 0.5f;
                        x = x < -40000.0f ? -40000.0f : (x > 40000.0f ? 40000.0f : x);
                        int q = static_cast<int>(x);
                        if (x < 0.0f && static_cast<float>(q) != x) --q;
                        dp[c] = cv::saturate_cast<short>(q);
                    }
                }
            });
        }
        *out = new VISIONDISCOVER_AI_Image_{ dst };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
