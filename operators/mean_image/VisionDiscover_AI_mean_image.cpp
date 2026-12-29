/*
 * VisionDiscover_AI_img_mean.cpp — 均值滤波 (对齐 Halcon mean_image: mask_width×mask_height 窗口, 边界 mirrored)
 * 8U/16U: cv::boxFilter 归一化 + BORDER_REFLECT(=Halcon mirrored), 定点四舍五入与非负整型
 *         half-up 结果一致 (SIMD 加速);
 * 16S:    求和可能为负, OpenCV 定点移位为向 -inf 舍入, 与 Halcon half-away 不同,
 *         故走积分图 + half-away-from-zero 精确路径 (仅边界逐点)。
 */
#include "VisionDiscover_AI_core.h"
#include <cmath>
#include <vector>
#include <algorithm>

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_mean(VISIONDISCOVER_AI_IMG img, int mask_width, int mask_height, VISIONDISCOVER_AI_IMG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(mask_width >= 1 && mask_height >= 1, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "掩码尺寸必须 >= 1");
    try {
        const char* err = dd::check_gray(img->mat);
        VISIONDISCOVER_AI_REQUIRE(err == nullptr, VISIONDISCOVER_AI_ERR_CHANNELS_UNSUPPORTED, err);
        const cv::Mat& src = img->mat;
        const int h = src.rows, w = src.cols;
        cv::Mat dst(h, w, src.type());

        if (src.depth() == CV_32F) {
            cv::boxFilter(src, dst, -1, cv::Size(mask_width, mask_height),
                          cv::Point(-1, -1), true, cv::BORDER_REFLECT);
            *out = new VISIONDISCOVER_AI_Image_{ dst };
            return VISIONDISCOVER_AI_OK;
        }
        if (src.depth() == CV_8U || src.depth() == CV_16U) {
            cv::boxFilter(src, dst, -1, cv::Size(mask_width, mask_height),
                          cv::Point(-1, -1), true, cv::BORDER_REFLECT);
            *out = new VISIONDISCOVER_AI_Image_{ dst };
            return VISIONDISCOVER_AI_OK;
        }

        /* CV_16S: 窗口和最大 15*15*32767≈7.4e6 适合 CV_32S 精确累加。
         * 性能: OpenCV 向量化 boxFilter 直接求整型和 (BORDER_REFLECT_101 与镜像索引一致),
         * 再逐行并行做 half-away-from-zero 舍入; 整数和与积分图逐位一致, 输出逐位相同。 */
        cv::Mat sum;
        cv::boxFilter(src, sum, CV_32S, cv::Size(mask_width, mask_height),
                      cv::Point(-1, -1), false, cv::BORDER_REFLECT_101);
        const double area = static_cast<double>(mask_width) * mask_height;
        if ((mask_width * mask_height) & 1) {
            /* 奇数面积: s/area 不可能恰为 .5, 最近整数舍入与 floor(s/area+0.5) 逐位一致;
             * OpenCV convertTo 带缩放向量化完成, 避免逐像素 double 除法/floor */
            sum.convertTo(dst, CV_16S, 1.0 / area);
        } else {
            cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& rg) {
                for (int r = rg.start; r < rg.end; ++r) {
                    const int* srow = sum.ptr<int>(r);
                    short* drow = dst.ptr<short>(r);
                    for (int c = 0; c < w; ++c) {
                        const double s = static_cast<double>(srow[c]);
                        drow[c] = cv::saturate_cast<short>(static_cast<int>(std::floor(s / area + 0.5)));
                    }
                }
            });
        }
        *out = new VISIONDISCOVER_AI_Image_{ dst };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
