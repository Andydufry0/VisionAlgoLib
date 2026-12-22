/*
 * VisionDiscover_AI_img_mean.cpp — 均值滤波 (对齐 Halcon mean_image: mask_width×mask_height 窗口, 边界 mirrored)
 * 8U/16U: cv::boxFilter 归一化 + BORDER_REFLECT(=Halcon mirrored), 定点四舍五入与非负整型
 *         half-up 结果一致 (SIMD 加速);
 * 16S:    求和可能为负, OpenCV 定点移位为向 -inf 舍入, 与 Halcon half-away 不同,
 *         故走积分图 + half-away-from-zero 精确路径 (仅边界逐点)。
 */
#include "VisionDiscover_AI_core.h"
#include <cmath>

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

        /* CV_16S: 积分图 (窗口完全在图像内) + mirrored 边界逐点求和, half-away 舍入 */
        cv::Mat integral;
        cv::integral(src, integral, CV_64F); /* (h+1)x(w+1) */
        auto reflect_idx = [](int i, int n) {
            if (n == 1) return 0;
            int period = 2 * n - 2;
            i = ((i % period) + period) % period;
            return i < n ? i : period - i;
        };
        const double area = static_cast<double>(mask_width) * mask_height;
        const int halfW = mask_width / 2, halfH = mask_height / 2;
        const double* ip = integral.ptr<double>();
        const int iw = integral.cols;
        auto window_sum = [&](int r, int c) -> double {
            if (r - halfH >= 0 && r + halfH < h && c - halfW >= 0 && c + halfW < w) {
                const double* p1 = ip + (r + halfH + 1) * iw;
                const double* p0 = ip + (r - halfH) * iw;
                return (p1[c + halfW + 1] - p0[c + halfW + 1] - p1[c - halfW] + p0[c - halfW]);
            }
            /* 跨界: mirrored 逐点求和 */
            double s = 0;
            for (int i = -halfH; i <= halfH; ++i) {
                const int rr = reflect_idx(r + i, h);
                const short* rp = src.ptr<short>(rr);
                for (int j = -halfW; j <= halfW; ++j)
                    s += rp[reflect_idx(c + j, w)];
            }
            return s;
        };
        short* dp = dst.ptr<short>();
        for (int r = 0; r < h; ++r)
            for (int c = 0; c < w; ++c)
                dp[r * w + c] = cv::saturate_cast<short>(static_cast<int>(std::floor(window_sum(r, c) / area + 0.5)));
        *out = new VISIONDISCOVER_AI_Image_{ dst };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
