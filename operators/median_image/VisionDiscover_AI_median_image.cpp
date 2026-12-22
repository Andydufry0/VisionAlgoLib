/*
 * VisionDiscover_AI_img_median.cpp — 中值滤波 (对齐 Halcon median_image: mask_type='square'/'circle')
 * byte+square: 滑动直方图 O(1) 快速路径; 其余组合逐窗口 nth_element (正确, 稍慢)。
 */
#include "VisionDiscover_AI_core.h"
#include <algorithm>
#include <cmath>

namespace {
/* 生成 'square'/'circle' 掩码偏移集 (相对于窗口中心) */
void build_mask(int mh, int mw, bool circle, std::vector<cv::Point>& offs) {
    offs.clear();
    const int cr = mh / 2, cc = mw / 2;
    if (!circle) {
        for (int i = 0; i < mh; ++i)
            for (int j = 0; j < mw; ++j)
                offs.emplace_back(j - cc, i - cr); /* (dx=col, dy=row) */
    } else {
        /* 圆盘: 像素中心到窗口中心距离 <= min(半高,半宽)+0.5 */
        const double ry = cr + 0.5, rx = cc + 0.5;
        for (int i = 0; i < mh; ++i)
            for (int j = 0; j < mw; ++j) {
                const double dy = i - cr, dx = j - cc;
                if (dy * dy / (ry * ry) + dx * dx / (rx * rx) <= 1.0 + 1e-9)
                    offs.emplace_back(j - cc, i - cr);
            }
        if (offs.empty()) offs.emplace_back(0, 0);
    }
}
} /* namespace */

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_median(VISIONDISCOVER_AI_IMG img, const char* mask_type, int height, int width, VISIONDISCOVER_AI_IMG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(mask_type);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(dd::str_eq(mask_type, "square") || dd::str_eq(mask_type, "circle"),
               VISIONDISCOVER_AI_ERR_INVALID_PARAM, "VisionDiscover_AI_img_median mask_type 仅支持 'square'/'circle'");
    VISIONDISCOVER_AI_REQUIRE(height >= 1 && width >= 1 && (height % 2 == 1) && (width % 2 == 1),
               VISIONDISCOVER_AI_ERR_INVALID_PARAM, "VisionDiscover_AI_img_median 掩码尺寸必须为 >=1 的奇数");
    try {
        const char* err = dd::check_gray(img->mat);
        VISIONDISCOVER_AI_REQUIRE(err == nullptr, VISIONDISCOVER_AI_ERR_CHANNELS_UNSUPPORTED, err);
        VISIONDISCOVER_AI_REQUIRE(img->mat.depth() != CV_16S, VISIONDISCOVER_AI_ERR_TYPE_UNSUPPORTED,
                   "VisionDiscover_AI_img_median 暂不支持 int2, 可选 byte/uint2/real");
        const cv::Mat& src = img->mat;
        const int h = src.rows, w = src.cols;
        cv::Mat dst(h, w, src.type());

        const bool square = dd::str_eq(mask_type, "square");
        std::vector<cv::Point> offs;
        build_mask(height, width, !square, offs);
        const int n = static_cast<int>(offs.size());
        const int cr = height / 2, cc = width / 2;

        /* byte + square: 滑动直方图 + 增量中值维护 (O(1) 均摊, 对齐 Halcon square 语义)。
         * 性能: 各行直方图完全独立, 逐行 cv::parallel_for_ 并行 (线程池复用),
         * 输出逐位一致 (行间无共享状态, 每行结果与串行实现相同) */
        if (src.depth() == CV_8U && square) {
            static const int BINS = 256;
            const int medPos = n / 2; /* 第 medPos 小 (0 基), n 奇数 */
            cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& rng) {
                std::vector<int> hist(BINS, 0);
                std::vector<const uchar*> rowPtr(height);
                auto ri = [h](int i) { if (h == 1) return 0; int p = 2 * h - 2; i = ((i % p) + p) % p; return i < h ? i : p - i; };
                auto ci = [w](int j) { if (w == 1) return 0; int p = 2 * w - 2; j = ((j % p) + p) % p; return j < w ? j : p - j; };
                for (int r = rng.start; r < rng.end; ++r) {
                    uchar* dpr = dst.ptr<uchar>(r);
                    std::fill(hist.begin(), hist.end(), 0);
                    /* 窗口行提升: 行镜像每行只算一次 */
                    for (int i = 0; i < height; ++i)
                        rowPtr[i] = src.ptr<uchar>(ri(r + i - cr));
                    /* 建立窗口直方图 */
                    for (const auto& o : offs)
                        ++hist[rowPtr[o.y + cr][ci(cc + o.x)]];
                    /* 中值与 less (严格小于 med 的元素数): 满足 less <= medPos < less + hist[med] */
                    int acc = 0, med = 0;
                    for (int b = 0; b < BINS; ++b) { acc += hist[b]; if (acc > medPos) { med = b; break; } }
                    int less = acc - hist[med];
                    dpr[0] = static_cast<uchar>(med);
                    for (int c = 1; c < w; ++c) {
                        /* 滑动: 移出列 c-1-cc, 移入列 c+cc (内部区域无镜像, 直接索引) */
                        const int cout = (c - 1 - cc >= 0 && c - 1 - cc < w) ? (c - 1 - cc) : ci(c - 1 - cc);
                        const int cin  = (c + cc >= 0 && c + cc < w) ? (c + cc) : ci(c + cc);
                        for (int i = 0; i < height; ++i) {
                            const uchar* rp = rowPtr[i];
                            const int vout = rp[cout];
                            const int vin = rp[cin];
                            if (vout != vin) {
                                --hist[vout];
                                ++hist[vin];
                                if (vout < med) --less;
                                if (vin < med) ++less;
                                /* 增量修正 med, 维持不变量 less <= medPos < less + hist[med] */
                                while (less + hist[med] <= medPos) { less += hist[med]; ++med; }
                                while (less > medPos) { --med; less -= hist[med]; }
                            }
                        }
                        dpr[c] = static_cast<uchar>(med);
                    }
                }
            });
            *out = new VISIONDISCOVER_AI_Image_{ dst };
            return VISIONDISCOVER_AI_OK;
        }

        /* 通用路径: 逐窗口收集 + nth_element (各行独立, 逐行并行, 输出逐位一致) */
        cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& rng) {
            std::vector<double> win;
            win.reserve(n);
            auto ri = [h](int i) { if (h == 1) return 0; int p = 2 * h - 2; i = ((i % p) + p) % p; return i < h ? i : p - i; };
            auto ci = [w](int j) { if (w == 1) return 0; int p = 2 * w - 2; j = ((j % p) + p) % p; return j < w ? j : p - j; };
            for (int r = rng.start; r < rng.end; ++r) {
                for (int c = 0; c < w; ++c) {
                    win.clear();
                    for (const auto& o : offs) {
                        const int rr = ri(r + o.y);
                        const int ccol = ci(c + o.x);
                        if (src.depth() == CV_8U)  win.push_back(src.at<uchar>(rr, ccol));
                        else if (src.depth() == CV_16U) win.push_back(src.at<ushort>(rr, ccol));
                        else win.push_back(src.at<float>(rr, ccol));
                    }
                    std::nth_element(win.begin(), win.begin() + n / 2, win.end());
                    const double med = win[n / 2];
                    if (src.depth() == CV_8U)       dst.at<uchar>(r, c) = static_cast<uchar>(med);
                    else if (src.depth() == CV_16U) dst.at<ushort>(r, c) = static_cast<ushort>(med);
                    else                            dst.at<float>(r, c) = static_cast<float>(med);
                }
            }
        });
        *out = new VISIONDISCOVER_AI_Image_{ dst };
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
