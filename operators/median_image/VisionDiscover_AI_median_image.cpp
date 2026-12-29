/*
 * VisionDiscover_AI_img_median.cpp — 中值滤波 (对齐 Halcon median_image: mask_type='square'/'circle')
 * 方形核: 镜像填充后走 OpenCV medianBlur (byte 任意奇数核, uint2/real 3/5 核);
 * 圆形核/其余情况: byte 用行区间对称滑动直方图, uint2/real 用镜像索引 + nth_element。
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

/* 镜像索引: 与 OpenCV BORDER_REFLECT_101 一致 (边缘不重复) */
inline int mirror_idx(int i, int n) {
    if (n == 1) return 0;
    const int period = 2 * n - 2;
    i = ((i % period) + period) % period;
    return i < n ? i : period - i;
}

/* 通用路径: 预计算镜像行列映射 + 类型化 nth_element, 逐行并行 */
template <typename T>
void median_generic(const cv::Mat& src, cv::Mat& dst, int height, int width,
                    const std::vector<std::vector<int>>& colRows, int n) {
    const int h = src.rows, w = src.cols;
    const int cr = height / 2, cc = width / 2;
    /* rowmap[k] = 源行号, k = r + i (i 为窗口内行序号 0..height-1) */
    std::vector<int> rowmap(h + height - 1);
    for (int k = 0; k < h + height - 1; ++k) rowmap[k] = mirror_idx(k - cr, h);
    /* colmap[k] = 源列号, k = c + j (j 为窗口内列序号 0..width-1) */
    std::vector<int> colmap(w + width - 1);
    for (int k = 0; k < w + width - 1; ++k) colmap[k] = mirror_idx(k - cc, w);

    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& rng) {
        std::vector<T> buf(n);
        std::vector<const T*> rp(height);
        for (int r = rng.start; r < rng.end; ++r) {
            for (int i = 0; i < height; ++i) rp[i] = src.ptr<T>(rowmap[r + i]);
            T* dpr = dst.ptr<T>(r);
            for (int c = 0; c < w; ++c) {
                int k = 0;
                for (int j = 0; j < width; ++j) {
                    const int col = colmap[c + j];
                    for (int i : colRows[j]) buf[k++] = rp[i][col];
                }
                std::nth_element(buf.begin(), buf.begin() + n / 2, buf.end());
                dpr[c] = buf[n / 2];
            }
        }
    });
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
        /* int2: 线性平移映射到 uint2 (-32768→0, 32767→65535), 走同一中值路径后平移还原;
         * 中值保持序关系, 结果与直接对 int2 取中值逐位一致。 */
        cv::Mat work;
        bool signed_in = false;
        if (img->mat.depth() == CV_16S) {
            img->mat.convertTo(work, CV_16U, 1.0, 32768.0);
            signed_in = true;
        }
        const cv::Mat& src = signed_in ? work : img->mat;
        const int h = src.rows, w = src.cols;
        cv::Mat dst(h, w, src.type());
        auto finish = [&](const cv::Mat& d) -> int {
            if (signed_in) {
                cv::Mat back;
                d.convertTo(back, CV_16S, 1.0, -32768.0);
                *out = new VISIONDISCOVER_AI_Image_{ back };
            } else {
                *out = new VISIONDISCOVER_AI_Image_{ d };
            }
            return VISIONDISCOVER_AI_OK;
        };

        const bool square = dd::str_eq(mask_type, "square");
        const int cr = height / 2, cc = width / 2;

        /* 性能: byte/uint2 方形小核: 镜像填充后走 OpenCV 向量化 medianBlur, 再裁回原尺寸。
         * 窗口完全落在填充区内, 边界由 BORDER_REFLECT_101 镜像提供, 与逐窗口取中值逐位一致。 */
        /* OpenCV medianBlur 支持: 8U 任意奇数方形核; 16U/32F 仅 3/5 方形核 */
        const bool cv_median_ok = square && height == width && height > 1 &&
            (src.depth() == CV_8U ||
             ((src.depth() == CV_16U || src.depth() == CV_32F) && height <= 5));
        if (cv_median_ok) {
            cv::Mat padded, med;
            cv::copyMakeBorder(src, padded, cr, cr, cc, cc, cv::BORDER_REFLECT_101);
            cv::medianBlur(padded, med, height);
            dst = med(cv::Rect(cc, cr, w, h)).clone();
            return finish(dst);
        }

        std::vector<cv::Point> offs;
        build_mask(height, width, !square, offs);
        const int n = static_cast<int>(offs.size());
        /* 按列分组: colRows[j] = 掩码在第 j 列 (dx = j - cc) 包含的窗口行序号 (dy + cr) */
        std::vector<std::vector<int>> colRows(width);
        for (const auto& o : offs) colRows[o.x + cc].push_back(o.y + cr);

        if (src.depth() == CV_8U) {
            /* byte: 行区间对称掩码 (square/circle 每行均为 [-hx,+hx] 连续区间) 滑动直方图。
             * 中心 c-1 -> c 时, 每行仅移出列 (c-1-hx) 并移入列 (c+hx), 均摊 O(height)/像素,
             * 逐行并行, 增量中值维护, 与逐窗口取中值逐位一致。 */
            static const int BINS = 256;
            const int medPos = n / 2;
            std::vector<int> rowHx(height, -1);
            for (const auto& o : offs) {
                const int i = o.y + cr;
                const int adx = std::abs(o.x);
                if (adx > rowHx[i]) rowHx[i] = adx;
            }
            /* cmap[x + cc] = mirror(x), x 范围 [-cc, w-1+cc] */
            std::vector<int> cmap(w + 2 * cc);
            for (int k = 0; k < w + 2 * cc; ++k) cmap[k] = mirror_idx(k - cc, w);
            /* 有效行列表 (升序) 与最大半宽: 内区列无需镜像查表, 直接指针寻址 */
            std::vector<int> actI, actHx;
            int maxHx = 0;
            for (int i = 0; i < height; ++i) {
                if (rowHx[i] >= 0) {
                    actI.push_back(i);
                    actHx.push_back(rowHx[i]);
                    if (rowHx[i] > maxHx) maxHx = rowHx[i];
                }
            }
            const int nact = static_cast<int>(actI.size());
            const int cStart = maxHx + 1;
            const int cEnd = w - 1 - maxHx;
            cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& rng) {
                std::vector<int> hist(BINS, 0);
                std::vector<const uchar*> rp(nact);
                for (int r = rng.start; r < rng.end; ++r) {
                    uchar* dpr = dst.ptr<uchar>(r);
                    std::fill(hist.begin(), hist.end(), 0);
                    for (int k = 0; k < nact; ++k)
                        rp[k] = src.ptr<uchar>(mirror_idx(r + actI[k] - cr, h));
                    /* 建立窗口直方图 (c = 0): 每行镜像列 [-hx, +hx] */
                    for (int k = 0; k < nact; ++k) {
                        const int hx = actHx[k];
                        const uchar* row = rp[k];
                        for (int dx = -hx; dx <= hx; ++dx) ++hist[row[cmap[dx + cc]]];
                    }
                    int acc = 0, med = 0;
                    for (int b = 0; b < BINS; ++b) { acc += hist[b]; if (acc > medPos) { med = b; break; } }
                    int less = acc - hist[med];
                    dpr[0] = static_cast<uchar>(med);
                    int c = 1;
                    /* 边界列 (镜像查表) */
                    for (; c < cStart && c < w; ++c) {
                        for (int k = 0; k < nact; ++k) {
                            const int hx = actHx[k];
                            const uchar* row = rp[k];
                            const int vout = row[cmap[(c - 1 - hx) + cc]];
                            --hist[vout];
                            if (vout < med) --less;
                            const int vin = row[cmap[(c + hx) + cc]];
                            ++hist[vin];
                            if (vin < med) ++less;
                        }
                        while (less + hist[med] <= medPos) { less += hist[med]; ++med; }
                        while (less > medPos) { --med; less -= hist[med]; }
                        dpr[c] = static_cast<uchar>(med);
                    }
                    /* 内区列: 直接指针寻址 */
                    for (; c <= cEnd && c < w; ++c) {
                        for (int k = 0; k < nact; ++k) {
                            const int hx = actHx[k];
                            const uchar* row = rp[k];
                            const int vout = row[c - 1 - hx];
                            --hist[vout];
                            if (vout < med) --less;
                            const int vin = row[c + hx];
                            ++hist[vin];
                            if (vin < med) ++less;
                        }
                        while (less + hist[med] <= medPos) { less += hist[med]; ++med; }
                        while (less > medPos) { --med; less -= hist[med]; }
                        dpr[c] = static_cast<uchar>(med);
                    }
                    /* 右侧边界列 */
                    for (; c < w; ++c) {
                        for (int k = 0; k < nact; ++k) {
                            const int hx = actHx[k];
                            const uchar* row = rp[k];
                            const int vout = row[cmap[(c - 1 - hx) + cc]];
                            --hist[vout];
                            if (vout < med) --less;
                            const int vin = row[cmap[(c + hx) + cc]];
                            ++hist[vin];
                            if (vin < med) ++less;
                        }
                        while (less + hist[med] <= medPos) { less += hist[med]; ++med; }
                        while (less > medPos) { --med; less -= hist[med]; }
                        dpr[c] = static_cast<uchar>(med);
                    }
                }
            });
            return finish(dst);
        }

        /* uint2 / real: 预计算镜像索引 + 类型化 nth_element, 逐行并行 */
        if (src.depth() == CV_16U) median_generic<ushort>(src, dst, height, width, colRows, n);
        else                       median_generic<float>(src, dst, height, width, colRows, n);
        return finish(dst);
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
