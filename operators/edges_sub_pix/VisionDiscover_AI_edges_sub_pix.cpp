/*
 * VisionDiscover_AI_img_ext_cnt.cpp — 亚像素边缘提取 (对齐 Halcon edges_sub_pix, filter='canny')
 * 流程: 高斯平滑(sigma) -> Sobel 梯度 -> 非极大值抑制 -> 滞后阈值
 *       (low=threshold, high=2.5*threshold) -> 梯度方向抛物线亚像素精化 -> 连通链排序。
 * 与 Halcon 内部滞后阈值比例可能存在差异, 以 threshold 参数语义为准。
 */
#include "VisionDiscover_AI_core.h"
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <vector>
#include <algorithm>

VISIONDISCOVER_AI_API int VisionDiscover_AI_img_ext_cnt(VISIONDISCOVER_AI_IMG img, const char* filter, double sigma, double threshold, VISIONDISCOVER_AI_CNT* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
    VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "图像为空");
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(filter);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    VISIONDISCOVER_AI_REQUIRE(dd::str_eq(filter, "canny"), VISIONDISCOVER_AI_ERR_INVALID_PARAM,
               "VisionDiscover_AI_img_ext_cnt filter 当前仅支持 'canny'");
    VISIONDISCOVER_AI_REQUIRE(sigma > 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "sigma 必须 > 0");
    try {
        const char* err = dd::check_gray(img->mat);
        VISIONDISCOVER_AI_REQUIRE(err == nullptr, VISIONDISCOVER_AI_ERR_CHANNELS_UNSUPPORTED, err);
        const cv::Mat& src = img->mat;
        const int h = src.rows, w = src.cols;

        /* 性能: 中间缓冲 thread_local 复用 — 必须在持久对象上调用 create()
         * (同尺寸免重新分配), 消除每次调用 5 张全尺寸图的分配抖动, 改善 p99;
         * 线程局部存储保证并发安全 (同一句柄不跨线程时各线程各自持有) */
        static thread_local cv::Mat t_f32, t_smooth, t_gx, t_gy, t_mag;
        cv::Mat& f32 = t_f32;
        cv::Mat& smooth = t_smooth;
        cv::Mat& gx = t_gx;
        cv::Mat& gy = t_gy;
        cv::Mat& mag = t_mag;
        f32.create(h, w, CV_32F);
        src.convertTo(f32, CV_32F);
        int ksize = std::max(3, static_cast<int>(std::ceil(sigma * 3)) | 1);
        smooth.create(h, w, CV_32F);
        cv::GaussianBlur(f32, smooth, cv::Size(ksize, ksize), sigma, sigma, cv::BORDER_REFLECT);

        gx.create(h, w, CV_32F);
        gy.create(h, w, CV_32F);
        cv::Sobel(smooth, gx, CV_32F, 1, 0, 3, 1, 0, cv::BORDER_REFLECT);
        cv::Sobel(smooth, gy, CV_32F, 0, 1, 3, 1, 0, cv::BORDER_REFLECT);
        mag.create(h, w, CV_32F);
        cv::magnitude(gx, gy, mag);
        const double low = threshold, high = 2.5 * threshold;

        /* 性能: 单次扫描收集梯度幅值达低阈值的候选点 (光顺区域提前剪枝),
         * 后续 NMS/种子/连通域收集均只遍历候选点, 按行主序保持与全图扫描一致。
         * 候选存储用线性索引 r*w+c (4 字节/点, 行主序), 替代 8 字节 cv::Point;
         * 行主序保证单调解码 r 无需除法 (while 推进均摊 O(1))。 */
        std::vector<int> cands;
        cands.reserve(1024);
        for (int r = 1; r < h - 1; ++r) {
            const float* mp = mag.ptr<float>(r);
            const int base = r * w;
            for (int c = 1; c < w - 1; ++c)
                if (mp[c] >= low) cands.push_back(base + c);
        }
        if (cands.empty()) { *out = new VISIONDISCOVER_AI_Cnt_(); return VISIONDISCOVER_AI_OK; } /* 无候选 → 空轮廓元组 (与旧全图路径输出一致) */

        /* 性能: 候选包围盒 — nms/keep/极性/visited/labels 等中间掩码只会在候选点
         * 位置被写 255 (候选点全部位于 bbox 内), bbox 局部访问与全图零垫画布逐位等价
         * (bbox 外访问等价读 0)。NMS/BFS 的幅值比较仍读全图 mag。 */
        int by0 = h, by1 = -1, bx0 = w, bx1 = -1;
        {
            int r = 0, rEnd = w;
            for (size_t i = 0; i < cands.size(); ++i) {
                const int li = cands[i];
                while (li >= rEnd) { ++r; rEnd += w; }
                const int c = li - r * w;
                if (r < by0) by0 = r;
                if (r > by1) by1 = r;
                if (c < bx0) bx0 = c;
                if (c > bx1) bx1 = c;
            }
        }
        const int bh = by1 - by0 + 1, bw = bx1 - bx0 + 1;

        /* 非极大值抑制 (仅候选点) + 强种子收集 */
        cv::Mat nms = cv::Mat::zeros(bh, bw, CV_8UC1);
        const double TAN67_5 = 2.414213562373095; /* tan(67.5°): 扇区边界, 免 atan2 */
        std::vector<cv::Point> seeds;
        {
            int r = 0, rEnd = w;
            for (size_t i = 0; i < cands.size(); ++i) {
                const int li = cands[i];
                while (li >= rEnd) { ++r; rEnd += w; }
                const int c = li - r * w;
                const float gyv = gy.ptr<float>(r)[c], gxv = gx.ptr<float>(r)[c];
            const float mpv = mag.ptr<float>(r)[c];
            /* 梯度方向量化 4 扇区: |gy|/|gx| 比值比较 (等价 atan2 八象限划分) */
            const double ax = std::fabs(static_cast<double>(gxv));
            const double ay = std::fabs(static_cast<double>(gyv));
            int dRow, dCol;
            if (ay > TAN67_5 * ax)      { dRow = 1; dCol = 0; }  /* 梯度接近 row 轴 */
            else if (ax > TAN67_5 * ay) { dRow = 0; dCol = 1; }  /* 梯度接近 col 轴 */
            else                        { dRow = 1; dCol = 1; }  /* 对角 */
            /* 方向符号跟随梯度分量 */
            dRow *= (gyv >= 0) ? 1 : -1;
            dCol *= (gxv >= 0) ? 1 : -1;
            const int nr1 = r + dRow, nc1 = c + dCol;
            const int nr2 = r - dRow, nc2 = c - dCol;
            double m1 = 0, m2 = 0;
            if (nr1 >= 0 && nr1 < h && nc1 >= 0 && nc1 < w) m1 = mag.ptr<float>(nr1)[nc1];
            if (nr2 >= 0 && nr2 < h && nc2 >= 0 && nc2 < w) m2 = mag.ptr<float>(nr2)[nc2];
                if (mpv >= m1 && mpv > m2) {
                    nms.ptr<uchar>(r - by0)[c - bx0] = 255;
                    if (mpv >= high) seeds.push_back(cv::Point(c, r));
                }
            }
        }

        /* 滞后阈值: 强边缘广度优先连通弱边缘 (vector 模拟 FIFO, 遍历次序不变) */
        cv::Mat keep = cv::Mat::zeros(bh, bw, CV_8UC1);
        std::vector<cv::Point> bfs;
        bfs.reserve(seeds.size() + 64);
        for (const cv::Point& p : seeds) {
            keep.ptr<uchar>(p.y - by0)[p.x - bx0] = 255;
            bfs.push_back(p);
        }
        for (size_t qi = 0; qi < bfs.size(); ++qi) {
            const cv::Point p = bfs[qi];
            for (int dr = -1; dr <= 1; ++dr)
                for (int dc = -1; dc <= 1; ++dc) {
                    const int nr = p.y + dr, nc = p.x + dc;
                    if (nr < by0 || nr > by1 || nc < bx0 || nc > bx1) continue; /* bbox 外掩码恒 0 */
                    if (keep.ptr<uchar>(nr - by0)[nc - bx0]) continue;
                    if (nms.ptr<uchar>(nr - by0)[nc - bx0] && mag.ptr<float>(nr)[nc] >= low) {
                        keep.ptr<uchar>(nr - by0)[nc - bx0] = 255;
                        bfs.push_back({ nc, nr });
                    }
                }
        }

        /* 亚像素精化: 沿梯度方向抛物线插值 (按需计算, 免除全图 sub/refined 缓存)。
         * 数值与旧"全图缓存"路径逐位一致: 结果先按 float 存储精度舍入。 */
        auto refine_pt = [&](int r, int c, double& orow, double& ocol) {
            const double m0 = mag.ptr<float>(r)[c];
            const double gyv = gy.ptr<float>(r)[c];
            const double gxv = gx.ptr<float>(r)[c];
            const double len = std::sqrt(gxv * gxv + gyv * gyv);
            if (len < 1e-9) { orow = static_cast<double>(r); ocol = static_cast<double>(c); return; }
            const double dr_ = gyv / len, dc_ = gxv / len;
            auto bilinear = [&](double r_, double c_) -> double {
                r_ = std::max(0.0, std::min(static_cast<double>(h - 1), r_));
                c_ = std::max(0.0, std::min(static_cast<double>(w - 1), c_));
                const int r0 = static_cast<int>(r_), c0 = static_cast<int>(c_);
                const int r1 = std::min(r0 + 1, h - 1), c1 = std::min(c0 + 1, w - 1);
                const double fr = r_ - r0, fc = c_ - c0;
                return mag.ptr<float>(r0)[c0] * (1 - fr) * (1 - fc) + mag.ptr<float>(r0)[c1] * (1 - fr) * fc +
                       mag.ptr<float>(r1)[c0] * fr * (1 - fc) + mag.ptr<float>(r1)[c1] * fr * fc;
            };
            const double mp_ = bilinear(r + dr_, c + dc_);
            const double mm_ = bilinear(r - dr_, c - dc_);
            const double denom = (mm_ - 2 * m0 + mp_);
            double delta = 0;
            if (std::fabs(denom) > 1e-12)
                delta = std::max(-0.5, std::min(0.5, 0.5 * (mm_ - mp_) / denom));
            /* 旧实现以 CV_32FC2 存储 (col, row), 保持 float 存储精度 */
            ocol = static_cast<double>(static_cast<float>(c + dc_ * delta));
            orow = static_cast<double>(static_cast<float>(r + dr_ * delta));
        };

        /* 极性分组: 边缘像素按 梯度方向 与 相对质心径向 的点积分成两组,
         * 分离细结构两侧边缘 (如圆环内/外边缘), 对齐 Halcon 两侧独立成链的行为
         * (性能: 候选点行主序遍历, 求和次序与全图扫描一致) */
        double cr_sum = 0, cc_sum = 0, w_sum = 0;
        {
            int r = 0, rEnd = w;
            for (size_t i = 0; i < cands.size(); ++i) {
                const int li = cands[i];
                while (li >= rEnd) { ++r; rEnd += w; }
                const int c = li - r * w;
                if (!keep.ptr<uchar>(r - by0)[c - bx0]) continue;
                cr_sum += r; cc_sum += c; ++w_sum;
            }
        }
        const double cenR = w_sum > 0 ? cr_sum / w_sum : 0.0;
        const double cenC = w_sum > 0 ? cc_sum / w_sum : 0.0;
        /* 注意: polA/polB/labels 必须保持全图 — connectedComponents 的标号顺序依赖
         * 画布尺寸 (tile 级并行标号), bbox 化会改变轮廓元组输出顺序, 违反逐位兼容。
         * 仅 nms/keep/visited (纯成员判定, 与标号顺序无关) 保持 bbox 局部。 */
        cv::Mat polA = cv::Mat::zeros(h, w, CV_8UC1);
        cv::Mat polB = cv::Mat::zeros(h, w, CV_8UC1);
        {
            int r = 0, rEnd = w;
            for (size_t i = 0; i < cands.size(); ++i) {
                const int li = cands[i];
                while (li >= rEnd) { ++r; rEnd += w; }
                const int c = li - r * w;
                if (!keep.ptr<uchar>(r - by0)[c - bx0]) continue;
                const double dot = gx.ptr<float>(r)[c] * (c - cenC) +
                                   gy.ptr<float>(r)[c] * (r - cenR);
                if (dot >= 0) polA.ptr<uchar>(r)[c] = 255;
                else polB.ptr<uchar>(r)[c] = 255;
            }
        }

        /* 链化: 每个极性组内按连通域游走, 方向连续优先 */
        VISIONDISCOVER_AI_Cnt_ res;
        cv::Mat* polarities[2] = { &polA, &polB };
        cv::Mat visited = cv::Mat::zeros(bh, bw, CV_8UC1); /* 复用: 各连通域像素集互不相交 */
        for (int pi = 0; pi < 2; ++pi) {
            cv::Mat labels;
            const int ncomp = cv::connectedComponents(*polarities[pi], labels, 8, CV_32S);
            std::vector<std::vector<cv::Point> > comps(ncomp);
            {
                int r = 0, rEnd = w;
                for (size_t i = 0; i < cands.size(); ++i) {
                    const int li = cands[i];
                    while (li >= rEnd) { ++r; rEnd += w; }
                    const int c = li - r * w;
                    const int lab = labels.ptr<int>(r)[c];
                    if (lab > 0) comps[lab].push_back(cv::Point(c, r));
                }
            }
            for (int lb = 1; lb < ncomp; ++lb) {
                std::vector<cv::Point>& pts = comps[lb];
                if (pts.empty()) continue;
                /* 邻居计数找端点 (开链), 闭链取任意起点 */
                cv::Point start = pts[0];
                for (const cv::Point& p : pts) {
                    int cnt = 0;
                    for (int dr = -1; dr <= 1; ++dr)
                        for (int dc = -1; dc <= 1; ++dc) {
                            if (dr == 0 && dc == 0) continue;
                            const int nr = p.y + dr, nc = p.x + dc;
                            if (nr < 0 || nr >= h || nc < 0 || nc >= w) continue;
                            if (labels.ptr<int>(nr)[nc] == lb) ++cnt;
                        }
                    if (cnt == 1) { start = p; break; }
                }
                VISIONDISCOVER_AI_Contour_ contour;
                cv::Point cur = start, prev(-1, -1);
                visited.ptr<uchar>(cur.y - by0)[cur.x - bx0] = 255;
                contour.rows.push_back(static_cast<double>(start.y));
                contour.cols.push_back(static_cast<double>(start.x));
                while (true) {
                    double pr = prev.x >= 0 ? cur.y - prev.y : 1.0;
                    double pc = prev.x >= 0 ? cur.x - prev.x : 0.0;
                    cv::Point next(-1, -1);
                    double best = -2.0;
                    for (int dr = -1; dr <= 1; ++dr)
                        for (int dc = -1; dc <= 1; ++dc) {
                            if (dr == 0 && dc == 0) continue;
                            const int nr = cur.y + dr, nc = cur.x + dc;
                            if (nr < 0 || nr >= h || nc < 0 || nc >= w) continue;
                            if (labels.ptr<int>(nr)[nc] != lb) continue;
                            if (nr < by0 || nr > by1 || nc < bx0 || nc > bx1) continue; /* bbox 外 visited 恒 0 */
                            if (visited.ptr<uchar>(nr - by0)[nc - bx0]) continue;
                            const double al = dr * pr + dc * pc;
                            if (al > best) { best = al; next = cv::Point(nc, nr); }
                        }
                    if (next.x < 0) break;
                    visited.ptr<uchar>(next.y - by0)[next.x - bx0] = 255;
                    contour.rows.push_back(static_cast<double>(next.y));
                    contour.cols.push_back(static_cast<double>(next.x));
                    prev = cur;
                    cur = next;
                }
                if (contour.rows.size() < 2) continue;
                /* 亚像素坐标替换 (按需精化, 数值与全图缓存路径一致) */
                for (size_t i = 0; i < contour.rows.size(); ++i) {
                    const int r = static_cast<int>(contour.rows[i]);
                    const int c = static_cast<int>(contour.cols[i]);
                    double sr = 0, sc = 0;
                    refine_pt(r, c, sr, sc);
                    contour.rows[i] = sr;
                    contour.cols[i] = sc;
                }
                res.contours.push_back(std::move(contour));
            }
        }
        *out = new VISIONDISCOVER_AI_Cnt_(std::move(res));
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

/* ============================ XLD 访问 ============================ */
VISIONDISCOVER_AI_API int VisionDiscover_AI_cnt_get_num(VISIONDISCOVER_AI_CNT xld, int* count) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(xld);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(count);
    *count = static_cast<int>(xld->contours.size());
    return VISIONDISCOVER_AI_OK;
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_cnt_get_pts(VISIONDISCOVER_AI_CNT xld, int index, double* rows, double* cols, int capacity, int* out_count) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(xld);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out_count);
    VISIONDISCOVER_AI_REQUIRE(index >= 0 && index < static_cast<int>(xld->contours.size()),
               VISIONDISCOVER_AI_ERR_INVALID_PARAM, "VisionDiscover_AI_cnt_get_pts 索引越界");
    const auto& c = xld->contours[index];
    const int n = static_cast<int>(c.rows.size());
    *out_count = n;
    if (capacity == 0 && rows == nullptr) return VISIONDISCOVER_AI_OK;
    VISIONDISCOVER_AI_REQUIRE(capacity >= n, VISIONDISCOVER_AI_ERR_CAPACITY_TOO_SMALL, "输出缓冲区容量不足");
    if (n > 0) {
        VISIONDISCOVER_AI_REQUIRE(rows != nullptr && cols != nullptr,
                   VISIONDISCOVER_AI_ERR_NULL_POINTER, "输出指针 rows/cols 存在 NULL");
    }
    for (int i = 0; i < n; ++i) {
        rows[i] = c.rows[i];
        cols[i] = c.cols[i];
    }
    return VISIONDISCOVER_AI_OK;
}
