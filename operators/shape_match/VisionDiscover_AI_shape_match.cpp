/*
 * VisionDiscover_AI_shape_match.cpp — 边缘模板匹配算子 (封装 VisionDiscovery_2d / EdgeMatchCpp)
 *
 * 对标 Halcon:
 *   VisionDiscover_AI_crt_shape_model  <-> create_shape_model
 *   VisionDiscover_AI_find_shape_model <-> find_shape_model
 *   VisionDiscover_AI_free_shape_model <-> clear_shape_model
 *
 * 算法内核 (EdgeMatchCpp, Apache-2.0, 未修改):
 *   灰度边缘点方向余弦打分 + 金字塔由粗到精 + 角度分层收敛 + 亚像素爬山;
 *   旋转解析计算, 不做图像重采样; 内部多线程并行度上限 8, 面向低配工控机。
 *
 * 规范对齐:
 *   - C ABI extern "C"; 句柄模型; capacity=0 查询范式; 输出指针逐个校验;
 *   - 输出缓冲区全部调用方分配, 库不向外返回堆指针;
 *   - C++ 异常统一 VISIONDISCOVER_AI_CATCH_ALL 捕获, 不抛到 C 层;
 *   - 模板句柄内部用 shared_ptr 持有只读模板, 匹配期间释放句柄不会悬空;
 *   - 不参与 check_compat_full golden 哈希校验 (独立 test_shape_match.cpp);
 *   - 未链接 EdgeMatchCpp 时以桩实现编译, SDK 其余算子不受影响。
 */
#include "VisionDiscover_AI_core.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifdef VISIONDISCOVER_AI_HAVE_EDGE_MATCH
#include "edge_matcher.h"
#include "edge_template.h"
#endif

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kRadToDeg = 180.0 / kPi;
constexpr double kDegToRad = kPi / 180.0;

/* 模板数据: 匹配期间只读, shared_ptr 保证 free 与 find 并发时数据不悬空 */
struct ShapeModelData {
#ifdef VISIONDISCOVER_AI_HAVE_EDGE_MATCH
    std::shared_ptr<edge::EdgeTemplate> tpl;
#endif
    double angleStart = -kPi;      /* 建模角范围 (弧度) */
    double angleExtent = 2.0 * kPi;
    double angleStepDeg = 6.0;     /* 粗层角度步长 (度) */
    int levels = 0;
    float edgeThreshold = 40.0f;
};

/* 模板构建时的优化档位 -> 每层保留边缘点上限 (对齐 Halcon Optimization)
   注意：本函数只做字符串解析、不依赖 EdgeMatch 内核，必须放在 #ifdef 之外。
   否则 EdgeMatch 被禁用（按桩实现编译）时，调用点会报 C3861「找不到标识符」。 */
bool map_optimization(const char* s, int& maxPoints) {
    maxPoints = 800;
    if (s == nullptr || s[0] == '\0' || std::strcmp(s, "auto") == 0) return true;
    if (std::strcmp(s, "none") == 0) { maxPoints = 1600; return true; }
    if (std::strcmp(s, "point_reduction_low") == 0) { maxPoints = 800; return true; }
    if (std::strcmp(s, "point_reduction_medium") == 0) { maxPoints = 500; return true; }
    if (std::strcmp(s, "point_reduction_high") == 0) { maxPoints = 300; return true; }
    return false;
}

#ifdef VISIONDISCOVER_AI_HAVE_EDGE_MATCH

/* 搜索图转 8 位单通道 (EdgeMatch 内核要求 8U 灰度) */
bool to_gray8(const cv::Mat& src, cv::Mat& out, std::string& err) {
    if (src.type() == CV_8UC1) { out = src; }
    else if (src.type() == CV_8UC3) { cv::cvtColor(src, out, cv::COLOR_BGR2GRAY); }
    else {
        err = "模板匹配仅支持 byte 8UC1 灰度 / 8UC3 彩色(BGR) 图像";
        return false;
    }
    if (!out.isContinuous()) out = out.clone();
    return true;
}

/* 把已找到目标的区域用邻域模糊内容覆盖, 供 NumMatches>1 时继续搜索 */
void mask_found(cv::Mat& work, const edge::MatchResult& r, double maxOverlap) {
    float c[4][2];
    r.corners(c);
    const float shrink = float(1.0 - std::clamp(maxOverlap, 0.0, 0.95));
    for (int i = 0; i < 4; ++i) {
        c[i][0] = r.X + (c[i][0] - r.X) * shrink;
        c[i][1] = r.Y + (c[i][1] - r.Y) * shrink;
    }
    float x0 = c[0][0], x1 = c[0][0], y0 = c[0][1], y1 = c[0][1];
    for (int i = 1; i < 4; ++i) {
        x0 = std::min(x0, c[i][0]); x1 = std::max(x1, c[i][0]);
        y0 = std::min(y0, c[i][1]); y1 = std::max(y1, c[i][1]);
    }
    const int pad = 3;
    const cv::Rect bb = cv::Rect(int(std::floor(x0)) - pad, int(std::floor(y0)) - pad,
                                 int(std::ceil(x1 - x0)) + 2 * pad + 1,
                                 int(std::ceil(y1 - y0)) + 2 * pad + 1)
                        & cv::Rect(0, 0, work.cols, work.rows);
    if (bb.width <= 0 || bb.height <= 0) return;

    cv::Mat mask = cv::Mat::zeros(work.size(), CV_8UC1);
    std::vector<cv::Point> pts;
    pts.reserve(4);
    for (int i = 0; i < 4; ++i) {
        pts.emplace_back(int(std::lround(c[i][0])), int(std::lround(c[i][1])));
    }
    cv::fillConvexPoly(mask, pts, cv::Scalar(255));
    cv::Mat blurred;
    cv::GaussianBlur(work(bb), blurred, cv::Size(0, 0), 2.0);
    blurred.copyTo(work(bb), mask(bb));
}

#endif /* VISIONDISCOVER_AI_HAVE_EDGE_MATCH */

} /* namespace */

struct VISIONDISCOVER_AI_ShapeModel_ {
    std::shared_ptr<const ShapeModelData> d;
};

/* ============================ 对外导出接口 ============================ */

VISIONDISCOVER_AI_API int VisionDiscover_AI_crt_shape_model(VISIONDISCOVER_AI_IMG tmpl, VISIONDISCOVER_AI_REG roi, int num_levels,
                                  double angle_start, double angle_extent, double angle_step,
                                  const char* optimization, const char* metric, int min_contrast,
                                  VISIONDISCOVER_AI_SHAPEMODEL* out_model) {
    try {
        VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out_model);
        *out_model = nullptr;
        VISIONDISCOVER_AI_REQUIRE_NOT_NULL(tmpl);
        VISIONDISCOVER_AI_REQUIRE(!tmpl->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "模板图像为空");
        VISIONDISCOVER_AI_REQUIRE(tmpl->mat.type() == CV_8UC1 || tmpl->mat.type() == CV_8UC3,
                     VISIONDISCOVER_AI_ERR_TYPE_UNSUPPORTED, "模板匹配仅支持 byte 8UC1/8UC3 图像");
        VISIONDISCOVER_AI_REQUIRE(num_levels >= 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "num_levels 不能为负");
        VISIONDISCOVER_AI_REQUIRE(angle_extent >= 0.0, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "angle_extent 不能为负");
        VISIONDISCOVER_AI_REQUIRE(angle_step >= 0.0, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "angle_step 不能为负");
        if (metric != nullptr && metric[0] != '\0' && std::strcmp(metric, "use_polarity") != 0) {
            return dd::set_error(VISIONDISCOVER_AI_ERR_INVALID_PARAM,
                                 "EdgeMatch 内核为极性敏感, metric 仅支持 use_polarity");
        }
        int maxPoints = 800;
        VISIONDISCOVER_AI_REQUIRE(map_optimization(optimization, maxPoints), VISIONDISCOVER_AI_ERR_INVALID_PARAM,
                     "optimization 取值非法 (none/auto/point_reduction_low/medium/high)");

#ifdef VISIONDISCOVER_AI_HAVE_EDGE_MATCH
        std::string err;
        cv::Mat gray;
        VISIONDISCOVER_AI_REQUIRE(to_gray8(tmpl->mat, gray, err), VISIONDISCOVER_AI_ERR_TYPE_UNSUPPORTED, err);

        int r1 = 0, c1 = 0, r2 = gray.rows - 1, c2 = gray.cols - 1;
        if (roi != nullptr) {
            int a1 = 0, b1 = 0, a2 = 0, b2 = 0;
            bool any = false;
            for (const VISIONDISCOVER_AI_RegionItem& it : roi->items) {
                if (it.mask.empty()) continue;
                int x1 = 0, y1 = 0, x2 = 0, y2 = 0;
                if (!dd::region_item_bbox(it, x1, y1, x2, y2)) continue;
                if (!any) { a1 = x1; b1 = y1; a2 = x2; b2 = y2; any = true; }
                else {
                    a1 = std::min(a1, x1); b1 = std::min(b1, y1);
                    a2 = std::max(a2, x2); b2 = std::max(b2, y2);
                }
            }
            VISIONDISCOVER_AI_REQUIRE(any, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "模板 ROI 为空");
            r1 = std::max(0, a1); c1 = std::max(0, b1);
            r2 = std::min(gray.rows - 1, a2); c2 = std::min(gray.cols - 1, b2);
            VISIONDISCOVER_AI_REQUIRE(r2 >= r1 && c2 >= c1, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "模板 ROI 超出图像范围");
        }
        cv::Mat crop = gray(cv::Rect(c1, r1, c2 - c1 + 1, r2 - r1 + 1));
        if (!crop.isContinuous()) crop = crop.clone();
        if (crop.cols < 8 || crop.rows < 8) {
            return dd::set_error(VISIONDISCOVER_AI_ERR_INVALID_PARAM, "模板 ROI 过小 (至少 8x8)");
        }

        edge::EdgeTemplate::Options bo;
        bo.EdgeThreshold = (min_contrast > 0) ? float(min_contrast) : 40.0f;
        bo.MaxPoints = maxPoints;
        bo.Levels = num_levels;
        edge::EdgeTemplate t = edge::EdgeTemplate::build(crop.data, crop.cols, crop.rows, bo);
        if (t.Levels.empty() || t.Levels[0].Count <= 0) {
            return dd::set_error(VISIONDISCOVER_AI_ERR_SHAPE_MODEL_CREATE,
                                 "模板无有效边缘点, 请降低 min_contrast 或更换模板区域");
        }
        t.TplCenterX = 0.5f * float(c1 + c2);
        t.TplCenterY = 0.5f * float(r1 + r2);

        auto d = std::make_shared<ShapeModelData>();
        d->tpl = std::make_shared<edge::EdgeTemplate>(std::move(t));
        d->angleStart = std::isfinite(angle_start) ? angle_start : -kPi;
        d->angleExtent = std::isfinite(angle_extent) && angle_extent > 0.0 ? angle_extent : 2.0 * kPi;
        d->angleStepDeg = (angle_step > 0.0) ? std::clamp(angle_step * kRadToDeg, 0.1, 30.0) : 6.0;
        d->levels = num_levels;
        d->edgeThreshold = bo.EdgeThreshold;
        *out_model = new VISIONDISCOVER_AI_ShapeModel_{d};
        return VISIONDISCOVER_AI_OK;
#else
        (void)tmpl; (void)roi; (void)min_contrast;
        return dd::set_error(VISIONDISCOVER_AI_ERR_SHAPE_MATCH_UNAVAILABLE,
                             "构建未启用 EdgeMatchCpp (third_party/visiondiscovery2d 缺失)");
#endif
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_find_shape_model(VISIONDISCOVER_AI_IMG img, VISIONDISCOVER_AI_REG roi, VISIONDISCOVER_AI_SHAPEMODEL model,
                                   double angle_start, double angle_extent, double min_score,
                                   int num_matches, double max_overlap, const char* sub_pixel,
                                   int num_levels, double greediness, int capacity,
                                   double* out_rows, double* out_cols, double* out_angles,
                                   double* out_scores, int* out_count) {
    try {
        /* 1) 参数/指针校验 */
        VISIONDISCOVER_AI_REQUIRE_NOT_NULL(img);
        VISIONDISCOVER_AI_REQUIRE(!img->mat.empty(), VISIONDISCOVER_AI_ERR_IMAGE_EMPTY, "搜索图像为空");
        VISIONDISCOVER_AI_REQUIRE(img->mat.type() == CV_8UC1 || img->mat.type() == CV_8UC3,
                     VISIONDISCOVER_AI_ERR_TYPE_UNSUPPORTED, "模板匹配仅支持 byte 8UC1/8UC3 图像");
        VISIONDISCOVER_AI_REQUIRE(model != nullptr && model->d != nullptr,
                     VISIONDISCOVER_AI_ERR_SHAPE_MODEL_INVALID, "模板句柄无效或已释放");
#ifdef VISIONDISCOVER_AI_HAVE_EDGE_MATCH
        VISIONDISCOVER_AI_REQUIRE(model->d->tpl != nullptr,
                     VISIONDISCOVER_AI_ERR_SHAPE_MODEL_INVALID, "模板句柄无效或已释放");
#endif
        VISIONDISCOVER_AI_REQUIRE(min_score >= 0.0 && min_score <= 1.0, VISIONDISCOVER_AI_ERR_INVALID_PARAM,
                     "min_score 取值须在 [0,1]");
        VISIONDISCOVER_AI_REQUIRE(num_matches >= 1, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "num_matches 须 >= 1");
        VISIONDISCOVER_AI_REQUIRE(max_overlap >= 0.0 && max_overlap < 1.0, VISIONDISCOVER_AI_ERR_INVALID_PARAM,
                     "max_overlap 取值须在 [0,1)");
        VISIONDISCOVER_AI_REQUIRE(greediness >= 0.0 && greediness <= 1.0, VISIONDISCOVER_AI_ERR_INVALID_PARAM,
                     "greediness 取值须在 [0,1]");
        VISIONDISCOVER_AI_REQUIRE(num_levels >= 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "num_levels 不能为负");
        VISIONDISCOVER_AI_REQUIRE(capacity >= 0, VISIONDISCOVER_AI_ERR_INVALID_PARAM, "capacity 不能为负");
        VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out_count);
        bool subpixel = true;
        if (sub_pixel != nullptr && sub_pixel[0] != '\0') {
            if (std::strcmp(sub_pixel, "none") == 0) subpixel = false;
            else if (std::strcmp(sub_pixel, "interpolation") == 0) subpixel = true;
            else if (std::strcmp(sub_pixel, "least_squares") == 0) subpixel = true;
            else return dd::set_error(VISIONDISCOVER_AI_ERR_INVALID_PARAM,
                                      "sub_pixel 取值非法 (none/interpolation/least_squares)");
        }
        const bool query = (capacity == 0);
        if (!query) {
            VISIONDISCOVER_AI_REQUIRE(out_rows != nullptr && out_cols != nullptr && out_angles != nullptr &&
                         out_scores != nullptr,
                         VISIONDISCOVER_AI_ERR_NULL_POINTER, "输出指针 out_rows/out_cols/out_angles/out_scores 存在 NULL");
        }

#ifdef VISIONDISCOVER_AI_HAVE_EDGE_MATCH
        /* 2) 复制只读模板数据 (free 并发安全) */
        const std::shared_ptr<const ShapeModelData> md = model->d;
        const double aStart = std::isfinite(angle_start) ? angle_start : md->angleStart;
        const double aExtent = std::isfinite(angle_extent) ? angle_extent : md->angleExtent;

        std::string err;
        cv::Mat gray;
        VISIONDISCOVER_AI_REQUIRE(to_gray8(img->mat, gray, err), VISIONDISCOVER_AI_ERR_TYPE_UNSUPPORTED, err);

        /* 3) 搜索区域: roi 为空=全图; 多连通域逐区域匹配 (等价 Halcon reduce_domain) */
        std::vector<cv::Rect> rects;
        if (roi == nullptr) {
            rects.emplace_back(0, 0, gray.cols, gray.rows);
        } else {
            for (const VISIONDISCOVER_AI_RegionItem& it : roi->items) {
                if (it.mask.empty()) continue;
                int r1 = 0, c1 = 0, r2 = 0, c2 = 0;
                if (!dd::region_item_bbox(it, r1, c1, r2, c2)) continue;
                const cv::Rect safe = cv::Rect(c1, r1, c2 - c1 + 1, r2 - r1 + 1) &
                                      cv::Rect(0, 0, gray.cols, gray.rows);
                if (safe.width > 0 && safe.height > 0) rects.push_back(safe);
            }
            if (rects.empty()) { *out_count = 0; return VISIONDISCOVER_AI_OK; }
        }

        struct Hit { double row, col, angle, score; };
        std::vector<Hit> hits;

        for (const cv::Rect& rect : rects) {
            /* 性能: 单目标且子图连续时直接使用原图缓冲 (match 接受 const 指针, 不修改),
             * 仅多目标迭代 (需就地屏蔽) 或非连续子区才拷贝; 省掉一次整幅 clone。 */
            cv::Mat work = gray(rect);
            const int want_total = std::min(num_matches - int(hits.size()), 64);
            if (want_total > 1 || !work.isContinuous()) work = work.clone();
            edge::EdgeMatcher::Options mo;
            mo.MinScore = float(min_score);
            mo.Greediness = float(greediness);
            mo.AngleStart = aStart * kRadToDeg;
            mo.AngleExtent = aExtent * kRadToDeg;
            mo.CoarseAngleStep = md->angleStepDeg;
            mo.MaxLevels = num_levels;
            mo.Subpixel = subpixel;
            mo.EdgeThreshold = md->edgeThreshold;
            mo.InputDownscale = 1;
            if (const char* ds = std::getenv("VISIONDISCOVER_AI_MATCH_DOWNSCALE")) {
                mo.InputDownscale = std::max(1, std::atoi(ds)); /* 现场调参: 大图降采样加速 */
            }
            if (const char* ml = std::getenv("VISIONDISCOVER_AI_MATCH_MAXLEVELS")) {
                mo.MaxLevels = std::max(0, std::atoi(ml));      /* 现场调参: 限制金字塔层数 */
            }

            edge::EdgeMatcher matcher(md->tpl, mo);
            const int want = std::min(num_matches - int(hits.size()), 64);
            for (int k = 0; k < want; ++k) {
                auto res = matcher.match(work.data, work.cols, work.rows);
                if (!res || !res->Found || res->Score < float(min_score)) break;
                hits.push_back(Hit{double(res->Y) + rect.y, double(res->X) + rect.x,
                                   double(res->AngleDeg) * kDegToRad, double(res->Score)});
                if (k + 1 < want) mask_found(work, *res, max_overlap);
            }
            if (int(hits.size()) >= num_matches) break;
        }

        /* 4) 按分数降序 (对齐 Halcon 结果顺序) */
        std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) {
            if (a.score != b.score) return a.score > b.score;
            if (a.row != b.row) return a.row < b.row;
            return a.col < b.col;
        });
        if (int(hits.size()) > num_matches) hits.resize(size_t(num_matches));

        /* 5) 回填调用方缓冲区 */
        const int n = int(hits.size());
        if (query) { *out_count = n; return VISIONDISCOVER_AI_OK; }
        VISIONDISCOVER_AI_REQUIRE(capacity >= n, VISIONDISCOVER_AI_ERR_CAPACITY_TOO_SMALL,
                     "输出缓冲区容量不足, 先以 capacity=0 查询 out_count");
        for (int i = 0; i < n; ++i) {
            out_rows[i] = hits[i].row;
            out_cols[i] = hits[i].col;
            out_angles[i] = hits[i].angle;
            out_scores[i] = hits[i].score;
        }
        *out_count = n;
        return VISIONDISCOVER_AI_OK;
#else
        (void)roi; (void)angle_start; (void)angle_extent; (void)min_score;
        (void)num_matches; (void)max_overlap; (void)sub_pixel; (void)num_levels;
        (void)greediness; (void)out_rows; (void)out_cols; (void)out_angles; (void)out_scores;
        return dd::set_error(VISIONDISCOVER_AI_ERR_SHAPE_MATCH_UNAVAILABLE,
                             "构建未启用 EdgeMatchCpp (third_party/visiondiscovery2d 缺失)");
#endif
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_free_shape_model(VISIONDISCOVER_AI_SHAPEMODEL model) {
    try {
        if (model != nullptr) delete model;
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
