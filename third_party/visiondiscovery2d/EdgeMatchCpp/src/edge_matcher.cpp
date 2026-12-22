#include "edge_matcher.h"
#include "img_proc.h"
#include "par.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace edge {
namespace {

// 计时工具（C# 用 Stopwatch，这里用 steady_clock）
double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace

// ======================= Rot =======================

void EdgeMatcher::Rot::ensure(int n) {
    if (static_cast<int>(Ix.size()) >= n) return;
    Ix.resize(n); Iy.resize(n); Off.resize(n);
    Ux.resize(n); Uy.resize(n);
    Fx.resize(n); Fy.resize(n);
}

EdgeMatcher::Rot& EdgeMatcher::tls_rot() {
    // 线程本地包络缓冲：粗扫和细化都是并行的，每个线程必须有自己的 Rot；
    // 每帧每层都 new 会持续制造垃圾，thread_local 跨帧复用
    static thread_local Rot inst;
    return inst;
}

EdgeMatcher::EdgeMatcher(std::shared_ptr<const EdgeTemplate> tpl, const Options& opt)
    : tpl_(std::move(tpl)) {
    if (!tpl_) {
        last_error_ = "模板为空";
        return;
    }
    copy_options(opt);
}

void EdgeMatcher::copy_options(const Options& o) {
    opt_.MinScore = o.MinScore;
    opt_.Greediness = o.Greediness;
    opt_.AngleStart = o.AngleStart;
    opt_.AngleExtent = o.AngleExtent;
    opt_.CoarseAngleStep = o.CoarseAngleStep;
    opt_.MinAngleStep = o.MinAngleStep;
    opt_.MaxLevels = o.MaxLevels;
    opt_.TopKPerAngle = o.TopKPerAngle;
    opt_.MaxCandidates = o.MaxCandidates;
    opt_.EdgeThreshold = o.EdgeThreshold;
    opt_.Subpixel = o.Subpixel;
    opt_.InputDownscale = o.InputDownscale;
    opt_.CoarseStride = o.CoarseStride;
    opt_.RefineSamples = o.RefineSamples;
    opt_.CoarseMinRatio = o.CoarseMinRatio;
    opt_.CoarseSmooth = o.CoarseSmooth;
    opt_.CoarseSmoothRadius = o.CoarseSmoothRadius;
    opt_.CoarseKeep = o.CoarseKeep;
    opt_.CoarseGreediness = o.CoarseGreediness;
    opt_.CoarsePointDiv = o.CoarsePointDiv;
    opt_.CoarseChunk = o.CoarseChunk;
    opt_.CoarseSortByOffset = o.CoarseSortByOffset;
    opt_.RefineGreediness = o.RefineGreediness;
    opt_.RefineWindow = o.RefineWindow;
}

// ======================= 提前终止阈值表 =======================

float* EdgeMatcher::get_thresholds(int n, double minScore, double greediness) {
    // 注意阈值是随分数线走的 —— 粗层用的是放宽后的分数线，
    // 若误用最终分数线，真目标会在粗层就被提前掐掉（隔点采样时尤其明显）
    double key2 = std::round(minScore * 1000.0) / 1000.0 * 1000 + std::round(greediness * 1000.0) / 1000.0;
    auto key = std::make_pair(n, key2);
    auto it = thr_cache_.find(key);
    if (it != thr_cache_.end()) return it->second.data();

    // 无上限增长保护：每换一次相似度/贪婪度就会多一个 key
    if (thr_cache_.size() > 256) thr_cache_.clear();

    double ms = minScore;
    double normMinScore = ms / n;
    double normGreediness = (1 - greediness * ms) / (1 - greediness) / n;
    std::vector<float> arr(static_cast<size_t>(n));
    for (int m = 0; m < n; ++m) {
        double k = m + 1;
        arr[m] = static_cast<float>(
            std::min(((ms - 1) + normGreediness * k) * k, normMinScore * k * k));
    }
    auto [ins, ok] = thr_cache_.emplace(key, std::move(arr));
    (void)ok;
    return ins->second.data();
}

void EdgeMatcher::invalidate_thresholds() { thr_cache_.clear(); }

// ======================= 参数防御 =======================

double EdgeMatcher::angle_step_safe() {
    // 0 / 负数 / NaN / Infinity 一律退回默认 6°：
    // for(a=start; a<end; a+=step) 在 step<=0 时永远不退出（现场填 0 = 卡死产线）
    double s = opt_.CoarseAngleStep;
    if (std::isnan(s) || std::isinf(s) || s <= 1e-6) return 6;
    return std::min(s, 180.0);
}

float EdgeMatcher::clamp_score(float v, float def) {
    if (std::isnan(v)) return def;
    if (v < 0.0f) return 0.0f;
    if (v > 1.0f) return 1.0f;
    return v;
}

void EdgeMatcher::clamp_options() {
    auto& o = opt_;

    // 分数类：NaN 会让所有比较恒为 false（等于永不通过），必须回默认值
    o.MinScore = clamp_score(o.MinScore, 0.70f);
    o.CoarseMinRatio = clamp_score(o.CoarseMinRatio, 0.45f);
    o.Greediness = clamp_score(o.Greediness, 0.90f);
    o.CoarseGreediness = clamp_score(o.CoarseGreediness, 0.98f);
    o.RefineGreediness = clamp_score(o.RefineGreediness, 0.98f);

    // 角度
    if (std::isnan(o.AngleStart) || std::isinf(o.AngleStart)) o.AngleStart = -180;
    if (std::isnan(o.AngleExtent) || std::isinf(o.AngleExtent)) o.AngleExtent = 360;
    if (o.MinAngleStep <= 1e-6 || o.MinAngleStep > 180) o.MinAngleStep = 0.5;

    // 计数类：<=0 会抛异常或让候选为空
    o.MaxCandidates = std::clamp(o.MaxCandidates <= 0 ? 6 : o.MaxCandidates, 1, 256);
    o.CoarseKeep = std::clamp(o.CoarseKeep <= 0 ? 16 : o.CoarseKeep, 1, 4096);
    o.TopKPerAngle = std::clamp(o.TopKPerAngle <= 0 ? 6 : o.TopKPerAngle, 1, 256);
    o.CoarseStride = std::clamp(o.CoarseStride <= 0 ? 2 : o.CoarseStride, 1, 32);
    o.CoarsePointDiv = std::clamp(o.CoarsePointDiv <= 0 ? 1 : o.CoarsePointDiv, 1, 64);
    o.RefineSamples = std::clamp(o.RefineSamples <= 0 ? 5 : o.RefineSamples, 1, 16);
    o.RefineWindow = std::clamp(o.RefineWindow < 0 ? 0 : o.RefineWindow, 0, 8);
    o.CoarseSmoothRadius = std::clamp(o.CoarseSmoothRadius < 0 ? 0 : o.CoarseSmoothRadius, 0, 8);
    o.CoarseChunk = std::clamp(o.CoarseChunk <= 0 ? 1 : o.CoarseChunk, 1, 64);
    if (o.MaxLevels < 0) o.MaxLevels = 0;
    o.InputDownscale = std::clamp(o.InputDownscale < 1 ? 1 : o.InputDownscale, 1, 16);

    // 边缘阈值：NaN/Inf 会让 gate 变 NaN → 整图当成没边缘（"什么都没改，突然全图找不到"）
    if (std::isnan(o.EdgeThreshold) || std::isinf(o.EdgeThreshold) || o.EdgeThreshold < 0)
        o.EdgeThreshold = 40.0f;
    else if (o.EdgeThreshold > 1e6f)
        o.EdgeThreshold = 1e6f;
}

std::optional<MatchResult> EdgeMatcher::abort(double totalMs, const std::string& why) {
    TotalMs = totalMs;
    last_error_ = why;
    return std::nullopt;
}

void EdgeMatcher::ensure_grad(GrayPyramid::Level& img, int x0, int y0, int x1, int y1, float gate) {
    auto t0 = std::chrono::steady_clock::now();
    img.ensure_gradient(x0, y0, x1, y1, gate);
    grad_ticks_.fetch_add(
        static_cast<long long>(std::chrono::duration<double, std::nano>(
                                   std::chrono::steady_clock::now() - t0).count()));
}

void EdgeMatcher::ensure_grad_multi(GrayPyramid::Level& img, const std::vector<TileRect>& rects,
                                    float gate) {
    auto t0 = std::chrono::steady_clock::now();
    img.ensure_gradient_multi(rects, gate);
    grad_ticks_.fetch_add(
        static_cast<long long>(std::chrono::duration<double, std::nano>(
                                   std::chrono::steady_clock::now() - t0).count()));
}

// ======================= 模板旋转包络 =======================

void EdgeMatcher::prepare(Rot& r, const EdgeTemplate::TplLevel& lv, double angleDeg, int imgW,
                          int pstride, bool sortByOffset) {
    int total = lv.Count;
    if (pstride < 1) pstride = 1;
    int n = (pstride == 1) ? total : (total + pstride - 1) / pstride;
    r.ensure(total);
    r.N = n;
    if (total == 0) { r.MinX = r.MinY = r.MaxX = r.MaxY = 0; return; }

    double rad = angleDeg * 3.14159265358979323846 / 180.0;
    float cos = static_cast<float>(std::cos(rad));
    float sin = static_cast<float>(std::sin(rad));

    int minX = INT_MAX, minY = INT_MAX, maxX = INT_MIN, maxY = INT_MIN;
    int k = 0;
    for (int i = 0; i < total; i += pstride, ++k) {
        float dx = lv.Dx[i], dy = lv.Dy[i];
        float fx = dx * cos - dy * sin;
        float fy = dx * sin + dy * cos;
        r.Fx[k] = fx;
        r.Fy[k] = fy;

        // C# MathF.Round 默认银行家舍入，用 rint 对齐
        int ix = static_cast<int>(std::rint(fx));
        int iy = static_cast<int>(std::rint(fy));
        r.Ix[k] = ix;
        r.Iy[k] = iy;
        r.Off[k] = iy * imgW + ix;
        if (ix < minX) minX = ix;
        if (ix > maxX) maxX = ix;
        if (iy < minY) minY = iy;
        if (iy > maxY) maxY = iy;

        float tx = lv.Ux[i], ty = lv.Uy[i];
        r.Ux[k] = tx * cos - ty * sin;
        r.Uy[k] = tx * sin + ty * cos;
    }
    r.MinX = minX; r.MaxX = maxX;
    r.MinY = minY; r.MaxY = maxY;
    if (sortByOffset && n > 1) sort_by_offset(r);
}

void EdgeMatcher::sort_by_offset(Rot& r) {
    // 按采样偏移（行优先）重排：连续点落在同一条扫描线上，预取能接上。
    // 点集不变，分数是同一个表达式，只是求和顺序变了（浮点差异 <1e-6）
    int n = r.N;
    std::vector<int> order(n);
    for (int i = 0; i < n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(),
              [&r](int a, int b) { return r.Off[a] < r.Off[b]; });

    std::vector<int> tIx(n), tIy(n), tOff(n);
    std::vector<float> tUx(n), tUy(n), tFx(n), tFy(n);
    for (int i = 0; i < n; ++i) {
        int s = order[i];
        tIx[i] = r.Ix[s]; tIy[i] = r.Iy[s]; tOff[i] = r.Off[s];
        tUx[i] = r.Ux[s]; tUy[i] = r.Uy[s];
        tFx[i] = r.Fx[s]; tFy[i] = r.Fy[s];
    }
    r.Ix.swap(tIx); r.Iy.swap(tIy); r.Off.swap(tOff);
    r.Ux.swap(tUx); r.Uy.swap(tUy);
    r.Fx.swap(tFx); r.Fy.swap(tFy);
}

// ======================= 匹配主流程 =======================

std::optional<MatchResult> EdgeMatcher::match(const std::uint8_t* gray, int w, int h) {
    // 不是为了并发提速，是为了让误用变成排队而不是崩溃
    std::lock_guard<std::mutex> lk(match_lock_);
    return match_core(gray, w, h);
}

std::optional<MatchResult> EdgeMatcher::match_core(const std::uint8_t* gray, int w, int h) {
    auto swTotal = std::chrono::steady_clock::now();
    grad_ticks_.store(0);
    CoarseMs = 0; RefineMs = 0; SubpixelMs = 0; BuildMs = 0;
    DiagLvTop = 0; DiagTopPoints = 0; DiagCoarseRaw = 0; DiagCoarseKept = 0;
    last_error_.clear();
    last_warning_.clear();
    clamp_options();

    // ---- 输入防御：空图 / 尺寸非法 / 缓冲长度不足 / 模板没点，统一挡成"没找到" ----
    if (gray == nullptr) return abort(ms_since(swTotal), "输入图为空");
    if (w <= 0 || h <= 0) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "输入尺寸非法 %dx%d", w, h);
        return abort(ms_since(swTotal), buf);
    }
    // 缓冲长度由调用方契约保证（>= w*h），C++ 端无 Length 可查
    if (!tpl_ || tpl_->Levels.empty()) return abort(ms_since(swTotal), "模板没有金字塔层");
    if (tpl_->Levels[0].Count <= 0)
        return abort(ms_since(swTotal), "模板没有边缘点（检查边缘阈值/模板区域）");

    // ---- 输入降采样：搜索图缩 ds 倍，模板层数整体下移 shift 层 ----
    // shift 不能超过「模板已建层数 - 1」，否则不存在可用的模板层（越界打崩）
    int maxShift = std::max(0, static_cast<int>(tpl_->Levels.size()) - 1);
    int ds = std::max(1, opt_.InputDownscale);
    int shift = static_cast<int>(std::lround(std::log2(static_cast<double>(ds))));
    if (shift > maxShift) shift = maxShift;
    if (shift < 0) shift = 0;
    ds = 1 << shift;
    if (shift < static_cast<int>(std::lround(std::log2(static_cast<double>(std::max(1, opt_.InputDownscale))))))
        last_warning_ = "降采样倍数超出模板层数，已退回 " + std::to_string(ds) + " 倍";

    std::vector<std::uint8_t> downBufs;   // shift>0 时持有降采样结果
    const std::uint8_t* workGray = gray;
    int ww = w, hh = h;
    if (shift > 0) {
        for (int i = 0; i < shift; ++i) {
            std::vector<std::uint8_t> tmp;
            int tw = 0, th = 0;
            downsample2(workGray, ww, hh, tmp, tw, th);
            downBufs = std::move(tmp);
            workGray = downBufs.data();
            ww = tw;
            hh = th;
        }
    }

    // ---- 金字塔层数：受模板层数、搜索图尺寸、用户上限共同约束 ----
    int maxByTpl = std::max(0, static_cast<int>(tpl_->Levels.size()) - 1 - shift);
    int lvTop = maxByTpl;
    if (opt_.MaxLevels > 0) lvTop = std::min(lvTop, opt_.MaxLevels - 1);
    while (lvTop > 0 &&
           ((ww >> lvTop) < 16 || (hh >> lvTop) < 16 ||
            (tpl_->RoiW >> (lvTop + shift)) < 8 || (tpl_->RoiH >> (lvTop + shift)) < 8))
        --lvTop;

    auto swPre = std::chrono::steady_clock::now();
    // 同一相机连续给同尺寸帧时复用金字塔缓冲区，省掉每帧几十 MB 的分配
    if (!pyr_cache_ || static_cast<int>(pyr_cache_->Levels.size()) != lvTop + 1 ||
        !pyr_cache_->reuse(workGray, ww, hh)) {
        pyr_cache_ = std::make_unique<GrayPyramid>(
            GrayPyramid::build(workGray, ww, hh, lvTop + 1));
    }
    GrayPyramid& pyr = *pyr_cache_;
    BuildMs = ms_since(swPre);
    float gate = std::max(3.0f, opt_.EdgeThreshold * 0.5f);

    auto swSearch = std::chrono::steady_clock::now();

    // ---- 最粗层：全图 × 全角度（角度并行） ----
    // 粗层是隔点采样的，采到的未必正好是峰顶，分数会比真值低一截。
    // 这里放宽一档收候选，真判定留给第 0 层的最终分数
    float coarseMin = std::max(0.2f, opt_.MinScore * opt_.CoarseMinRatio);
    int strideTop = std::max(1, opt_.CoarseStride);

    const EdgeTemplate::TplLevel& topTpl = tpl_->Levels[static_cast<size_t>(lvTop) + shift];
    GrayPyramid::Level& topImg = *pyr.Levels[static_cast<size_t>(lvTop)];
    DiagLvTop = lvTop;
    DiagTopPoints = topTpl.Count;
    double gCoarse = opt_.CoarseGreediness > 0 ? opt_.CoarseGreediness : opt_.Greediness;
    int pdiv = std::max(1, opt_.CoarsePointDiv);
    int topN = (pdiv == 1) ? topTpl.Count : (topTpl.Count + pdiv - 1) / pdiv;
    const float* thrTop = get_thresholds(topN, coarseMin, gCoarse);

    std::vector<double> angles;
    double step = angle_step_safe();

    double aStart = std::isnan(opt_.AngleStart) || std::isinf(opt_.AngleStart) ? 0 : opt_.AngleStart;
    double aExtent = std::isnan(opt_.AngleExtent) || std::isinf(opt_.AngleExtent) ? 0 : opt_.AngleExtent;

    // 角度总数封顶：1e6 度的搜索范围 = 16 万个角度，跑完要几分钟，等于把产线卡死。
    // 超限时按上限放大步长 —— 保住覆盖范围，牺牲角度分辨率
    constexpr int MaxAngleSamples = 4096;
    if (aExtent > 0 && step > 0) {
        double est = aExtent / step;
        if (est > MaxAngleSamples) {
            step = aExtent / MaxAngleSamples;
            char buf[96];
            std::snprintf(buf, sizeof(buf), "角度样本 %.0f 超过上限 %d，步长放宽到 %.3f°",
                          est, MaxAngleSamples, step);
            last_warning_ = buf;
        }
    }
    for (double a = aStart; a < aStart + aExtent - 1e-9; a += step) {
        angles.push_back(a);
        if (static_cast<int>(angles.size()) > MaxAngleSamples) break;   // 双保险
    }

    std::vector<Cand> merged;
    auto swCoarse = std::chrono::steady_clock::now();
    if (topTpl.Count > 0 && !angles.empty()) {
        // 最粗层整层算梯度（只有原图的 1/64，整层走 Multi 并行版本）
        ensure_grad_multi(topImg, {{0, 0, topImg.W, topImg.H}}, gate);
        // 平滑半径封顶：BoxR 是 O(N·r)，r=100 时等于把整层抄 100 遍
        if (opt_.CoarseSmooth)
            topImg.smooth_gradient(std::min(8, std::max(0, opt_.CoarseSmoothRadius)));

        int chunk = opt_.CoarseChunk <= 0 ? 1 : opt_.CoarseChunk;
        std::mutex mergedLock;
        const int imgW = topImg.W;
        const float* pUx = topImg.px();
        const float* pUy = topImg.py();
        const int scanW = topImg.W, scanH = topImg.H;

        Par::parallel_dynamic(0, static_cast<int>(angles.size()), [&](int ai) {
            if (ai % chunk != 0) return;   // chunk>1 时只让每组的第一个下标干活（默认 chunk=1 全干）
            int end = std::min(static_cast<int>(angles.size()), ai + chunk);
            Rot& rot = tls_rot();
            std::vector<Cand> list;
            list.reserve(32);
            for (int k = ai; k < end; ++k) {
                double a = angles[k];
                list.clear();
                // 榜单必须「每个角度一份」：共用 top-K 会让后面的角度挤掉前面的候选
                prepare(rot, topTpl, a, imgW, pdiv, opt_.CoarseSortByOffset);
                scan_window(topImg, rot, thrTop, 0, 0, scanW, scanH,
                            a, lvTop, list, std::clamp(opt_.TopKPerAngle, 0, 64), coarseMin, strideTop);
                if (!list.empty()) {
                    std::lock_guard<std::mutex> lk(mergedLock);
                    merged.insert(merged.end(), list.begin(), list.end());
                }
            }
        });
    }

    CoarseMs = ms_since(swCoarse);

    int radiusTop = std::max(2, static_cast<int>(
        std::min(topTpl.W, topTpl.H) * 0.25 / strideTop));
    // 候选数封顶：填 10000 会让细化阶段真的去细化 1 万个候选
    int keepTop = std::clamp(std::max(opt_.MaxCandidates, opt_.CoarseKeep), 1, 128);
    DiagCoarseRaw = static_cast<int>(merged.size());
    std::vector<Cand> kept = nms(merged, radiusTop, keepTop);
    DiagCoarseKept = static_cast<int>(kept.size());

    // ---- 由粗到精：位置 ±2、角度步长减半 ----
    auto swRefine = std::chrono::steady_clock::now();
    double angStep = step;
    std::vector<Cand> next;
    next.reserve(static_cast<size_t>(opt_.MaxCandidates) * 8);
    std::vector<TileRect> rectBuf;
    for (int lv = lvTop - 1; lv >= 0; --lv) {
        GrayPyramid::Level& img = *pyr.Levels[static_cast<size_t>(lv)];
        const EdgeTemplate::TplLevel& tlv = tpl_->Levels[static_cast<size_t>(lv) + shift];
        if (tlv.Count == 0) break;
        double gRefine = opt_.RefineGreediness > 0 ? opt_.RefineGreediness : opt_.Greediness;
        const float* thr = get_thresholds(tlv.Count, coarseMin, gRefine);

        // 角度步长逐层减半，但不再细于 MinAngleStep
        bool splitAngle = angStep / 2.0 >= opt_.MinAngleStep - 1e-9;
        double nextStep = splitAngle ? angStep / 2.0 : angStep;
        // 角度采样必须比「理论上够用」的范围更宽（{0,±新步长,±步长} 五个样本）：
        // 粗层的分数面在角度方向是窄峰，估计值会漂到理论范围之外，必须留宽覆盖兜住
        std::vector<double> das;
        if (!splitAngle) das = {0.0};
        else if (opt_.RefineSamples >= 5)
            das = {-angStep, -nextStep, 0.0, nextStep, angStep};
        else
            das = {-angStep, 0.0, angStep};

        next.clear();
        // 门限切换必须在并行区外面做：否则各线程一边清「已算」标记一边算，
        // 会把别人刚算好的块又标成未完成
        img.prepare_gate(gate);

        constexpr int batch = 8;
        Rot& rotPre = tls_rot();
        int radius = std::max(2, static_cast<int>(std::min(tlv.W, tlv.H) * 0.25));
        int keepThis = std::clamp(
            std::max(opt_.MaxCandidates, keepTop >> std::max(0, lvTop - lv)), 1, 128);
        int pr = std::clamp(opt_.RefineWindow, 0, 32);
        const int imgW = img.W;

        for (size_t b0 = 0; b0 < kept.size(); b0 += batch) {
            size_t b1 = std::min(kept.size(), b0 + batch);

            // ① 先把这批候选要用的梯度算完（必须在并行区外），然后 ② 并行打分。
            // 分 8 个一批：候选聚在一起时工作集放得进 L3；先全算完再打分就是全部 cache miss
            rectBuf.clear();
            for (size_t i = b0; i < b1; ++i) {
                const Cand& cand = kept[i];
                int cbx = cand.X * 2, cby = cand.Y * 2;
                int ex0 = INT_MAX, ey0 = INT_MAX, ex1 = INT_MIN, ey1 = INT_MIN;
                for (double da : das) {
                    prepare(rotPre, tlv, cand.Angle + da, imgW);
                    if (rotPre.MinX < ex0) ex0 = rotPre.MinX;
                    if (rotPre.MinY < ey0) ey0 = rotPre.MinY;
                    if (rotPre.MaxX > ex1) ex1 = rotPre.MaxX;
                    if (rotPre.MaxY > ey1) ey1 = rotPre.MaxY;
                }
                // 扫描窗口 ±RefineWindow，卷积还要 1 圈邻居 → 各边留 4 的余量
                rectBuf.push_back({cbx - 4 + ex0, cby - 4 + ey0, cbx + 5 + ex1, cby + 5 + ey1});
            }
            ensure_grad_multi(img, rectBuf, gate);

            // ② 各候选互不影响，按候选并行；单候选 5 角度 × 25 位置串行
            std::mutex nextLock;
            Par::parallel_for(static_cast<int>(b0), static_cast<int>(b1), 1, [&](int lo, int hi) {
                for (int idx = lo; idx < hi; ++idx) {
                    const Cand& c = kept[static_cast<size_t>(idx)];
                    Rot& rot = tls_rot();
                    // 每个候选单独留名次：共用 top-K 时高分干扰会把低分但正确的挤掉
                    std::vector<Cand> local;
                    int bx = c.X * 2, by = c.Y * 2;

                    // 位置细化：一次扫满 ±RefineWindow 方窗，每一层都要 ±2
                    // （贪心局部搜索会在分数面有噪声时停在中心格，实测漏检翻倍）
                    for (double da : das) {
                        double a = c.Angle + da;
                        prepare(rot, tlv, a, imgW);
                        scan_window(img, rot, thr, bx - pr, by - pr, bx + pr + 1, by + pr + 1,
                                    a, lv, local, 2, 0.0);
                    }
                    // 结果必须当场交出去，不能等分区收尾（会丢一大半细化结果）
                    if (!local.empty()) {
                        std::lock_guard<std::mutex> lk(nextLock);
                        next.insert(next.end(), local.begin(), local.end());
                    }
                }
            });
        }

        kept = nms(next, radius, keepThis);
        if (kept.empty()) break;
        angStep = splitAngle ? nextStep : angStep;
    }

    RefineMs = ms_since(swRefine);

    if (kept.empty()) {
        TotalMs = ms_since(swTotal);
        return std::nullopt;
    }

    const Cand& best = kept[0];
    double finalAngle = best.Angle;
    float fx = static_cast<float>(best.X);
    float fy = static_cast<float>(best.Y);
    float score = static_cast<float>(best.Score);

    // ---- 亚像素：在连续（双线性插值）分数面上几何收缩爬山 ----
    if (opt_.Subpixel && lvTop >= 1) {
        auto swSub = std::chrono::steady_clock::now();
        GrayPyramid::Level& img0 = *pyr.Levels[0];
        const EdgeTemplate::TplLevel& t0 = tpl_->Levels[static_cast<size_t>(shift)];
        Rot& rot = tls_rot();

        // 角度插值要用 finalAngle±fin 两个「没在细化里试过」的角度，
        // 其包络可能比细化时保证过的区域更外扩，必须先补算梯度，否则读到陈旧值
        double fin = std::max(angStep * 0.5, 0.05);
        int ex0 = INT_MAX, ey0 = INT_MAX, ex1 = INT_MIN, ey1 = INT_MIN;
        const double probes[3] = { finalAngle - fin, finalAngle, finalAngle + fin };
        for (double a : probes) {
            prepare(rot, t0, a, img0.W);
            if (rot.MinX < ex0) ex0 = rot.MinX;
            if (rot.MinY < ey0) ey0 = rot.MinY;
            if (rot.MaxX > ex1) ex1 = rot.MaxX;
            if (rot.MaxY > ey1) ey1 = rot.MaxY;
        }
        ensure_grad(img0, best.X - 4 + ex0, best.Y - 4 + ey0, best.X + 5 + ex1, best.Y + 5 + ey1, gate);

        polish(img0, t0, rot, fx, fy, finalAngle, score, fin);
        SubpixelMs = ms_since(swSub);
    }

    TotalMs = ms_since(swTotal);

    MatchResult res;
    res.Found = score >= opt_.MinScore;
    res.X = fx * ds;
    res.Y = fy * ds;
    res.AngleDeg = static_cast<float>(finalAngle);
    res.Score = score;
    res.Width = static_cast<float>(tpl_->RoiW);
    res.Height = static_cast<float>(tpl_->RoiH);
    res.SearchMs = ms_since(swSearch);
    res.PreprocessMs = BuildMs;
    res.Levels = lvTop + 1;
    res.TemplatePoints = tpl_->Levels[0].Count;
    res.SubpixelMs = SubpixelMs;
    res.TotalMs = TotalMs;
    return res;
}

// ======================= 亚像素（几何收缩爬山） =======================

void EdgeMatcher::polish(GrayPyramid::Level& img, const EdgeTemplate::TplLevel& t0, Rot& rot,
                         float& fx, float& fy, double& angle, float& score, double fin) {
    // 三点抛物线在「真实峰比抛物线更窄」时会算反（0.8px 越修越偏），
    // 所以用几何收缩的爬山：步长 h 逐轮减半，某个方向确实更高才走，
    // 位置与角度交替推进以处理「角度偏一点 → 位置峰也跟着偏」的耦合
    double h = 1.0;
    double ha = std::max(fin, 0.2);
    float best = score;
    prepare(rot, t0, angle, img.W);
    float c0 = score_frac(img, rot, fx, fy);
    if (c0 > best) best = c0;

    for (int scale = 0; scale < 5; ++scale) {
        // --- x ---
        float sm = score_frac(img, rot, fx - static_cast<float>(h), fy);
        float sp = score_frac(img, rot, fx + static_cast<float>(h), fy);
        if (sm > c0 || sp > c0) {
            if (sp >= sm) { fx += static_cast<float>(h); c0 = sp; }
            else { fx -= static_cast<float>(h); c0 = sm; }
            if (c0 > best) best = c0;
        }

        // --- y ---
        sm = score_frac(img, rot, fx, fy - static_cast<float>(h));
        sp = score_frac(img, rot, fx, fy + static_cast<float>(h));
        if (sm > c0 || sp > c0) {
            if (sp >= sm) { fy += static_cast<float>(h); c0 = sp; }
            else { fy -= static_cast<float>(h); c0 = sm; }
            if (c0 > best) best = c0;
        }

        // --- 角度（重算包络，浮点偏移随之更新）---
        prepare(rot, t0, angle - ha, img.W);
        float am = score_frac(img, rot, fx, fy);
        prepare(rot, t0, angle + ha, img.W);
        float ap = score_frac(img, rot, fx, fy);
        if (am > c0 || ap > c0) {
            if (ap >= am) { angle += ha; c0 = ap; }
            else { angle -= ha; c0 = am; }
            if (c0 > best) best = c0;
        }
        // 无论角度是否改变，包络都必须回到「当前角度」，
        // 否则下一轮的位置打分用的是 ±ha 那个角度的模板（实测会跑飞几百像素）
        prepare(rot, t0, angle, img.W);

        h *= 0.5;
        ha *= 0.5;
        if (h < 0.02 && ha < 0.02) break;
    }

    score = best;
}

double EdgeMatcher::peak_offset(float sm, float s0, float sp) {
    double den = sm - 2.0 * s0 + sp;
    if (std::fabs(den) < 1e-9) return 0;
    double off = 0.5 * (sm - sp) / den;
    return std::clamp(off, -1.0, 1.0);
}

// ======================= 连续坐标打分 =======================

float EdgeMatcher::score_frac(GrayPyramid::Level& img, const Rot& r, float cx, float cy) {
    int n = r.N;
    if (n <= 0) return 0;
    const int W = img.W, H = img.H;
    float maxX = W - 1.001f, maxY = H - 1.001f;
    double sum = 0;

    const float* pUx = img.px();
    const float* pUy = img.py();
    const float* pFx = r.Fx.data();
    const float* pFy = r.Fy.data();
    const float* pTUx = r.Ux.data();
    const float* pTUy = r.Uy.data();

    for (int m = 0; m < n; ++m) {
        float sx = cx + pFx[m];
        float sy = cy + pFy[m];
        if (sx < 0 || sy < 0 || sx > maxX || sy > maxY) continue;
        int ix = static_cast<int>(sx), iy = static_cast<int>(sy);
        float ax = sx - ix, ay = sy - iy;
        int i00 = iy * W + ix;
        float w10 = ax * (1 - ay);
        float w01 = (1 - ax) * ay;
        float w00 = (1 - ax) - w01;
        float w11 = ax - w10;
        float ux = w00 * pUx[i00] + w10 * pUx[i00 + 1] + w01 * pUx[i00 + W] + w11 * pUx[i00 + W + 1];
        float uy = w00 * pUy[i00] + w10 * pUy[i00 + 1] + w01 * pUy[i00 + W] + w11 * pUy[i00 + W + 1];
        sum += pTUx[m] * ux + pTUy[m] * uy;
    }
    return static_cast<float>(sum / n);
}

// ======================= 扫描窗口 =======================

void EdgeMatcher::scan_window(GrayPyramid::Level& img, const Rot& r, const float* thr,
                              int x0, int y0, int x1, int y1,
                              double angle, int level,
                              std::vector<Cand>& outList, int topK, double minScore, int stride) {
    int n = r.N;
    if (n <= 0) return;
    x0 = std::max(0, x0); y0 = std::max(0, y0);
    x1 = std::min(img.W, x1); y1 = std::min(img.H, y1);
    if (x0 >= x1 || y0 >= y1) return;

    const int W = img.W, H = img.H;

    // 位置 + 整数偏移必然落在图内的范围
    const int fx0 = std::max(x0, -r.MinX), fx1 = std::min(x1, W - r.MaxX);
    const int fy0 = std::max(y0, -r.MinY), fy1 = std::min(y1, H - r.MaxY);

    const float* pUx = img.px();
    const float* pUy = img.py();
    const int* pOff = r.Off.data();
    const int* pIx = r.Ix.data();
    const int* pIy = r.Iy.data();
    const float* pTUx = r.Ux.data();
    const float* pTUy = r.Uy.data();

    if (stride < 1) stride = 1;

    for (int y = y0; y < y1; y += stride) {
        int rowBase = y * W;
        (void)rowBase;
        bool fastRow = y >= fy0 && y < fy1;

        // 三段：左慢带 / 中间快区 / 右慢带；非快行只跑一段慢带
        int a0 = x0, a1 = fastRow ? std::min(x1, fx0) : x1;
        int b0 = fastRow ? std::max(x0, fx0) : 0, b1 = fastRow ? std::min(x1, fx1) : 0;
        int c0 = fastRow ? std::max(x0, fx1) : 0, c1 = fastRow ? x1 : 0;

        for (int x = a0; x < a1; x += stride) {
            float s = eval_slow(pUx, pUy, pIx, pIy, pTUx, pTUy, thr, n, W, H, y, x);
            if (s >= minScore * n)
                insert_top(outList, Cand{static_cast<double>(s) / n, x, y, angle, level}, topK);
        }
        for (int x = b0; x < b1; x += stride) {
            int b = y * W + x;
            float s = eval_fast(pUx, pUy, pOff, pTUx, pTUy, thr, n, b);
            if (s >= minScore * n)
                insert_top(outList, Cand{static_cast<double>(s) / n, x, y, angle, level}, topK);
        }
        for (int x = c0; x < c1; x += stride) {
            float s = eval_slow(pUx, pUy, pIx, pIy, pTUx, pTUy, thr, n, W, H, y, x);
            if (s >= minScore * n)
                insert_top(outList, Cand{static_cast<double>(s) / n, x, y, angle, level}, topK);
        }
    }
}

// 快路径：整块模板必定在图内，逐点无越界判断。返回负无穷表示被提前终止
float EdgeMatcher::eval_fast(const float* pUx, const float* pUy, const int* pOff,
                             const float* pTUx, const float* pTUy, const float* pThr,
                             int n, int b) {
    float a0 = 0, a1 = 0;
    int m = 0;
    int even = n & ~1;
    for (; m < even; m += 2) {
        int o0 = pOff[m];
        int o1 = pOff[m + 1];
        a0 += pTUx[m] * pUx[b + o0] + pTUy[m] * pUy[b + o0];
        a1 += pTUx[m + 1] * pUx[b + o1] + pTUy[m + 1] * pUy[b + o1];
        if (a0 + a1 < pThr[m + 1]) return -3.4028235e38f;   // float.NegativeInfinity 等价
    }
    if (m < n) {
        int o0 = pOff[m];
        a0 += pTUx[m] * pUx[b + o0] + pTUy[m] * pUy[b + o0];
        if (a0 + a1 < pThr[m]) return -3.4028235e38f;
    }
    return a0 + a1;
}

// 慢路径：逐点做越界判断（越界点贡献 0，仍计入分母）
float EdgeMatcher::eval_slow(const float* pUx, const float* pUy, const int* pIx, const int* pIy,
                             const float* pTUx, const float* pTUy, const float* pThr,
                             int n, int W, int H, int y, int x) {
    float a0 = 0, a1 = 0;
    int m = 0;
    int even = n & ~1;
    for (; m < even; m += 2) {
        int px0 = x + pIx[m], py0 = y + pIy[m];
        if (static_cast<unsigned>(px0) < static_cast<unsigned>(W) &&
            static_cast<unsigned>(py0) < static_cast<unsigned>(H)) {
            int i0 = py0 * W + px0;
            a0 += pTUx[m] * pUx[i0] + pTUy[m] * pUy[i0];
        }
        int px1 = x + pIx[m + 1], py1 = y + pIy[m + 1];
        if (static_cast<unsigned>(px1) < static_cast<unsigned>(W) &&
            static_cast<unsigned>(py1) < static_cast<unsigned>(H)) {
            int i1 = py1 * W + px1;
            a1 += pTUx[m + 1] * pUx[i1] + pTUy[m + 1] * pUy[i1];
        }
        if (a0 + a1 < pThr[m + 1]) return -3.4028235e38f;
    }
    if (m < n) {
        int px0 = x + pIx[m], py0 = y + pIy[m];
        if (static_cast<unsigned>(px0) < static_cast<unsigned>(W) &&
            static_cast<unsigned>(py0) < static_cast<unsigned>(H)) {
            int i0 = py0 * W + px0;
            a0 += pTUx[m] * pUx[i0] + pTUy[m] * pUy[i0];
        }
        if (a0 + a1 < pThr[m]) return -3.4028235e38f;
    }
    return a0 + a1;
}

// 插入有序前 topK（小列表线性插入，比每次 Sort 便宜）
void EdgeMatcher::insert_top(std::vector<Cand>& list, const Cand& c, int topK) {
    if (topK <= 0) return;
    int i;
    if (static_cast<int>(list.size()) < topK) {
        list.push_back(c);
        i = static_cast<int>(list.size()) - 1;
    } else {
        if (c.Score <= list.back().Score) return;
        i = topK - 1;
    }
    for (; i > 0 && list[i - 1].Score < c.Score; --i) list[i] = list[i - 1];
    list[i] = c;
}

// 非极大值抑制：同一位置上只留分数最高的那个（角度不参与判定：
// 同一位置的不同角度就是同一个目标，占掉候选名额会把真正的第 2、3 个挤掉）
std::vector<EdgeMatcher::Cand> EdgeMatcher::nms(std::vector<Cand>& src, int radius, int maxKeep) {
    if (src.empty()) return {};
    // 排序必须「全序」：std::sort 不稳定，分数相同的候选谁先谁后取决于进入顺序，
    // 而列表是多个线程并发填充的 —— 同一帧跑两次可能留下不同候选。
    // 工业设备要求「同一输入必须同一输出」，补上位置/角度作为次序键。
    // 注意：std::sort 的比较器必须返回 bool 的严格弱序 ——
    // 不能照搬 C# 的 int CompareCand（双向同时返回 true 是未定义行为，实测把
    // 正确的粗层候选排丢，最终只剩 0.347 分的错误候选）
    std::sort(src.begin(), src.end(), compare_cand);
    std::vector<Cand> res;
    res.reserve(std::min(static_cast<size_t>(maxKeep), src.size()));
    for (const Cand& c : src) {
        bool dup = false;
        for (const Cand& k : res) {
            if (k.Level == c.Level &&
                std::abs(k.X - c.X) <= radius && std::abs(k.Y - c.Y) <= radius) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        res.push_back(c);
        if (static_cast<int>(res.size()) >= maxKeep) break;
    }
    return res;
}

// 候选的全序比较：分数降序，同分再按层/位置/角度排，保证结果可复现。
// 返回 bool（std::sort 要求严格弱序），语义 = "a 应排在 b 之前"
bool EdgeMatcher::compare_cand(const Cand& a, const Cand& b) {
    if (a.Score != b.Score) return a.Score > b.Score;
    if (a.Level != b.Level) return a.Level < b.Level;
    if (a.X != b.X) return a.X < b.X;
    if (a.Y != b.Y) return a.Y < b.Y;
    return a.Angle < b.Angle;
}

} // namespace edge
