#pragma once
// ============================================================
// 边缘模板匹配器 —— 对应 C# 版 Edge-Match/EdgeMatcher.cs
// 灰度、旋转不变、亚像素。
// 打分公式（方向余弦均值 + 贪婪度提前终止，与开源参考实现一致）：
//     partialScore = Σ (Tx·Sx + Ty·Sy) / (|T|·|S|) / m
//     提前终止判据：partialScore < min( (minScore-1) + g·m , (minScore/N)·m )
// 在此之上的四件事（与 C# 版相同，否则 2592×1944 全图全角度跑不动）：
//   1. 金字塔由粗到精：最粗层全图全角度扫，之后每层只在候选 ±2 邻域细化；
//   2. 角度分层收敛：粗层大步长，每往下一层步长减半（6°→3°→1.5°→0.5°）；
//   3. 角度并行 + 动态分区；
//   4. 末级亚像素：在双线性插值的连续分数面上几何收缩爬山，位置与角度同时收敛。
// 旋转是解析计算的（旋转偏移量 + 旋转单位梯度），不做图像重采样。
//
// 一个实例同一时刻只能被一个线程调用（内部 lock 与 C# 一致：
// 误用变成排队而不是崩溃）。
// ============================================================
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "edge_template.h"
#include "gray_pyramid.h"
#include "match_result.h"

namespace edge {

class EdgeMatcher {
public:
    struct Options {
        /// <summary>接受匹配的最低分数（方向余弦均值，理论上限 1.0）。</summary>
        float MinScore = 0.70f;

        /// <summary>
        /// 粗层收候选的分数线相对 MinScore 的比例。粗层分数天生比末层低
        /// （降采样 + 隔点采样 + 角度取样误差），用末层分数线收候选会把真目标掐掉。
        /// </summary>
        float CoarseMinRatio = 0.45f;

        /// <summary>贪婪度，越大越激进地提前终止，0.9 是常用值。</summary>
        float Greediness = 0.90f;

        double AngleStart = -180;
        double AngleExtent = 360;

        /// <summary>最粗层的角度步长，每往下一层减半。</summary>
        double CoarseAngleStep = 6;

        /// <summary>
        /// 角度不再继续细分的下限（0.5°）。不能停在 1°：末层细化一旦不再细分，
        /// 角度误差被冻结在上一层水平，细线模板 1° 误差在 100px 半径上就是 1.7px 位移。
        /// </summary>
        double MinAngleStep = 0.5;

        /// <summary>金字塔层数上限，0 = 用模板建好的全部层。</summary>
        int MaxLevels = 0;

        int TopKPerAngle = 6;

        /// <summary>每层细化保留几个候选（粗层排序对弱纹理/细线模板并不可靠，留 6 个）。</summary>
        int MaxCandidates = 6;

        /// <summary>搜索图的梯度噪声门限（幅值低于此值视为无边缘）。</summary>
        float EdgeThreshold = 40.0f;

        bool Subpixel = true;

        /// <summary>输入降采样：2 = 先把搜索图缩一半再搜（结果坐标自动 ×2 还原）。</summary>
        int InputDownscale = 1;

        /// <summary>最粗层的采样间隔。2 = 隔一个像素采一次，粗扫量降到 1/4。</summary>
        int CoarseStride = 2;

        /// <summary>粗层梯度场是否做一次 3×3 平滑（把「刀刃峰」变宽，隔点采样不漏峰）。</summary>
        bool CoarseSmooth = true;

        /// <summary>粗层 NMS 之后最多留几个「不同位置」的候选送进细化。</summary>
        int CoarseKeep = 16;

        /// <summary>粗层梯度平滑半径（1 = 3×3，2 = 5×5）。</summary>
        int CoarseSmoothRadius = 1;

        /// <summary>粗扫单独用的贪婪度（粗层只负责找候选，可以更激进）。0 = 跟随 Greediness。</summary>
        float CoarseGreediness = 0.98f;

        /// <summary>粗扫的模板点抽样步长（1 = 全部点，实测抽一半会掉检）。</summary>
        int CoarsePointDiv = 1;

        /// <summary>细化层专用贪婪度（0 = 跟随 Greediness）。</summary>
        float RefineGreediness = 0.98f;

        /// <summary>细化阶段每个候选周围的位置搜索半径（像素，本级坐标系）。</summary>
        int RefineWindow = 2;

        /// <summary>粗扫并行分块：一个线程一次领几个角度。1 = 逐角度动态领取。</summary>
        int CoarseChunk = 1;

        /// <summary>
        /// 粗扫模板点是否按采样偏移排序（快 15~20%，但打乱「强边缘优先」，
        /// 部分真实位置会被误判提前终止）。默认关闭。
        /// </summary>
        bool CoarseSortByOffset = false;

        /// <summary>每层细化取几个角度样本：5 = {0,±新步长,±步长}，3 = {0,±步长}。必须用 5。</summary>
        int RefineSamples = 5;
    };

    explicit EdgeMatcher(std::shared_ptr<const EdgeTemplate> tpl, const Options& opt = Options());

    const EdgeTemplate& tpl() const { return *tpl_; }
    const Options& opt() const { return opt_; }

    /// <summary>在搜索图上做一次匹配（nullopt = 一个候选都没有，看 last_error 区分原因）。</summary>
    std::optional<MatchResult> match(const std::uint8_t* gray, int w, int h);

    /// <summary>清除提前终止阈值表缓存（改参数后不用手动调，内部自动建新键）。</summary>
    void invalidate_thresholds();

    // ---- 分阶段计时（对齐 C# 节点日志口径）----
    double CoarseMs = 0.0;
    double RefineMs = 0.0;
    double BuildMs = 0.0;
    double grad_ms() const { return static_cast<double>(grad_ticks_.load()) / 1e6; }
    double SubpixelMs = 0.0;
    double TotalMs = 0.0;

    const std::string& last_error() const { return last_error_; }
    const std::string& last_warning() const { return last_warning_; }

    // ---- 诊断（只读，调参/排查用）----
    int DiagLvTop = 0;
    int DiagTopPoints = 0;
    int DiagCoarseRaw = 0;
    int DiagCoarseKept = 0;

private:
    struct Cand {
        double Score;
        int X, Y;
        double Angle;
        int Level;
    };

    struct Rot {
        int N = 0;
        std::vector<int> Ix, Iy, Off;
        std::vector<float> Ux, Uy, Fx, Fy;
        int MinX = 0, MinY = 0, MaxX = 0, MaxY = 0;

        void ensure(int n);
    };

    static Rot& tls_rot();
    void copy_options(const Options& o);
    float* get_thresholds(int n, double minScore, double greediness);
    double angle_step_safe();
    void clamp_options();
    static float clamp_score(float v, float def);
    std::optional<MatchResult> abort(double totalMs, const std::string& why);
    void ensure_grad(GrayPyramid::Level& img, int x0, int y0, int x1, int y1, float gate);
    void ensure_grad_multi(GrayPyramid::Level& img, const std::vector<TileRect>& rects, float gate);

    void prepare(Rot& r, const EdgeTemplate::TplLevel& lv, double angleDeg, int imgW,
                 int pstride = 1, bool sortByOffset = false);
    static void sort_by_offset(Rot& r);

    std::optional<MatchResult> match_core(const std::uint8_t* gray, int w, int h);
    void polish(GrayPyramid::Level& img, const EdgeTemplate::TplLevel& t0, Rot& rot,
                float& fx, float& fy, double& angle, float& score, double fin);
    static double peak_offset(float sm, float s0, float sp);
    static float score_frac(GrayPyramid::Level& img, const Rot& r, float cx, float cy);
    static void scan_window(GrayPyramid::Level& img, const Rot& r, const float* thr,
                            int x0, int y0, int x1, int y1, double angle, int level,
                            std::vector<Cand>& outList, int topK, double minScore, int stride = 1);
    static float eval_fast(const float* pUx, const float* pUy, const int* pOff,
                           const float* pTUx, const float* pTUy, const float* pThr,
                           int n, int b);
    static float eval_slow(const float* pUx, const float* pUy, const int* pIx, const int* pIy,
                           const float* pTUx, const float* pTUy, const float* pThr,
                           int n, int W, int H, int y, int x);
    static void insert_top(std::vector<Cand>& list, const Cand& c, int topK);
    static std::vector<Cand> nms(std::vector<Cand>& src, int radius, int maxKeep);
    static bool compare_cand(const Cand& a, const Cand& b);

    std::shared_ptr<const EdgeTemplate> tpl_;
    Options opt_;

    std::map<std::pair<int, double>, std::vector<float>> thr_cache_;
    std::unique_ptr<GrayPyramid> pyr_cache_;

    std::mutex match_lock_;
    std::atomic<long long> grad_ticks_{0};   // 纳秒计时

    std::vector<TileRect> rect_buf_;
    std::string last_error_;
    std::string last_warning_;
};

} // namespace edge
