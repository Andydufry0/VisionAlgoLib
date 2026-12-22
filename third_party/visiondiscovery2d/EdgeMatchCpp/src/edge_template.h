#pragma once
// ============================================================
// 边缘模板 —— 对应 C# 版 Edge-Match/EdgeTemplate.cs
// 与开源参考实现的差异（与 C# 版一致）：
//   1. Sobel + 非极大值抑制取边缘点（不用 Canny 双阈值 + 轮廓追踪）
//   2. 每层金字塔各自从降采样后的 ROI 重新提取边缘点
//   3. 边缘点按梯度幅值从强到弱排序（提前终止先算强点更快更稳）
// 打分数学与开源版完全一致：score = Σ(Tx·Sx+Ty·Sy)/(|T|·|S|)/N。
//
// 支持 JSON 读写，与 C# 版 TemplateStore 的 模板.json 完全兼容 ——
// C++ 端直接加载 C# 版建的模板，保证两边对比的是同一份模板。
// ============================================================
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "template_mask.h"

namespace edge {

class EdgeTemplate {
public:
    struct TplLevel {
        int Level = 0;
        int W = 0, H = 0;
        /// <summary>模板中心（该层像素坐标），匹配结果报的就是这个点在搜索图上的位置。</summary>
        float Cx = 0.0f, Cy = 0.0f;
        int Count = 0;   // 有效点数（<= Dx.size()，JSON 反序列化后校准）
        std::vector<float> Dx, Dy;   // 相对中心的偏移（按该层尺度缩放）
        std::vector<float> Ux, Uy;   // 单位梯度方向
        int MaskedOut = 0;           // 本层被掩膜挡掉的够格点数（诊断）
    };

    struct Options {
        /// <summary>梯度幅值阈值，低于它的点不参与打分。</summary>
        float EdgeThreshold = 40.0f;
        /// <summary>每层保留的边缘点上限（按幅值从大到小取前 N 个）。</summary>
        int MaxPoints = 800;
        /// <summary>金字塔层数，0 = 自动（最粗层不小于 MinLevelSize）。</summary>
        int Levels = 0;
        /// <summary>自动推算层数时最粗层允许的最小边长（px）。</summary>
        int MinLevelSize = 24;
        /// <summary>建模掩膜（尺寸必须等于 ROI）。null = 整块 ROI 都参与。</summary>
        std::shared_ptr<TemplateMask> Mask;
    };

    int RoiW = 0;
    int RoiH = 0;
    float TplCenterX = 0.0f;   // 建模板时的中心坐标（原图坐标系），用于匹配后纠偏
    float TplCenterY = 0.0f;
    std::vector<TplLevel> Levels;   // 第 0 层到第 N 层，索引即金字塔层数
    double BuildMs = 0.0;
    std::shared_ptr<TemplateMask> Mask;
    int MaskedPoints = 0;           // 建模时被掩膜挡掉的第 0 层强边缘点数（诊断）
    std::string BuildWarning;       // 建模降级说明

    bool has_mask() const { return Mask != nullptr && !Mask->is_empty(); }

    /// <summary>从 ROI 灰度数据构建模板（含掩膜/层数/降档逻辑，与 C# 一致）。</summary>
    static EdgeTemplate build(const std::uint8_t* roiGray, int rw, int rh,
                              const Options& opt = Options());

    /// <summary>绕中心旋转模板点（屏幕顺时针为正），解析计算，不做图像重采样。</summary>
    static void rotate(const TplLevel& lv, double angleDeg,
                       std::vector<int>& ix, std::vector<int>& iy,
                       std::vector<float>& ux, std::vector<float>& uy);

    /// <summary>旋转后采样偏移的包围盒（相对模板中心）。</summary>
    static void bounds(const std::vector<int>& ix, const std::vector<int>& iy, int n,
                       int& minX, int& minY, int& maxX, int& maxY);

    // ---- 持久化（JSON，与 C# TemplateStore 兼容）----
    std::string to_json() const;
    /// <summary>从 JSON 文本还原模板。失败返回 false。</summary>
    static bool from_json(const char* text, size_t len, EdgeTemplate& out, std::string& err);

private:
    static TplLevel build_level(const std::uint8_t* gray, int w, int h, int level,
                                const Options& opt, int maxPoints,
                                const std::uint8_t* tplMask, int mw, int mh);
};

} // namespace edge
