#pragma once
// ============================================================
// 全局并行度控制 —— 对应 C# 版 Edge-Match/Par.cs
//
// 实测依据（见 C# Par.cs）：16 线程 8.26ms / 8 线程 8.86ms，
// 8 → 16 只快 7%：本算法访存密集（打分按模板边缘点随机 gather），
// 瓶颈在内存带宽不在核数，多开线程只是多抢带宽。
// ============================================================
#include <functional>

namespace edge {

class Par {
public:
    /// <summary>并行度绝对上限。超过这个值实测无收益。</summary>
    static constexpr int MaxDop = 8;

    /// <summary>给「抓帧回调 / PLC 通信 / UI」预留的核数。核数紧张时才真正扣减。</summary>
    static constexpr int ReserveCores = 2;

    /// <summary>本机实际并行度。可用环境变量 EDGE_DOP 强制覆盖（仅用于性能排查）。</summary>
    static int dop();

    /// <summary>按机器核数推算并行度（与 C# DopFor 一致）：
    ///   16 核 → 8   10 核 → 8   9 核 → 7   8 核 → 6
    ///    6 核 → 4    4 核 → 3    2 核 → 1   1 核 → 1
    /// </summary>
    static int dop_for(int cores);

    /// <summary>
    /// 把 [begin,end) 按 grain 分块并行执行 fn(lo,hi)，阻塞直到全部完成。
    /// 对应 C# 的 Parallel.ForEach(Partitioner.Create(...)) 静态分块。
    /// 主线程也参与计算，减少一次 fork/join 的等待。
    /// </summary>
    static void parallel_for(int begin, int end, int grain,
                             const std::function<void(int, int)>& fn);

    /// <summary>
    /// 动态领取：每个工作单元一个下标，谁闲谁领。
    /// 对应 C# Parallel.ForEach 的动态分区 —— 粗扫各角度耗时差异大
    /// （提前终止命中率不同），静态切块会让某线程领到几个慢角度变成尾部瓶颈。
    /// </summary>
    static void parallel_dynamic(int begin, int end,
                                 const std::function<void(int)>& fn);
};

} // namespace edge
