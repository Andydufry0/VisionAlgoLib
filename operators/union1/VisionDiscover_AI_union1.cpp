/*
 * VisionDiscover_AI_reg_union1.cpp — 区域集合运算
 * (对齐 Halcon union1 / union2 / intersection / difference; 逐对象语义,
 *  union2/intersection/difference 两元组长度不等时以末对象补齐)
 */
#include "VisionDiscover_AI_core.h"
#include <memory>
#include <algorithm>

namespace {
/* 两掩码对齐到全局包围盒并做位运算; op: 0=or 1=and 2=a-and-not-b
 * 性能: 只分配输出一张全局包围盒画布, 按各自矩形 ROI 拷贝/位运算。 */
void mask_binary_op(const VISIONDISCOVER_AI_RegionItem& A, const VISIONDISCOVER_AI_RegionItem& B, int op, VISIONDISCOVER_AI_RegionItem& out) {
    if (A.mask.empty() && B.mask.empty()) { out = VISIONDISCOVER_AI_RegionItem(); return; }
    if (A.mask.empty()) { out = (op == 0) ? B : VISIONDISCOVER_AI_RegionItem(); return; }
    if (B.mask.empty()) { out = (op == 1 || op == 2) ? VISIONDISCOVER_AI_RegionItem() : A; return; }
    const int gR0 = std::min(A.r0, B.r0);
    const int gC0 = std::min(A.c0, B.c0);
    const int gR1 = std::max(A.r0 + A.mask.rows - 1, B.r0 + B.mask.rows - 1);
    const int gC1 = std::max(A.c0 + A.mask.cols - 1, B.c0 + B.mask.cols - 1);
    out.r0 = gR0;
    out.c0 = gC0;
    out.mask.create(gR1 - gR0 + 1, gC1 - gC0 + 1, CV_8UC1);
    out.mask.setTo(0);
    const cv::Rect ra(A.c0 - gC0, A.r0 - gR0, A.mask.cols, A.mask.rows);
    const cv::Rect rb(B.c0 - gC0, B.r0 - gR0, B.mask.cols, B.mask.rows);
    if (op == 0) {
        A.mask.copyTo(out.mask(ra));
        cv::bitwise_or(out.mask(rb), B.mask, out.mask(rb));
        return;
    }
    /* 交集/差集只需在 A 与 B 的重叠矩形内运算, 其余保持 0 */
    const int r0 = std::max(ra.y, rb.y), c0 = std::max(ra.x, rb.x);
    const int r1 = std::min(ra.y + ra.height, rb.y + rb.height);
    const int c1 = std::min(ra.x + ra.width, rb.x + rb.width);
    if (r1 <= r0 || c1 <= c0) return;
    const cv::Rect ro(c0, r0, c1 - c0, r1 - r0);
    const cv::Rect rao(ro.x - ra.x, ro.y - ra.y, ro.width, ro.height);
    const cv::Rect rbo(ro.x - rb.x, ro.y - rb.y, ro.width, ro.height);
    if (op == 1) {
        /* 交集: 重叠区外至少一方为 0, 结果恒 0, 无需处理 */
        cv::bitwise_and(A.mask(rao), B.mask(rbo), out.mask(ro));
    } else {
        /* 差集: 重叠区外 B 为 0, 结果等于 A, 故先完整拷入 A, 再仅在重叠区清除 B */
        A.mask.copyTo(out.mask(ra));
        cv::Mat bnot;
        cv::bitwise_not(B.mask(rbo), bnot);
        cv::bitwise_and(A.mask(rao), bnot, out.mask(ro));
    }
}

const VISIONDISCOVER_AI_RegionItem& pick(const std::vector<VISIONDISCOVER_AI_RegionItem>& items, int i) {
    if (items.empty()) { static const VISIONDISCOVER_AI_RegionItem kEmpty; return kEmpty; } /* 空元组补齐 */
    return items[std::min(i, static_cast<int>(items.size()) - 1)];
}
} /* namespace */

VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_union1(VISIONDISCOVER_AI_REG region, VISIONDISCOVER_AI_REG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(region);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    try {
        /* 性能: 先求所有非空项的全局包围盒, 只分配一次输出画布, 逐项把掩膜 OR 进对应 ROI。 */
        bool any = false;
        int gR0 = 0, gC0 = 0, gR1 = -1, gC1 = -1;
        for (const VISIONDISCOVER_AI_RegionItem& it : region->items) {
            if (it.mask.empty()) continue;
            const int r1 = it.r0 + it.mask.rows - 1, c1 = it.c0 + it.mask.cols - 1;
            if (!any) { gR0 = it.r0; gC0 = it.c0; gR1 = r1; gC1 = c1; any = true; }
            else {
                gR0 = std::min(gR0, it.r0); gC0 = std::min(gC0, it.c0);
                gR1 = std::max(gR1, r1); gC1 = std::max(gC1, c1);
            }
        }
        *out = new VISIONDISCOVER_AI_Region_();
        if (any) {
            VISIONDISCOVER_AI_RegionItem acc;
            acc.r0 = gR0; acc.c0 = gC0;
            acc.mask.create(gR1 - gR0 + 1, gC1 - gC0 + 1, CV_8UC1);
            acc.mask.setTo(0);
            for (const VISIONDISCOVER_AI_RegionItem& it : region->items) {
                if (it.mask.empty()) continue;
                const cv::Rect roi(it.c0 - gC0, it.r0 - gR0, it.mask.cols, it.mask.rows);
                cv::bitwise_or(acc.mask(roi), it.mask, acc.mask(roi));
            }
            (*out)->items.push_back(std::move(acc));
        }
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_union2(VISIONDISCOVER_AI_REG r1, VISIONDISCOVER_AI_REG r2, VISIONDISCOVER_AI_REG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(r1);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(r2);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    try {
        const int n = std::max(r1->items.size(), r2->items.size());
        std::unique_ptr<VISIONDISCOVER_AI_Region_> res(new VISIONDISCOVER_AI_Region_());
        res->items.reserve(n);
        for (int i = 0; i < static_cast<int>(n); ++i) {
            VISIONDISCOVER_AI_RegionItem it;
            mask_binary_op(pick(r1->items, i), pick(r2->items, i), 0, it);
            if (!it.mask.empty()) res->items.push_back(std::move(it));
        }
        *out = res.release();
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_inter(VISIONDISCOVER_AI_REG r1, VISIONDISCOVER_AI_REG r2, VISIONDISCOVER_AI_REG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(r1);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(r2);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    try {
        const int n = std::max(r1->items.size(), r2->items.size());
        std::unique_ptr<VISIONDISCOVER_AI_Region_> res(new VISIONDISCOVER_AI_Region_());
        res->items.reserve(n);
        for (int i = 0; i < static_cast<int>(n); ++i) {
            VISIONDISCOVER_AI_RegionItem it;
            mask_binary_op(pick(r1->items, i), pick(r2->items, i), 1, it);
            if (!it.mask.empty()) res->items.push_back(std::move(it));
        }
        *out = res.release();
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}

VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_diff(VISIONDISCOVER_AI_REG r1, VISIONDISCOVER_AI_REG r2, VISIONDISCOVER_AI_REG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(r1);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(r2);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    try {
        const int n = std::max(r1->items.size(), r2->items.size());
        std::unique_ptr<VISIONDISCOVER_AI_Region_> res(new VISIONDISCOVER_AI_Region_());
        res->items.reserve(n);
        for (int i = 0; i < static_cast<int>(n); ++i) {
            VISIONDISCOVER_AI_RegionItem it;
            mask_binary_op(pick(r1->items, i), pick(r2->items, i), 2, it);
            if (!it.mask.empty()) res->items.push_back(std::move(it));
        }
        *out = res.release();
        return VISIONDISCOVER_AI_OK;
    }
    VISIONDISCOVER_AI_CATCH_ALL()
}
