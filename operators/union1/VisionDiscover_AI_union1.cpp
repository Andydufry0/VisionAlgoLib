/*
 * VisionDiscover_AI_reg_union1.cpp — 区域集合运算
 * (对齐 Halcon union1 / union2 / intersection / difference; 逐对象语义,
 *  union2/intersection/difference 两元组长度不等时以末对象补齐)
 */
#include "VisionDiscover_AI_core.h"
#include <memory>
#include <algorithm>

namespace {
/* 两掩码对齐到全局包围盒并做位运算; op: 0=or 1=and 2=a-and-not-b */
void mask_binary_op(const VISIONDISCOVER_AI_RegionItem& A, const VISIONDISCOVER_AI_RegionItem& B, int op, VISIONDISCOVER_AI_RegionItem& out) {
    if (A.mask.empty() && B.mask.empty()) { out = VISIONDISCOVER_AI_RegionItem(); return; }
    if (A.mask.empty()) { out = (op == 0) ? B : VISIONDISCOVER_AI_RegionItem(); return; }
    if (B.mask.empty()) { out = (op == 1 || op == 2) ? VISIONDISCOVER_AI_RegionItem() : A; return; }
    const int gR0 = std::min(A.r0, B.r0);
    const int gC0 = std::min(A.c0, B.c0);
    const int gR1 = std::max(A.r0 + A.mask.rows - 1, B.r0 + B.mask.rows - 1);
    const int gC1 = std::max(A.c0 + A.mask.cols - 1, B.c0 + B.mask.cols - 1);
    cv::Mat ma(gR1 - gR0 + 1, gC1 - gC0 + 1, CV_8UC1, cv::Scalar(0));
    cv::Mat mb(gR1 - gR0 + 1, gC1 - gC0 + 1, CV_8UC1, cv::Scalar(0));
    A.mask.copyTo(ma(cv::Rect(A.c0 - gC0, A.r0 - gR0, A.mask.cols, A.mask.rows)));
    B.mask.copyTo(mb(cv::Rect(B.c0 - gC0, B.r0 - gR0, B.mask.cols, B.mask.rows)));
    out.r0 = gR0;
    out.c0 = gC0;
    switch (op) {
    case 0: cv::bitwise_or(ma, mb, out.mask); break;
    case 1: cv::bitwise_and(ma, mb, out.mask); break;
    case 2: cv::bitwise_not(mb, mb); cv::bitwise_and(ma, mb, out.mask); break;
    }
}

const VISIONDISCOVER_AI_RegionItem& pick(const std::vector<VISIONDISCOVER_AI_RegionItem>& items, int i) {
    if (items.empty()) { static const VISIONDISCOVER_AI_RegionItem kEmpty; return kEmpty; } /* 空元组补齐 (原实现 items[-1] UB 崩溃) */
    return items[std::min(i, static_cast<int>(items.size()) - 1)];
}
} /* namespace */

VISIONDISCOVER_AI_API int VisionDiscover_AI_reg_union1(VISIONDISCOVER_AI_REG region, VISIONDISCOVER_AI_REG* out) {
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(region);
    VISIONDISCOVER_AI_REQUIRE_NOT_NULL(out);
    try {
        VISIONDISCOVER_AI_RegionItem acc;
        for (const VISIONDISCOVER_AI_RegionItem& it : region->items) {
            VISIONDISCOVER_AI_RegionItem tmp;
            mask_binary_op(acc, it, 0, tmp);
            acc = std::move(tmp);
        }
        *out = new VISIONDISCOVER_AI_Region_();
        if (!acc.mask.empty()) (*out)->items.push_back(std::move(acc));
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
