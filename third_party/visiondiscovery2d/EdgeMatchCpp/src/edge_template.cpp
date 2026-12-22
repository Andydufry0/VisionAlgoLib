#include "edge_template.h"
#include "img_proc.h"
#include "json.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace edge {
namespace {

// ---- JSON 序列化辅助（模板文件是明文 JSON，缩进格式与 C# 端一致）----
void json_write_float_array(std::ostringstream& os, const std::vector<float>& v, int count) {
    os << '[';
    for (int i = 0; i < count; ++i) {
        if (i) os << ", ";
        os << v[i];
    }
    os << ']';
}

std::string fmt_float(double v, const char* spec = "%g") {
    char buf[64];
    std::snprintf(buf, sizeof(buf), spec, v);
    return buf;
}

} // namespace

// ======================= 构建 =======================

EdgeTemplate EdgeTemplate::build(const std::uint8_t* roiGray, int rw, int rh,
                                 const Options& opt) {
    EdgeTemplate t;
    t.RoiW = rw;
    t.RoiH = rh;

    // 参数防御：MaxPoints<=0 会让数组分配抛异常，空 ROI 会让 Sobel 越界。
    // 直接返回「没有边缘点」的模板（Match 会报"模板没有金字塔层"，不会崩）
    int maxPoints = std::max(1, opt.MaxPoints);
    if (roiGray == nullptr || rw <= 0 || rh <= 0) {
        t.BuildMs = 0;
        return t;
    }
    size_t need = static_cast<size_t>(rw) * rh;
    // roiGray 缓冲长度由调用方保证 >= rw*rh（C# 端有 Length 校验，C++ 端由接口契约承担）

    int lvCount = opt.Levels > 0
        ? opt.Levels
        : std::max(1, static_cast<int>(std::floor(
                          std::log2(std::min(rw, rh) / static_cast<double>(
                                        std::max(8, opt.MinLevelSize)))) + 1));
    lvCount = std::clamp(lvCount, 1, 8);

    // ---- 掩膜准备：内缩（隔离 Sobel 邻居污染）→ 逐层降采样 ----
    // 尺寸不一致就整张作废而不是硬套：掩膜坐标与模板点坐标必须是同一套
    std::vector<std::uint8_t> maskBits;
    bool hasMaskBits = false;
    if (opt.Mask != nullptr && !opt.Mask->is_empty()) {
        if (opt.Mask->W != rw || opt.Mask->H != rh) {
            t.BuildWarning = "掩膜尺寸与模板区域不一致，本次忽略掩膜（重新画一次即可）";
        } else {
            maskBits = opt.Mask->decode();
            int fe = std::clamp(opt.Mask->Feather, 0, 8);
            if (fe > 0) TemplateMask::erode(maskBits.data(), rw, rh, fe);

            int keep = 0;
            for (std::uint8_t b : maskBits) if (b != 0) ++keep;
            if (keep == 0) {
                t.Mask = opt.Mask;
                t.BuildWarning = fe > 0
                    ? "掩膜把整块区域都遮住了（含边界内缩），没有可建模的像素"
                    : "掩膜把整块区域都遮住了，没有可建模的像素";
                t.BuildMs = 0;
                return t;   // Levels 为空 → Match 报“模板没有金字塔层”
            }
            // 一个像素都没遮就当没掩膜：存下来只会误导现场排查
            if (opt.Mask->ignored_count() > 0) t.Mask = opt.Mask;
            hasMaskBits = true;
        }
    }

    auto start = std::chrono::steady_clock::now();

    std::vector<std::uint8_t> cur(roiGray, roiGray + need);
    int cw = rw, ch = rh;
    std::vector<std::uint8_t> mcur;
    int mw = rw, mh = rh;
    if (hasMaskBits) mcur = maskBits;

    for (int l = 0; l < lvCount; ++l) {
        TplLevel lv = build_level(cur.data(), cw, ch, l, opt, maxPoints,
                                  mcur.empty() ? nullptr : mcur.data(), mw, mh);

        // 粗层被掩膜吃空了就到此为止：层数越粗像素越少，掩膜按「全保留才保留」往下传，
        // 一旦某层空了，更粗的层必定也空 —— 继续建只会塞空层，
        // 而 Match 会用最粗层当粗扫层，拿到 0 个点直接判"没找到"
        if (l > 0 && lv.Count == 0) break;

        if (l == 0) t.MaskedPoints = lv.MaskedOut;
        t.Levels.push_back(std::move(lv));
        if (l == lvCount - 1) break;

        int pw = cw, ph = ch;
        std::vector<std::uint8_t> down;
        int dw = 0, dh = 0;
        downsample2(cur.data(), cw, ch, down, dw, dh);
        cur = std::move(down);
        cw = dw;
        ch = dh;
        // 掩膜必须跟着同一套降采样走：粗层一个像素代表原图 2×2，
        // 只降图像不降掩膜，粗层就会拿第 0 层的掩膜去索引，越界或错位
        if (!mcur.empty()) {
            std::vector<std::uint8_t> mdown;
            int mdw = 0, mdh = 0;
            TemplateMask::downsample2(mcur.data(), mw, mh, mdown, mdw, mdh);
            mcur = std::move(mdown);
            mw = mdw;
            mh = mdh;
        }
        if (cw < 8 || ch < 8) break;
    }

    auto end = std::chrono::steady_clock::now();
    t.BuildMs = std::chrono::duration<double, std::milli>(end - start).count();

    // 掩膜把粗层点吃空导致层数减少 → 粗扫要在更细的层上做，匹配明显变慢，必须提示
    if (hasMaskBits && static_cast<int>(t.Levels.size()) < lvCount) {
        std::ostringstream os;
        if (t.Levels.size() == 1)
            os << "只剩 1 层金字塔（没有粗扫层），匹配会慢到几倍以上";
        else
            os << "金字塔从 " << lvCount << " 层降到 " << t.Levels.size()
               << " 层，粗扫要在更细的层上做，匹配会明显变慢";
        if (!t.BuildWarning.empty()) t.BuildWarning += "；";
        t.BuildWarning += "掩膜把最粗几层的边缘点吃空了：" + os.str() +
                          "；建议缩小掩膜面积或调小内缩";
    }
    return t;
}

EdgeTemplate::TplLevel EdgeTemplate::build_level(const std::uint8_t* gray, int w, int h,
                                                 int level, const Options& opt, int maxPoints,
                                                 const std::uint8_t* tplMask, int mw, int mh) {
    TplLevel lv;
    lv.Level = level;
    lv.W = w;
    lv.H = h;
    lv.Cx = (w - 1) / 2.0f;
    lv.Cy = (h - 1) / 2.0f;

    std::vector<float> gx, gy, mag;
    sobel_full(gray, w, h, gx, gy, mag);

    // 阈值下限 0.5：阈值填 0 时平坦像素也会被判成"局部极大"，
    // 然后 gx/m = 0/0 = NaN，整张模板的梯度方向全变 NaN
    float th = std::max(0.5f, opt.EdgeThreshold);
    std::vector<std::uint8_t> nms;
    int kept = 0;
    // 阈值过高取不到点时自动降档（统计的是掩膜之前的点数：
    // 降档的目的是"这块图没有边缘"，不是"用户遮得太多"）
    for (int attempt = 0; attempt < 4; ++attempt) {
        nms = non_max_suppress(gx.data(), gy.data(), mag.data(), w, h, th);
        kept = 0;
        for (std::uint8_t b : nms) if (b) ++kept;
        if (kept >= 40 || th <= 3.0f) break;
        th *= 0.5f;
    }

    // 掩膜只在「点已通过边缘筛选」之后起作用：NMS 仍按原梯度场做，
    // 被遮住区域的像素照常参与自己的 NMS 判定，只是结果不进模板
    bool useMask = tplMask != nullptr && mw == w && mh == h;
    int maskedOut = 0;

    struct Pt { float mag, dx, dy, ux, uy; };
    std::vector<Pt> pts;
    pts.reserve(kept);
    for (int y = 0; y < h; ++y) {
        int r = y * w;
        for (int x = 0; x < w; ++x) {
            int i = r + x;
            if (!nms[i]) continue;
            float m = mag[i];
            if (!(m > 0)) continue;        // 幅值 0 绝不能进模板（NaN 源）
            if (useMask && tplMask[i] == 0) { ++maskedOut; continue; }
            pts.push_back({ m, x - lv.Cx, y - lv.Cy, gx[i] / m, gy[i] / m });
        }
    }
    lv.MaskedOut = maskedOut;

    // 强边缘优先（提前终止按点序推进），同幅值按位置排全序 ——
    // List/Sort 不稳定，只按幅值排的话 MaxPoints 截断在边界上留哪几个点不确定，
    // 工业设备要求"同一张图建出来的模板必须一模一样"
    std::sort(pts.begin(), pts.end(), [](const Pt& a, const Pt& b) {
        if (a.mag != b.mag) return a.mag > b.mag;
        if (a.dy != b.dy) return a.dy < b.dy;
        return a.dx < b.dx;
    });

    int n = std::min(static_cast<int>(pts.size()), maxPoints);
    lv.Count = n;
    lv.Dx.resize(n);
    lv.Dy.resize(n);
    lv.Ux.resize(n);
    lv.Uy.resize(n);
    for (int i = 0; i < n; ++i) {
        lv.Dx[i] = pts[i].dx;
        lv.Dy[i] = pts[i].dy;
        lv.Ux[i] = pts[i].ux;
        lv.Uy[i] = pts[i].uy;
    }
    return lv;
}

void EdgeTemplate::rotate(const TplLevel& lv, double angleDeg,
                          std::vector<int>& ix, std::vector<int>& iy,
                          std::vector<float>& ux, std::vector<float>& uy) {
    double rad = angleDeg * 3.14159265358979323846 / 180.0;
    float cos = static_cast<float>(std::cos(rad));
    float sin = static_cast<float>(std::sin(rad));

    int n = lv.Count;
    ix.resize(n);
    iy.resize(n);
    ux.resize(n);
    uy.resize(n);

    for (int i = 0; i < n; ++i) {
        float dx = lv.Dx[i], dy = lv.Dy[i];
        // C# Math.Round 默认银行家舍入（midpoint to even），用 rint 对齐
        ix[i] = static_cast<int>(std::rint(dx * cos - dy * sin));
        iy[i] = static_cast<int>(std::rint(dx * sin + dy * cos));
        float tx = lv.Ux[i], ty = lv.Uy[i];
        ux[i] = tx * cos - ty * sin;
        uy[i] = tx * sin + ty * cos;
    }
}

void EdgeTemplate::bounds(const std::vector<int>& ix, const std::vector<int>& iy, int n,
                          int& minX, int& minY, int& maxX, int& maxY) {
    if (n <= 0) { minX = minY = maxX = maxY = 0; return; }
    minX = maxX = ix[0];
    minY = maxY = iy[0];
    for (int i = 1; i < n; ++i) {
        if (ix[i] < minX) minX = ix[i];
        if (ix[i] > maxX) maxX = ix[i];
        if (iy[i] < minY) minY = iy[i];
        if (iy[i] > maxY) maxY = iy[i];
    }
}

// ======================= JSON 持久化 =======================

std::string EdgeTemplate::to_json() const {
    std::ostringstream os;
    os << "{\n";
    os << "  \"RoiW\": " << RoiW << ",\n";
    os << "  \"RoiH\": " << RoiH << ",\n";
    os << "  \"TplCenterX\": " << fmt_float(TplCenterX, "%g") << ",\n";
    os << "  \"TplCenterY\": " << fmt_float(TplCenterY, "%g") << ",\n";
    os << "  \"Levels\": [\n";
    for (size_t li = 0; li < Levels.size(); ++li) {
        const TplLevel& lv = Levels[li];
        os << "    {\n";
        os << "      \"Level\": " << lv.Level << ",\n";
        os << "      \"W\": " << lv.W << ", \"H\": " << lv.H << ",\n";
        os << "      \"Cx\": " << fmt_float(lv.Cx, "%g") << ", \"Cy\": " << fmt_float(lv.Cy, "%g") << ",\n";
        os << "      \"Count\": " << lv.Count << ",\n";
        os << "      \"Dx\": ";
        json_write_float_array(os, lv.Dx, lv.Count);
        os << ",\n";
        os << "      \"Dy\": ";
        json_write_float_array(os, lv.Dy, lv.Count);
        os << ",\n";
        os << "      \"Ux\": ";
        json_write_float_array(os, lv.Ux, lv.Count);
        os << ",\n";
        os << "      \"Uy\": ";
        json_write_float_array(os, lv.Uy, lv.Count);
        os << "\n";
        os << "    }";
        if (li + 1 < Levels.size()) os << ',';
        os << '\n';
    }
    os << "  ],\n";
    os << "  \"BuildMs\": " << fmt_float(BuildMs, "%g");
    // 尾逗号：System.Text.Json 默认严格模式，"BuildMs": X, 后直接 } 会解析失败
    if (Mask != nullptr && !Mask->is_empty()) {
        os << ",\n  \"Mask\": {\n";
        os << "    \"W\": " << Mask->W << ", \"H\": " << Mask->H << ",\n";
        os << "    \"Rle\": \"" << Mask->Rle << "\",\n";
        os << "    \"Feather\": " << Mask->Feather << "\n";
        os << "  }";
    }
    os << "\n}";
    return os.str();
}

bool EdgeTemplate::from_json(const char* text, size_t len, EdgeTemplate& out, std::string& err) {
    JsonValue root;
    if (!json_parse(text, len, root, err)) return false;
    if (!root.is_object()) { err = "模板 JSON 根必须是对象"; return false; }

    out = EdgeTemplate();
    out.RoiW = root.find("RoiW") ? root.find("RoiW")->int_or(0) : 0;
    out.RoiH = root.find("RoiH") ? root.find("RoiH")->int_or(0) : 0;
    out.TplCenterX = root.find("TplCenterX") ? static_cast<float>(root.find("TplCenterX")->num_or(0)) : 0.0f;
    out.TplCenterY = root.find("TplCenterY") ? static_cast<float>(root.find("TplCenterY")->num_or(0)) : 0.0f;
    out.BuildMs = root.find("BuildMs") ? root.find("BuildMs")->num_or(0) : 0;

    if (const JsonValue* mask = root.find("Mask"); mask != nullptr && mask->is_object()) {
        auto m = std::make_shared<TemplateMask>();
        m->W = mask->find("W") ? mask->find("W")->int_or(0) : 0;
        m->H = mask->find("H") ? mask->find("H")->int_or(0) : 0;
        m->Rle = mask->find("Rle") ? mask->find("Rle")->str_or("") : "";
        m->Feather = mask->find("Feather") ? mask->find("Feather")->int_or(1) : 1;
        m->sanitize();
        if (!m->is_empty()) out.Mask = m;
    }

    if (const JsonValue* levels = root.find("Levels"); levels != nullptr && levels->is_array()) {
        for (const JsonValue& jv : levels->arr) {
            if (!jv.is_object()) continue;
            TplLevel lv;
            lv.Level = jv.find("Level") ? jv.find("Level")->int_or(0) : 0;
            lv.W = jv.find("W") ? jv.find("W")->int_or(0) : 0;
            lv.H = jv.find("H") ? jv.find("H")->int_or(0) : 0;
            lv.Cx = jv.find("Cx") ? static_cast<float>(jv.find("Cx")->num_or(0)) : 0.0f;
            lv.Cy = jv.find("Cy") ? static_cast<float>(jv.find("Cy")->num_or(0)) : 0.0f;
            lv.Count = jv.find("Count") ? jv.find("Count")->int_or(0) : 0;

            auto grab = [&jv](const char* key, std::vector<float>& v) {
                if (const JsonValue* a = jv.find(key); a != nullptr && a->is_array()) {
                    v.resize(a->arr.size());
                    for (size_t i = 0; i < a->arr.size(); ++i)
                        v[i] = static_cast<float>(a->arr[i].num_or(0));
                }
            };
            grab("Dx", lv.Dx);
            grab("Dy", lv.Dy);
            grab("Ux", lv.Ux);
            grab("Uy", lv.Uy);

            // 校正反序列化数据：Count 与实际数组长度对齐，宁可少几个点也不让越界
            size_t m2 = std::min({lv.Dx.size(), lv.Dy.size(), lv.Ux.size(), lv.Uy.size()});
            lv.Count = std::clamp(lv.Count, 0, static_cast<int>(m2));
            if (!out.Levels.empty() && lv.Count == 0) continue;   // 跳过中段空层
            out.Levels.push_back(std::move(lv));
        }
    }
    // 截到最后一段有效层（空层夹在中间会让 Match 提前 break 丢层）
    while (!out.Levels.empty() && out.Levels.back().Count == 0)
        out.Levels.pop_back();
    return true;
}

} // namespace edge
