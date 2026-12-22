#include "template_mask.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace edge {

TemplateMask TemplateMask::full(int w, int h, int feather) {
    TemplateMask m;
    m.W = std::max(0, w);
    m.H = std::max(0, h);
    m.Rle = "0," + std::to_string(std::max(0, w) * std::max(0, h));
    m.Feather = feather;
    return m;
}

std::string TemplateMask::encode(int w, int h, const std::uint8_t* bits) {
    long long n = static_cast<long long>(std::max(0, w)) * std::max(0, h);
    if (n <= 0) return "";
    std::ostringstream sb;
    int cur = 0;
    long long cnt = 0;
    for (long long i = 0; i < n; ++i) {
        int v = (bits != nullptr && i < static_cast<long long>(w) * h && bits[i] != 0) ? 1 : 0;
        if (v == cur) { ++cnt; continue; }
        sb << cnt << ',';
        cur = v;
        cnt = 1;
    }
    sb << cnt;
    return sb.str();
}

TemplateMask TemplateMask::from_bits(int w, int h, const std::uint8_t* bits, int feather) {
    TemplateMask m;
    m.W = std::max(0, w);
    m.H = std::max(0, h);
    m.Rle = encode(w, h, bits);
    m.Feather = feather;
    return m;
}

std::vector<std::uint8_t> TemplateMask::decode() const {
    int n = total();
    std::vector<std::uint8_t> bits(static_cast<size_t>(n), 1);
    if (n == 0) return bits;
    if (Rle.empty() || Rle.find_first_not_of(" \t\r\n") == std::string::npos) return bits;

    int pos = 0, cur = 0;
    size_t start = 0;
    while (start <= Rle.size() && pos < n) {
        size_t comma = Rle.find(',', start);
        size_t end = (comma == std::string::npos) ? Rle.size() : comma;
        std::string token = Rle.substr(start, end - start);
        char* e = nullptr;
        long len = std::strtol(token.c_str(), &e, 10);
        if (e == token.c_str() || len < 0)
            return std::vector<std::uint8_t>(static_cast<size_t>(n), 1); // 脏数据：整张按保留
        if (len > n - pos) len = n - pos;
        if (cur == 0)
            std::memset(bits.data() + pos, 0, static_cast<size_t>(len));
        pos += static_cast<int>(len);
        cur ^= 1;
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return bits;
}

int TemplateMask::ignored_count() const {
    int n = total();
    if (n == 0 || Rle.empty()) return 0;

    int pos = 0, cur = 0, ignored = 0;
    size_t start = 0;
    while (start <= Rle.size() && pos < n) {
        size_t comma = Rle.find(',', start);
        size_t end = (comma == std::string::npos) ? Rle.size() : comma;
        std::string token = Rle.substr(start, end - start);
        char* e = nullptr;
        long len = std::strtol(token.c_str(), &e, 10);
        if (e == token.c_str() || len < 0) return 0;
        if (len > n - pos) len = n - pos;
        if (cur == 0) ignored += static_cast<int>(len);
        pos += static_cast<int>(len);
        cur ^= 1;
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return ignored;
}

double TemplateMask::ignored_ratio() const {
    int n = total();
    return n <= 0 ? 0.0 : static_cast<double>(ignored_count()) / n;
}

void TemplateMask::sanitize() {
    if (W <= 0 || H <= 0 || Rle.empty() || total() > 64'000'000) {
        W = 0; H = 0; Rle.clear();
        return;
    }
    if (Feather < 0) Feather = 0;
    if (Feather > 8) Feather = 8;
    // 编码长度上限：正常掩膜几万像素也就几百段，超过 4 倍像素数说明数据是坏的
    if (static_cast<long long>(Rle.size()) > static_cast<long long>(total()) * 4 + 64) {
        W = 0; H = 0; Rle.clear();
    }
}

void TemplateMask::erode(std::uint8_t* bits, int w, int h, int rad) {
    if (bits == nullptr || rad <= 0 || w <= 0 || h <= 0) return;
    int n = w * h;
    if (n <= 0) return;

    // 用临时缓冲而不是原地来回扫：腐蚀取邻域最小值，原地扫会让收缩量
    // 沿扫描方向累积（一张图左右两边收得不一样多）
    std::vector<std::uint8_t> src(bits, bits + n);
    std::vector<std::uint8_t> dst(n);

    for (int r = 0; r < rad; ++r) {
        std::memcpy(dst.data(), src.data(), static_cast<size_t>(n));
        for (int y = 0; y < h; ++y) {
            int row = y * w;
            int up = y > 0 ? row - w : row;
            int dn = y < h - 1 ? row + w : row;
            for (int x = 0; x < w; ++x) {
                if (src[row + x] == 0) continue;
                int l = x > 0 ? x - 1 : x;
                int rr = x < w - 1 ? x + 1 : x;
                // 3×3 邻域里有任何一个被忽略 → 本点也判为忽略
                if (src[up + l] == 0 || src[up + x] == 0 || src[up + rr] == 0 ||
                    src[row + l] == 0 || src[row + rr] == 0 ||
                    src[dn + l] == 0 || src[dn + x] == 0 || src[dn + rr] == 0)
                    dst[row + x] = 0;
            }
        }
        std::memcpy(src.data(), dst.data(), static_cast<size_t>(n));
    }
    std::memcpy(bits, src.data(), static_cast<size_t>(n));
}

void TemplateMask::downsample2(const std::uint8_t* bits, int w, int h,
                               std::vector<std::uint8_t>& dst, int& ow, int& oh) {
    ow = std::max(1, w >> 1);
    oh = std::max(1, h >> 1);
    dst.assign(static_cast<size_t>(ow) * oh, 0);
    if (bits == nullptr || w <= 0 || h <= 0) {
        std::fill(dst.begin(), dst.end(), 1);
        return;
    }

    // 规则必须用「2×2 四个全保留才算保留」（逻辑与，不是平均）：
    // 粗层一个像素代表原图 2×2 的区域，只要有一个被用户遮住，粗层这个点就不该带分
    for (int y = 0; y < oh; ++y) {
        int y0 = y * 2;
        int r0 = y0 * w;
        int r1 = (y0 + 1 < h) ? r0 + w : r0;
        int di = y * ow;
        for (int x = 0; x < ow; ++x) {
            int x0 = x * 2;
            int x1 = (x0 + 1 < w) ? x0 + 1 : x0;
            std::uint8_t v = 1;
            if (r0 + x0 >= w * h || bits[r0 + x0] == 0) v = 0;
            else if (r0 + x1 >= w * h || bits[r0 + x1] == 0) v = 0;
            else if (r1 + x0 >= w * h || bits[r1 + x0] == 0) v = 0;
            else if (r1 + x1 >= w * h || bits[r1 + x1] == 0) v = 0;
            dst[di + x] = v;
        }
    }
}

void TemplateMask::fill_polygon(const std::vector<std::pair<float, float>>& pts,
                                std::uint8_t value, std::uint8_t* bits, int w, int h) {
    if (bits == nullptr || pts.size() < 3 || w <= 0 || h <= 0) return;

    float minY = 3.4e38f, maxY = -3.4e38f;
    for (const auto& p : pts) {
        float x = p.first, y = p.second;
        if (!std::isfinite(x) || !std::isfinite(y)) return;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
    }
    int y0 = std::max(0, static_cast<int>(std::floor(minY)));
    int y1 = std::min(h - 1, static_cast<int>(std::ceil(maxY)));
    if (y1 < y0) return;

    std::vector<float> xs;
    for (int y = y0; y <= y1; ++y) {
        float cy = y + 0.5f;
        xs.clear();
        // 半开区间判定：顶点正好压在扫描线上时只算一次
        for (size_t i = 0, j = pts.size() - 1; i < pts.size(); j = i++) {
            float ay = pts[j].second, by = pts[i].second;
            if ((ay <= cy) == (by <= cy)) continue;
            float dy = by - ay;
            if (std::fabs(dy) < 1e-9f) continue;
            float t = (cy - ay) / dy;
            xs.push_back(pts[j].first + t * (pts[i].first - pts[j].first));
        }
        if (xs.size() < 2) continue;
        std::sort(xs.begin(), xs.end());

        int row = y * w;
        for (size_t k = 0; k + 1 < xs.size(); k += 2) {
            int xa = static_cast<int>(std::ceil(xs[k] - 0.5f));
            int xb = static_cast<int>(std::floor(xs[k + 1] - 0.5f));
            if (xa < 0) xa = 0;
            if (xb > w - 1) xb = w - 1;
            for (int x = xa; x <= xb; ++x) bits[row + x] = value;
        }
    }
}

void TemplateMask::apply_margin(std::uint8_t* bits, int w, int h, int margin) {
    if (bits == nullptr || margin <= 0 || w <= 0 || h <= 0) return;
    int m = std::min(margin, std::min(w, h) / 2);   // 防止把整块吃光
    for (int y = 0; y < h; ++y) {
        int row = y * w;
        if (y < m || y >= h - m) {
            for (int x = 0; x < w; ++x) bits[row + x] = 0;
            continue;
        }
        for (int x = 0; x < m; ++x) { bits[row + x] = 0; bits[row + w - 1 - x] = 0; }
    }
}

} // namespace edge
