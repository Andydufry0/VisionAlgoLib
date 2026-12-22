# VisionAlgoLib — 完整项目（full-project 分支）

工业 2D 机器视觉算法库的**完整实现**：101 个 C ABI 算子 + C++ 封装 + C# 绑定 + 示例 + 第三方依赖，克隆后只需安装 OpenCV 即可编译。

> **本仓库的 main 分支只放 skill**（算子开发与验证规程），用于分发给智能体按规程开发算子。
> 完整可编译项目在本 `full-project` 分支。
>
> 只想拿 skill：`git clone https://github.com/Andydufry0/VisionAlgoLib.git`（默认 main）
> 要完整项目：`git clone -b full-project https://github.com/Andydufry0/VisionAlgoLib.git`

## 快速开始

前置：VS2022（含 C++ 工具链）+ CMake 3.20+ + OpenCV 4.x + **可访问 GitHub**（首次配置会下载依赖）。

```powershell
git clone -b full-project https://github.com/Andydufry0/VisionAlgoLib.git
cd VisionAlgoLib
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DOpenCV_DIR="<你的OpenCV>/build"
cmake --build build --config Release
```

产物：`build/Release/VisionDiscover_AI.dll`（101 个导出函数）。

首次 `cmake` 配置会自动下载两个第三方依赖（约 4 分钟，一次性，之后缓存在 `build/_deps`）：

| 依赖 | 锁定版本 | 用途 |
|---|---|---|
| [zxing-cpp](https://github.com/zxing-cpp/zxing-cpp) | `v3.2.1` | 二维码解码 |
| [VisionDiscovery_2d](https://github.com/Andydufry0/VisionDiscovery_2d) 的 `EdgeMatchCpp` | 提交 `1b5ba35` | 形状模板匹配 |

仓库里**不保存任何第三方源码**，只有上面这两行版本号。升级依赖改 `CMakeLists.txt` 里的
`VISIONDISCOVER_AI_ZXING_TAG` / `VISIONDISCOVER_AI_EDGE_MATCH_TAG` 即可。

**离线 / 内网环境**：把依赖源码放到 `third_party/zxing-cpp` 与 `third_party/visiondiscovery2d/EdgeMatchCpp`（CMake 检测到就优先用本地），或用 `-DVISIONDISCOVER_AI_FETCH_DEPS=OFF` 关闭自动下载（对应算子编译为桩实现）。

## 目录结构

```
VisionAlgoLib/
├─ include/
│  ├─ VisionDiscover_AI.h          C 接口契约（101 个导出函数 + 状态码 + 缩写词典）
│  └─ VisionDiscover_AI.hpp        C++ RAII 封装（header-only）
├─ core/                           内部基础设施（句柄/错误/类型/坐标）
├─ operators/                      29 个算子目录，逐算子分文件
├─ bindings/csharp/                C# P/Invoke 转接口 + demo
├─ examples/                       C++ 调用示例
├─ docs/                           接口说明、各算子优化报告
├─ validation/                     skill 验证用的探针算子实现
├─ VisionAlgoLib_SKILL.md          算子开发与验证规程（与 main 分支同一份）
└─ CMakeLists.txt                  含第三方依赖的版本锁定
```

> `third_party/` 不在仓库中，由 CMake 按版本自动下载（见上）。

## 算子覆盖（101 个导出函数 / 29 个源文件）

| 类别 | 内容 |
|---|---|
| 图像 IO / 算术 | 读图、尺寸、类型转换、加减乘、绝对差、取反、缩放、裁剪、镜像、旋转 |
| 滤波 / 增强 | 高斯、均值、中值、强调、直方图均衡 |
| 阈值 / 区域 | 区间阈值、局部阈值、矩形/旋转矩形/圆/点集构造、连通域、选择、并交集差、形状变换、填充、形状筛选 |
| 形态学 | 矩形/圆形结构元的腐蚀、膨胀、开、闭 |
| 区域特征 | 面积质心、最小外接正矩形、最小外接旋转矩形 |
| 卡尺测量 | 创建测量矩形、单边缘提取、边缘对提取 |
| 轮廓与拟合 | 亚像素边缘轮廓、直线拟合、圆拟合 |
| 2D 变换 | 单位/平移/旋转/缩放/复合矩阵、刚体/相似/投影拟合、图像/区域/轮廓仿射与投影变换 |
| 模板匹配 | 形状模板创建与查找（EdgeMatchCpp 内核） |
| 识别 | OCR（PaddleOCR）、二维码（zxing-cpp） |

## OCR 运行依赖（编译不需要）

Paddle 推理库与 OCR 模型体积过大，未纳入仓库：

| 文件 | 大小 | 放哪 |
|---|---|---|
| `paddle_inference.dll` 等运行库 | ~115 MB | 见 Releases 页的 `paddle-runtime` 附件 |
| `models/`（det / rec / rec_int8 / rec_en） | ~38 MB | 见 Releases 页的 `ocr-models` 附件 |

OCR 算子编译时会自动检测 Paddle 头文件：找不到就编译为桩实现，不影响其余算子。
要启用，配置时加 `-DVISIONDISCOVER_AI_PADDLE_ROOT=<paddle根目录>`。

## 开发与验证规程

算子开发、三层测试、性能口径、工业验收与暴力测试的完整规程见
**[VisionAlgoLib_SKILL.md](VisionAlgoLib_SKILL.md)**。
