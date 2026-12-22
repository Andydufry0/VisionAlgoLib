# VisionAlgoLib

工业 2D 机器视觉**算子开发与验证规程**（skill），供智能体按固定流程从零实现工业级算子。

> 本仓库的主体就是这个 skill。**完整可编译的参考实现（101 个算子）在 [`full-project` 分支](../../tree/full-project)**。

## 这是什么

一份被实测磨出来的算子开发规程，不是大纲。它规定了从调研选型到交付验收的每一步，以及每一步的判定阈值：

- 怎么对标 Halcon / VisionPro 的公开方案，怎么选型
- 三层测试怎么分层（L1 接口 / L2 参数 / L3 精度），每层断言什么
- 精度怎么定档（A ≤0.1px / B 0.1~0.5px / C ≤1px 硬底线）
- 性能怎么测才可信（三同原则、预热次数、线程数跟随物理核）
- 优化纪律（profile 先行、提速白名单/黑名单、等价变换必须逐像素比对证明）
- 暴力测试（参数极值、随机 fuzz、反复调用、线程数扫描）
- 「能不能上产线」必须怎么回答（能直接用 / 有条件 / 不能用 三段式）

## 怎么用

把 [VisionAlgoLib_SKILL.md](VisionAlgoLib_SKILL.md) 放进智能体的 skills 目录，或直接让智能体读取该文件，即可按其流程执行算子开发任务。

触发方式：对话中说「用 VisionAlgoLib 做一个 XX 算子」或提出定位、匹配、测量、缺陷、Blob、卡尺、边缘等算子需求。

## 参考实现

`full-project` 分支包含 101 个 C ABI 算子的完整实现（边缘、卡尺、Blob、阈值、模板匹配、2D 变换、OCR、二维码），克隆后只需安装 OpenCV 即可编译：

```powershell
git clone -b full-project https://github.com/Andydufry0/VisionAlgoLib.git
cd VisionAlgoLib
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DOpenCV_DIR="<你的OpenCV>/build"
cmake --build build --config Release
```

该分支同时包含 `validation/` 目录：skill 验证过程中用来暴露流程缺口的探针算子实现（卡尺边缘对、NCC 模板匹配、亚像素边缘、最小外接矩形、局部阈值、圆拟合、Blob）。

## 这套规程是怎么来的

skill 不是一次写成的，而是「写算子 → 暴露缺口 → 回写条款」循环出来的。三个批次共 8 个算子、约 160 项断言、若干轮提速与暴力测试，每轮都把踩到的坑固化成了条款，例如：

| 踩过的坑 | 固化成的条款 |
|---|---|
| 合成图坐标约定用 `[c, c+1)`，真值整体偏 0.5 px | §10.8 坐标约定 |
| 把金字塔当「歪门邪道」默认关掉，交付慢 3.6 倍 | §10.4 模板匹配默认 auto |
| 用「缩小 ROI」当提速手段（改变问题规模，不是优化） | §10.5 ROI 是业务域 |
| 线程数写死 4~6，8/16 核机器浪费一半算力 | §10.12 跟随物理核 |
| 用 RSS 判内存泄漏、不预热就取基线 | §13.9 判据改为私有提交 + 预热 |
| 只做功能测试，单行图采样索引 -1 直接崩溃 | §13.9 暴力测试必做 |

## 目录

```
VisionAlgoLib/
├─ README.md                  本文件
└─ VisionAlgoLib_SKILL.md     算子开发与验证规程（完整正文）
```
