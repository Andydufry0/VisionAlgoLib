# VisionAlgoLib

工业 2D 机器视觉**算子开发与验证规程**（skill），供智能体按固定流程从零实现工业级算子。

> 本仓库的主体就是这个 skill。**`main` 只保留 Python 版规程；C++ 版规程与完整可编译的参考实现（101 个算子）都在 [`full-project` 分支](../../tree/full-project)**。

## 这是什么

一份被实测磨出来的算子开发规程，不是大纲。它规定了从调研选型到交付验收的每一步，以及每一步的判定阈值：

- 怎么对标 Halcon / VisionPro 的公开方案，怎么选型
- 三层测试怎么分层（L1 接口 / L2 参数 / L3 精度），每层断言什么
- 精度怎么定档（A ≤0.1px / B 0.1~0.5px / C ≤1px 硬底线）
- 性能怎么测才可信（三同原则、预热次数、线程数跟随物理核）
- 优化纪律（profile 先行、提速白名单/黑名单、等价变换必须逐像素比对证明）
- 暴力测试（参数极值、随机 fuzz、反复调用、线程数扫描）
- 过程怎么看得见（每轮 1 张合成诊断图，内联回显在对话里，不弹窗、不写本机文件）
- 「能不能上产线」必须怎么回答（能直接用 / 有条件 / 不能用 三段式）

## 怎么用

`main` 分支提供 **Python 版 skill**：

| 文件 | 适用环境 | 流程 |
|---|---|---|
| [VisionAlgoLib-Py_SKILL.md](VisionAlgoLib-Py_SKILL.md) | **只有 Python + OpenCV**（如 Google Gemini 网页版、在线沙箱） | 先用 Python 完成编写/改错/测试/优化，通过门禁 G1~G7 后，再按映射表转成 C++ 交付 |

**C++ 版 skill（`VisionAlgoLib_SKILL.md`）随源代码一起放在 [`full-project` 分支](../../tree/full-project)**，适用于有 C++ 编译环境（VS2022 + CMake + OpenCV）的场景：直接用 C++ 实现算子，三层测试 + 性能 + 暴力测试一次到位。

把对应文件的全文喂给智能体（放进 skills 目录，或作为附件/粘贴），即可按其流程执行。

触发方式：对话中说「用 VisionAlgoLib 做一个 XX 算子」或「用 VisionAlgoLib-Py 做一个 XX 算子」，或直接提出定位、匹配、测量、缺陷、Blob、卡尺、边缘等算子需求。

## 两份 skill 的区别

`VisionAlgoLib_SKILL.md`（`full-project` 分支）假定手上有编译器，所以优化手段以「profile → 改 C++ 写法」为主（行指针、SIMD、并行分块）。

`VisionAlgoLib-Py_SKILL.md`（本分支）假定没有编译器，因此规定：

- **一切验证都在 Python 里完成**——写代码、改代码、跑测试、profile、优化、回归，全部在沙箱内迭代到达标；
- 门禁 **G1~G7**（三层测试全绿、精度达档、性能达标、暴力测试通过、无内存增长、稳定性零漂移、参数与基准已冻结）全过，才允许转 C++；
- 三条红线：Python 没跑通不许输出 C++、不许把测试或优化推到 C++ 阶段、不许跳过暴力测试；
- Python 侧的核心纪律是**禁止逐像素循环**（实测 1080P 局部极大：向量化 4.14 ms vs 双层循环 271.96 ms，差 66×）；
- **过程可视化**：每轮出 1 张合成诊断图（基准自检 / 检出叠加 / 残差分布 / 失败特写 / 性能对照 / 结论卡），只用 `matplotlib.use("Agg")` 内联回显在对话中，**不弹窗、不写本地文件**；环境不支持回显时降级为数值 + ASCII 残差条，且图只作佐证、判据仍是数值；
- 转 C++ 时按 §8 的映射表逐函数翻译，并对坐标、分数、布尔掩码做逐值交叉验证。

## 参考实现

`full-project` 分支包含 101 个 C ABI 算子的完整实现（边缘、卡尺、Blob、阈值、模板匹配、2D 变换、OCR、二维码），以及 C++ 版 skill `VisionAlgoLib_SKILL.md`；克隆后只需安装 OpenCV 即可编译：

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
├─ README.md                       本文件
└─ VisionAlgoLib-Py_SKILL.md       Python 版规程（只有 Python 环境时用，达标后转 C++）
```

C++ 版规程 `VisionAlgoLib_SKILL.md` 已随源代码移到 [`full-project` 分支](../../tree/full-project)。
