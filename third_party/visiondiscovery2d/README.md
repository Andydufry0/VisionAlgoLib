# VisionDiscovery

节点式机器视觉流程编辑器（Windows 桌面，C# / .NET 8 / WinForms）。
把图像源、模板匹配、OCR、颜色/区域算子等拖到画布上连线，即可搭出一条检测流程；
带结果图显示、日志、通讯（TCP/串口）、相机管理与运行控制。

## 解决方案结构

| 工程 | 说明 |
| --- | --- |
| `Vision-Discovery` | 主程序：节点编辑器、算子、图像显示、运行控制、相机接入 |
| `ST.Library.UI` | 节点编辑器内核（节点/连接/画布/属性面板） |
| `ShapeView` | 图形交互控件（模板编辑器等基于它做拖拽绘制） |
| `CommTool` | 通讯服务（TCP 服务端/客户端、串口），供上位机对接 |
| `lib` | 海康 MVS SDK 的 .Net 托管接口库 `MvCameraControl.Net.dll` |

## 环境要求

- Windows 10/11 x64
- .NET 8 SDK
- Visual Studio 2022（可选，用 `dotnet` 命令行也能编译）
- 海康 MVS 客户端（可选，只有用海康相机时才需要；`MvCameraControl.dll` 原生库由它安装到系统）

## 编译

```bash
git clone https://github.com/Andydufry0/VisionDiscovery_2d.git
cd VisionDiscovery_2d
dotnet build VisionDiscovery_1.0.sln -c Debug
```

首次编译需要联网还原 NuGet 包：

- OpenCvSharp4 / OpenCvSharp4.runtime.win（图像处理）
- PaddleOCRSharp（OCR，Paddle 原生库由 `CopyPaddleNative` 目标自动拷到输出目录）
- ZXing.Net（条码/二维码）
- System.Drawing.Common、System.IO.Ports

> `bin/`、`obj/` 不入版本库（含数百 MB 的原生运行库），clone 后编译会自动生成。

## 目录速览（主工程）

```
Vision-Discovery/
├── Nodes_2d/        算子节点（图像源、模板匹配、OCR、颜色、区域…）
├── Edge-Match/      模板匹配内核（金字塔梯度匹配、掩膜、模板存储）
├── Camera/          相机接入（海康 / USB UVC）
├── BaseControl/     节点菜单、结果面板、日志
├── Shared/          共享状态、显示调度
├── FindFit/         轨迹 / 拟合
└── NodesEdit/       节点属性编辑器
```

## 分支

- `main`：项目主线（本分支，完整解决方案）
- `cpp-edge-match-algorithm`：**边缘模板匹配算法的 C++17 独立实现**（从 `Vision-Discovery/Edge-Match/` 的 C# 内核逐行移植，含金字塔梯度匹配、AVX2 加速、亚像素收敛与基准测试工具；与 C# 版结果逐位一致、速度快约 2 倍，纯算法库、不依赖主程序，可单独集成）
