# SciVector V55 使用指南

[返回首页](README.md) · [English](USAGE_EN.md) · [使用许可](LICENSE) · [模型说明](MODEL_CARD.md)

先用自带的三支试管跑一遍。成功的标志是生成了能单独打开的 **`out/demo/v55.svg`**。只想看成品可以直接打开[参考 SVG](examples/expected.svg)。

## 1　准备环境

下列步骤适用于 Apple Silicon Mac。在「终端」里逐段执行，某一步报错时先停在该步。需要 Python 3.12、Node.js 20.9 或更新版本、npm、Rust、Cargo 和系统编译工具。下面用 uv 管理 Python，首次安装可能联网。安装完成后转换只在本机运行。

```sh
uv --version
node --version
npm --version
rustc --version
cargo --version
```

如果某项显示 `command not found`，可从 [uv](https://docs.astral.sh/uv/)、[Node.js](https://nodejs.org/) 或 [Rust](https://www.rust-lang.org/tools/install) 安装缺少的工具，再重新打开终端。macOS 提示缺少链接器时，先运行 `xcode-select --install` 完成系统编译工具安装。已有 Python 3.12 且习惯用 pip 的用户可跳过 uv，见第 3 步。

## 2　校验并合并两份压缩包

从[本版发布页](https://github.com/laurasidhu831-ux/SciVector-V55/releases/tag/v55-preview.1)下载三个附件。请使用名称如下的文件，GitHub 自动打包的源码缺少权重。

在同一文件夹放好可信的 `SciVector-V55-source.zip`、`SciVector-V55-weights.zip` 和同一批的 `SHA256SUMS`。先不要双击解压。打开终端，输入 `cd` 和一个空格，把这个文件夹拖入终端，按回车。

```sh
shasum -a 256 -c SHA256SUMS
```

仅当上述两个 ZIP 各显示一次 `OK` 且没有其他异常时继续。摘要能核对文件是否一致，清单本身也需要来自可信来源。遇到不同版本或校验失败，请重新取得匹配文件。

```sh
mkdir SciVector-clean &&
unzip -q SciVector-V55-source.zip -d SciVector-clean &&
unzip -qn SciVector-V55-weights.zip -d SciVector-clean &&
cd SciVector-clean/SciVector-V55
```

两包共享目录结构，模型必须保留各自的子目录。最后应能在当前文件夹看到 `v55.py` 和 `weights.json`。如果 `SciVector-clean` 已存在，请保留原文件，换一个全新的父目录重试。

## 3　安装与自检

推荐用 uv。它可以单独找到或安装 Python 3.12，系统的 `python3` 可以是其他版本。

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip check
```

若系统已有 `python3.12` 且未使用 uv，改用下列命令。两种安装方式选一种。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

两种方式都要继续完成渲染依赖和 Rust 核心的安装。

```sh
npm ci --no-audit --no-fund
cargo build --manifest-path rust/Cargo.toml --release --locked
python v55.py --check
```

看到 `Verified 16 weights, Rust binary and rendering dependencies.` 就可以运行示例。以后重新打开终端，进入含 `v55.py` 的文件夹，执行 `source .venv/bin/activate` 即可。

## 4　先跑示例，再换自己的图

```sh
python v55.py examples/demo.png out/demo
```

运行时会生成两份底稿，再逐轮筛选。等命令结束，用访达打开 `out/demo/v55.svg`，也可以在终端运行 `open out/demo/v55.svg`。应看到三支试管。放大核对管口、液面和细线，在矢量编辑器中点选一段路径改色，再另存副本。

| [示例 PNG](examples/demo.png) | [参考 SVG](examples/expected.svg) |
| :---: | :---: |
| ![三支试管的位图](examples/demo.png) | ![三支试管的矢量输出](examples/expected.svg) |

把自己的单张 8 位 PNG 放在 `v55.py` 旁边，替换下方引号里的文件名。路径有空格时保留引号。第二个参数必须是**尚不存在的输出目录**，不需要先创建。

```sh
python v55.py "my figure.png" out/figure
```

成品为 `out/figure/v55.svg`。再次转换可用 `out/another`。输入文件保持不变，透明区域会合成白底。不会恢复原始图层。

**只分享经核对且有权分享的成品 SVG。** 输出目录可能包含 `src.png`、两份底稿和带本机路径的诊断记录，即便运行失败也可能留下文件。不要整目录发送。

**V55 不支持把图片中的文字直接转换为可编辑文本。** 已有文字可能被描成路径。请先转换无字稿，再在矢量编辑器中添加可编辑标注。

V55 会根据画面拟合纯色、线性渐变和径向渐变。大面积连续渐变可能出现色带、接缝或高光偏移。密集颗粒、交叉细线和复杂纹理会增加计算量，建议放大检查连接处和小孔。

## 速度和内存

默认设置会在同一次转换中复用相同的计算。两轮仍分别运行各自的模型。对不超过 2,097,152 像素的图片，在多核机器上最多同时生成两份 Rust 候选。较大的图会依次生成候选。转换时如有内存压力，可用下面的命令强制依次计算。

```sh
SCIVECTOR_RUST_WORKERS=1 python v55.py "my figure.png" out/serial
```

[三张图的完整实测及复核方法](PERFORMANCE.md)列出了本机耗时。复杂插画仍可能需要几分钟。当前版本暂不支持原生 Windows。

## 生物机制图示例

[膜通道](assets/channel/source.png) · [囊泡渐变](assets/gradient/source.png) · [分泌通路](assets/network/source.png)。这些无字稿由 AI 生成，用来演示图形转换。可在源码目录运行下列命令，用矢量编辑器对照[随附成品](assets/gradient/v55.svg)检查右下方的细接缝。

```sh
python v55.py assets/gradient/source.png out/vesicle
```

## 常见问题

| 看到的提示或现象 | 应该怎么做 |
| --- | --- |
| `Missing …` 或 `Weight checksum mismatch` | 只解压源码无法推理。核对两包版本与摘要，按第 2 步解压到空目录。不要把模型集中移动到一个目录 |
| `Install Node.js and run npm ci` 或提示构建 Rust | 在 `v55.py` 所在目录重做第 3 步的对应命令，确认 Node.js 版本并检查构建日志 |
| `ModuleNotFoundError` | 确认已激活项目的 `.venv`，执行 `python --version` 应显示 3.12，再检查依赖 |
| `The input must exist and the output directory must be new` | 检查输入路径，保留旧结果，为本次指定一个新输出目录 |
| `Use an 8-bit PNG` | 用图像编辑器另存为 8 位 RGB 或 RGBA PNG。只改扩展名不会改变格式 |
| `PRIVACY GUARDRAIL BLOCKED` | 停止处理，核查材料和路径是否涉及保密内容。部分普通名称如 `out/demo12` 也可能被误判。请用自绘示例报告现象，勿绕过检查或发送原稿 |
| 看到高光斑、断线或小孔消失 | 对照原图逐处检查，在编辑器中调整有误的路径。不要用转换结果做定量测量 |

## 开发者复验

```sh
cargo test --manifest-path rust/Cargo.toml --locked
python tests/test_speed.py
python tests/smoke.py
```

测试会在临时目录检查画布、图形结构、15 轮记录和已有结果保护。同一环境下可运行 `python tests/smoke.py --exact` 比较参考 SVG 的每个字节。跨平台和渲染库版本可能导致差异。

反馈问题时给出系统与芯片、工具版本、失败步骤、去除路径后的报错，以及示例能否复现。请勿提交实际项目图、训练材料或完整日志。[许可及商用问题](USE_POLICY.md)
