# SciVector V55

[English](README.en.md) · [下载本版](https://github.com/laurasidhu831-ux/SciVector-V55/releases/tag/v55-preview.1) · [安装与使用](USAGE_CN.md) · [性能实测](PERFORMANCE.md) · [模型说明](MODEL_CARD.md) · [许可问答](USE_POLICY.md)

把科研插画从 PNG 转成可编辑的 SVG。神经网络估计边界、细线和明暗，几何算法重建路径、纯色填充和渐变。转换在本机运行，安装完成后不需要在线接口。

**源码与推理权重仅供非商业使用。** 商业用途须事先另获相应权利人书面授权。详见[许可全文](LICENSE)。

## 先看转换效果

| 无字 PNG 原图 | V55 生成的 SVG |
| :---: | :---: |
| [![膜通道原图](assets/channel/source.png)](assets/channel/source.png) | [![膜通道矢量结果](assets/channel/v55.svg)](assets/channel/v55.svg) |
| [膜通道与跨膜运输 · PNG](assets/channel/source.png) | [膜通道与跨膜运输 · SVG](assets/channel/v55.svg) |
| [![囊泡原图](assets/gradient/source.png)](assets/gradient/source.png) | [![囊泡矢量结果](assets/gradient/v55.svg)](assets/gradient/v55.svg) |
| [囊泡的连续明暗 · PNG](assets/gradient/source.png) | [囊泡的连续明暗 · SVG](assets/gradient/v55.svg) |
| [![分泌通路原图](assets/network/source.png)](assets/network/source.png) | [![分泌通路矢量结果](assets/network/v55.svg)](assets/network/v55.svg) |
| [分泌通路中的密集细节 · PNG](assets/network/source.png) | [分泌通路中的密集细节 · SVG](assets/network/v55.svg) |

三张原图均由 AI 生成，仅用于展示转换效果。可下载[中英文离线对照页](https://github.com/laurasidhu831-ux/SciVector-V55/releases/download/v55-preview.1/SciVector-V55-comparison.html)，在浏览器中打开，拖动分界线比较原图和矢量图。

- **膜通道**　通道轮廓和成对的波浪线保留下来，青绿色圆形里的浅色纹理变淡，个别轮廓交接处变粗。
- **囊泡渐变**　左上方亮区的过渡较平滑，右下方两颗红球之间的深蓝底色上仍有细接缝。
- **分泌通路**　右侧开口和箭头仍可辨认，青色膜上的短线粗细和间距有变化，部分红色膜片的高光呈现分层。

**不支持把图中文字直接转换为可编辑文本。** 已有文字可能变成图形路径。建议先转无字稿，再用矢量编辑器添加标注。大面积连续渐变、多重高光、复杂纹理和交叉细线仍是难点。请对照原图核查重要结构，勿据此进行定量测量。

## 开始使用

本版在 Apple Silicon Mac 上验证过，暂不支持原生 Windows。需 Python 3.12、Node.js、npm 和 Rust。先下载同一批次的三个文件。

| 文件 | 内容 |
| --- | --- |
| [SciVector-V55-source.zip](https://github.com/laurasidhu831-ux/SciVector-V55/releases/download/v55-preview.1/SciVector-V55-source.zip) | 源码、安装文档、测试和三组机制图 |
| [SciVector-V55-weights.zip](https://github.com/laurasidhu831-ux/SciVector-V55/releases/download/v55-preview.1/SciVector-V55-weights.zip) | 16 份推理权重，完整转换必需 |
| [SHA256SUMS](https://github.com/laurasidhu831-ux/SciVector-V55/releases/download/v55-preview.1/SHA256SUMS) | 两个压缩包的 SHA-256 校验值 |

按[中文指南](USAGE_CN.md)校验、合并两个压缩包并安装依赖。克隆仓库时也需另外取得推理权重。激活 Python 环境后可先运行[试管示例](examples/demo.png)。

```sh
python v55.py --check
python v55.py examples/demo.png out/demo
```

打开 `out/demo/v55.svg` 与[参考结果](examples/expected.svg)比较。换成自己的 8 位 PNG 时，请指定一个全新的输出目录。透明区域会铺白底。输出目录中还有原图副本和本机路径，分享前请单独取出已检查的 SVG。

## 性能与复验

在 Apple M1 Pro、32 GB 内存的 Mac 上，三张 1536 × 1024 图各测一次，总用时从上一构建的 20 分 42 秒降至 10 分 37 秒。三份成品 SVG 逐字节一致。最复杂的示例仍需约 6 分 24 秒。[各步耗时和复验命令](PERFORMANCE.md)

[入口程序](v55.py)校验权重和依赖，再生成两份底稿。程序比较 15 轮候选，并复核局部渐变、细线和弧线。查看[模型说明](MODEL_CARD.md)了解各权重用途。训练图、评分记录与完整训练过程不随本版提供。

[报告问题](https://github.com/laurasidhu831-ux/SciVector-V55/issues)时请尽量用随附示例复现，去掉隐私信息。需要[商业授权](USE_POLICY.md)时，可通过公开 Issue 询问联络方式，请勿公开原稿、合同或个人联系方式。
