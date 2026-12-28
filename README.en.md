# SciVector V55

[中文](README.md) · [Downloads](https://github.com/laurasidhu831-ux/SciVector-V55/releases/tag/v55-preview.1) · [Installation](USAGE_EN.md) · [Performance](PERFORMANCE.md) · [Model card](MODEL_CARD.md) · [Usage terms](USE_POLICY.md)

Turn scientific illustrations into editable SVG paths, fills and gradients. Neural networks estimate boundaries, fine strokes and shading. A geometry engine reconstructs the drawing. Conversion runs locally after installation.

**The source and inference weights are available for noncommercial use.** Commercial use requires prior written permission from the relevant rights holders. See the [license](LICENSE) and [English summary](USE_POLICY.md#english-summary).

## Compare the illustrations

| Original PNG without labels | V55 output SVG |
| :---: | :---: |
| [![Membrane channel input](assets/channel/source.png)](assets/channel/source.png) | [![Membrane channel output](assets/channel/v55.svg)](assets/channel/v55.svg) |
| [Membrane transport · PNG](assets/channel/source.png) | [Membrane transport · SVG](assets/channel/v55.svg) |
| [![Vesicle input](assets/gradient/source.png)](assets/gradient/source.png) | [![Vesicle output](assets/gradient/v55.svg)](assets/gradient/v55.svg) |
| [Vesicle shading · PNG](assets/gradient/source.png) | [Vesicle shading · SVG](assets/gradient/v55.svg) |
| [![Secretory pathway input](assets/network/source.png)](assets/network/source.png) | [![Secretory pathway output](assets/network/v55.svg)](assets/network/v55.svg) |
| [Dense secretory pathway · PNG](assets/network/source.png) | [Dense secretory pathway · SVG](assets/network/v55.svg) |

These AI-generated images illustrate conversion behavior. Download the [offline comparison](https://github.com/laurasidhu831-ux/SciVector-V55/releases/download/v55-preview.1/SciVector-V55-comparison.html), open it in a browser, select English and drag the divider to inspect fine details.

- **Membrane channel** — The outlines and paired wavy lines survive. Pale textures in the teal circles fade, and some joins get thicker.
- **Vesicle** — The upper-left highlight fades smoothly. A fine seam remains in the dark blue between two red particles on the lower right.
- **Secretory pathway** — The opening and arrows on the right remain visible. Short strokes on the teal membrane vary in width and spacing. Some highlights on the red folds break into bands.

**V55 cannot convert text in a picture directly into editable text.** Labels can turn into paths. Convert an unlabeled copy first and add text in a vector editor. Broad gradients, overlapping highlights, intricate textures and crossing strokes can produce artifacts. Check critical structures against the original and avoid using the output for quantitative measurements.

## Get started

Tested on Apple Silicon macOS. Native Windows is currently unsupported. You need Python 3.12, Node.js, npm and Rust. Download these three matching files.

| File | Contents |
| --- | --- |
| [SciVector-V55-source.zip](https://github.com/laurasidhu831-ux/SciVector-V55/releases/download/v55-preview.1/SciVector-V55-source.zip) | Source, guides, tests and three illustration pairs |
| [SciVector-V55-weights.zip](https://github.com/laurasidhu831-ux/SciVector-V55/releases/download/v55-preview.1/SciVector-V55-weights.zip) | All 16 inference weights required for conversion |
| [SHA256SUMS](https://github.com/laurasidhu831-ux/SciVector-V55/releases/download/v55-preview.1/SHA256SUMS) | SHA-256 checksums for both archives |

Follow the [installation guide](USAGE_EN.md) to verify the files, extract both packages and install dependencies. Cloning this repository also requires downloading the weights separately. With the Python environment active, try the [test tubes](examples/demo.png).

```sh
python v55.py --check
python v55.py examples/demo.png out/demo
```

Open `out/demo/v55.svg` and compare it to the [reference](examples/expected.svg). Provide a new output directory for each 8-bit PNG. Transparency is composited on white. The output folder also contains an input copy and local paths. Share only the reviewed SVG.

## Performance and testing

On a 32 GB Apple M1 Pro Mac, converting the three 1536 × 1024 illustrations took 10 min 37 s in total, down from 20 min 42 s on the preceding build. Each build ran once per input. All three SVG outputs matched byte for byte. The densest example still took about 6 min 24 s. [Timing details and reproduction steps](PERFORMANCE.md)

The [entry point](v55.py) checks the weights and dependencies. V55 generates two drafts, evaluates 15 rounds of changes and checks local gradients, lines and arcs. The [model card](MODEL_CARD.md) lists the weights. Training images, ratings and a complete training pipeline are excluded.

When [reporting issues](https://github.com/laurasidhu831-ux/SciVector-V55/issues), use an included example if possible and remove private information. For [commercial permission](USE_POLICY.md), request a contact channel through an issue. Keep source artwork, contracts and personal contact details out of public issues.
