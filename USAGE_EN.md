# SciVector V55 user guide

[Overview](README.md) · [中文](USAGE_CN.md) · [License](LICENSE) · [Model notes](MODEL_CARD.md)

Try the bundled test tubes first. Your finished file will be **`out/demo/v55.svg`**. You can [open the reference SVG](examples/expected.svg) before installing anything.

## 1　Check your tools

These commands were prepared for Apple Silicon macOS. Run each block in Terminal and stop if a step fails. You need Python 3.12, Node.js 20.9 or later, npm, Rust, Cargo and a system linker. The first installation may use the network. Conversion runs locally.

```sh
uv --version
node --version
npm --version
rustc --version
cargo --version
```

If a command is missing, install [uv](https://docs.astral.sh/uv/), [Node.js](https://nodejs.org/) or [Rust](https://www.rust-lang.org/tools/install) as needed and open a new terminal. On macOS, run `xcode-select --install` if the linker is missing. You can skip uv if you already have Python 3.12 and prefer pip.

## 2　Check and extract both archives

Download the three named attachments from [this release](https://github.com/laurasidhu831-ux/SciVector-V55/releases/tag/v55-preview.1). GitHub’s automatic source archives do not include model weights.

Put `SciVector-V55-source.zip`, `SciVector-V55-weights.zip` and their matching `SHA256SUMS` together in a new folder. Use a trusted source for all three files. In Terminal, type `cd` and a space, drag the folder into the window and press Return.

```sh
shasum -a 256 -c SHA256SUMS
```

Continue only if both named ZIPs show `OK` once, with no other warnings or files. A checksum verifies a match with the supplied list. The list itself must also be trustworthy.

```sh
mkdir SciVector-clean &&
unzip -q SciVector-V55-source.zip -d SciVector-clean &&
unzip -qn SciVector-V55-weights.zip -d SciVector-clean &&
cd SciVector-clean/SciVector-V55
```

Both archives share a directory structure. Keep the weights in their original subdirectories. You should see `v55.py` and `weights.json` in the current directory. If `SciVector-clean` exists, preserve it and start again in a new parent folder.

## 3　Install and check

Use uv to find or install Python 3.12 without changing the system Python.

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip check
```

If you already have `python3.12` and skipped uv, use this block instead. Choose one installation method.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

For either method, install the renderer, build the native engine and check the installation.

```sh
npm ci --no-audit --no-fund
cargo build --manifest-path rust/Cargo.toml --release --locked
python v55.py --check
```

Look for `Verified 16 weights, Rust binary and rendering dependencies.` In a new terminal, return to the directory containing `v55.py` and run `source .venv/bin/activate` again.

## 4　Run the example and convert your own image

```sh
python v55.py examples/demo.png out/demo
```

The program creates two drafts and evaluates a series of changes. When it finishes, open `out/demo/v55.svg` in Finder or run `open out/demo/v55.svg`. Look for three test tubes. Zoom in on the rims, liquid levels and fine edges. Try changing a path color in a vector editor and save a copy.

| [Input PNG](examples/demo.png) | [Reference SVG](examples/expected.svg) |
| :---: | :---: |
| ![Three test tubes in the original PNG](examples/demo.png) | ![Reconstructed vector paths and gradients](examples/expected.svg) |

Place a single 8-bit PNG next to `v55.py`. Replace the quoted filename below. Keep the quotes for paths with spaces. The second argument names a **new output directory**. Let the program create it.

```sh
python v55.py "my figure.png" out/figure
```

Your file is `out/figure/v55.svg`. Use another directory, such as `out/another`, for a second run. The original stays intact. Transparency is composited on white. The original layer hierarchy cannot be recovered.

**Share only the reviewed final SVG if you have permission to do so.** Even a failed run can leave an input copy named `src.png`. Drafts and diagnostics may contain local information. Keep the entire working directory private.

**V55 cannot turn text in an image directly into editable text.** Existing labels may become paths. Convert a copy without labels first, then add editable labels in your vector editor.

V55 fits solid fills, linear gradients and radial gradients. Large areas of continuous shading may show bands, seams or misplaced highlights. Dense particles, crossing lines and complex textures can take longer to process. Zoom in to check connections and small holes.

## Speed and memory

Both passes run their own models. The program reuses identical computations within one conversion. On multicore machines, up to two Rust candidates can run at once for images up to 2,097,152 pixels. Larger images use one worker. To reduce peak memory use, run the candidates one at a time.

```sh
SCIVECTOR_RUST_WORKERS=1 python v55.py "my figure.png" out/serial
```

See [timings and verification for three illustrations](PERFORMANCE.md). Complex images may still take several minutes. Native Windows is currently unsupported.

## Biological illustrations

[Membrane channel](assets/channel/source.png) · [Shaded vesicle](assets/gradient/source.png) · [Secretory pathway](assets/network/source.png). These unlabeled, AI-generated illustrations demonstrate conversion. Run the following command from the source directory. Compare the result with the [reference SVG](assets/gradient/v55.svg) in a vector editor and inspect the faint seam near the lower right.

```sh
python v55.py assets/gradient/source.png out/vesicle
```

## Troubleshooting

| Symptom | Next step |
| --- | --- |
| `Missing …` or `Weight checksum mismatch` | Source alone cannot run inference. Verify the matching archives and extract both into a new folder. Preserve subdirectories |
| Missing sharp or Rust executable | Repeat the relevant part of step 3 beside `v55.py`. Check the Node version and build output |
| `ModuleNotFoundError` | Activate the correct environment, check for Python 3.12 and verify dependencies |
| `The input must exist and the output directory must be new` | Check the input path, keep the old result and choose a fresh destination |
| `Use an 8-bit PNG` | Export a new 8-bit RGB or RGBA PNG in an editor. Renaming a file cannot change its encoding |
| `PRIVACY GUARDRAIL BLOCKED` | Stop and check confidentiality. An ordinary name such as `out/demo12` can also trigger the guard. Report the issue using the bundled example and keep private files local. Leave the guard enabled |
| Extra highlights, gaps or missing holes | Inspect the relevant paths against the original. Avoid quantitative measurements from the result |

## Developer checks

```sh
cargo test --manifest-path rust/Cargo.toml --locked
python tests/test_speed.py
python tests/smoke.py
```

The smoke test checks the canvas, SVG structure, all 15 stage records and protection of an existing directory. To compare the example byte for byte, run `python tests/smoke.py --exact`. Platforms and rendering libraries may differ.

For a useful report, include the OS, CPU, tool versions, failing step, redacted error and whether the example reproduces it. Omit original project files, private paths and full logs. See the [usage terms](USE_POLICY.md).
