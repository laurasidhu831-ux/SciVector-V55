"""Local command line entry point for SciVector V55."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "SciVector_Core/Artisan_V_Redraw"
REFINE = ROOT / "refine"


def check_environment():
    weights = json.loads((ROOT / "weights.json").read_text())
    for name, entry in weights.items():
        path = ROOT / name
        if not path.is_file():
            raise SystemExit(f"Missing {name}. Extract the V55 weight pack at the repository root.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise SystemExit(f"Weight checksum mismatch: {name}")
    if not os.access(ROOT / "rust/target/release/sci-vector-core", os.X_OK):
        raise SystemExit("Build the Rust core with cargo build --manifest-path rust/Cargo.toml --locked --release")
    if not shutil.which("node") or subprocess.run(
            ["node", "-e", "require('sharp')"], cwd=ROOT, capture_output=True).returncode:
        raise SystemExit("Install Node.js and run npm ci at the repository root.")
    for name in ("cv2", "torch", "numpy", "scipy", "PIL", "skimage", "lxml", "resvg_py", "pathops", "fontTools"):
        __import__(name)
    print(f"Verified {len(weights)} weights, Rust binary and rendering dependencies.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="SciVector V55 | 8-bit PNG to SVG")
    parser.add_argument("image", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?", help="New output directory")
    parser.add_argument("--check", action="store_true", help="Verify weights and dependencies")
    args = parser.parse_args()
    if not args.check and not (args.image and args.output):
        parser.error("Provide an input PNG and a new output directory.")
    check_environment()
    if args.check:
        return
    if not args.image.is_file() or args.output.exists():
        parser.error("The input must exist and the output directory must be new.")
    from PIL import Image
    with Image.open(args.image) as image:
        if image.format != "PNG" or image.mode.startswith("I"):
            parser.error("Use an 8-bit PNG.")
    import cv2
    import numpy as np
    decoded = cv2.imread(str(args.image), cv2.IMREAD_UNCHANGED)
    if decoded is None or decoded.dtype != np.uint8:
        parser.error("Use an 8-bit PNG.")
    env = os.environ.copy()
    paths = [ENGINE / "V52_generalization", ENGINE / "V53_fusion", REFINE / "round3"]
    env.update(R=str(REFINE), A=str(ENGINE), PYTHONPATH=os.pathsep.join(map(str, paths)),
               VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, "-u", ENGINE / "V55_verified/cli.py",
                    args.image.resolve(), args.output.resolve()], env=env, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
