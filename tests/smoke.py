"""Exercise an unpacked copy, including the native renderer and all 15 proposals."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as directory:
    out = Path(directory) / "sample run"
    cmd = [sys.executable, str(ROOT / "v55.py"), str(ROOT / "examples/demo.png"), str(out)]
    subprocess.run(cmd, check=True, cwd=directory)
    svg = (out / "v55.svg").read_bytes()
    tree = ET.fromstring(svg)
    assert tree.tag.endswith("}svg") and tree.get("viewBox") == "0 0 320 208"
    assert not any(e.tag.split("}")[-1] in {"image", "foreignObject", "script", "feGaussianBlur"} for e in tree.iter())
    assert b"data:image" not in svg
    assert [x["stage"] for x in json.loads((out/"stages.json").read_text())] == list(range(1,16))
    assert json.loads((out/"audit.json").read_text())["passed"]
    assert all((out/f).is_file() for f in ("base.svg", "r1.svg", "local.json", "lines.json", "arcs.json"))
    again = subprocess.run(cmd, cwd=directory, capture_output=True)
    assert again.returncode != 0 and (out/"v55.svg").read_bytes() == svg
    if svg == (ROOT / "examples/expected.svg").read_bytes():
        print("PASS: reference SVG matched byte for byte.")
    else:
        print("Structural checks passed. SVG bytes differ from the reference build.")
        if "--exact" in sys.argv:
            raise SystemExit(1)
