from pathlib import Path
import json
import os
import sys
import time

import cv2
import numpy as np
import v53_redraw as v
from benchmarks.topology_audit import render_cache_scope

cv2.setNumThreads(1)
D = Path(__file__).resolve().parent
A = D.parent
R = Path(os.environ['R'])
S = R / 'round3'
orig = v.v52api.DEFAULT_V52_CKPT


def run(p, src):
    p.mkdir(exist_ok=True, parents=True)
    im = cv2.imread(str(src), -1)
    assert im is not None and im.dtype == np.uint8
    if im.ndim == 3 and im.shape[2] == 4:
        im = np.rint(255 - (255 - im[:, :, :3].astype('f')) * im[:, :, 3:4] / 255).astype('uint8')
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    f = p / 'src.png'
    if f.exists():
        assert np.array_equal(im, cv2.imread(str(f)))
    elif not cv2.imwrite(str(f), im):
        raise OSError(f"Cannot write {f}")

    # Only the fixed V49 signals and identical geometric inputs can cross
    # the two V52 checkpoints. All reuse ends when this conversion returns.
    pair_cache = {}
    with render_cache_scope():
        for key, model in [('base', orig), ('r1', R / 'round1/round1.pt')]:
            done = p / (key + '.done')
            if done.exists():
                continue
            t = time.perf_counter()
            log, out = p / (key + '.json'), p / (key + '.svg')
            v.run_v53_route(
                'v53d', f, out, decision_log_path=log, v52_checkpoint=model,
                pair_cache=pair_cache,
            )
            assert '<image' not in out.read_text()
            done.write_text(v.v52api.sha256_file(model))
            print(p.name, key, round(time.perf_counter() - t, 2),
                  json.loads(log.read_text()).get('frontend_chosen'), flush=True)
