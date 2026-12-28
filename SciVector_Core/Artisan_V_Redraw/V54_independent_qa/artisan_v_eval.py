from typing import Any
import numpy as np
import cv2

def detect_ghost_orb_suspects(ref_rgb: np.ndarray, ren_rgb: np.ndarray) -> dict[str, Any]:
    """Detect stray colored/shaded blobs painted onto clean white reference background.

    Catches artifacts like floating radial-gradient ghost orbs (e.g. V44/V45 stray
    shadow/orb regressions) without any hardcoded image coordinates or colors.
    """
    if ref_rgb.shape != ren_rgb.shape:
        ren_rgb = cv2.resize(ren_rgb, (ref_rgb.shape[1], ref_rgb.shape[0]), interpolation=cv2.INTER_AREA)
    # Clean white background in ref (eroded by 3px so legitimate 1-2px silhouette AA doesn't trigger)
    ref_white = (np.min(ref_rgb, axis=2) >= 248).astype(np.uint8)
    safe_bg = cv2.erode(ref_white, np.ones((7, 7), np.uint8), iterations=1) > 0
    diff_l1 = np.mean(np.abs(ref_rgb.astype(np.float32) - ren_rgb.astype(np.float32)), axis=2)
    stray = (safe_bg & (diff_l1 >= 14.0)).astype(np.uint8)
    stray = cv2.morphologyEx(stray, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    ncc, _labels, stats, _centroids = cv2.connectedComponentsWithStats(stray, connectivity=8)
    suspects = 0
    stray_area_px = 0
    for cid in range(1, ncc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area >= 24:
            suspects += 1
            stray_area_px += area
    return {
        "ghost_orb_suspects": suspects,
        "ghost_bg_stray_px": stray_area_px,
    }
