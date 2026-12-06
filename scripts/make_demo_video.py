"""Make a synthetic demo video from the reference frames (for testing until real video exists).

Crabs are cut out of docs/reference/crabs.png, the background is inpainted, and the
crabs are animated walking across the frame (rotating, sideways-ish, new crabs entering).
The first second shows the checkerboard frame for calibration.

    python scripts/make_demo_video.py [-o data/demo/demo.mp4] [--seconds 12]

Also writes <name>_truth.csv with the true centre of every pasted crab per frame.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from crabtrack.detection.color import ColorDetector

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "docs" / "reference"


def cut_crabs(img: np.ndarray):
    """Return background (crabs inpainted) and a list of (patch, alpha) cut-outs."""
    det = ColorDetector()
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    crab_px = (ColorDetector.red_mask(hsv) | (hsv[..., 2] < 80)).astype(np.uint8)
    crab_px = cv2.morphologyEx(crab_px, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    hole = np.zeros(img.shape[:2], np.uint8)
    cuts = []
    for d in det.detect(img):
        x1, y1, x2, y2 = d.box.astype(int)
        x1, y1 = max(0, x1 - 4), max(0, y1 - 4)
        x2, y2 = min(img.shape[1], x2 + 4), min(img.shape[0], y2 + 4)
        m = crab_px[y1:y2, x1:x2].copy()
        n, lab = cv2.connectedComponents(m)
        c = d.center.astype(int) - [x1, y1]
        keep = lab == lab[c[1], c[0]] if lab[c[1], c[0]] > 0 else m > 0
        m = cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8))
        if m.sum() < 500:
            continue
        hole[y1:y2, x1:x2] |= m
        alpha = cv2.GaussianBlur(m.astype(np.float32), (5, 5), 0)
        cuts.append((img[y1:y2, x1:x2].copy(), alpha))
    hole = cv2.dilate(hole, np.ones((9, 9), np.uint8))
    bg = cv2.inpaint(img, hole, 7, cv2.INPAINT_TELEA)
    return bg, cuts


def paste(canvas, patch, alpha, center, angle):
    h, w = patch.shape[:2]
    S = int(np.ceil(np.hypot(h, w))) + 2
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    M[:, 2] += (S / 2 - w / 2, S / 2 - h / 2)
    p = cv2.warpAffine(patch, M, (S, S), flags=cv2.INTER_LINEAR)
    a = cv2.warpAffine(alpha, M, (S, S), flags=cv2.INTER_LINEAR)[..., None]
    x0, y0 = int(center[0] - S / 2), int(center[1] - S / 2)
    H, W = canvas.shape[:2]
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x0 + S), min(H, y0 + S)
    if cx0 >= cx1 or cy0 >= cy1:
        return False
    sub = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
    pp = p[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0].astype(np.float32)
    aa = a[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    canvas[cy0:cy1, cx0:cx1] = (sub * (1 - aa) + pp * aa).astype(np.uint8)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--output", default=str(ROOT / "data" / "demo" / "demo.mp4"))
    ap.add_argument("--seconds", type=float, default=12)
    ap.add_argument("--fps", type=float, default=25)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    crabs_img = cv2.imread(str(REF / "crabs.png"))
    H, W = crabs_img.shape[:2]
    board = cv2.resize(cv2.imread(str(REF / "checkerboard.png")), (W, H))
    bg, cuts = cut_crabs(crabs_img)
    print(f"{len(cuts)} crab cut-outs")

    # Migration heading roughly towards the lower left, crabs walk partly sideways.
    base_dir = np.radians(200)  # image angle of travel (0 = +x, y down)
    agents = []

    def spawn(pos=None):
        i = len(agents)
        patch, alpha = cuts[i % len(cuts)]
        speed = rng.uniform(40, 110)  # px/s
        d = base_dir + rng.normal(0, 0.35)
        if pos is None:  # enter from the upper-right edges
            pos = np.array([rng.uniform(W * 0.4, W + 40), -40.0]) if rng.random() < 0.5 \
                else np.array([W + 40.0, rng.uniform(-40, H * 0.6)])
        agents.append(dict(id=i + 1, pos=np.array(pos, float), dir=d, speed=speed, patch=patch,
                           alpha=alpha, angle=rng.uniform(0, 360), spin=rng.normal(0, 8),
                           wobble=rng.uniform(0, 6.28)))

    for k in range(12):
        spawn(np.array([rng.uniform(150, W - 150), rng.uniform(100, H - 100)]))

    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W, H))
    truth = ["frame,true_id,x,y"]
    n_board = int(a.fps)
    for _ in range(n_board):
        vw.write(board)
    n = int(a.seconds * a.fps)
    dt = 1 / a.fps
    for f in range(n):
        if rng.random() < 1.2 * dt:
            spawn()
        canvas = bg.copy()
        for ag in agents:
            ag["dir"] += rng.normal(0, 0.15) * dt * 3
            ag["wobble"] += dt * 2.0
            v = np.array([np.cos(ag["dir"]), np.sin(ag["dir"])]) * ag["speed"] * (0.8 + 0.3 * np.sin(ag["wobble"]))
            ag["pos"] += v * dt
            ag["angle"] += ag["spin"] * dt
            if paste(canvas, ag["patch"], ag["alpha"], ag["pos"], ag["angle"]):
                x, y = ag["pos"]
                if 0 <= x < W and 0 <= y < H:
                    truth.append(f"{f + n_board},{ag['id']},{x:.1f},{y:.1f}")
        vw.write(canvas)
    vw.release()
    out.with_name(out.stem + "_truth.csv").write_text("\n".join(truth) + "\n")
    print(f"wrote {out} ({n_board + n} frames, board in frames 0-{n_board - 1})")


if __name__ == "__main__":
    main()
