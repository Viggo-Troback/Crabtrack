"""Command-line entry point: `crabtrack <command> ...`."""

from __future__ import annotations

import argparse
import sys


def _pts(s: str) -> list[tuple[float, float]]:
    """Parse 'x1,y1;x2,y2;...' into a list of points."""
    return [tuple(float(v) for v in p.split(",")) for p in s.split(";") if p.strip()]


def _pattern(s: str) -> tuple[int, int]:
    c, r = s.lower().split("x")
    return int(c), int(r)


def cmd_calibrate(args) -> int:
    from crabtrack.calibration import calibrate_from_images, calibrate_manual
    from crabtrack.io import load_frame

    img = load_frame(args.source, args.frame)
    h, w = img.shape[:2]
    if args.manual:
        p1, p2 = _pts(args.manual)
        cal = calibrate_manual((w, h), p1, p2, args.length_mm)
    else:
        if args.square_mm is None:
            print("--square-mm is required for checkerboard calibration", file=sys.stderr)
            return 2
        extras = [load_frame(args.source, f) for f in args.extra_frames]
        extras += [load_frame(p) for p in args.extra_images]
        cal = calibrate_from_images(img, args.square_mm, args.pattern, extras)
    if args.north:
        tail, head = _pts(args.north)
        cal.set_north_from_pixels(tail, head)
    cal.save(args.output)

    print(f"method: {cal.method}")
    for k, v in cal.meta.items():
        print(f"{k}: {v}")
    print(f"scale at image centre: {cal.mm_per_px([[w / 2, h / 2]])[0]:.4f} mm/px")
    print(f"north set: {cal.north_set}")
    print(f"saved -> {args.output}")
    return 0


def cmd_gui(args) -> int:
    from crabtrack.ui.app import run

    return run(args.source)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="crabtrack", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("calibrate", help="Create calibration.json from an image or video frame")
    c.add_argument("source", help="Image or video file")
    c.add_argument("--frame", type=int, default=0, help="Frame index if source is a video")
    c.add_argument("--square-mm", type=float, help="Checkerboard square size in mm")
    c.add_argument("--pattern", type=_pattern, help="Inner corners, e.g. 9x6 (auto if omitted)")
    c.add_argument("--extra-frames", type=int, nargs="*", default=[],
                   help="More video frames with the board elsewhere (enables lens correction)")
    c.add_argument("--extra-images", nargs="*", default=[], help="More board images")
    c.add_argument("--manual", help="Manual scale: 'x1,y1;x2,y2' endpoints of a known object")
    c.add_argument("--length-mm", type=float, help="Length of the manual reference object")
    c.add_argument("--north", help="Compass needle 'tail_x,tail_y;head_x,head_y' (head = north)")
    c.add_argument("-o", "--output", default="calibration.json")
    c.set_defaults(func=cmd_calibrate)

    g = sub.add_parser("gui", help="Open the desktop app")
    g.add_argument("source", nargs="?", help="Optional video or image to open")
    g.set_defaults(func=cmd_gui)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
