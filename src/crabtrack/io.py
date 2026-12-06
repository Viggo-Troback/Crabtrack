"""Image / video frame loading."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".mts"}


def load_frame(path: str | Path, frame_index: int = 0) -> np.ndarray:
    """Load an image, or a single frame from a video, as BGR."""
    path = Path(path)
    if path.suffix.lower() in VIDEO_EXTS:
        reader = FrameReader(path)
        frame = reader.read(frame_index)
        reader.release()
        if frame is None:
            raise ValueError(f"Could not read frame {frame_index} from {path}")
        return frame
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image {path}")
    return img


def video_timing(path: str | Path, probe_frames: int = 12) -> tuple[float, int]:
    """(fps, n_frames) of a video, from the frame timestamps rather than the header.

    Some cameras/editors write a wrong rate into the header (e.g. 50 fps for a 25 fps
    video); the frame count OpenCV reports is then wrong by the same factor.
    """
    cap = cv2.VideoCapture(str(path))
    header_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    header_n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ts = []
    for _ in range(probe_frames):
        if not cap.grab():
            break
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC))
    cap.release()
    dt = np.diff(ts)
    dt = dt[dt > 0]
    if len(dt) < 3:
        return header_fps, header_n
    fps = 1000.0 / float(np.median(dt))
    if abs(fps - header_fps) / header_fps < 0.05:
        return header_fps, header_n
    return fps, int(round(header_n * fps / header_fps))


class FrameReader:
    """Frame-accurate random access to a video.

    OpenCV's CAP_PROP_POS_FRAMES seek is not reliable on H.264/mp4 (it converts the frame
    number to a time using the header frame rate, which can be wrong, and lands on a
    nearby keyframe). This reader reads forward when the target is close, and otherwise
    seeks by time to somewhere before the target, finds out where it actually landed
    from the frame's own timestamp, and reads forward from there.
    """

    def __init__(self, path: str | Path, fps: float | None = None, max_forward: int | None = 120):
        """max_forward: read forward instead of seeking when the target is at most this many
        frames ahead. None = always read forward (one sequential pass; for sorted batch reads)."""
        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video {path}")
        self.fps = fps or video_timing(path)[0]
        self.dt_ms = 1000.0 / self.fps
        self.max_forward = max_forward
        self.next = 0                    # index of the frame the next read() returns
        self._open()

    def _open(self):
        """(Re)open and read the first frame: on some files (.MTS) a seek on a capture that has
        not read anything yet is silently ignored and lands on frame 0, after which reading
        forward to the target took tens of seconds."""
        if getattr(self, "cap", None) is None or not self.cap.isOpened():
            self.cap = cv2.VideoCapture(self.path)
        self._ts0, self.next = 0, 0
        if self.cap.grab():
            self._ts0 = self._ts_index()
            self.next = 1

    def _ts_index(self) -> int:
        return int(round(self.cap.get(cv2.CAP_PROP_POS_MSEC) / self.dt_ms))

    def _index_of_last_read(self) -> int:
        """Frame number of the last grabbed frame, counted like a sequential decode (the first
        decoded frame is 0; on .MTS its timestamp is not)."""
        return self._ts_index() - self._ts0

    def read(self, f: int) -> np.ndarray | None:
        f = int(f)
        if f < 0:
            return None
        ahead = f - self.next
        if ahead < 0 or (self.max_forward is not None and ahead > self.max_forward):
            back_s, retried = 2.0, False
            while True:
                self.cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, (f + self._ts0) * self.dt_ms - back_s * 1000))
                ok = self.cap.grab()
                if not ok:
                    return None
                landed = self._index_of_last_read()
                short = f - landed > (back_s + 10) * self.fps    # seek ignored: far before target
                if short and not retried:
                    retried = True                # once more, now that the capture has read a frame
                    continue
                if landed <= f or back_s * 1000 > f * self.dt_ms:
                    break
                back_s *= 2                  # landed past the target: seek further back
            if landed > f:                   # cannot get before f (e.g. near the start): reopen
                self.cap.release()
                self.cap = None
                self._open()
                if f == 0:
                    ok, img = self.cap.retrieve()
                    return img if ok else None
            else:
                self.next = landed + 1
                if landed == f:
                    ok, img = self.cap.retrieve()
                    return img if ok else None
        while self.next < f:
            if not self.cap.grab():
                return None
            self.next += 1
        ok, img = self.cap.read()
        self.next = f + 1
        return img if ok else None

    def release(self):
        self.cap.release()
