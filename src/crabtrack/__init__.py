import os

# Silence FFmpeg's decoder chatter (e.g. "Missing reference picture" on .MTS files after a
# seek). It is harmless: FrameReader decodes forward to the exact frame. Must be set before
# cv2 is first imported; an explicit setting by the user wins.
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
