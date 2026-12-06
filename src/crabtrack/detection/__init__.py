from crabtrack.detection.base import Detection, Detector


def make_detector(kind: str, weights: str | None = None, conf: float = 0.35) -> Detector:
    """kind: 'yolo' (needs weights) or 'color' (baseline, no training).

    A YOLO weights file can hold a pose model (4 keypoints) or a segmentation model
    (crab + back-plate masks, keypoints derived from the plate); the file decides which.
    """
    if kind == "yolo":
        if not weights:
            raise ValueError("YOLO detector needs a weights file (.pt).")
        from ultralytics import YOLO

        model = YOLO(weights)
        if model.task == "segment":
            from crabtrack.detection.yolo_seg import YoloSegDetector

            return YoloSegDetector(weights, conf=conf, model=model)
        if model.task == "pose":
            from crabtrack.detection.yolo import YoloPoseDetector

            return YoloPoseDetector(weights, conf=conf, model=model)
        raise ValueError(f"{weights} is a YOLO '{model.task}' model; need a pose or segmentation model.")
    if kind == "color":
        from crabtrack.detection.color import ColorDetector

        return ColorDetector()
    raise ValueError(f"Unknown detector: {kind}")


__all__ = ["Detection", "Detector", "make_detector"]
