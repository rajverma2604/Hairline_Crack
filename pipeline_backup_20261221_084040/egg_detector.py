import math

from ultralytics import YOLO


class EggDetector:

    def __init__(self, model_path, config):

        self.config = config
        self.model = YOLO(str(model_path))

        if self.model.task != "detect":
            raise RuntimeError("Egg detection model required.")

        if set(self.model.names.values()) != {"egg"}:
            raise RuntimeError(
                f"Unexpected classes: {self.model.names}"
            )

        print("Egg detection model loaded:", model_path)


    def detect(self, frame):

        cfg = self.config["egg_detection"]

        result = self.model.track(
            source=frame,
            persist=True,
            tracker=self.config["tracking"]["tracker"],
            imgsz=cfg["imgsz"],
            conf=cfg["confidence"],
            device=self.config["runtime"]["device"],
            max_det=cfg["max_det"],
            verbose=False
        )[0]

        eggs = []

        height, width = frame.shape[:2]

        if result.boxes is None:
            return eggs

        if result.boxes.id is None:
            return eggs

        boxes = result.boxes.xyxy.cpu().tolist()

        ids = result.boxes.id.int().cpu().tolist()

        scores = result.boxes.conf.cpu().tolist()

        for box, track_id, confidence in zip(
            boxes, ids, scores
        ):

            x1, y1, x2, y2 = box

            x1 = max(0, math.floor(x1))
            y1 = max(0, math.floor(y1))

            x2 = min(width, math.ceil(x2))
            y2 = min(height, math.ceil(y2))

            if min(x2-x1, y2-y1) < cfg["min_pixels"]:
                continue

            eggs.append({

                "id": track_id,

                "box": (x1, y1, x2, y2),

                "confidence": confidence,

                "center": (
                    (x1+x2)/2,
                    (y1+y2)/2
                )

            })

        return eggs
