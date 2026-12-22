import math

from ultralytics import YOLO


class CrackDetector:

    def __init__(self, model_path, config):

        self.config = config

        self.model = YOLO(str(model_path))

        if self.model.task != "detect":

            raise RuntimeError(
                "Crack object detection model required."
            )

        if set(self.model.names.values()) != {"crack"}:

            raise RuntimeError(
                f"Unexpected classes: {self.model.names}"
            )

        print("Crack detection model loaded:", model_path)


    def inspect(self, frame, eggs):

        cfg = self.config["crack_detection"]

        height, width = frame.shape[:2]

        jobs = []

        results = {}


        # Extract original-resolution crops

        for egg in eggs:

            x1, y1, x2, y2 = egg["box"]

            # Skip eggs partially outside the frame

            if (
                x1 <= 0 or y1 <= 0
                or x2 >= width or y2 >= height
            ):
                continue

            px = round((x2-x1)*cfg["padding"])
            py = round((y2-y1)*cfg["padding"])

            ox = max(0, x1-px)
            oy = max(0, y1-py)

            ex = min(width, x2+px)
            ey = min(height, y2+py)

            crop = frame[oy:ey, ox:ex]

            if crop.size == 0:
                continue

            jobs.append((egg, crop, ox, oy))


        # Batch crack inference

        batch_size = cfg["batch_size"]

        for start in range(0, len(jobs), batch_size):

            batch = jobs[start:start+batch_size]

            predictions = self.model.predict(
                source=[job[1] for job in batch],
                imgsz=cfg["imgsz"],
                conf=cfg["confidence"],
                device=self.config["runtime"]["device"],
                verbose=False
            )

            if len(predictions) != len(batch):

                raise RuntimeError(
                    "Crack prediction count mismatch."
                )

            for job, prediction in zip(
                batch, predictions
            ):

                egg, crop, ox, oy = job

                ex1, ey1, ex2, ey2 = egg["box"]

                hits = []

                if prediction.boxes is not None:

                    for box in prediction.boxes:

                        x1, y1, x2, y2 = (
                            box.xyxy[0].cpu().tolist()
                        )

                        confidence = float(
                            box.conf.item()
                        )

                        # Map crack coordinates
                        # to original video frame

                        x1 = max(ex1, math.floor(x1+ox))
                        y1 = max(ey1, math.floor(y1+oy))

                        x2 = min(ex2, math.ceil(x2+ox))
                        y2 = min(ey2, math.ceil(y2+oy))

                        if x2 <= x1 or y2 <= y1:
                            continue

                        hits.append({

                            "box": (x1,y1,x2,y2),

                            "confidence": confidence

                        })

                results[egg["id"]] = hits

        return results
