import cv2


class Zones:

    def __init__(self, config):

        z = config["zones"]

        self.length = float(
            config["conveyor"]["length_mm"]
        )

        self.start = float(
            z["start_mm"]
        ) / self.length

        self.stop = float(
            z["stop_mm"]
        ) / self.length

        self.count = float(
            z["count_mm"]
        ) / self.length

        self.direction = config[
            "counting"
        ]["direction"]

        if not (
            0 < self.start
            < self.stop
            < self.count < 1
        ):
            raise ValueError(
                "Invalid zone positions"
            )

        if (
            abs(
                config["counting"]["line_position"]
                - self.count
            ) > 1e-6
            or config["counting"]["hysteresis"] != 0
        ):
            raise ValueError(
                "Counting line must match zones.count_mm"
            )

    def pos(self, egg, w, h):

        x1, y1, x2, y2 = egg["box"]

        # Return trailing and leading edges.

        return {

            "down": (y1/h, y2/h),

            "up": (1-y2/h, 1-y1/h),

            "right": (x1/w, x2/w),

            "left": (1-x2/w, 1-x1/w)

        }[self.direction]

    def action(self, egg, state, w, h):

        rear, front = self.pos(
            egg, w, h
        )

        if state.counted:
            return "track"

        if front >= self.count:
            return "count"

        if front >= self.stop:
            return "lock"

        if state.finalized:
            return "track"

        if rear >= self.start:
            return "inspect"

        return "wait"

    def draw(self, frame):

        h, w = frame.shape[:2]

        lines = [

            (
                self.start,
                "INSPECTION START",
                (0, 220, 0)
            ),

            (
                self.stop,
                "INFERENCE STOP",
                (0, 165, 255)
            ),

            (
                self.count,
                "COUNTING LINE",
                (255, 180, 0)
            )

        ]

        thickness = max(2, w//800)

        scale = max(0.5, w/2200)

        for position, label, color in lines:

            if self.direction in ("down", "up"):

                if self.direction == "up":
                    position = 1-position

                y = int(position*h)

                cv2.line(
                    frame,
                    (0,y),
                    (w-1,y),
                    color,
                    thickness
                )

                origin = (10, max(20,y-8))

            else:

                if self.direction == "left":
                    position = 1-position

                x = int(position*w)

                cv2.line(
                    frame,
                    (x,0),
                    (x,h-1),
                    color,
                    thickness
                )

                origin = (
                    min(x+8, max(0,w-250)),
                    h-15
                )

            cv2.putText(
                frame,
                label,
                origin,
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                (0,0,0),
                thickness+2,
                cv2.LINE_AA
            )

            cv2.putText(
                frame,
                label,
                origin,
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                color,
                thickness,
                cv2.LINE_AA
            )

        return frame
