from collections import Counter


class EggCounter:

    def __init__(self, config, state_manager):

        self.config = config

        self.states = state_manager

    def progress(self, center, width, height):

        x, y = center

        direction = self.config[
            "counting"
        ]["direction"]

        return {

            "down": y/height,

            "up": 1-y/height,

            "right": x/width,

            "left": 1-x/width

        }[direction]

    def ready_to_count(
        self,
        egg,
        state,
        width,
        height
    ):

        if state.counted:
            return False

        cfg = self.config["counting"]

        x1,y1,x2,y2 = egg["box"]

        position = {

            "down": y2/height,

            "up": 1-y1/height,

            "right": x2/width,

            "left": 1-x1/width

        }[cfg["direction"]]

        line = cfg["line_position"]

        if position < line:
            state.armed = True

        return (
            state.armed
            and position >= line
        )

    def update(
        self,
        egg,
        state,
        frame_number,
        width,
        height
    ):

        if not state.finalized:
            return False

        if not self.ready_to_count(
            egg,
            state,
            width,
            height
        ):
            return False

        state.counted = True

        state.counted_frame = frame_number

        return True

    def summary(self):

        counts = Counter()

        for state in self.states.eggs.values():

            if state.counted and state.finalized:

                counts[state.final_status] += 1

        total = sum(counts.values())

        return {

            "total": total,

            "cracked": counts["cracked"],

            "no_crack": counts["no_crack"],

            "uninspected": counts["uninspected"],

            "crack_percentage": round(
                counts["cracked"] * 100
                / max(total,1),
                2
            )

        }
