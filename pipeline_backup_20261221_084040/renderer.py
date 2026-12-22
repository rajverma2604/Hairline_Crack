import cv2


class Renderer:

    def __init__(self, config):

        self.config = config


    def draw(self, frame, eggs, states, cracks, counts):

        height, width = frame.shape[:2]

        thickness = max(2, width//900)

        scale = max(0.45, width/2800)

        minimum = self.config[
            "crack_detection"
        ]["min_inspections"]

        for egg in eggs:

            state = states.eggs[egg["id"]]

            status = state.status(minimum)

            x1, y1, x2, y2 = egg["box"]

            if status == "cracked":

                color = (0, 0, 255)
                name = "CRACKED"

            elif status == "no_crack":

                color = (0, 200, 0)
                name = "NO CRACK"

            else:

                color = (0, 255, 255)
                name = "PENDING"

            label = f"ID:{egg['id']} {name}"

            if state.counted:
                label += " *"

            cv2.rectangle(
                frame,
                (x1,y1),
                (x2,y2),
                color,
                thickness
            )

            cv2.putText(
                frame,
                label,
                (x1,max(20,y1-5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                color,
                thickness,
                cv2.LINE_AA
            )

            # Draw current crack region detections

            for hit in cracks.get(egg["id"], []):

                a,b,c,d = hit["box"]

                cv2.rectangle(
                    frame,
                    (a,b),
                    (c,d),
                    (0,255,255),
                    thickness
                )


        # Draw counting line

        cfg = self.config["counting"]

        line = cfg["line_position"]

        direction = cfg["direction"]

        if direction in ("up","left"):
            line = 1-line

        if direction in ("down","up"):

            y = int(height*line)

            cv2.line(
                frame,
                (0,y),
                (width-1,y),
                (255,180,0),
                3
            )

        else:

            x = int(width*line)

            cv2.line(
                frame,
                (x,0),
                (x,height-1),
                (255,180,0),
                3
            )


        # Live statistics

        text = (
            f"Total: {counts['total']} | "
            f"Cracked: {counts['cracked']} | "
            f"No Crack: {counts['no_crack']} | "
            f"Pending: {counts['uninspected']} | "
            f"Crack: {counts['crack_percentage']}%"
        )

        cv2.rectangle(
            frame,
            (0,0),
            (width,int(55*scale)+15),
            (20,20,20),
            -1
        )

        cv2.putText(
            frame,
            text,
            (10,int(40*scale)+5),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (255,255,255),
            thickness,
            cv2.LINE_AA
        )

        return frame
