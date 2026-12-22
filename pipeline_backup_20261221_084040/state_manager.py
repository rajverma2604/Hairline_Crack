from dataclasses import dataclass


@dataclass
class EggState:

    track_id: int

    first_frame: int
    last_frame: int

    cracked: bool = False
    counted: bool = False
    armed: bool = False

    finalized: bool = False
    final_status: str | None = None
    finalized_frame: int | None = None

    inspections: int = 0
    last_inspected: int = -1000000

    max_crack_confidence: float = 0.0

    crack_frame: int | None = None
    counted_frame: int | None = None

    def status(self, minimum):

        if self.finalized:
            return self.final_status

        if self.cracked:
            return "cracked"

        if self.inspections >= minimum:
            return "no_crack"

        return "uninspected"


class StateManager:

    def __init__(self):

        self.eggs = {}

    def observe(self, track_id, frame_number):

        if track_id not in self.eggs:

            self.eggs[track_id] = EggState(
                track_id=track_id,
                first_frame=frame_number,
                last_frame=frame_number
            )

        state = self.eggs[track_id]

        state.last_frame = frame_number

        return state

    def inspect(self, track_id, frame_number, confidence):

        state = self.eggs[track_id]

        # Never modify finalized or counted eggs.

        if state.finalized or state.counted:
            return False

        # Prevent duplicate inspection of the same frame.

        if state.last_inspected == frame_number:
            return False

        state.inspections += 1
        state.last_inspected = frame_number

        if confidence is not None:

            state.max_crack_confidence = max(
                state.max_crack_confidence,
                confidence
            )

            if not state.cracked:

                state.cracked = True
                state.crack_frame = frame_number

                return True

        return False

    def finalize(self, track_id, frame_number, minimum):

        state = self.eggs[track_id]

        if state.finalized:
            return state.final_status

        state.final_status = state.status(minimum)

        state.finalized = True

        state.finalized_frame = frame_number

        return state.final_status
