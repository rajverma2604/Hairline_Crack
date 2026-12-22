import unittest

from state_manager import StateManager
from counter import EggCounter


class PipelineTests(unittest.TestCase):

    def setUp(self):

        self.states = StateManager()

        self.config = {

            "counting": {

                "direction": "down",

                "line_position": 0.80,

                "hysteresis": 0.01

            },

            "crack_detection": {

                "min_inspections": 3

            }

        }

        self.counter = EggCounter(
            self.config,
            self.states
        )

    def test_permanent_crack(self):

        state = self.states.observe(105, 1)

        self.states.inspect(105, 2, 0.95)

        self.states.inspect(105, 3, None)

        self.assertTrue(state.cracked)

    def test_no_count_before_finalization(self):

        state = self.states.observe(105, 1)

        egg = {"center": (50, 20)}

        self.counter.ready_to_count(
            egg, state, 100, 100
        )

        egg["center"] = (50, 90)

        self.assertFalse(
            self.counter.update(
                egg, state, 2, 100, 100
            )
        )

        self.assertEqual(
            self.counter.summary()["total"],
            0
        )

    def test_count_once(self):

        state = self.states.observe(105, 1)

        egg = {"center": (50, 20)}

        self.counter.ready_to_count(
            egg, state, 100, 100
        )

        egg["center"] = (50, 90)

        self.states.inspect(105, 2, 0.95)

        self.states.finalize(105, 2, 3)

        self.assertTrue(
            self.counter.update(
                egg, state, 2, 100, 100
            )
        )

        self.assertFalse(
            self.counter.update(
                egg, state, 3, 100, 100
            )
        )

        self.assertEqual(
            self.counter.summary()["total"],
            1
        )

        self.assertEqual(
            self.counter.summary()["cracked"],
            1
        )

    def test_no_late_crack(self):

        state = self.states.observe(105, 1)

        for frame in range(1, 4):

            self.states.inspect(
                105, frame, None
            )

        self.states.finalize(105, 4, 3)

        state.counted = True

        # Attempt to modify after finalization.

        changed = self.states.inspect(
            105, 5, 0.99
        )

        self.assertFalse(changed)

        self.assertFalse(state.cracked)

        self.assertEqual(
            state.final_status,
            "no_crack"
        )

        self.assertEqual(
            self.counter.summary()["cracked"],
            0
        )

    def test_insufficient_inspection(self):

        state = self.states.observe(105, 1)

        self.states.inspect(105, 1, None)

        self.states.finalize(105, 2, 3)

        self.assertEqual(
            state.final_status,
            "uninspected"
        )


if __name__ == "__main__":

    unittest.main()
