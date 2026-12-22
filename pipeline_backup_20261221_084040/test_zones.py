import unittest

from zones import Zones
from counter import EggCounter
from state_manager import StateManager


class TestZones(unittest.TestCase):

    def setUp(self):

        self.cfg = {

            "conveyor": {
                "length_mm": 304.8
            },

            "zones": {
                "start_mm": 25,
                "stop_mm": 230,
                "count_mm": 275
            },

            "counting": {
                "direction": "down",
                "line_position": 275/304.8,
                "hysteresis": 0
            }
        }

        self.zone = Zones(self.cfg)

        self.states = StateManager()

        self.counter = EggCounter(
            self.cfg,
            self.states
        )

        self.state = self.states.observe(1,1)

        self.w = 304.8
        self.h = 304.8

    def egg(self, rear, front):

        return {
            "id": 1,
            "box": (0,rear,40,front),
            "center": (
                20,
                (rear+front)/2
            )
        }

    def action(self, rear, front):

        return self.zone.action(
            self.egg(rear,front),
            self.state,
            self.w,
            self.h
        )

    def test_before_start(self):

        self.assertEqual(
            self.action(0,40),
            "wait"
        )

    def test_inspection_start(self):

        self.assertEqual(
            self.action(25,65),
            "inspect"
        )

    def test_before_stop(self):

        self.assertEqual(
            self.action(189,229),
            "inspect"
        )

    def test_inference_stop(self):

        self.assertEqual(
            self.action(190,230),
            "lock"
        )

    def test_counting_line(self):

        self.assertEqual(
            self.action(235,275),
            "count"
        )

    def test_no_late_crack(self):

        for f in range(1,4):

            self.states.inspect(
                1,f,None
            )

        self.states.finalize(1,4,3)

        changed = self.states.inspect(
            1,5,0.99
        )

        self.assertFalse(changed)

        self.assertEqual(
            self.state.final_status,
            "no_crack"
        )

    def test_count_once(self):

        self.counter.ready_to_count(
            self.egg(100,140),
            self.state,
            self.w,
            self.h
        )

        self.states.inspect(1,2,0.95)

        self.states.finalize(1,3,3)

        egg = self.egg(235,275)

        self.assertTrue(
            self.counter.update(
                egg,self.state,4,
                self.w,self.h
            )
        )

        self.assertFalse(
            self.counter.update(
                egg,self.state,5,
                self.w,self.h
            )
        )

        self.assertEqual(
            self.counter.summary()["cracked"],
            1
        )

    def test_startup_beyond_count(self):

        egg = self.egg(250,290)

        self.states.finalize(1,1,3)

        self.assertFalse(
            self.counter.update(
                egg,self.state,1,
                self.w,self.h
            )
        )

    def test_no_reinspection_after_lock(self):

        self.states.finalize(1,2,3)

        self.assertEqual(
            self.action(100,140),
            "track"
        )


if __name__ == "__main__":
    unittest.main()
