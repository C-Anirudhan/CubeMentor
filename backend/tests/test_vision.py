"""Deterministic BGR video fixture; exercises the actual detector and CUDA path."""
from collections import deque
import unittest
from unittest.mock import patch

from av import VideoFrame
import numpy as np

from backend.cube import SOLVED, VIEWS, PERMS, apply, inverse, shortest_recovery, turn
from backend.cv_engine import (BASE, OUTLINE, QUADS, UNIT, Calibration, classify_batch,
                               classify_cpu, cv2, patches, reconstruct)
from backend.session import Session


def render(state, pose=(0, 2, 1)):
    h, w = 360, 480
    points = OUTLINE*h + np.float32([w/2, h/2])
    # Fixed physical face geometry differs slightly from the nominal guide.
    points = np.vstack((points, [w/2, h*.46])).astype("float32") + [4, -3]
    canvas = np.zeros((h, w, 3), np.uint8)
    colors = cv2.cvtColor(BASE.astype("uint8")[None], cv2.COLOR_HSV2BGR)[0]
    labels = np.frombuffer(state, np.uint8)[VIEWS[pose]]
    for face, quad in enumerate(QUADS):
        transform = cv2.getPerspectiveTransform(UNIT, points[list(quad)].astype("float32"))
        for cell in range(9):
            r, c = divmod(cell, 3)
            vertices = (UNIT*.92 + [.04+c, .04+r])/3
            polygon = cv2.perspectiveTransform(vertices.astype("float32")[None], transform)[0]
            color = colors[labels[face*9 + cell]].tolist()
            cv2.fillConvexPoly(canvas, np.rint(polygon).astype(int), color)
    return VideoFrame.from_ndarray(canvas, format="bgr24")


class VisionTests(unittest.TestCase):
    def test_permutations_and_shortest_path(self):
        state = apply(["F", "U", "R2"])
        for move in PERMS:
            self.assertEqual(turn(turn(state, move), inverse(move)), state)
        wrong = apply(["U", "U", "L", "L'"], state)
        self.assertEqual(shortest_recovery(wrong, state, ["L", "L'", "U'", "U'"]), ["U2"])
        self.assertEqual(len(VIEWS), 24)

    def test_projected_rgbs_and_purple(self):
        state = apply(["B2", "F'", "R2", "U", "L", "D"])
        for pose in VIEWS:
            samples = patches(render(state, pose), accelerated=True)
            expected = np.frombuffer(state, np.uint8)[VIEWS[pose]]
            np.testing.assert_array_equal(classify_cpu(samples, BASE), expected)
        purple = np.full((27, 49, 3), [148, 210, 170], dtype=np.uint8)
        self.assertTrue((classify_batch([purple], BASE) == -1).all())
        with self.assertRaises(ValueError):
            Calibration().finish()

    def test_reconstruction_and_release(self):
        scramble = ["R", "U", "F2", "L'"]
        solution = [inverse(m) for m in reversed(scramble)]
        states = [apply(scramble)]
        for m in solution:
            states.append(turn(states[-1], m))
        frames = deque()
        for i, state in enumerate(states):
            pose = (0, 2, 1) if i < 2 else (2, 3, 1)
            for j in range(5):
                frames.append((100*i + 18*j, render(state, pose)))
        moves = reconstruct(frames, scramble, BASE, 500, lambda p: None)
        self.assertEqual([m["move"] for m in moves], solution)
        self.assertEqual([m["ms"] for m in moves], [100, 200, 300, 400])
        self.assertFalse(frames)
        bad = deque((15*i, render(states[0])) for i in range(7))
        with self.assertRaises(ValueError):
            reconstruct(bad, scramble, BASE, 150, lambda p: None)
        self.assertFalse(bad)

    def test_slice_metric(self):
        state = apply(["R", "L'"])
        frames = deque((i*20, render(state if i<5 else SOLVED)) for i in range(12))
        moves = reconstruct(frames, ["R", "L'"], BASE, 250, lambda p: None)
        self.assertEqual(len(moves), 2)
        self.assertEqual(sum(m["stm"] for m in moves), 1)

    def test_calibrate_all_six_and_capture_limit(self):
        calibration = Calibration()
        for pose in VIEWS:
            calibration.observe(patches(render(SOLVED, pose)))
        np.testing.assert_allclose(calibration.finish(), BASE, atol=2)
        session = Session()
        session.load(["R"])
        session.inspect("test", 115, True)
        session.recent.append((99.95, render(turn(SOLVED, "R"))))
        session.begin(100)
        self.assertEqual(len(session.frames), 1)
        with patch("backend.session.MAX_BYTES", 64):
            session.append(100.1, render(SOLVED))
        self.assertFalse(session.frames)
        self.assertEqual(session.size, 0)
        self.assertIn("recording limit", session.problem)
