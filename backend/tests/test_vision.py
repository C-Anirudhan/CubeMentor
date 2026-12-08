"""Deterministic BGR video fixture; exercises the actual detector and CUDA path."""
from collections import deque
import unittest
from unittest.mock import patch

from av import VideoFrame
import numpy as np

from backend.cube import SOLVED, VIEWS, PERMS, apply, inverse, shortest_recovery, turn
from backend.cv_engine import (BASE, UNIT, Calibration, Tracker, classify_batch,
                               classify_cpu, cv2, detect, patches, reconstruct, box_faces,
                               draw_sticker_dots, MARKER_BGR, cube_box, sample_grid, sticker_bounds)
from backend.session import Session


def render(state, pose=(0, 2, 1)):
    h, w = 360, 480
    outline = np.float32([(0,-.42),(.36,-.24),(.36,.21),(0,.42),(-.36,.21),(-.36,-.24)])
    points = outline*h + np.float32([w/2, h/2])
    points = np.vstack((points, [w/2, h*.46])).astype("float32") + [4, -3]
    canvas = np.zeros((h, w, 3), np.uint8)
    colors = cv2.cvtColor(BASE.astype("uint8")[None], cv2.COLOR_HSV2BGR)[0]
    labels = np.frombuffer(state, np.uint8)[VIEWS[pose]]
    for face, quad in enumerate(((0,1,6,5),(5,6,3,4),(6,1,2,3))):
        transform = cv2.getPerspectiveTransform(UNIT, points[list(quad)].astype("float32"))
        for cell in range(9):
            r, c = divmod(cell, 3)
            vertices = (UNIT*.92 + [.04+c, .04+r])/3
            polygon = cv2.perspectiveTransform(vertices.astype("float32")[None], transform)[0]
            color = colors[labels[face*9 + cell]].tolist()
            cv2.fillConvexPoly(canvas, np.rint(polygon).astype(int), color)
    return VideoFrame.from_ndarray(canvas, format="bgr24")


class VisionTests(unittest.TestCase):
    def test_missing_right_face_junction_and_preview_dots(self):
        frame = render(turn(SOLVED, "U"))
        pixels = frame.to_ndarray(format="bgr24")
        cv2.circle(pixels, (309, 210), 16, (0, 0, 0), -1)
        with patch("backend.cv_engine.cube_box", return_value=([113, 24, 376, 331], .95)):
            _, overlay = detect(VideoFrame.from_ndarray(pixels, format="bgr24"), BASE)
        self.assertEqual(len(overlay["dots"]), 27)
        u, f, r = [face["polygon"] for face in overlay["faces"]]
        self.assertEqual(u[2], f[1])
        self.assertEqual(u[2], r[0])
        expected = np.frombuffer(turn(SOLVED, "U"), np.uint8)[VIEWS[(0, 2, 1)]].astype(int)
        expected[22] = -1
        self.assertEqual(overlay["dotColors"], expected.tolist())
        preview = np.zeros_like(pixels)
        draw_sticker_dots(preview, overlay)
        for (x, y), color in zip(overlay["dots"], expected):
            actual = preview[round(y * 360), round(x * 480)]
            np.testing.assert_equal(actual, MARKER_BGR[color] if color >= 0 else [125]*3)

    def test_turn_requires_twenty_matches_and_two_consecutive_frames(self):
        tracker = Tracker(SOLVED)
        indices = VIEWS[(0, 2, 1)]
        tracker.observe(np.frombuffer(SOLVED, np.uint8)[indices], 0)
        changed = np.frombuffer(turn(SOLVED, "U"), np.uint8)[indices].astype(int)
        changed[[0, 1]] = -1
        changed[[2, 3, 5, 6, 7]] = 3
        self.assertIsNone(tracker.observe(changed, 20))
        noisy = changed.copy()
        noisy[8] = 3
        self.assertIsNone(tracker.observe(noisy, 40))
        self.assertIn("Rejected: 19 matches", tracker.hint)
        self.assertIsNone(tracker.observe(changed, 60))
        self.assertEqual(tracker.observe(changed, 80), {"turns": ("U",), "ms": 60})
        self.assertIn("20 matches", tracker.hint)

    def test_brief_reverse_and_two_sticker_improvement(self):
        tracker = Tracker(SOLVED)
        view = VIEWS[(0, 2, 1)]
        solved = np.frombuffer(SOLVED, np.uint8)[view].astype(int)
        changed = np.frombuffer(turn(SOLVED, "U"), np.uint8)[view].astype(int)
        tracker.observe(solved, 0)
        for ms in (20, 40):
            event = tracker.observe(changed, ms)
        self.assertEqual(event["turns"], ("U",))
        weak = solved.copy()
        weak[np.flatnonzero(solved != changed)[1:]] = -1
        for ms in (80, 100, 120):
            self.assertIsNone(tracker.observe(weak, ms))
            self.assertIn("fewer than two", tracker.hint)
        for ms, labels in [(140, solved), (180, changed), (200, solved)]:
            self.assertIsNone(tracker.observe(labels, ms))
        self.assertEqual(tracker.observe(solved, 220), {"turns": ("U'",), "ms": 200})

    def test_glare_skin_and_purple_patch_medians(self):
        colors = np.uint8([*BASE, [12, 96, 195], [148, 210, 170]])
        patches = np.repeat(colors[:, None], 25, axis=1)
        patches[:, :8] = [0, 0, 255]
        patches[:, 8:10] = [0, 0, 0]
        expected = [0, 1, 2, 3, 4, 5, -1, -1]
        np.testing.assert_equal(classify_cpu(patches, BASE), expected)
        np.testing.assert_equal(classify_batch([patches], BASE)[0], expected)

    def test_box_geometry_and_local_y_refinement(self):
        image = np.zeros((300, 400, 3), np.uint8)
        box = [47, 23, 247, 223]
        faces = box_faces(image, box)
        expected = np.float32([[147, 23], [247, 71], [143, 115], [47, 71],
                               [143, 223], [47, 175], [247, 175]])
        np.testing.assert_allclose(faces, expected[[[0,1,2,3], [3,2,4,5], [2,1,6,4]]])
        junction = np.array([146, 118])
        for endpoint in expected[[1, 4, 3]]:
            cv2.line(image, tuple(junction), tuple(endpoint.astype(int)), (255,255,255), 1)
        refined = box_faces(image, box)
        self.assertLess(np.linalg.norm(refined[0,2] - junction), 3)
        np.testing.assert_equal(refined[0,2], refined[1,1])
        np.testing.assert_equal(refined[0,2], refined[2,0])
        np.testing.assert_equal(refined[2, 1:], faces[2, 1:])

    def test_tight_bounds_and_adjustable_grid(self):
        hsv = np.zeros((100, 100, 3), np.uint8)
        hsv[15:85, 10:90] = BASE[2]
        hsv[:8] = [12, 96, 195]
        hsv[93:] = [148, 210, 170]
        self.assertEqual(sticker_bounds(hsv, [0,0,100,100], BASE), [10,15,90,85])
        for scale in (.85, 1., 1.15):
            _, points = sample_grid(hsv, UNIT * 100, scale)
            np.testing.assert_allclose(points[4], [.5, .5])
            np.testing.assert_allclose(points[[0,8], 0], [.5-.32*scale, .5+.32*scale], atol=1e-6)

    def test_detector_requests_only_cube_boxes(self):
        from types import SimpleNamespace
        import torch
        image = np.zeros((96, 128, 3), np.uint8)
        with patch("backend.cv_engine.load_pose_model") as load:
            prediction = load.return_value.predict
            boxes = unittest.mock.MagicMock()
            boxes.__len__.return_value = 1
            boxes.xyxy = torch.tensor([[13., 9., 83., 79.]])
            boxes.conf = torch.tensor([.93])
            prediction.return_value = [SimpleNamespace(boxes=boxes)]
            box, confidence = cube_box(image)
            self.assertEqual(box, [13, 9, 83, 79])
            self.assertAlmostEqual(confidence, .93)
            self.assertEqual(prediction.call_args.kwargs["classes"], [0])

    def test_red_row_is_one_front_face_and_one_u_turn(self):
        tracker = Tracker(SOLVED)
        with patch("backend.cv_engine.cube_box", return_value=([113, 24, 376, 331], .95)):
            for ms, state in enumerate([SOLVED] + [turn(SOLVED, "U")] * 3):
                samples, overlay = detect(render(state), BASE)
                labels = classify_cpu(samples, BASE)
                self.assertEqual([f["name"] for f in overlay["faces"]], ["U", "F", "R"])
                if ms:
                    self.assertEqual(labels[9:18].tolist(), [1]*3 + [2]*6)
                event = tracker.observe(labels, ms*20)
                self.assertEqual(event, {"turns": ("U",), "ms": 20} if ms == 2 else None)
            # Change the visible center colors with a regrip: screen labels stay fixed.
            _, overlay = detect(render(SOLVED, (2, 3, 1)), BASE)
            self.assertEqual([f["name"] for f in overlay["faces"]], ["U", "F", "R"])

    def test_missing_side_face_predictions(self):
        pose = (0, 2, 1)
        state = apply(["F", "R", "U2"])
        image = render(state, pose).to_ndarray(format="bgr24")
        # Dim the lower part of the image and add sticker-colored clutter outside the box.
        image[165:] = (image[165:] * .73).astype(np.uint8)
        image[60:220, :95] = (0, 150, 255)
        frame = VideoFrame.from_ndarray(image, format="bgr24")
        with patch("backend.cv_engine.cube_box", return_value=([113, 24, 376, 331], .95)):
            _, overlay = detect(frame, BASE)
        self.assertTrue(overlay["locked"])
        self.assertEqual([f["name"] for f in overlay["faces"]], ["U", "F", "R"])
        self.assertTrue(all(len(f["polygon"]) == 4 for f in overlay["faces"]))
        self.assertEqual(len(overlay["dots"]), 27)
        self.assertEqual(overlay["dotColors"], np.frombuffer(state, np.uint8)[VIEWS[pose]].tolist())

    def test_one_face_cannot_commit_a_turn(self):
        initial = apply(["F", "R", "U2", "D", "B'", "L2"])
        tracker = Tracker(initial)
        def observation(state):
            labels = np.full(27, -1)
            labels[:9] = np.frombuffer(state, np.uint8)[:9]
            labels[[0, 8]] = -1
            return labels
        tracker.observe(observation(initial), 0)
        changed = observation(turn(initial, "R'"))
        self.assertIsNone(tracker.observe(changed, 20))
        self.assertIsNone(tracker.observe(changed, 40))
        self.assertIsNone(tracker.observe(changed, 60))
        self.assertIn("20 known", tracker.hint)
        self.assertEqual(tracker.state, initial)

    def test_free_motion_regrip_and_occlusion(self):
        state = apply(["U","B","R2","F"])
        tracker = Tracker(state)
        for index,(angle,scale,x,y) in enumerate([(0,.47,98,90),(79,.59,490,184),(-124,.65,165,287)]):
            pose = list(VIEWS)[index*5]
            bgr = render(state,pose).to_ndarray(format="bgr24")
            transform = cv2.getRotationMatrix2D((240,180),angle,scale)
            transform[:,2] += [x-240,y-180]
            img = cv2.warpAffine(bgr,transform,(620,420))
            cv2.rectangle(img,(370,300),(570,397),(160,175,211),-1)
            cv2.circle(img,(320,76),39,(155,32,167),-1)
            samples, data = detect(VideoFrame.from_ndarray(img,format="bgr24"),BASE)
            self.assertTrue(data["locked"],(angle,len(data["dots"])))
            points = np.array(data["dots"])*[620,420]
            np.testing.assert_allclose(points.mean(0),[x,y],atol=22)
            labels = classify_cpu(samples,BASE)
            self.assertIsNone(tracker.observe(labels,index*80))
            if (labels >= 0).sum() >= 21:
                self.assertEqual(tracker.last_match, index*80)
            else:
                self.assertIn("20 known", tracker.hint)
                self.assertNotEqual(tracker.last_match, index*80)
            tracker.observe(np.full(27,-1),index*80+20)
        empty,overlay = detect(VideoFrame.from_ndarray(np.zeros_like(img),format="bgr24"),BASE)
        self.assertFalse(overlay["dots"])
        self.assertFalse(overlay["locked"])
    def test_permutations_and_shortest_path(self):
        state = apply(["F", "U", "R2"])
        for move in PERMS:
            self.assertEqual(turn(turn(state, move), inverse(move)), state)
        wrong = apply(["U", "U", "L", "L'"], state)
        self.assertEqual(shortest_recovery(wrong, state, ["L", "L'", "U'", "U'"]), ["U2"])
        self.assertEqual(len(VIEWS), 24)

    def test_perspective_turn_with_hand_covering_the_cube(self):
        start = apply(["U","F","L2"])
        dst = np.float32([(124,6),(540,110),(466,402),(25,293)])
        H = cv2.getPerspectiveTransform(np.float32([(0,0),(479,0),(479,359),(0,359)]),dst)
        tracker = Tracker(start)
        turns = []
        for i in range(7):
            state = start if i<3 else turn(start,"B'")
            source = render(state, (0,2,1) if i<3 else (2,3,1)).to_ndarray(format="bgr24")
            img = cv2.warpPerspective(source,H,(580,430))
            if i==2:
                cv2.ellipse(img,(280,196),(171,112),28,0,360,(115,154,210),-1)
            samples,_ = detect(VideoFrame.from_ndarray(img,format="bgr24"),BASE)
            event = tracker.observe(classify_cpu(samples,BASE),30*i)
            if event:
                turns.extend(event["turns"])
        self.assertEqual(turns,["B'"])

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
