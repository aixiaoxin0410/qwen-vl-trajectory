import math
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_nuscenes import (
    quaternion_to_rotation_matrix,
    global_pose_to_current_ego,
    classify_instruction,
    RuleConfig,
    connected_lane_steps,
    build_record,
)
from demo import build_demo


def pose(x, y, yaw):
    angle = math.radians(yaw) / 2
    return {
        "translation": [x, y, 0],
        "rotation": [math.cos(angle), 0, 0, math.sin(angle)],
    }


class GeometryTests(unittest.TestCase):
    def test_90_degree_ego_frame(self):
        result = global_pose_to_current_ego(pose(10, 20, 90), pose(7, 25, 120))
        np.testing.assert_allclose(result, [5, 3, 30], atol=1e-10)

    def test_nonunit_quaternion_is_normalized(self):
        np.testing.assert_allclose(
            quaternion_to_rotation_matrix([2, 0, 0, 0]), np.eye(3)
        )

    def test_invalid_quaternion_rejected(self):
        for quaternion in ([0, 0, 0, 0], [1, 2, 3], [float("nan"), 0, 0, 0]):
            with self.subTest(quaternion=quaternion), self.assertRaises(ValueError):
                quaternion_to_rotation_matrix(quaternion)

    def test_heading_wraparound(self):
        self.assertAlmostEqual(
            global_pose_to_current_ego(pose(0, 0, 179), pose(0, 0, -179))[2], 2
        )

    def test_global_rigid_transform_invariance(self):
        a, b = pose(0, 0, 0), pose(8, 4, 20)
        angle = math.radians(55)
        rotated = pose(
            100 + 8 * math.cos(angle) - 4 * math.sin(angle),
            200 + 8 * math.sin(angle) + 4 * math.cos(angle),
            75,
        )
        np.testing.assert_allclose(
            global_pose_to_current_ego(a, b),
            global_pose_to_current_ego(pose(100, 200, 55), rotated),
            atol=1e-10,
        )


class RuleTests(unittest.TestCase):
    def test_synthetic_round_trip_and_cases(self):
        result = build_demo()
        self.assertEqual(
            [r["instruction"]["code"] for r in result["cases"]],
            ["left", "straight", "right", "uncertain", "uncertain"],
        )
        straight = result["cases"][1]["future_xy"]
        np.testing.assert_allclose(
            straight, [[3, 0], [6, 0], [9, 0], [12, 0], [15, 0], [18, 0]], atol=1e-12
        )

    def test_left_right_symmetry(self):
        left, _, right, *_ = build_demo()["cases"]
        np.testing.assert_allclose(
            np.asarray(left["future_xy"]) * [1, -1], right["future_xy"], atol=1e-12
        )

    def test_empty_future_abstains(self):
        self.assertEqual(
            classify_instruction([], 0, RuleConfig()).detail, "missing_future"
        )

    def test_invalid_future_rejected(self):
        for points in ([[1, float("nan")]], [[1, 2, 3]]):
            with self.subTest(points=points), self.assertRaises(ValueError):
                classify_instruction(points, 0, RuleConfig())

    def test_numpy_input_supported(self):
        result = classify_instruction(np.asarray([[3, 0], [6, 0]]), 0, RuleConfig())
        self.assertEqual(result.code, "straight")

    def test_map_cycles_terminate(self):
        class Map:
            def get_outgoing_lane_ids(self, lane):
                return {"a": ["b"], "b": ["a", "c"], "c": []}[lane]

        self.assertEqual(connected_lane_steps(Map(), "a", "c"), 2)
        self.assertIsNone(connected_lane_steps(Map(), "a", "missing"))
        self.assertIsNone(connected_lane_steps(Map(), "a", "c", max_depth=1))


class SamplingTests(unittest.TestCase):
    @staticmethod
    def record(times):
        class FakeNuScenes:
            def get(self, table, token):
                if table == "sample":
                    index = int(token)
                    return {
                        "token": token,
                        "scene_token": "scene",
                        "next": str(index + 1) if index < 6 else "",
                        "data": {"CAM_FRONT": str(index)},
                    }
                if table == "sample_data":
                    return {
                        "timestamp": int(times[int(token)] * 1e6),
                        "ego_pose_token": token,
                        "filename": "front.jpg",
                    }
                if table == "ego_pose":
                    return pose(int(token) * 3, 0, 0)
                if table == "scene":
                    return {"log_token": "log"}
                if table == "log":
                    return {"location": "synthetic-map-for-unit-test"}
                raise KeyError(table)

        return build_record(
            FakeNuScenes(),
            "0",
            "unused",
            "CAM_FRONT",
            "CAM_FRONT",
            RuleConfig(),
            {},
            False,
        )

    def test_regular_samples_eligible(self):
        self.assertTrue(self.record([0, 0.5, 1, 1.5, 2, 2.5, 3])["training_eligible"])

    def test_correct_endpoint_does_not_hide_bad_intermediate_timing(self):
        record = self.record([0, 0.1, 1, 1.5, 2, 2.5, 3])
        self.assertEqual(record["actual_horizon_s"], 3)
        self.assertFalse(record["training_eligible"])


if __name__ == "__main__":
    unittest.main()
