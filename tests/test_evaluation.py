import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trajectory_io import (
    displacement_metrics,
    validate_splits,
    validate_instruction_protocol,
    accumulation_divisor,
    load_training_records,
    prepare_training_output,
    FRAME,
)
from evaluate_predictions import evaluate


class EvaluationTests(unittest.TestCase):
    def test_training_does_not_overwrite_existing_experiment(self):
        with tempfile.TemporaryDirectory() as directory:
            output = prepare_training_output(Path(directory) / "experiment")
            artifact = output / "history.jsonl"
            artifact.write_text('{"epoch":1}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare_training_output(output)
            self.assertEqual(artifact.read_text(encoding="utf-8"), '{"epoch":1}\n')

    def test_ade_fde_have_different_time_aggregation(self):
        prediction = np.zeros((6, 2))
        prediction[-1] = [3, 4]
        metrics = displacement_metrics(prediction, np.zeros((6, 2)))
        self.assertAlmostEqual(metrics["ade_m"], 5 / 6)
        self.assertAlmostEqual(metrics["fde_m"], 5)

    def test_shape_mismatch_rejected_instead_of_broadcast(self):
        with self.assertRaises(ValueError):
            displacement_metrics([[0, 0]], np.zeros((6, 2)))

    def test_nonfinite_prediction_rejected(self):
        value = np.zeros((6, 2))
        value[1, 1] = np.inf
        with self.assertRaises(ValueError):
            displacement_metrics(value, np.zeros((6, 2)))

    def test_scene_overlap_rejected(self):
        with self.assertRaises(ValueError):
            validate_splits(
                [{"scene_token": "one", "sample_token": "a"}],
                [{"scene_token": "one", "sample_token": "b"}],
            )

    def test_disjoint_scenes_allowed(self):
        validate_splits(
            [{"scene_token": "one", "sample_token": "a"}],
            [{"scene_token": "two", "sample_token": "b"}],
        )

    def test_weak_instruction_requires_explicit_oracle_protocol(self):
        record = {"instruction_source": "future_trajectory_rule"}
        with self.assertRaises(ValueError):
            validate_instruction_protocol([record], "external")
        validate_instruction_protocol([record], "weak-oracle")

    def test_incomplete_gradient_group_scaling(self):
        self.assertEqual(
            [accumulation_divisor(i, 10, 4) for i in range(1, 11)], [4] * 8 + [2] * 2
        )

    def test_ineligible_records_are_not_trained(self):
        eligible = {
            "training_eligible": True,
            "sample_token": "a",
            "scene_token": "s",
            "image_relpath": "front.jpg",
            "future_xy": [[1, 0]] * 6,
            "instruction": {"text_zh": "保持直行"},
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "records.jsonl"
            path.write_text(
                json.dumps({"training_eligible": False}) + "\n" + json.dumps(eligible),
                encoding="utf-8",
            )
            self.assertEqual(len(load_training_records(path)), 1)

    def test_synthetic_metrics_cannot_enter_real_report(self):
        record = {
            "instruction_source": "user_command",
            "coordinate_frame": FRAME,
            "sample_token": "a",
            "synthetic": True,
            "prediction_xy": [[0, 0]] * 6,
            "future_xy": [[0, 0]] * 6,
        }
        with self.assertRaises(ValueError):
            evaluate([record], "external")

    def test_real_report_labels_protocol(self):
        record = {
            "instruction_source": "user_command",
            "coordinate_frame": FRAME,
            "sample_token": "a",
            "synthetic": False,
            "prediction_xy": [[3, 4]] * 6,
            "future_xy": [[0, 0]] * 6,
        }
        result = evaluate([record], "external")
        self.assertEqual(result["ade_m"], 5)
        self.assertEqual(result["instruction_protocol"], "external")


if __name__ == "__main__":
    unittest.main()
