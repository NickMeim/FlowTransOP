"""Convergence diagnostics must not confuse worsening losses with stability."""
import unittest

from summarize_scientific_pilot import window_diagnostic


class PilotDiagnosticsTests(unittest.TestCase):
    def test_improvement_and_deterioration_are_both_flagged(self):
        for last, expected in ((8.0, -.2), (12.0, .2)):
            result = window_diagnostic([10.0]*10+[last]*10, 10, .05)
            self.assertAlmostEqual(result["relative_window_change"], expected)
            self.assertFalse(result["within_stability_threshold"])
        self.assertTrue(window_diagnostic([10.0]*20, 10, .05)["within_stability_threshold"])

    def test_incomplete_or_nonfinite_history_is_rejected(self):
        for values in ([1.0]*19, [1.0]*19+[float("nan")]):
            with self.assertRaises(ValueError):
                window_diagnostic(values, 10, .05)


if __name__ == "__main__":
    unittest.main()
