"""Regression tests for STOP timing independent of canonical memory validation."""
import unittest

from canonical_v5 import check, validate_canonical_reason


class StopTimingTests(unittest.TestCase):
    def test_timing_disagreement_does_not_discard_valid_memory(self):
        instruction = "Follow the hallway to the stairs and stop there."
        for remaining, plan in ((8, "Stop in the hallway."), (0, "Proceed towards the stairs.")):
            with self.subTest(remaining=remaining):
                memory = dict(scene="A hallway with stairs ahead.",
                              evidence_steps=[4], progress="The stairs are visible beyond the hallway.",
                              instruction_span="Follow the hallway to the stairs", next_plan=plan)
                self.assertTrue(check(memory, remaining == 0, remaining))
                self.assertEqual(validate_canonical_reason(memory, [4], instruction, remaining), memory)
                with self.assertRaisesRegex(ValueError, "evidence_steps"):
                    validate_canonical_reason(dict(memory, evidence_steps=[9]), [4], instruction, remaining)


if __name__ == "__main__":
    unittest.main()
