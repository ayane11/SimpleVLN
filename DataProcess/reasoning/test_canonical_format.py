import unittest

from canonical_v5 import _source_span, validate_canonical_reason
from dagger_binary_policy import validate as binary_validate


class CanonicalFormattingTests(unittest.TestCase):
    def memory(self, span, plan):
        return dict(scene="A doorway opens into the tiled bathroom.",
                    evidence_steps=[0], progress="I have passed the sink and reached the doorway.",
                    instruction_span=span, next_plan=plan)

    def check(self, instr, span, plan):
        value = self.memory(span, plan)
        self.assertIs(value, validate_canonical_reason(value, [0], instr, None))
        self.assertIn(value["instruction_span"], instr)
        return value

    def test_known_source_typos_and_spacing(self):
        for actual, quoted in [
            ("Turn left atnd stop in bathroom.", "Turn left and stop in bathroom."),
            ("Go staright towards the bathroom.", "Go straight towards the bathroom."),
            ("Walk in front of the toilet .", "Walk in front of the toilet."),
            ("Wat at the entrance.", "Wait at the entrance."),
            ("ithrough the room with a red rug", "through the room with a red rug"),
            ("Wake until you see a doorway. Wait there.", "Wait until you see a doorway. Wait there."),
            ("GO through the  doorway.", "Go through the doorway."),
        ]:
            with self.subTest(quoted=quoted):
                self.assertEqual(_source_span(quoted, actual), actual)

    def test_walk_quote_restores_unique_misspelled_source_clause(self):
        prefix = "Leave the bathroom.  "
        source = "Wake until you see a doorway to a room with many round tables and chairs and two large wooden doors."
        instruction = prefix + source + "  Wait there."
        for ending, expected in [("", source), (" Wait there.", source + "  Wait there.")]:
            with self.subTest(ending=ending):
                quote = source.replace("Wake", "Walk", 1) + ending
                self.assertEqual(_source_span(quote, instruction), expected)

    def test_walk_quote_does_not_change_actions_or_guess_a_route(self):
        quote = "Walk until you see a doorway to a room with two large wooden doors."
        typo = quote.replace("Walk", "Wake", 1)
        cases = [
            (quote, quote.replace("Walk", "Wait", 1)),
            (quote.replace("Walk", "Wait", 1), quote),
            (quote, "Do not " + typo),
            (quote, typo + " " + typo),
            (quote, typo.replace("two", "three")),
            (quote.replace("to a room", "to the left of a room"), typo),
            (quote, typo.replace("see a doorway", "see the stairs and then a doorway")),
            ("Walk until you see", typo),
        ]
        for proposed, instruction in cases:
            with self.subTest(proposed=proposed, instruction=instruction), self.assertRaises(ValueError):
                _source_span(proposed, instruction)

    def test_contiguous_spatial_tail(self):
        for actual, quoted, result in [
            ("Walk passed the two large beds and into the bathroom, stopping near the sink.",
             "Walk into the bathroom, stopping near the sink.", "into the bathroom, stopping near the sink."),
            ("Walk towards the stairs and then towards the sofas. Wait by the white and gold sofa.",
             "Walk towards the sofas. Wait by the white and gold sofa.",
             "towards the sofas. Wait by the white and gold sofa."),
        ]:
            self.assertEqual(_source_span(quoted, actual), result)

    def test_substitution_or_ambiguous_anchor_not_allowed(self):
        for span, instr in [
            ("Turn left towards the stairs.", "Turn right towards the stairs."),
            ("Walk into the room and stop.", "Do not go into the room and stop. Then go into the room and stop."),
            ("Go to the second bathroom.", "Go to the first bathroom."),
            (".", "Walk down the stairs. Stop there."),
            ("Walk into the room and stop.", "Do not go into the room and stop."),
        ]:
            with self.subTest(span=span), self.assertRaises(ValueError):
                _source_span(span, instr)

    def test_stops_are_normalized_without_guessing_landmarks(self):
        for text in ["Stop.", "Stop moving.", "Wait here."]:
            value = self.check("Enter the room and stop.", "Enter the room and stop.", text)
            self.assertIn("at the current position", value["next_plan"])
        for plan in ["Turn left.", "Go straight."]:
            with self.assertRaises(ValueError):
                self.check("Go straight.", "Go straight.", plan)

    def test_quantity_must_be_in_the_quoted_subtask(self):
        ins = "Turn around 180 degrees. Wait by the sink."
        v = self.memory("Turn around 180 degrees.", "Turn around 180 degrees and face the other wall.")
        v["progress"] = "The 180-degree turn is not yet complete."
        self.assertIs(v, validate_canonical_reason(v, [0], ins, None))
        for value in [self.memory("Wait by the sink.", v["next_plan"]),
                      self.memory(v["instruction_span"], "Turn around 90 degrees and face the other wall.")]:
            with self.assertRaisesRegex(ValueError, "numeric motion unit"):
                validate_canonical_reason(value, [0], ins, None)

    def test_binary_student_contains_same_literal_span_as_ordinary(self):
        ins = "Turn left atnd stop in bathroom."
        msg = {"is_deviated": False, "memory": self.memory("Turn left and stop in bathroom.", "Stop.")}
        binary_validate(msg, [0], ins)
        self.assertEqual(self.check(ins, "Turn left and stop in bathroom.", "Stop."), msg["memory"])

    def test_short_spatial_goal(self):
        self.assertEqual(self.check("Enter bathroom.", "Enter bathroom.", "Enter bathroom.")["next_plan"], "Enter bathroom.")
        with self.assertRaises(ValueError):
            self.check("Walk through the hall again.", "Walk through the hall again.", "Walk again.")


if __name__ == "__main__":
    unittest.main()
