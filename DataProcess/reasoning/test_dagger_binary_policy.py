"""Pure CPU regression tests for the binary DAgger-only policy."""
import copy
import json
import unittest

from dagger_binary_policy import (FIELDS, REVISION, student_steps, visual_messages, validate,
                                  disputes, project, physical_conflict)

I = "Continue down the stairs and turn left at the landing."
G = {"truth": "confirmed_error", "observed_motion": "ascended", "facts": ["DO_NOT_SEND_1.741m"]}
C = {"truth": "confirmed_consistent", "observed_motion": "descended", "facts": ["DO_NOT_SEND_secret_hall"]}
U = {"truth": "unknown", "observed_motion": None, "facts": ["PRIVATE_UNRESOLVED"]}
IM = [f"/server/view_{i}.jpg" for i in range(20)]


def answer(flag, progress="I can see the railing beside the stair treads."):
    return dict(is_deviated=flag, memory=dict(
        scene="Wooden stairs and a railing are visible.", evidence_steps=[2, 4], progress=progress,
        instruction_span="Continue down the stairs", next_plan="Identify the descending section of the staircase."))


class BinaryPolicy(unittest.TestCase):
    def test_student_images(self):
        from convert_vln import sample_history_plus_current, normalize_pair
        for t in [0, 1, 3, 8, 9, 205, 420]:
            self.assertEqual(student_steps(t), normalize_pair(sample_history_plus_current(list(range(t + 1)), 8)))

    def test_revision_is_original_inputs_and_feedback_only(self):
        v = answer(True)
        first = visual_messages(I, IM, 4)
        revised = visual_messages(I, IM, 4, v)
        self.assertEqual(first, revised[:2])
        self.assertEqual(json.loads(revised[-2]["content"]), v)
        self.assertEqual(revised[-1]["content"], REVISION)
        self.assertIn("local movement", REVISION)
        self.assertIn("does not establish", REVISION)
        self.assertNotIn("view_5.jpg", json.dumps(revised))
        self.assertNotIn("DO_NOT_SEND", json.dumps(revised))
        self.assertNotIn("PRIVATE_UNRESOLVED", json.dumps(revised))
        with self.assertRaises(ValueError):
            visual_messages(I, IM, 4, answer(False))

    def test_binary_only(self):
        for bad in [0, 1, "true", "false", None, "unknown"]:
            with self.assertRaises(ValueError):
                validate(answer(bad), [2, 4], I)
        for v in [dict(answer(False), audit="x"), dict(is_deviated=False)]:
            with self.assertRaises(ValueError):
                validate(v, [2, 4], I)

    def test_invalid_field_evidence_quote_or_privileged_text(self):
        for k, val in [("extra", 1), ("evidence_steps", [4, 5]), ("evidence_steps", [2]),
                       ("instruction_span", "turn around"), ("progress", "The teacher confirmed my correction.")]:
            v=answer(False);v["memory"][k]=val
            with self.assertRaises(ValueError):
                validate(v, [2, 4], I)

    def test_exactly_one_quadrant_requests_revision(self):
        for g in [G, C, U]:
            for flag in [True, False]:
                self.assertEqual(bool(disputes(answer(flag), g)), flag and g is C)
        self.assertFalse(disputes(None, C))

    def test_keep_original_no_rewrite(self):
        for g, flag in [(G, True), (G, False), (C, False), (U, True), (U, False)]:
            raw=answer(flag); original=copy.deepcopy(raw)
            v=validate(raw, [2, 4], I)
            p=project(v, answer(not flag), g)
            self.assertEqual(p["student"], original["memory"])
            self.assertEqual(set(p["student"]), set(FIELDS))
            self.assertEqual(p["final_is_deviated"], flag)
            self.assertEqual(raw, original)
            if g is U:self.assertEqual(p["verification"], "unverified")

    def test_revision_success_and_failure_are_separate(self):
        a=answer(True);b=answer(False,"The nearest visible landmark is the wooden railing.")
        q=project(a,b,C,[],I)
        self.assertEqual(q["student"],b["memory"]);self.assertEqual(q["source"],"revision")
        for v in [None,a,answer(False,"I am off course."),answer(False,"I ascended the staircase.")]:
            self.assertIsNone(project(a,v,C)["student"])
        self.assertIsNone(project(None,b,C)["student"])

    def test_failed_to_detect_is_retained_except_contradicted_physical_assertion(self):
        for progress in ["I can see the downward stairs.", "I need to descend the stairs.",
                         "I am not sure whether I descended.", "I have not descended the stairs."]:
            v=answer(False,progress)
            self.assertEqual(project(v,None,G)["student"],v["memory"])
        for progress in ["I have successfully descended the stairs.", "I am descending the staircase.", "I walked down these steps."]:
            v=answer(False,progress)
            self.assertIsNone(project(v,None,G)["student"])
            self.assertEqual(project(v,None,U)["student"],v["memory"])
            # A return can make both directions true at different points.
            self.assertFalse(physical_conflict(v["memory"],dict(G,recovery_state="recovered_stair_displacement")))

    def test_turn_conflict_needs_specific_committed_motion(self):
        cert=dict(G, observed_motion="turned_right_and_advanced")
        self.assertIsNotNone(project(answer(False,"I can see a left opening."),None,cert)["student"])
        self.assertIsNone(project(answer(False,"I turned left and advanced."),None,cert)["student"])


if __name__ == "__main__":
    unittest.main()
