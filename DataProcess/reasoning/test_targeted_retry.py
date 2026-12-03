"""Contract tests for scoped canonical v5.5 retry prompts and stored responses."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import generate as g
from canonical_v5 import validate_canonical_reason, canonical_reason_text
from response_reuse import load_responses, request_identity


class StubTeacher:
    def __init__(self, answers):
        self.answers = iter(answers)
        self.calls = []

    def generate(self, messages):
        self.calls.append(copy.deepcopy(messages))
        return {"text": next(self.answers)}


class TargetedRetryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.msg = [{"role":"system","content":"Test system"}, {"role":"user","content":[
            {"type":"text","text":"Annotate navigation.\nPrevious navigation memory (3 steps ago, fallible): old"},
            {"type":"text","text":"causal history/current: step=23"},
            {"type":"text","text":"causal history/current: step=26"}]}]
        self.settings = {"canonical_v5": True}
        self.ins = "Go through the door."
        self.base = dict(scene="A hallway leads to a door.",
                         evidence_steps=[23,26], progress="The doorway is visible ahead.",
                         instruction_span="Go through the door.", next_plan="Continue toward the open door.")
        self.long = {**self.base, "scene": " ".join(["hallway"] * 31)}
        self.oldcache = g.REUSED_RESPONSES
        self.addCleanup(setattr, g, "REUSED_RESPONSES", self.oldcache)
        g.REUSED_RESPONSES = {}

    def valid(self, value):
        return validate_canonical_reason(value, [23,26], self.ins, 0)

    def test_scene_only_targets_overlong_values(self):
        for err in ["scene must be 3-28 words, got 2", "progress must be 3-28 words, got 2",
                    "next_plan must be 3-26 words, got 2",
                    "Total word count must be 15-65 words, got 14", "Stopping conflict"]:
            self.assertIsNone(g.canonical_retry_messages(self.msg, "{}", err))
        normal = StubTeacher([json.dumps(self.base)])
        self.assertEqual(g.request_json(normal, self.msg, self.valid, self.settings, self.root, 3)[0], self.base)
        self.assertEqual(normal.calls, [self.msg])

    def test_strict_scene_patch_and_exact_reuse(self):
        words28 = {"scene":" ".join(["tile"] * 28)}
        good = {"scene":"A hallway opens onto a doorway beside the stairs."}
        malformed = '{"scene":'
        model = StubTeacher([json.dumps(self.long), malformed, json.dumps(words28), json.dumps(good)])
        result, key = g.request_json(model, self.msg, self.valid, self.settings, self.root, 3)
        self.assertEqual(model.calls[0], self.msg)
        self.assertEqual(result, {**self.long, **good})
        for messages in model.calls[1:]:
            self.assertTrue(g._is_scene_retry(messages))
            self.assertEqual(messages[:-2], self.msg)
            self.assertEqual(json.loads(messages[-2]["content"]), self.long)
        self.assertIn("28 words", model.calls[-1][-1]["content"])
        artifact=json.loads((self.root/"requests"/(key+".json")).read_bytes())
        self.assertEqual(artifact["response"]["text"],json.dumps(good))
        self.assertEqual(len(artifact["preceding_failed_attempts"]),3)
        cache=load_responses(self.root,self.settings)
        self.assertIn(request_identity(model.calls[-1],[],self.settings),cache)
        self.assertNotIn(request_identity(self.msg,[],self.settings),cache)
        # A single-field response from a matching repair message must reconstruct the same full record.
        self.assertEqual(g.parse_targeted_retry(cache[request_identity(model.calls[-1],[],self.settings)]["text"],model.calls[-1]), result)
        self.assertEqual(g.request_json(StubTeacher([]),self.msg,self.valid,self.settings,self.root,3)[0],result)

    def test_other_error_after_scene_uses_full_assembled_record(self):
        invalid={**self.long,"evidence_steps":[]}
        model=StubTeacher([json.dumps(invalid),json.dumps({"scene":self.base["scene"]}),json.dumps(self.base)])
        result,_=g.request_json(model,self.msg,self.valid,self.settings,self.root,2)
        self.assertEqual(result,self.base)
        self.assertFalse(g._is_scene_retry(model.calls[-1]))
        self.assertEqual(json.loads(model.calls[-1][-2]["content"]),{**invalid,"scene":self.base["scene"]})

    def test_each_overlong_slot_and_total_get_explicit_budgets(self):
        for mode, failure in [("scene", "scene must be 3-28 words, got 29"),
                              ("progress", "progress must be 3-28 words, got 32"),
                              ("next_plan", "next_plan must be 3-26 words, got 27"),
                              ("total", "Total word count must be 15-65 words, got 67")]:
            with self.subTest(mode=mode):
                req = g.canonical_retry_messages(self.msg, json.dumps(self.base), ValueError(failure))
                self.assertEqual(g._length_mode(req), mode)
                self.assertEqual(req[:-2], self.msg)
                for phrase in ("scene 3 to", "progress 3 to 28", "next_plan 3 to 26", "15 to 65"):
                    self.assertIn(phrase, req[-1]["content"])
        # Already accepted 28-word scenes remain valid outside the strict scene-repair path.
        candidate = {**self.base, "scene": " ".join(["lamp"] * 28)}
        self.assertEqual(self.valid(candidate)["scene"], candidate["scene"])

    def test_field_only_repair_keeps_anchor_even_after_wrong_schema(self):
        for mode, length in [("progress", 30), ("next_plan", 31)]:
            with self.subTest(mode=mode):
                initial = {**self.base, mode: " ".join(["door"] * length)}
                mod = StubTeacher([json.dumps(initial), '{"extra":"door"}', json.dumps({mode:self.base[mode]})])
                v, _ = g.request_json(mod, self.msg, self.valid, self.settings, self.root/mode, 2)
                self.assertEqual(v, self.base)
                for m in mod.calls[1:]:
                    self.assertEqual(g._length_mode(m), mode)
                    self.assertEqual(json.loads(m[-2]["content"]), initial)

    def test_total_only_edits_prose_and_carries_anchor_through_invalid_patch(self):
        current = {**self.base, "scene": " ".join(["lamp"] * 26),
                   "progress":" ".join(["hall"] * 24), "next_plan":" ".join(["door"] * 20)}
        final = {k:self.base[k] for k in ("scene", "progress", "next_plan")}
        mod = StubTeacher([json.dumps(current), json.dumps({**final, "evidence_steps":[]}), json.dumps(final)])
        v, _ = g.request_json(mod, self.msg, self.valid, self.settings, self.root, 2)
        self.assertEqual(v, self.base)
        for m in mod.calls[1:]:
            self.assertEqual(g._length_mode(m), "total")
            self.assertEqual(json.loads(m[-2]["content"]), current)

    def test_chained_different_modes_validate_the_merged_record(self):
        # The immutable two fields use 49 words, leaving only 16 for scene.
        current = {**self.long, "progress":" ".join(["hall"] * 27), "next_plan":" ".join(["door"] * 22)}
        too_long = {"scene":" ".join(["tile"] * 17)}
        ok = {"scene":" ".join(["tile"] * 16)}
        mod = StubTeacher([json.dumps(current), json.dumps(too_long), json.dumps(ok)])
        v, _ = g.request_json(mod, self.msg, self.valid, self.settings, self.root, 2)
        self.assertEqual([g._length_mode(x) for x in mod.calls], [None, "scene", "scene"])
        self.assertEqual(v, {**current, **ok})
        self.assertEqual(json.loads(mod.calls[-1][-2]["content"]), current)
        self.assertIn("scene 3–16 words", mod.calls[1][-1]["content"])

    def test_hard_retry_caps_apply_only_to_rewritten_slots(self):
        r = g.canonical_retry_messages(self.msg, json.dumps(self.base), "Total word count must be 15-65 words, got 66")
        self.assertEqual(g._length_mode(r), "total")
        patch = {k:" ".join(["landmark"]*n) for k,n in (("scene",18),("progress",16),("next_plan",11))}
        self.assertEqual(g.parse_targeted_retry(json.dumps(patch),r), {**self.base, **patch})
        for k in patch:
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, k+" has"):
                g.parse_targeted_retry(json.dumps({**patch,k:patch[k]+" landmark"}),r)
        too_short={k:"one two three" for k in patch}
        with self.assertRaisesRegex(ValueError, "all three have 9"):
            g.parse_targeted_retry(json.dumps(too_short),r)
        # Older stored requests keep their original length semantics when audited.
        legacy = copy.deepcopy(r)
        legacy[-1]["content"] = g._LENGTH_PREFIX["total"]
        legacy_patch = {**patch, "scene":patch["scene"]+" large window"}
        self.assertEqual(g.parse_targeted_retry(json.dumps(legacy_patch),legacy)["scene"], legacy_patch["scene"])
        # If the frozen slots already consume all 65 words, request only the three prose slots.
        crowded={**self.base, "scene":" ".join(["tile"]*34),"progress":" ".join(["door"]*31)}
        switched=g.canonical_retry_messages(self.msg,json.dumps(crowded),"next_plan must be 3-26 words, got 27")
        self.assertEqual(g._length_mode(switched),"total")
        self.assertIn("next_plan 3–11 words",switched[-1]["content"])


    def test_repeat_gives_real_frame_numbers_and_keeps_same_plan(self):
        updated={**self.base,"scene":"The doorway fills the view ahead."}
        def validate(v):
            return validate_canonical_reason(v,[23,26],self.ins,None,canonical_reason_text(self.base))
        model=StubTeacher([json.dumps(self.base),json.dumps(updated)])
        result,_=g.request_json(model,self.msg,validate,self.settings,self.root,3)
        feedback=model.calls[1][-1]["content"]
        self.assertIn("step 23",feedback)
        self.assertIn("step 26",feedback)
        self.assertIn("You may keep the same plan",feedback)
        self.assertIn("forward command alone",feedback)
        self.assertEqual(result["next_plan"],self.base["next_plan"])

    def test_identical_repeat_request_not_sent_twice(self):
        raw=json.dumps(self.base)
        model=StubTeacher([raw,raw])
        def validate(v):
            raise ValueError(g._REPEAT_ERROR)
        with self.assertRaisesRegex(ValueError,"All three fields"):
            g.request_json(model,self.msg,validate,self.settings,self.root,3)
        self.assertEqual(len(model.calls),2)
        error=json.loads(next((self.root/'errors').glob('*.json')).read_bytes())
        self.assertEqual(error["retry_stop_reason"],"identical_repeat_repair_request")
        self.assertEqual(error["messages"],model.calls[-1])
        self.assertEqual(len(error["attempts"]),2)


if __name__ == "__main__":
    unittest.main()
