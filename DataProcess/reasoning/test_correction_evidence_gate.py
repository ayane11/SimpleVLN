"""Regression tests for prefix-only evidence at the eleven approved pilot nodes."""
import json
import unittest
from pathlib import Path
from correction_evidence_gate import (BINDINGS,Binding,evaluate,make_grant,grants_for_rows)
KITCHEN=next(v for k,v in BINDINGS.items() if k.startswith("Make a left"))
GARAGE=next(v for k,v in BINDINGS.items() if k.startswith("Turn right"))
NEAREST=next(v for k,v in BINDINGS.items() if k.startswith("Go into"))
DOWN=next(v for k,v in BINDINGS.items() if k.startswith("Continue"))
D=Path("/workspace/VLN/runs/outputs/reasoning/oracle_four_r2r_20261203_gpu2/cases.jsonl")

def make(specs):
    out=[]
    for i,(xyz,cats) in enumerate(specs):
        out.append(dict(step=i,position=xyz,region_candidates=[dict(id=ident,category=name) for ident,name in cats]))
    return out

O=[('a','familyroom/lounge')];W=[('w','kitchen')];S=[('s','stairs')];H=[('h','hallway')]
M=[('m','meetingroom/conferenceroom')];B=[('b','bathroom')]
def obs(xs,cats):
    return make([((x,0,0),cat) for x,cat in zip(xs,cats)])
def elev(ys):
    return make([((.25*i,y,0),S) for i,y in enumerate(ys)])
def hard_witness():
    return dict(kind="explicitly_forbidden_area",source="verified_instruction_grounding",clause=KITCHEN.clause,region_id="w",category="kitchen",verified_at=0)

class EvidenceTests(unittest.TestCase):
    def test_rotation_only(self):
        g=evaluate(GARAGE,obs([0]*8,[H]*8),[3]*7)
        self.assertEqual((g["phase"],g["judgment"]),("no_committed_movement","insufficient"))
        self.assertFalse(g["allow_return"])
    def test_first_wrong_region_only(self):
        g=evaluate(KITCHEN,obs([0,.25],[O,W]),[1])
        self.assertEqual((g["physical_event_state"],g["first_evidence_step"],g["confirmed_step"]),("provisional",1,None))
    def test_spinning_within_wrong_box_doesnt_confirm_entry(self):
        g=evaluate(KITCHEN,obs([0,.25,.25,.25],[O,W,W,W]),[1,2,2])
        self.assertEqual(g["physical_event_state"],"provisional")
    def test_overlap_and_gaps_do_not_confirm(self):
        for obslist in [[O,W,O+W],[O,W,[]],[O,W,[('w','kitchen'),('w2','kitchen')]]]:
            g=evaluate(KITCHEN,obs([0,.25,.5],obslist),[1,1]);self.assertNotEqual(g["physical_event_state"],"confirmed")
    def test_returning_motion_doesnt_confirm_continued_entry(self):
        g=evaluate(KITCHEN,obs([0,.3,.1],[O,W,W]),[1,1]);self.assertNotEqual(g["physical_event_state"],"confirmed")
    def test_two_positions_without_unique_semantics(self):
        g=evaluate(KITCHEN,obs([0,.25,.5],[O,W,W]),[1,1])
        self.assertEqual((g["physical_event_state"],g["first_evidence_step"],g["confirmed_step"],g["judgment"]),("confirmed",1,2,"insufficient"))
        self.assertFalse(g["allow_instruction_error"]);self.assertFalse(g["allow_return"])
    def test_already_inside_is_not_an_entry(self):
        g=evaluate(KITCHEN,obs([0,.25,.5],[W,W,W]),[1,1]);self.assertIsNone(g["confirmed_step"])
    def test_unbound_clause_and_unknown_region_abstain(self):
        g=make_grant(dict(step=1,active_clause='unknown',instruction='an unknown way'),obs([0,.25],[O,W]),[1])
        self.assertEqual(g["phase"],"unresolved")
    def test_future_rows_rejected(self):
        with self.assertRaises(ValueError):make_grant(dict(step=1,active_clause=KITCHEN.clause,instruction=KITCHEN.clause),obs([0,.25,.5],[O,W,W]),[1,1])
    def test_stairs_one_rise_and_noise(self):
        for ys in ([0,.17],[0,.03,.05],[0,.13,.13,.24]):
            g=evaluate(DOWN,elev(ys),[1]*(len(ys)-1));self.assertFalse(g["allow_instruction_error"])
    def test_vertical_motion_outside_stair_segment(self):
        rows=elev([0,.17,.34]);rows[1]['region_candidates']=[dict(id='h',category='hallway')]
        self.assertFalse(evaluate(DOWN,rows,[1,1])["allow_instruction_error"])
    def test_down_latch_persists_through_in_place_turn(self):
        rows=elev([0,.17,.34]);rows.append(dict(rows[2],step=3));g=evaluate(DOWN,rows,[1,1,2])
        self.assertEqual((g['first_evidence_step'],g['instruction_error_confirmed_step'],g['phase']),(1,2,'confirmed_instruction_error'))
        self.assertFalse(g["allow_return"])
    def test_reference_only_not_a_witness_against_nearest(self):
        rows=obs([0,.25,.5,.75],[M,[],B,B]);ref=dict(step=2,room_from=M[0][1],room_to='hallway')
        self.assertEqual(evaluate(NEAREST,rows,[1]*3,reference=ref)["judgment"],"reference_difference_only")
        self.assertEqual(evaluate(NEAREST,rows,[1]*3,reference=dict(ref,step=4))["judgment"],"insufficient")
        self.assertEqual(evaluate(NEAREST,rows,[1]*3)["judgment"],"insufficient")
    def test_independent_semantic_witness_required_and_scoped(self):
        rows=obs([0,.25,.5],[O,W,W]); cert=hard_witness()
        for c in [dict(cert,source="qwen"),dict(cert,clause="wrong"),dict(cert,verified_at=3),dict(cert,region_id="another"),{}]:
            self.assertFalse(evaluate(KITCHEN,rows,[1,1],semantic_witness=c)["allow_instruction_error"])
        self.assertTrue(evaluate(KITCHEN,rows,[1,1],semantic_witness=cert)["allow_instruction_error"])
        self.assertTrue(evaluate(KITCHEN,rows,[1,1],semantic_witness=dict(cert,kind='exclusive_alternative_branch',source='reviewed_topology'))['allow_instruction_error'])
    def test_two_separate_proofs_for_error_and_return(self):
        # Presence in a forbidden area proves an error, not a safe or unique escape route.
        rows=obs([0,.25,.5],[O,W,W]);c=hard_witness()
        route=dict(source='verified_causal_topology',verified_at=2,clause=KITCHEN.clause,anchor_unique=True,reverse_path_verified=True,visible_or_tracked_now=True)
        for r in [None,dict(route,visible_or_tracked_now=False),dict(route,verified_at=3)]:
            self.assertFalse(evaluate(KITCHEN,rows,[1,1],semantic_witness=c,return_witness=r)["allow_return"])
        self.assertTrue(evaluate(KITCHEN,rows,[1,1],semantic_witness=c,return_witness=route)["allow_return"])

@unittest.skipUnless(D.is_file(),"archived four-episode manifest not installed")
class PilotTests(unittest.TestCase):
    def test_all_eleven_real_prefixes(self):
        rows=[json.loads(s) for s in D.read_text().splitlines() if s.strip()]
        results=grants_for_rows(rows)
        self.assertEqual(len(results),11)
        errors={k for k,v in results.items() if v["allow_instruction_error"]}
        self.assertEqual(errors,{('9324',4),('9324',5)})
        self.assertEqual({k for k,v in results.items() if v['judgment']=='reference_difference_only'},{('3747',16)})
        for k,steps in {( '9033',11):(10,11),('7623',9):(8,9),('7623',10):(8,9),('3747',16):(15,16),('9324',4):(3,4),('9324',5):(3,4)}.items():
            v=results[k];self.assertEqual((v['physical_event_state'],v['first_evidence_step'],v['confirmed_step']),('confirmed',*steps))
        self.assertFalse(any(v["allow_return"] for v in results.values()))
        self.assertEqual(results['9033',10]['physical_event_state'],'provisional')
        self.assertEqual(results['7623',7]['phase'],'no_committed_movement')
        self.assertIn('turned right',results['7623',9]['safe_progress'])
        self.assertEqual(results['3747',14]['physical_event_state'],'absent')

if __name__=='__main__':unittest.main()
