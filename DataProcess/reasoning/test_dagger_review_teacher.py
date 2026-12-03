"""CPU-only production boundary, split and resume tests. No actual GPU calls."""
import copy,json,tempfile,unittest
from pathlib import Path
from dagger_review_policy import *
from dagger_review_teacher import schedule,request
G=dict(truth='confirmed_error',observed_motion='ascended',instruction_span='Continue down the stairs',witness_steps=[2,3,4],confirmed_step=4)
UNK=dict(truth='unknown',observed_motion=None,instruction_span=None,witness_steps=[],confirmed_step=None)
INS='Continue down the stairs and cross the hall.'
def draft(status='error',mot='ascended'):
    return dict(route_status=status,observed_motion=mot,landmark='the stairs',evidence=[{'step':2,'anchor':'middle railing knob','observation':'The knob is above eye level near the landing.'},{'step':4,'anchor':'middle railing knob','observation':'The same knob is lower relative to the camera and closer.'}],memory={'scene':'Stair treads and a metal railing are visible.','evidence_steps':[2,4],'progress':'I am studying the railing beside the stairs.','instruction_span':'Continue down the stairs','next_plan':'Turn around and retrace my steps.'})
class TestBoundaries(unittest.TestCase):
    def test_sampler_matches_actual_student(self):
        from convert_vln import normalize_pair,sample_history_plus_current
        for t in [0,1,2,7,8,26,200,224,503]:self.assertEqual(student_steps(t),normalize_pair(sample_history_plus_current(list(range(t+1)),8)))
    def test_review_blind(self):
        v=visual_messages('ins',['0','1','2','3','4','forbidden future'],4,True)
        flat=json.dumps(v);self.assertNotIn('forbidden future',flat);self.assertEqual(len(v),2);self.assertEqual(v[0]['content'],REVISION)
        self.assertNotIn('offline_evidence',flat);self.assertNotIn('"role": "assistant"',flat)
    def test_visible_positive(self):
        q=draft();self.assertTrue(certified(q,G));p=project(q,None,G,[],INS)
        self.assertEqual(p['disposition'],'visible_error_candidate');self.assertNotIn('turn around',p['student']['next_plan'].lower())
    def test_wrong_reason(self):
        for mod in ('time','motion','anchor','observation'):
            q=draft()
            if mod=='time':q['evidence'][0]['step']=4
            if mod=='motion':q['observed_motion']='descended'
            if mod=='anchor':q['evidence'][0]['anchor']='different lamp'
            if mod=='observation':q['evidence'][1]['observation']=q['evidence'][0]['observation']
            self.assertFalse(certified(q,G),mod)
    def test_revision_can_rescue(self):
        first=draft('consistent','descended');r=disputes(first,G);self.assertTrue(r)
        self.assertEqual(project(first,draft(),G,r,INS)['disposition'],'visible_error_candidate')
    def test_uncertainty_and_teacher_only(self):
        first=draft('consistent','descended'); reasons=disputes(first,G)
        yes=project(first,draft('uncertain','unclear'),G,reasons,INS)
        self.assertEqual(yes['disposition'],'visible_uncertainty_after_offline_error');self.assertIn('not verified',yes['student']['progress'])
        self.assertIsNone(project(first,first,G,reasons,INS)['student'])
    def test_uncorroborated_error_or_arrival(self):
        q=draft();self.assertFalse(certified(q,UNK))
        self.assertEqual(project(q,q,UNK,['claimed'],INS)['disposition'],'uncertain_revision')
        q=draft('consistent','other');q['memory']['progress']='I successfully entered the goal room as instructed.'
        self.assertTrue(disputes(q,UNK));self.assertIn('not verified',project(q,q,UNK,['claimed'],INS)['student']['progress'])
    def test_future_citation(self):
        q=draft();q['evidence'][0]['step']=10
        with self.assertRaises(ValueError):validate(q,[2,4],INS)
    def test_schedule(self):
        ep={'executed_actions':[1,3,1,1,0],'executed_action_sources':['model','model','expert','expert','expert'],'model_call_groups':[{'call_step_id':3,'model_output':'</think>\nstop','planned_actions':[1]},{'call_step_id':1,'model_output':'right'},{'call_step_id':4,'model_output':'stop'}]}
        a=schedule(ep,[dict(step=2,type='newroom')],5,[2],'key-events')
        self.assertEqual(set(a),{2,3});self.assertEqual(set(a[2]),{'newroom','recorded_intervention_start','prefix_motion_certificate'});self.assertNotIn(4,a)
        self.assertEqual(set(schedule(ep,[],5,[],'all-decisions')),{1,2,3,4})
    def test_no_artificial_fallback(self):
        ep={'executed_actions':[1,1,0],'model_call_groups':[{'call_step_id':1,'model_output':'forward'}]}
        self.assertEqual(schedule(ep,[],3,[],'key-events'),{})
    def test_ordinary_uses_exact_v55(self):
        import argparse
        from core import SYSTEM,image_turn,memory_steps
        from canonical_v5 import canonical_node_prompt
        from dagger_review_teacher import ordinary_messages,ordinary_settings
        images=list(map(str,range(23)));actions=['forward']*len(images);node={'step':20,'type':'newroom'};prev='Earlier ordinary memory.'
        m,ids=ordinary_messages(INS,node,actions,images,prev,8)
        expected=[{'role':'system','content':SYSTEM},image_turn(canonical_node_prompt(INS,node,actions,memory_steps(20,8,8),prev,8),images,ids,'causal history/current')]
        self.assertEqual(m,expected);self.assertEqual(ids,memory_steps(20,8,8))
        ns,settings=ordinary_settings(argparse.Namespace(base_url='http://127.0.0.1:22997/v1',served_model='qwen35-27b',timeout=420))
        self.assertFalse(hasattr(ns,'generation_seed') or hasattr(ns,'top_p'));self.assertEqual(ns.max_new_tokens,512)
    def test_raw_immutable_resume(self):
        class Teacher:
            calls=0
            def generate(self,msg):
                self.calls+=1
                return dict(text='partial raw',finish_reason='length')
        with tempfile.TemporaryDirectory() as td:
            x=Teacher();p=Path(td)
            a=request(x,p,'first',[],[0],'Hello');b=request(x,p,'first',[],[0],'Hello')
            self.assertEqual(x.calls,1);self.assertEqual(a,b);self.assertFalse(a['valid']);self.assertEqual(a['response']['text'],'partial raw')
if __name__=='__main__':unittest.main()
