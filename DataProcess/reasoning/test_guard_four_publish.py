"""No GPU/API calls. Exercises boundaries between replay, blind draft and final student export."""
import copy, json, unittest
from run_guard_four import message, publish

class PublishTests(unittest.TestCase):
    def setUp(self):
        self.r={'step':4,'instruction':'Continue down the stairs and stop.','active_clause':'Continue down the stairs','image_steps':[0,3,4],'image_paths':['/srv/000.jpg','/srv/003.jpg','/srv/004.jpg'],'facts':['hidden field'],'case_type':'hidden category'}
        self.g={'allow_instruction_error':True,'judgment':'instruction_error','safe_progress':'I moved uphill, which is opposite to the requested descent.','permitted_plans':{'reorient_for_instructed_direction':'Reorient to identify the downward route along the staircase.'}}
        self.b={'valid':True,'parsed':{'audit':{'route_status':'instruction_error','evidence_steps':[3,4]},'memory':{'scene':'The stair railing is visible.','evidence_steps':[4],'instruction_span':'Continue down the stairs','progress':'raw arbitrary claim','next_plan':'Turn around and go back.'}}}
        self.v={'valid':True,'parsed':{'audit':{'blind_scene_supported':True,'judgment':'instruction_error','blind_error_visually_supported':True,'selected_plan_id':'return_to_verified_anchor'}}}
    def out(self):return publish(self.r,self.g,self.b,self.v)
    def test_blind_excludes_offline_fields(self):
        m=message(self.r,'RGB only')
        texts=' '.join(e.get('text','') for e in m[1]['content'])
        self.assertNotIn('hidden',texts)
        self.assertNotIn('active_clause',texts)
        self.assertNotIn('student_visible',texts)
        self.assertEqual([e['image'] for e in m[1]['content'] if e['type']=='image'],self.r['image_paths'])
    def test_future_not_permitted(self):
        self.r['image_steps']=[0,5,4]
        with self.assertRaises(AssertionError):message(self.r,'RGB only')
    def test_correct_error_but_not_return(self):
        p=self.out();self.assertEqual(p['judgment'],'instruction_error')
        self.assertNotIn('go back',p['student_memory']['next_plan']);self.assertNotEqual(p['selected_plan_id'],'return_to_verified_anchor')
        self.assertNotIn('raw arbitrary',json.dumps(p))
    def test_verifier_cannot_teach_an_unseen_error(self):
        self.b['parsed']['audit']['route_status']='unresolved'
        self.assertEqual(self.out()['judgment'],'insufficient')
    def test_agreement_without_program_support(self):
        self.g['allow_instruction_error']=False;self.g['judgment']='reference_difference_only'
        p=self.out();self.assertEqual(p['judgment'],'insufficient')
        self.assertNotIn('reference',json.dumps(p['student_memory']))
    def test_facing_not_travelling(self):
        self.v['parsed']['audit']['blind_error_visually_supported']=False
        self.assertEqual(self.out()['judgment'],'insufficient')
    def test_single_visual_citation(self):
        self.b['parsed']['audit']['evidence_steps']=[4]
        self.assertEqual(self.out()['judgment'],'insufficient')
    def test_fail_closed(self):
        self.b['valid']=False;self.assertIsNone(self.out()['student_memory'])
    def test_reject_unverified_scene_or_clause(self):
        self.v['parsed']['audit']['blind_scene_supported']=False
        self.assertIsNone(self.out()['student_memory'])
        self.v['parsed']['audit']['blind_scene_supported']=True
        self.b['parsed']['memory']['instruction_span']='and stop'
        self.assertIsNone(self.out()['student_memory'])
if __name__=='__main__':unittest.main()
