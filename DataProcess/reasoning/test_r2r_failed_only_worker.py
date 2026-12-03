"""Focused CPU-only checks for the ordinary R2R failed-node worker."""
import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import r2r_failed_only_worker as w

F0=dict(scene='A broad tiled hallway approaches a wooden door.',evidence_steps=[0],progress='I am walking past the white wall.',instruction_span='Walk down the hallway',next_plan='Walk toward the wooden doorway.')
F1=dict(scene='A hall with pale walls and an open door ahead.',evidence_steps=[0,1,2],progress='I reached the end of the hallway.',instruction_span='stop at the wooden door',next_plan='Stop at the wooden door.')
class Fake:
 queue=[];seen=[]
 def __init__(self,args):pass
 def generate(self,m):
  Fake.seen.append(copy.deepcopy(m))
  if not Fake.queue:raise AssertionError('unexpected inference')
  return dict(text=json.dumps(Fake.queue.pop(0)),seconds=.01)
class FailedOnlyTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.base=Path(self.tmp.name)
  imgs=[]
  for i in range(3):
   p=self.base/(str(i)+'.jpg');p.write_bytes(bytes([i]));imgs.append(str(p))
  self.ep=dict(key='["r2r","76",0]',dataset='r2r',episode_id='76',instruction_index=0,
   instruction='Walk down the hallway and stop at the wooden door.',actions=['forward 25 cm','forward 25 cm','stop'],
   teacher=dict(canonical_v5=True,history_frames=8,model='fake',max_pixels=100,max_new_tokens=128,served_model='fake',base_url='http://127.0.0.1:22993/v1'),images=imgs,
   nodes=[dict(step=0,reasoning=copy.deepcopy(F0))],supplied_nodes=[dict(step=0),dict(step=2)],excluded_nodes=[],failed_nodes=[dict(step=2,error=w.REPEAT)])
  Fake.queue=[];Fake.seen=[]
  ctx=w.context(self.ep,2);self.ordinary=ctx['messages']
  self.row=dict(key=self.ep['key'],step=2,source_dir=str(self.base/'source'),source_episode=copy.deepcopy(self.ep),error=w.REPEAT)
 def archive(self,raw,err,m=None):
  ctx=w.context(self.row['source_episode'],2);key=w.g.digest(dict(messages=ctx['messages'],images=ctx['images'],settings=self.ep['teacher']))
  p=self.base/'source/errors'/(key+'.json');w.atomic(p,dict(messages=m or ctx['messages'],settings=self.ep['teacher'],attempts=[dict(attempt=0,error='ValueError: '+err,response=dict(text=json.dumps(raw)))]));self.row['error']=err
 def run_case(self,answers):
  Fake.queue=list(answers)
  with patch.object(w,'VLLMTeacher',Fake):
   return w.repair_case(self.row,self.ep,self.base/'out')
 def test_first_blind_never_receives_archive_or_reminder(self):
  dup={**F0,'evidence_steps':[0,2]};self.archive(dup,w.REPEAT);v=self.run_case([F1])
  self.assertEqual(v['status'],'accepted');self.assertEqual(v['new_calls'],1);b=Fake.seen[0]
  self.assertEqual(len(b),2);self.assertNotIn('Previous navigation memory',str(b))
  self.assertNotIn(w.g.canonical_reason_text(F0),str(b))
  self.assertEqual(b[1]['content'][1:],self.ordinary[1]['content'][1:]);self.assertIn('Executed actions from step 0 to 2',str(b))
  self.assertEqual(self.run_case([])['new_calls'],0)
 def test_held_visual_recheck_is_neutral_and_blind(self):
  dup={**F0,'evidence_steps':[0,2]};self.archive(dup,w.REPEAT);self.row['prior_blind_review_hold']=True
  z=self.run_case([F1]);self.assertEqual(z['method'],'blind_visual_recheck')
  text=str(Fake.seen[0]);self.assertEqual(len(Fake.seen[0]),2)
  self.assertNotIn('Previous navigation memory',text);self.assertNotIn(w.REPEAT,text)
  self.assertIn('Use the current image for scene features',text);self.assertEqual(Fake.seen[0][1]['content'][1:],self.ordinary[1]['content'][1:])
 def test_blind_repeat_again_goes_to_review(self):
  bad={**F0,'evidence_steps':[0,2]};self.archive(bad,w.REPEAT)
  out=self.run_case([bad]);self.assertEqual(out['status'],'rejected');self.assertEqual(out['new_calls'],1)
 def test_length_only_patches_offending_field(self):
  old={**F1,'scene':' '.join(['doorway']*29)};err='scene must be 3-28 words, got 29';self.archive(old,err)
  res=self.run_case([{'scene':'A grey hallway leads toward a wooden doorway.'}])
  self.assertEqual(res['status'],'accepted');self.assertEqual(res['new_calls'],1)
  self.assertEqual(w.g._length_mode(Fake.seen[0]),'scene');self.assertEqual(Fake.seen[0][:2],self.ordinary)
  self.assertEqual([k for k in old if res['after'][k]!=old[k]],['scene'])
 def test_current_pass_and_old_revalidation_are_zero_call(self):
  self.archive(F1,'Old stopping policy');z=self.run_case([]);self.assertEqual(z['method'],'archived_reply_revalidated')
  self.ep['nodes'].append(dict(step=2,reasoning=F1));self.assertEqual(self.run_case([])['method'],'already_accepted')
 def test_different_prior_disables_archive_answer_reuse(self):
  self.archive(F1,'Old stopping policy')
  self.ep['nodes'][0]['reasoning']['progress']='I have just turned at a doorway.'
  v=self.run_case([F1]);self.assertEqual(v['status'],'accepted');self.assertFalse(v['context_matched']);self.assertEqual(v['new_calls'],1);self.assertEqual(len(Fake.seen[0]),2)
 def test_wrong_archived_case_refused(self):
  self.row['source_episode']['failed_nodes']=[];self.assertRaisesRegex(ValueError,'failed-node record',self.run_case,[])
 def test_regex_allows_only_requested_slot_and_word_budget(self):
  import re
  pattern=w.wordregex('scene',3,4)
  self.assertTrue(re.fullmatch(pattern,'{"scene":"A white hallway."}'))
  self.assertFalse(re.fullmatch(pattern,'{"scene":"A white hallway with a door."}'))
