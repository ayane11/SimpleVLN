import json, tempfile, unittest
from pathlib import Path
from dagger_binary_teacher import annotate_binary, FIELDS, make_segments, canonical_reason_text
from dagger_review_teacher import read
from dagger_binary_policy import claim_evidence

class Fake:
    def __init__(self,answers):self.answers=iter(answers);self.messages=[]
    def generate(self,messages):
        self.messages.append(messages)
        return {'text':json.dumps(next(self.answers)),'finish_reason':'stop'}

class BinaryPipelineTests(unittest.TestCase):
    instr='Walk along the hallway toward the wooden door.'
    def value(self,flag):
        return dict(is_deviated=flag,memory=dict(scene='The hallway has a wooden door and a light wall.',evidence_steps=[0,1],
            progress='I may have taken the wrong passage.' if flag else 'I can see a door along the hallway.',
            instruction_span=self.instr,next_plan='Identify the wooden door along the hallway.'))
    def exercise(self,truth,flag,second=False):
        with tempfile.TemporaryDirectory() as td:
            f=Path(td);t=Fake([self.value(flag),self.value(second)])
            g={'truth':truth,'evidence_kind':'matching_reference_prefix','facts':['never include this marker'],'witness_steps':[0,1]}
            args=(t,f,dict(executed_actions=[1,3]),1,self.instr,['0.jpg','1.jpg','2.jpg'],g,['recorded_intervention_start'],'key')
            node,dec,disp,rewritten=annotate_binary(*args)
            self.assertEqual(len(t.messages),1+int(flag and truth=='confirmed_consistent'))
            self.assertEqual(rewritten,len(t.messages)==2)
            self.assertNotIn('never include this marker',json.dumps(t.messages))
            self.assertNotIn('2.jpg',json.dumps(t.messages))
            self.assertEqual(len(t.messages[0]),2)
            if rewritten:self.assertEqual(t.messages[0],t.messages[1][:2])
            self.assertEqual(annotate_binary(*args)[0],node)
            self.assertEqual(len(t.messages),1+int(rewritten))
            if second and rewritten:
                self.assertIsNone(node);return
            self.assertEqual(set(node['reasoning']),FIELDS)
            self.assertEqual(node['reasoning'],self.value(False if rewritten else flag)['memory'])
            seg=make_segments([node],3,reason_fn=canonical_reason_text)
            self.assertNotIn('is_deviated',json.dumps(seg))
            self.assertIsNone(seg[0]['updated_content'])
            self.assertIn('Scene:',seg[1]['updated_content'])
            self.assertEqual(node['type'],'correction_part1' if flag and truth=='confirmed_error' else 'observation')
    def test_matrix(self):
        for truth in ['confirmed_error','confirmed_consistent','unknown']:
            for flag in [True,False]:
                with self.subTest(truth=truth,flag=flag):self.exercise(truth,flag)
    def test_failed_correction_not_released(self):self.exercise('confirmed_consistent',True,True)
    def test_local_evidence_does_not_disprove_unrelated_error(self):
        for kind in ['recovered_stair_direction','initial_stair_direction']:
            self.assertEqual(claim_evidence(self.value(True),{'truth':'confirmed_consistent','evidence_kind':kind})['truth'],'unknown')
if __name__=='__main__':unittest.main()
