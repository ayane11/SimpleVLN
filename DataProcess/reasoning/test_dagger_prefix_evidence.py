import copy
import json
import unittest
from dagger_prefix_evidence import bind,timeline,prefix_evidence

def frames(xyz,cat='stairs',rid='r'):
    return [dict(step=i,position=p,region_candidates=[{'id':rid,'category':cat}]) for i,p in enumerate(xyz)]
def incline(ys):return frames([(.20*i,h,0) for i,h in enumerate(ys)])
class Evidence(unittest.TestCase):
    def test_direct(self):
        for s,side in [('Continue down the stairs, then turn.',-1),('Descend these steps.',-1),('Walk upstairs and stop.',1),('Go up the wooden staircase.',1)]:
            self.assertEqual(bind(s)[:2],('stairs',side))
        self.assertEqual(bind('You are facing the sofa, turn right and go straight.')[:2],('turn',1))
        self.assertEqual(bind('You are standing on the stairs. Now go down the stairs.')[:2],('stairs',-1))
        self.assertIsNone(bind('You are standing near a door, go to the window then turn left and enter.'))
        self.assertIsNone(bind('You are facing the door. When you reach it, turn right and walk.'))
        for s in ['Go down the hall towards the stairs.', 'Walk forward, then go up the stairs.', 'Walk up to the staircase.','At the landing turn left and walk on.','Turn left at the window and go outside.','The stairs are to your left, head right.']:self.assertIsNone(bind(s))
    def test_immutable_prefix_actual_motion(self):
        f=frames([(0,0,0),(0,0,0),(0,0,0),(.2,.17,0),(.4,.34,0),(.4,.34,0)])
        a=[2,2,1,1,2];tt,extras=timeline(f,a,'Continue down the stairs and wait.')
        self.assertEqual(extras,[4]);self.assertEqual([x['truth'] for x in tt],['unknown']*4+['confirmed_error']*2)
        self.assertEqual((tt[5]['first_evidence_step'],tt[5]['confirmed_step'],tt[5]['witness_steps']),(3,4,[2,3,4]))
        for t,z in enumerate(tt):
            self.assertEqual(timeline(f[:t+1],a[:t],'Continue down the stairs and wait.')[0][-1],z)
    def test_hall_not_certified(self):
        f=incline([0,.17,.34]); f[0]['region_candidates'][0]['category']='hallway'
        self.assertEqual(timeline(f,[1,1],'Go down the stairs')[1],[])
    def test_noise_and_wrong_floor(self):
        for f in [incline([0,.02,.04]),frames([(0,0,0),(0,.17,0),(0,.34,0)])]:
            self.assertFalse(timeline(f,[1,1],'Go down the stairs')[1])
        f=incline([0,.17,.34]);f[-1]['region_candidates'][0]['id']='other'
        self.assertEqual(timeline(f,[1,1],'Go down the stairs')[0][-1]['truth'],'unknown')
    def test_no_error_propagation_after_flat_or_leave(self):
        f=incline([0,.17,.34,.34,.34]);tt,_=timeline(f,[1,1,1,1],'Go down the stairs')
        self.assertEqual(tt[2]['truth'],'confirmed_error');self.assertEqual(tt[-1]['truth'],'unknown')
    def test_recovery_requires_anchor(self):
        f=frames([(0,0,0),(.2,.17,0),(.4,.34,0),(.2,.17,0),(0,0,0)])
        tt,extras=timeline(f,[1]*4,'Go down the stairs')
        self.assertEqual(extras,[2,4]);self.assertEqual(tt[3]['truth'],'unknown')
        self.assertEqual(tt[4]['recovery_state'],'recovered_stair_displacement')
        f[-1]['position']=(.6,0,0); tt,_=timeline(f,[1]*4,'Go down the stairs')
        self.assertNotEqual(tt[-1]['recovery_state'],'recovered_stair_displacement')
    def test_reference_requires_whole_motion(self):
        f=frames([(0,0,0),(0,0,0),(.25,0,0)]); a=[3,1]
        tt,_=timeline(f,a,'Head towards the plant.',(f,a))
        self.assertEqual(tt[1]['truth'],'unknown');self.assertEqual(tt[2]['truth'],'confirmed_consistent');self.assertIsNone(tt[2]['instruction_span'])
        rr=copy.deepcopy(f);rr[1]['position']=[.30,0,0]
        self.assertEqual(timeline(f,a,'Head towards the plant.',(rr,a))[0][-1]['truth'],'unknown')
        self.assertEqual(timeline(f,a,'Head towards the plant.',(f,[2,1]))[0][-1]['truth'],'unknown')
    def test_conflicting_reference_abstains(self):
        f=incline([0,.17,.34]);a=[1,1]
        self.assertEqual(timeline(f,a,'Go down the stairs.',(f,a))[0][-1]['truth'],'unknown')
        self.assertEqual(timeline(f,a,'Go down the stairs.',(f,a))[1],[])
    def test_unsupported_room_and_facing(self):
        f=frames([(0,0,0)]*7+[(.25,0,0),(.5,0,0)],cat='kitchen')
        self.assertEqual(timeline(f,[3]*6+[1,1],'Walk to the sitting area.')[0][-1]['truth'],'unknown')
    def test_initial_turn_requires_opposite_committed_side(self):
        f=frames([(0,0,0)]*7+[(.25,0,0),(.50,0,0)],cat='hallway')
        tt,ex=timeline(f,[3]*6+[1,1],'Turn left and walk through the door.')
        self.assertEqual(ex,[8]);self.assertTrue(all(d['truth']=='unknown' for d in tt[:-1]))
        self.assertEqual(tt[-1]['observed_motion'],'turned_right_and_advanced')
        self.assertEqual(timeline(f,[3]*6+[1,1],'Turn right and walk through the door.')[0][-1]['truth'],'unknown')
    def test_dataset_routing(self):
        with self.assertRaises(ValueError):prefix_evidence('/x/rxr',{},0,'Go downstairs')
if __name__=='__main__':unittest.main()
