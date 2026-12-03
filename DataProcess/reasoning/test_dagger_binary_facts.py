import unittest
from dagger_binary_facts import proven_contradiction as check

def result(progress,act=(3,3),g=None,t=None):
    return check({'progress':progress},g or {},{'executed_actions':list(act)},len(act) if t is None else t)

UP=dict(evidence_kind='initial_stair_direction',truth='confirmed_error',observed_motion='ascended',first_evidence_step=3,confirmed_step=4)
DOWN=dict(UP,observed_motion='descended',truth='confirmed_consistent')
A=(2,2,1,1,2)

class Contradictions(unittest.TestCase):
    def test_turned_in_place(self):
        for p in ['I moved forward.','I have entered the kitchen.',"I've successfully walked through the doorway.",'I turned right and then walked forward.', 'I descended the stairs.', 'I have taken two steps.']:
            self.assertEqual(result(p),'claimed_translation_without_executed_move',p)
    def test_still_or_visible(self):
        for p in ['I can see the kitchen.','I am in the bathroom.','I reached the landing.', 'I am facing downstairs.','I looked down the stairs.', 'I turned right.', 'I am about to enter the kitchen.']:
            self.assertIsNone(result(p),p)
    def test_conditional_and_uncertainty(self):
        for p in ['I may have walked forward.', 'I have not moved forward.', 'I have never descended.', 'I thought I entered the kitchen.', 'If I entered the kitchen, I should check.', 'I have moved forward, or perhaps I only turned.', 'I entered the kitchen?', 'I need to enter the kitchen.', 'I have moved forward, but I am unsure.', 'The note says “I moved forward.”']:
            self.assertIsNone(result(p),p)
    def test_excludes_planned_and_quoted(self):
        m={'instruction_span':'I moved forward.', 'next_plan':'I walked into the kitchen.', 'scene':'The stairs face down.'}
        self.assertIsNone(check(m,{},dict(executed_actions=[3]),1))
        m['scene']='I have entered the kitchen.'
        self.assertTrue(check(m,{},dict(executed_actions=[3]),1))
    def test_positive_height_conflict(self):
        for p in ['I have successfully continued down the stairs as instructed.', 'I have descended the spiral staircase.', 'I went downstairs.','I walked down the wooden stairs.']:
            self.assertEqual(result(p,A,UP),'claimed_descent_but_prefix_only_ascended',p)
        self.assertIsNone(result('I walked down the hall.',A,UP))
        self.assertIsNone(result('I looked down the staircase.',A,UP))
        self.assertIsNone(result('I have ascended the stairs.',A,UP))
    def test_negative_height_conflict(self):
        self.assertEqual(result('I moved up the stairs.',A,DOWN),'claimed_ascent_but_prefix_only_descended')
        self.assertIsNone(result('I moved up to the stairs.',A,DOWN))
    def test_past_movement_may_be_real(self):
        self.assertIsNone(result('I descended the stairs.',(1,2,1,1),UP))
        self.assertIsNone(result('I descended the stairs.',(2,2,1,1,1),UP))
        self.assertIsNone(result('I descended the stairs.',A,dict(UP,evidence_kind='recovered_stair_direction',recovery_state='recovered_stair_displacement')))
    def test_no_route_generalization(self):
        for g in [dict(UP),dict(UP,truth='unknown'),dict(UP,evidence_kind='matching_reference_prefix')]:
            self.assertIsNone(result('I am off route. I may have taken the wrong branch.',A,g))
        self.assertIsNone(result('I descended the stairs.',A,dict(UP,evidence_kind='matching_reference_prefix')))
    def test_turn_wrap(self):
        self.assertTrue(result('I turned left.',(3,)*6))
        self.assertTrue(result('I turned right.',(1,1)))
        self.assertIsNone(result('I turned left.',(3,)*18))
        self.assertIsNone(result('I turned my attention to the stairs.',(1,1)))
        self.assertIsNone(result('I turned right around.',(2,2)))
    def test_current_and_future_actions_ignored(self):
        self.assertEqual(result('I moved forward.',(3,3,1,999),t=2),result('I moved forward.',(3,3)))
        self.assertIsNone(result('I descended the stairs.',A,UP,t=3))
        self.assertIsNone(result('I moved forward.',(3,1,3)))
    def test_unavailable_evidence(self):
        self.assertIsNone(check({'progress':'I moved forward.'},UP,{},2))
        self.assertIsNone(result('I moved forward.',(3,),t=2))
        self.assertIsNone(result('I moved forward.',(999,)))
        self.assertIsNone(result('I moved forward.',(3,),t=-1))
if __name__=='__main__':unittest.main()
