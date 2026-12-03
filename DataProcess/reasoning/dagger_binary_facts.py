"""Narrow contradictions between a claimed executed movement and a known prefix.

Teacher-side filter. None means no *proven* conflict was found. It never means a
route, room, landmark, destination, stop or correction direction has been verified.
The function has no file access. It reads only existing causal evidence and
executed_actions[:step], never the planned/current action, STOP proposal, source
of an action, future frame, reference continuation or instruction text.
"""
import re

# Accept direct, retrospective first-person statements. Abstain on conditional,
# quoted, negated, uncertain or self-corrected sentences. In particular, facing
# a stairway and the plan to descend are both compatible with prior ascent.
_HEDGE = re.compile(
    r"\b(?:not|no|never|nor|without|cannot|can't|couldn't|haven't|hadn't|didn't|"
    r"wasn't|weren't|isn't|aren't|unsure|unclear|uncertain|unconfirmed|unverified|"
    r"unknown|uncertainty|if|unless|whether|might|may|could|would|should|must|"
    r"maybe|perhaps|possibly|apparently|presumably|probably|likely|either|or|"
    r"appear\w*|seem\w*|suspect\w*|assum\w*|think|thought|believ\w*|guess\w*|"
    r"doubt\w*|imagin\w*|mistaken\w*|suppos\w*|hypothetically|according|"
    r"correction|quoted|previously reported|supposed to|was told|before starting)\b"
)
_SUBJECT = re.compile(r"^(?:(?:so far|now|already|just|then|at this point)[, ]+)?(?:i|we)\s+")
_AUX = re.compile(r"^(?:(?:have|had|did|now|just|already|only|also|finally|then|"
                  r"successfully|actually|recently|clearly|definitely|directly|"
                  r"physically|apparently|now)\s+)*")
_TURN = re.compile(r"^(?:turned|rotated|pivoted)\s+(?:(?:to|toward|towards)\s+)?"
                   r"(?:(?:my|our|the|slightly|a little)\s+)?(left|right)\b")
_MADE = re.compile(r"^(?:made|took)\s+(?:(?:a|the)\s+)?(left|right)\s+turn\b")
_STAIR = r"(?:stairs?|stairway|stairwell|staircase|steps|flight of stairs)"
_VERTICAL = re.compile(
    r"^(?:went|gone|walked|moved|travelled|traveled|climbed|proceeded|continued|"
    r"headed|stepped|advanced|been walking|been going|been moving|been climbing|"
    r"been heading|been proceeding|been traveling|been travelling)\s+"
    r"(?:(?:further|farther|directly|straight|all the way|partway|partially)\s+)?"
    r"(?P<dir>up|down)(?:stairs\b|\s+(?:(?:the|a|these|those|some|several|"
    r"two|three|four|few|first|last|wooden|spiral|metal|carpeted|stone|\d+)\s+){0,4}"
    + _STAIR + r"\b)")
_ENTRY = re.compile(r"^(?:entered|exited|walked into|crossed into)\s+"
                    r"(?:[\w-]+\s+){0,4}(?:room|hall|hallway|kitchen|lounge|"
                    r"bathroom|bedroom|garage|foyer|corridor|entryway|doorway|"
                    r"office|washroom|lobby|stairwell|closet|patio|balcony)\b")
_TRANSLATE = re.compile(
    r"^(?:walked|stepped|been walking|been stepping)\s+"
    r"(?:forward|forwards|back|backward|backwards|along|across|into|out|through|"
    r"past|toward|towards|straight|upstairs|downstairs|to|from|up|down|\d+)\b"
    r"|^(?:moved|gone|went|proceeded|advanced|continued|been moving|been going|"
    r"been advancing|been proceeding)\s+(?:(?:straight|further|farther|a bit)\s+)?"
    r"(?:forward|forwards|backward|backwards|through|past|across|into|out of)\b"
    r"|^(?:taken|took)\s+(?:a|one|two|three|four|several|a few|\d+)\s+"
    r"(?:forward\s+)?steps?\b")
def _claim(fragment):
    text=_AUX.sub('',fragment.strip())
    x=_TURN.match(text) or _MADE.match(text)
    if x and not re.search(r"\b(?:right around|left off|my head|our heads?|gaze|attention|"
                           r"the camera|the view|my view|my eyes)\b",text):
        return 'turn_'+x.group(1)
    if re.match(r"^(?:ascended|been ascending|continued ascending)\b",text):return 'up'
    if re.match(r"^(?:descended|been descending|continued descending)\b",text):return 'down'
    x=_VERTICAL.match(text)
    if x:return x.group('dir')
    if _ENTRY.match(text) or _TRANSLATE.match(text):return 'translated'
    return None

def _claims(s):
    if not isinstance(s,str):return
    s=s.lower().replace('’',"'").replace("i've","i have").replace("we've","we have")
    # Quoted material may span sentences. Do not treat it as a motion claim.
    if re.search('["“”‘\x60]',s):return
    for sentence in re.findall(r"[^.!?\n]+[.!?]?",s):
        if sentence.endswith('?') or _HEDGE.search(sentence):continue
        sentence=' '.join(sentence.strip(' .!').split())
        m=_SUBJECT.match(sentence)
        if not m:continue
        # Inherit the subject only across an uninterrupted chain of *actions*.
        # Do not attribute a landmark description or someone else's action to me.
        for fragment in re.split(r",?\s+(?:and|then)\s+",sentence[m.end():]):
            action=_claim(_SUBJECT.sub('',fragment.strip()))
            if action is None:break
            yield action

def _exclusive_height_sign(g,actions):
    # Local movement is insufficient to refute a claim about an earlier segment.
    # Use the signed run only if all translations in the entire available prefix
    # are inside that run. Returning to an anchor does not erase earlier travel.
    if not isinstance(g,dict) or g.get('evidence_kind')!='initial_stair_direction':return None
    if g.get('truth') not in ('confirmed_error','confirmed_consistent'):return None
    if g.get('recovery_state'):return None
    a=g.get('first_evidence_step');b=g.get('confirmed_step')
    if type(a) is not int or type(b) is not int or not 1<=a<b<=len(actions):return None
    if 1 in actions[:a-1] or 1 in actions[b:] or actions[a-1:b].count(1)<2:return None
    return {'ascended':'up','descended':'down'}.get(g.get('observed_motion'))

def proven_contradiction(memory,g,episode,step):
    """Return a stable reason string for a proven action contradiction, else None.

    Only inspect scene/progress claims. Do not use an affirmative route judgment,
    room identity, a different reference branch, the planned action, or a local
    movement match as a blanket reason to rewrite. The caller must provide the
    same-episode, same-step evidence returned by prefix_evidence.
    """
    if type(step) is not int or step<0 or not isinstance(episode,dict):return None
    raw=episode.get('executed_actions')
    if not isinstance(raw,(tuple,list,bytes)) or len(raw)<step:return None
    actions=raw[:step]
    if any(type(a) is not int or a not in (0,1,2,3) for a in actions):return None
    if isinstance(memory,str):memory={'progress':memory}
    if not isinstance(memory,dict):return None
    height=_exclusive_height_sign(g,actions)
    for key in ('progress','scene'):
        for claim in _claims(memory.get(key)):
            if claim in ('up','down','translated'):
                if 1 not in actions:return 'claimed_translation_without_executed_move'
                if height=='up' and claim=='down':return 'claimed_descent_but_prefix_only_ascended'
                if height=='down' and claim=='up':return 'claimed_ascent_but_prefix_only_descended'
            elif claim in ('turn_left','turn_right'):
                if 2 not in actions and 3 not in actions:return 'claimed_turn_without_executed_turn'
                # Only short one-sided 15-degree turns: a long rotation can end
                # on the other side, so its side description is ambiguous.
                wanted=2 if claim=='turn_left' else 3
                if wanted not in actions and actions.count(5-wanted)<=8:
                    return 'claimed_'+claim+'_but_only_opposite_short_turns'
    return None
