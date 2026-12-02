"""Single-pass compact structured reasoning prompt and validator (canonical v5)."""

import json
import re

CANONICAL_VERSION = "simplevln-canonical-v5.5"

_PREFIX_STRIP_RE = re.compile(r"^(?:scene|progress|next[_\s]+plan|plan)\s*:\s*", re.IGNORECASE)
_FORBIDDEN_META_RE = re.compile(
    r"\b(?:expert|ground truth|annotator|metadata|simulator|privileged|json|frame\s+\d+|step\s+\d+)\b",
    re.IGNORECASE,
)
_ATOMIC_TEMPLATE_RE = re.compile(
    r"\bthe next plan is to (?:move forward|turn left|turn right|stop(?:\s+and\s+wait)?)\b",
    re.IGNORECASE,
)
_METRIC_UNIT_RE = re.compile(r"\b\d+\s*(?:cm|centimeters?|deg|degrees?)\b", re.IGNORECASE)
_BARE_ATOM_PART = (
    r"(?:to\s+)?(?:(?:move|walk|go|proceed|continue|head)\s+)?"
    r"(?:forward|straight|ahead|left|right|back|around)"
    r"|turn\s+(?:left|right|around)|stop(?:\s+and\s+wait)?|wait"
)
_BARE_MOVEMENT_RE = re.compile(
    rf"^(?:{_BARE_ATOM_PART})(?:\s*(?:,|and\s+then|then|and)\s*(?:{_BARE_ATOM_PART}))*[.!\s]*$",
    re.IGNORECASE,
)
_BARE_TURN_OR_STOP_RE = _BARE_MOVEMENT_RE


def action_runs_compact(actions):
    """Run-length encode a sequence of action strings for compact prompt display."""
    runs = []
    for action in actions:
        if runs and runs[-1]["action"] == action:
            runs[-1]["count"] += 1
        else:
            runs.append({"action": action, "count": 1})
    return runs


def _clean_slot(text: str) -> str:
    cleaned = " ".join((text or "").strip().split())
    cleaned = _PREFIX_STRIP_RE.sub("", cleaned).strip()
    cleaned = cleaned.rstrip(".!?").strip()
    return f"{cleaned}." if cleaned else ""


def canonical_reason_text(value: dict) -> str:
    """Format validated JSON slots into the single-line Scene/Progress/Plan memory string."""
    scene = _clean_slot(value["scene"])
    progress = _clean_slot(value["progress"])
    plan = _clean_slot(value["next_plan"])
    return f"Scene: {scene} Progress: {progress} Plan: {plan}"


RULES = """Return one JSON object with exactly these keys, generated in this order: {"scene":"...", "evidence_steps":[...], "progress":"...", "instruction_span":"...", "next_plan":"..."}.
scene: Name only visible, navigation-relevant features in the current frame. Use a neutral description for an ambiguous entrance. Never copy objects from the instruction unless clearly visible in the current frame.
evidence_steps: Nonempty integer list from the supplied history frame IDs; include the current frame.
progress: State only the most recent instruction-related milestone or movement supported by the observed history. Describe reaching, approaching, passing and entering accurately. If no completed milestone is established, use the latest supported position or movement. Omit lists of unseen objects, pending tasks, speculative arrivals and stock disclaimers. A route instruction alone does not establish past progress. Seeing a room or target through a doorway or from afar does NOT mean having entered or reached it.
instruction_span is for audit only: copy a short contiguous passage EXACTLY from the instruction identifying the immediate subtask. Preserve its order and spatial relations, including the approach if it is still underway. Do not quote the entire remaining route.
next_plan: Give the nearest unfinished spatial objective or the instructed stopping relation when the local goal is reached. Respect approach, intermediate maneuver and orientation in their original order. Keep qualifiers that change the route (first, between, one stair then turn back, looking into a room). A short connected sequence is appropriate when needed to define one objective. A turn toward a landmark does not by itself establish entry. Consider whether the final doorway has already been crossed before proposing another one. Ground the plan in both the instruction and the observations. Do not invent an intermediate room, detour, or new goal.
Aim for 28–45 English words across scene, progress and next_plan together; shorter is fine when sufficient. Keep necessary spatial and sequence qualifiers. Omit repeated goals, decorations and filler. No Scene/Progress/Plan prefixes in field values."""


def canonical_node_prompt(instruction, node, actions, history_steps, previous, previous_step):
    """Build the single-pass structured Scene/Progress/Plan prompt with high-level Plan guidance."""
    t = node["step"]
    start = previous_step if previous_step is not None else 0
    steps_ago = None if previous_step is None else (t - previous_step)
    return f"""Annotate the navigation state at step {t}, BEFORE action {t}.
Frame {t} is the ONLY current observation. Earlier frames in {history_steps} are causal history.

Instruction: {json.dumps(instruction)}
Previous navigation memory ({steps_ago} steps ago, fallible — verify against images and update): {json.dumps(previous)}
Executed actions from step {start} to {t}: {json.dumps(action_runs_compact(actions[start:t]))}

{RULES}
Allowed evidence IDs: {history_steps}; current ID: {t}."""


def validate_canonical_reason(value, visible_steps, instruction, remaining, previous=None):
    """Validate structured canonical v5 output length, high-level Plan rule, evidence, and STOP causality."""
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")

    if list(value) != ['scene','evidence_steps','progress','instruction_span','next_plan']:
        raise ValueError('Use exactly the requested keys in the requested order: scene, evidence_steps, progress, instruction_span, next_plan.')

    for key in ("scene", "progress", "next_plan"):
        if not isinstance(value.get(key), str) or not value[key].strip():
            raise ValueError(f"Missing nonempty {key}")

    scene = _clean_slot(value["scene"])
    progress = _clean_slot(value["progress"])
    next_plan = _clean_slot(value["next_plan"])

    if _BARE_MOVEMENT_RE.match(next_plan) or _BARE_TURN_OR_STOP_RE.match(next_plan):
        raise ValueError("next_plan must describe a spatial/landmark goal, not a bare atomic movement")

    if not 3 <= len(scene.split()) <= 28:
        raise ValueError(f"scene must be 3-28 words, got {len(scene.split())}")
    if not 3 <= len(progress.split()) <= 28:
        raise ValueError(f"progress must be 3-28 words, got {len(progress.split())}")
    if not 3 <= len(next_plan.split()) <= 26:
        raise ValueError(f"next_plan must be 3-26 words, got {len(next_plan.split())}")

    combined = f"Scene: {scene} Progress: {progress} Plan: {next_plan}"
    total_words = sum(len(slot.split()) for slot in (scene, progress, next_plan))
    if not 15 <= total_words <= 65:
        raise ValueError(f"Total word count must be 15-65 words, got {total_words}")

    evidence = value.get("evidence_steps")
    if (
        not isinstance(evidence, list)
        or not evidence
        or any(type(i) is not int or i not in visible_steps for i in evidence)
    ):
        raise ValueError("evidence_steps must cite supplied causal history/current frames")
    if max(visible_steps) not in evidence:
        raise ValueError("Cite the CURRENT frame in evidence_steps")

    if _FORBIDDEN_META_RE.search(combined):
        raise ValueError("Forbidden privileged/meta reference or frame/step number in prose")

    for field_name, field_val in (("progress", progress), ("next_plan", next_plan)):
        if _ATOMIC_TEMPLATE_RE.search(field_val):
            raise ValueError(f"{field_name} must not use atomic 'The next plan is to ...' template")
        if _METRIC_UNIT_RE.search(field_val):
            raise ValueError(f"{field_name} must not contain numeric step units (cm/degrees)")

    if _BARE_MOVEMENT_RE.match(next_plan) or _BARE_TURN_OR_STOP_RE.match(next_plan):
        raise ValueError("next_plan must describe a spatial/landmark goal, not a bare atomic movement")

    if previous:
        norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
        if norm(combined) == norm(previous):
            raise ValueError("All three fields repeat the previous memory; re-evaluate the current view")

    span = value.get('instruction_span')
    if not isinstance(span,str) or not normalize(span) or normalize(span) not in normalize(instruction):
        raise ValueError('Copy the instruction_span exactly from the supplied instruction, without ellipses or paraphrase.')
    if remaining is not None and (remaining == 0 or remaining >= 4) and check(value, remaining == 0, remaining):
        feedback = "Describe the instructed stopping relation without further travel." if remaining == 0 else "The previous answer asserted completion. Re-examine the distance to the landmark in the current image. Describe the observed position in progress. Select the approach clause from the instruction for instruction_span. Write next_plan as an imperative stating the remaining spatial objective. Remove any claim that the agent is already at its endpoint. Do not repeat the rejected answer."
        raise ValueError("Stopping conflict: " + feedback)
    return value


def normalize(s):
    return ' '.join(s.split()).casefold()


def check(r, terminal,remaining):
    plan=r['next_plan'].lower()
    progress=r['progress'].lower()
    flags=[]
    if terminal and re.search(r'\b(locate|find|search|enter|walk|continue|move|turn|approach|proceed|head|go|step|climb)\b',plan):
        flags.append('终点仍有寻找或移动措辞')
    if remaining>=4:
        if re.search(r'\b(stopped|arrived at (?:the )?(?:final )?(?:goal|destination|endpoint)|reach(?:ed|ing) (?:the |its )?(?:final )?(?:destination|endpoint|goal)|(?:destination|endpoint|goal) (?:has been |is )?reached|completed (?:the )?(?:route|task|navigation))\b',progress):
            flags.append('尚余至少四步，Progress 声称停止或到达')
        if re.match(r'^(?:(?:the (?:agent|next plan) (?:should|is to) )?)(?:stop|wait|remain|stay|confirm arrival)\b',plan):
            flags.append('尚余至少四步，Plan 以停止或等待开头')
    if remaining>=4 and re.search(r'no further movement is (?:needed|required)|has reached the final destination|goal has been reached',plan):
        flags.append('尚余至少四步，Plan 宣告已到达或无需再移动')
    if 0<remaining<4 and re.match(r'^(stop|wait|remain|stay)\b',plan):
        flags.append('临近终点，需区分当前停止与下一步停止')
    return flags
