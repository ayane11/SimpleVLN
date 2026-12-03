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
_METRIC_UNIT_RE = re.compile(r"(?<![\w.])([0-9]+(?:\.[0-9]+)?)[\s-]*(cm|centimeters?|deg|degrees?)\b", re.IGNORECASE)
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


# Deterministic formatting only. Keep raw model text in the request audit.
_WORD = re.compile(r"\w+(?:['’]\w+)*", re.UNICODE)
# Source misspellings with unambiguous corrections in the observed R2R data.
_SOURCE_TYPOS = {"atnd": "and", "staright": "straight", "wat": "wait", "ithrough": "through"}
_SHORT_STOPS = {
    "stop": "Stop at the current position.",
    "stop moving": "Stop at the current position.",
    "stop here": "Stop at the current position.",
    "wait": "Wait at the current position.",
    "wait here": "Wait at the current position.",
    "stop and wait": "Stop and wait at the current position.",
}


def _source_span(proposed, instruction):
    """Return a literal source slice. Never splice words or infer a landmark."""
    if not isinstance(proposed, str) or not proposed.strip():
        raise ValueError("Copy a nonempty instruction_span verbatim from the instruction.")
    proposed = proposed.strip()
    if not _WORD.search(proposed):
        raise ValueError("Copy an instruction_span containing words from the instruction.")
    if re.search(r"(?<!\w)" + re.escape(proposed) + r"(?!\w)", instruction):
        return proposed
    src = list(_WORD.finditer(instruction))
    source = [m.group().casefold() for m in src]
    words = [m.group().casefold() for m in _WORD.finditer(proposed)]
    if not words:
        raise ValueError("Copy an instruction_span containing words from the instruction.")

    def extract(start, n):
        end = src[start+n-1].end()
        # Include terminal punctuation if the model quoted it, retaining source spacing.
        if proposed[-1] in ".?!":
            punct = re.match(r"\s*[.?!]", instruction[end:])
            if punct:
                end += punct.end()
        return instruction[src[start].start():end]

    def hits(query, text):
        return [i for i in range(len(text)-len(query)+1)
                if text[i:i+len(query)] == query]

    matches = hits(words, source)
    if matches:
        slices = {extract(i, len(words)) for i in matches}
        if len(slices) == 1:
            return slices.pop()
    if len(words) >= 4:
        fixed = [_SOURCE_TYPOS.get(w, w) for w in source]
        # In this source "Wake until you see ..." is the unusual verb spelling.
        for i, w in enumerate(source):
            if source[i:i+4] == ["wake", "until", "you", "see"]:
                fixed[i] = "wait"
        matches = hits(words, fixed)
        if len(matches) == 1:
            return extract(matches[0], len(words))
        # Some R2R quotes correct sentence-initial "Wake until you see ..."
        # to "Walk ...". Restore the original spelling only when the complete
        # remaining quoted phrase identifies one continuous source interval.
        if len(words) >= 8 and words[:4] == ["walk", "until", "you", "see"]:
            candidates = hits(["wake", *words[1:]], source)
            if len(candidates) == 1:
                start = candidates[0]
                prefix = instruction[:src[start].start()].rstrip()
                if not prefix or prefix.endswith((".", "!", "?")):
                    return extract(start, len(words))
        # The model sometimes prepends "Walk" to a unique quoted prepositional
        # phrase. Drop only that generic verb, never a qualifier, negation or turn.
        if (len(words) >= 6 and words[0] in {"walk", "go", "proceed", "move"}
                and words[1] in {"toward", "towards", "into"}):
            matches = hits(words[1:], source)
            if len(matches) == 1 and matches[0] > 0 and source[matches[0]-1] in {"and", "then"}:
                # An omitted lead-in must not drop a negation or exception.
                lead = re.split(r"[.!?;]", instruction[:src[matches[0]].start()])[-1]
                if not re.search(r"\b(not|never|avoid|except|instead|without|don.t)\b", lead, re.I):
                    return extract(matches[0], len(words)-1)
    raise ValueError("Copy one contiguous instruction_span from the original instruction, "
                     "including its spelling. Do not join clauses or add a direction.")


def _quantity(m):
    return m.group(1), "angle" if m.group(2).lower().startswith("deg") else "length"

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
    """Validate the structured memory. Demonstration STOP timing does not affect acceptance."""
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")

    if list(value) != ['scene','evidence_steps','progress','instruction_span','next_plan']:
        raise ValueError('Use exactly the requested keys in the requested order: scene, evidence_steps, progress, instruction_span, next_plan.')

    for key in ("scene", "progress", "next_plan"):
        if not isinstance(value.get(key), str) or not value[key].strip():
            raise ValueError(f"Missing nonempty {key}")

    span = _source_span(value.get("instruction_span"), instruction)
    scene = _clean_slot(value["scene"])
    progress = _clean_slot(value["progress"])
    plan = _SHORT_STOPS.get(_clean_slot(value["next_plan"]).rstrip(".").casefold(), value["next_plan"])
    next_plan = _clean_slot(plan)

    if not 3 <= len(scene.split()) <= 28:
        raise ValueError(f"scene must be 3-28 words, got {len(scene.split())}")
    if not 3 <= len(progress.split()) <= 28:
        raise ValueError(f"progress must be 3-28 words, got {len(progress.split())}")
    short_goal = re.fullmatch(r"(?:enter|exit|approach|pass|cross|ascend|descend) "
                              r"(?:stairs?|staircase|hallway|door(?:way)?|corridor|bedroom|"
                              r"bathroom|kitchen|room|landing|lobby|porch|patio|garage)", next_plan.rstrip("."), re.I)
    if not short_goal and not 3 <= len(next_plan.split()) <= 26:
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
        allowed = {_quantity(m) for m in _METRIC_UNIT_RE.finditer(span)}
        if any(_quantity(m) not in allowed for m in _METRIC_UNIT_RE.finditer(field_val)):
            raise ValueError(f"{field_name} contains a numeric motion unit absent from the quoted instruction_span. Use the landmark objective instead.")

    if _BARE_MOVEMENT_RE.match(next_plan):
        raise ValueError("Name the spatial objective or visible landmark of this movement in next_plan; do not just list actions.")

    if previous:
        norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
        if norm(combined) == norm(previous):
            raise ValueError("All three fields repeat the previous memory; re-evaluate the current view")

    # STOP timing is review-only. Preserve the teacher answer even when it differs from the demonstration.
    # request_json stores the validated dictionary; keep the original response for audit.
    value["instruction_span"], value["next_plan"] = span, plan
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
