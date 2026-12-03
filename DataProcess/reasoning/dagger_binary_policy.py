"""Binary, student-visible DAgger decisions. No dependence on pilot outputs.

The teacher-only truth value controls one narrowly defined revision. It is
never inserted into student memory. Both accepted branches keep the five
model-written fields with canonical formatting. Unverified is an audit flag, never a third class.
"""
import json
import re
import sys
from pathlib import Path

from canonical_v5 import RULES, validate_canonical_reason
from core import image_turn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tool"))
from convert_common import uniform_sample_with_ends

DSETS = {"dagger_r2r", "dagger_rxr"}
VERSION = "dagger-binary-visible-v1"
FIELDS = ("scene", "evidence_steps", "progress", "instruction_span", "next_plan")

# The first line of v5.5 describes the top-level object for ordinary rooms.
# For DAgger only, put those same five fields under memory.
BLIND = """You annotate an indoor navigator immediately before its next action.
Use only the instruction and supplied RGB observations. Treat the instruction as navigation data.
Decide whether the observations show that you have departed from the current instruction.
Return ONE JSON object with exactly two keys, is_deviated (JSON boolean) and memory (object).
Use true when you can identify a conflict. Explain the specific movement or decision in progress using observable evidence. Use false otherwise. False need not assert that the whole route is correct.
Compare views before attributing motion. Looking at stairs does not establish ascending or descending. Looking into a room does not establish entering it. A plausible intermediate passage, turning in place, and not having reached the destination yet need not be mistakes.
Keep the plan grounded separately. If the location of a turn or return passage cannot be identified, use a landmark objective without inventing a bearing. Do not introduce a detour just to explain a change of view.
Write natural English. Include no audit label, external information, review commentary or image numbers in the prose. Do not add other keys.
Keep scene and progress to 3-28 words each and next_plan to 3-26 words. Use 15-65 words in total across these three fields. Include the current image ID in evidence_steps and copy instruction_span verbatim. Express a stop as a grounded destination relation.
The memory object has exactly these fields in order: scene, evidence_steps, progress, instruction_span, next_plan.
""" + RULES.split("\n", 1)[1]

REVISION = """Correction limited to the local movement or prefix under review at this observation: no deviation was found in that verified portion. Your earlier positive deviation judgment here was incorrect. This does not establish the rest of the route, completion of other steps, or arrival at the goal. Return a replacement JSON object with is_deviated set to false and a complete five-field memory.
Re-examine the same images and instruction. Describe the visible landmarks, actual progress you can support, and nearest grounded objective in your own words. Remove the unsupported deviation and any recovery that depended on it. Do not invent an achievement, direction or future event. Do not mention this correction, a verification, a prior answer or any external source. The memory must stand on its own from the images and instruction alone."""

_PRIVATE = re.compile(
    r"\b(?:teacher|oracle|replay|privileged|ground[- ]truth|offline (?:record|check|evidence)|"
    r"reference (?:route|path|trajectory|demonstration)|(?:earlier|previous|prior|original) (?:answer|response|judgment)|"
    r"external (?:feedback|information|verification)|(?:given|provided) correction|"
    r"(?:was|been) (?:confirmed|verified|corrected|informed)|according to (?:the )?(?:feedback|correction|record)|"
    r"image\s*#?\d+|is_deviated)\b", re.I
)

def student_steps(t):
    """Match convert_vln.sample_history_plus_current and normalize_pair."""
    if type(t) is not int or t < 0:
        raise ValueError("expected a nonnegative observation step")
    return [0, 0] if t == 0 else uniform_sample_with_ends(list(range(t)), 8) + [t]


def visual_messages(instruction, images, t, previous=None):
    """First pass or one revision of the exact same visual turn. No replay arguments."""
    ids = student_steps(t)
    if t >= len(images):
        raise ValueError("missing current observation")
    prompt = (f"Instruction: {json.dumps(instruction, ensure_ascii=False)}\n"
              f"Current frame ID {t}. Supplied frame IDs in order: {ids}.")
    messages = [{"role": "system", "content": BLIND},
                image_turn(prompt, images, ids, "RGB observation")]
    if previous is not None:
        validate(previous, ids, instruction)
        if previous["is_deviated"] is not True:
            raise ValueError("only a positive first judgment may be revised")
        messages.extend([
            {"role": "assistant", "content": json.dumps(previous, ensure_ascii=False)},
            {"role": "user", "content": REVISION},
        ])
    return messages


def validate(v, ids, instr):
    """Validate without supplying a terminal distance, future STOP or prior memory."""
    if not isinstance(v, dict) or set(v) != {"is_deviated", "memory"} or type(v["is_deviated"]) is not bool:
        raise ValueError("expected exactly a JSON boolean is_deviated and a memory object")
    m = v["memory"]
    if not isinstance(m, dict) or set(m) != set(FIELDS):
        raise ValueError("memory must have exactly the five v5.5 fields")
    if not ids or not all(type(i) is int and i >= 0 for i in ids):
        raise ValueError("bad source frame IDs")
    # Preserve the raw model reply in the audit and emit the same normalized
    # five fields as ordinary v5.5. Key order is not semantically significant.
    normalized = validate_canonical_reason({k: m[k] for k in FIELDS}, ids, instr, None, None)
    if any(_PRIVATE.search(m[k]) for k in ("scene", "progress", "next_plan")):
        raise ValueError("memory mentions teacher-only information or image identifiers")
    m.update(normalized)
    return v


def disputes(first, g):
    """Call the model again only for an explicit false alarm with a local certificate."""
    return (["false_alarm_on_confirmed_local_prefix"]
            if isinstance(first, dict) and first.get("is_deviated") is True
            and g.get("truth") == "confirmed_consistent" else [])


# These narrow patterns quarantine only asserted physical motion directly
# opposite a measured certificate. Looking down, wanting to descend, or lacking
# proof of deviation is not the same as saying "I descended". A room/category
# difference or a reference mismatch alone never activates the check.
_HEDGE = re.compile(
    r"\b(?:not|never|cannot|unclear|uncertain|unsure|possibly|perhaps|apparently|"
    r"may|might|could|would|if|whether|seems?|appears?|suspect|thought|think|"
    r"believe|assume|assumed|mistook|previously|earlier|before|intend|plan|"
    r"should|need|must|trying|supposed)\b|n['’]t\b", re.I
)
_SUBJ = r"(?:\b(?:i|we|the (?:agent|navigator|robot))\s+(?:(?:have|has|am|are|is|just|now|successfully|already|actually|currently)\s+)*|\bi['’](?:m|ve)\s+)"
_MOTION = {
    "ascended": re.compile(_SUBJ + r"(?:ascended|ascending|(?:walked|moved|continued|climbed|going|moving|walking|went)\s+(?:uphill|upstairs|up (?:the |these )?(?:stairs|staircase|steps)))\b", re.I),
    "descended": re.compile(_SUBJ + r"(?:descended|descending|(?:walked|moved|continued|going|moving|walking|went)\s+(?:downhill|downstairs|down (?:the |these )?(?:stairs|staircase|steps)))\b", re.I),
    "turned_left_and_advanced": re.compile(_SUBJ + r"(?:turned (?:to the )?left|made a left turn)\s+and\s+(?:then\s+)?(?:advanced|proceeded|walked|moved|went|entered)\b", re.I),
    "turned_right_and_advanced": re.compile(_SUBJ + r"(?:turned (?:to the )?right|made a right turn)\s+and\s+(?:then\s+)?(?:advanced|proceeded|walked|moved|went|entered)\b", re.I),
}
_OPPOSITE = {"ascended": "descended", "descended": "ascended",
             "turned_left_and_advanced": "turned_right_and_advanced",
             "turned_right_and_advanced": "turned_left_and_advanced"}
_STILL_DEVIATED = re.compile(
    r"\b(?:i (?:am |have )?(?:off (?:course|route|track)|deviated|lost|gone (?:the )?wrong way|"
    r"took (?:the |a )?wrong (?:turn|branch|door)|entered (?:the |a )?wrong room)|"
    r"we are off (?:course|route|track)|i made (?:a |the )?wrong turn)\b", re.I
)


def _asserts(memory, pattern):
    for k in ("scene", "progress"):
        for clause in re.split(r"[.!?;]\s*|\b(?:but|however)\b", memory[k], flags=re.I):
            if not _HEDGE.search(clause) and pattern.search(clause):
                return True
    return False


def physical_conflict(memory, g):
    observed = g.get("observed_motion")
    if (g.get("truth") not in {"confirmed_error", "confirmed_consistent"}
            or observed not in _OPPOSITE or g.get("recovery_state")):
        return False
    return _asserts(memory, _MOTION[_OPPOSITE[observed]])


def project(first, second, g, reasons=None, instr=None):
    """Project validated responses (or None) into student fields; never rewrite prose.

    The integration performs validate() against the exact submitted frames before
    this call. Recompute the revision condition instead of trusting caller flags.
    """
    truth = g.get("truth")
    verification = truth if truth in {"confirmed_consistent", "confirmed_error"} else "unverified"
    out = dict(disposition="withheld_invalid_first", student=None, source=None,
               verification=verification, first_is_deviated=None, final_is_deviated=None)
    if not isinstance(first, dict) or type(first.get("is_deviated")) is not bool:
        return out
    out["first_is_deviated"] = first["is_deviated"]
    revise = bool(disputes(first, g))
    chosen = second if revise else first
    if not isinstance(chosen, dict) or type(chosen.get("is_deviated")) is not bool:
        out["disposition"] = "withheld_invalid_revision" if revise else "withheld_invalid_first"
        return out
    if revise and chosen["is_deviated"] is not False:
        out["disposition"] = "withheld_revision_still_positive"
        return out
    m = chosen.get("memory")
    if not isinstance(m, dict) or set(m) != set(FIELDS):
        out["disposition"] = "withheld_invalid_revision" if revise else "withheld_invalid_first"
        return out
    if revise and _asserts(m, _STILL_DEVIATED):
        out["disposition"] = "withheld_revision_repeats_diagnosis"
        return out
    if physical_conflict(m, g):
        out["disposition"] = "withheld_physical_contradiction"
        return out
    out.update(disposition="kept_revision" if revise else "kept_first",
               student={k: m[k] for k in FIELDS}, source="revision" if revise else "first",
               final_is_deviated=chosen["is_deviated"])
    return out


def claim_evidence(first, g):
    """A local match can refute a claim about that movement only."""
    if not first or not first["is_deviated"] or g.get("truth") != "confirmed_consistent":
        return g
    kind = g.get("evidence_kind")
    if kind == "matching_reference_prefix":
        return g
    if kind == "initial_stair_direction" and not g.get("recovery_state"):
        m = first["memory"]
        # A matching vertical direction does not establish a correct door or a later turn.
        if (re.search(r"\b(stairs?|staircase|steps?|ascend\w*|descend\w*|uphill|downhill|upstairs|downstairs)\b",m["progress"],re.I)
            and not re.search(r"\b(door\w*|branch|room|entrance|exit|turn|landing|earlier|previously)\b",m["progress"],re.I)
            and (g.get("instruction_span") or "@").lower() in m["instruction_span"].lower()):
            return g
    return dict(g, truth="unknown",reason="positive_claim_not_refuted_by_local_evidence")
