"""Decide original collection and existing-data reuse as one study-design choice."""
import json

from predict_large_provenance import ACTIVITY_RULES, PRIOR_RULES
import provenance_decision


STATES = {
    "new_only": ("yes", "no"),
    "prior_only": ("no", "yes"),
    "both": ("yes", "yes"),
    "neither": ("no", "no"),
    "new_yes_prior_unclear": ("yes", "unclear"),
    "new_unclear_prior_yes": ("unclear", "yes"),
    "new_unclear_prior_no": ("unclear", "no"),
    "new_no_prior_unclear": ("no", "unclear"),
    "both_unclear": ("unclear", "unclear"),
}

SYSTEM = """Review one article using the excerpt evidence. Return concise English JSON for the current work. First decide status.empirical. Determine whether the authors produced any fresh observations during this work and whether they used any already existing observations or data. Choose new_only for fresh observations alone, prior_only for existing inputs alone, both for both kinds, neither for neither kind, and an explicit unclear option if evidence is missing. A retrospective analysis is prior_only even when the paper describes how the earlier cohort was collected. Reanalysis plus a new interview is both. A prospective experiment using a published questionnaire is new_only when the questionnaire is an instrument. A narrative review that only discusses earlier papers is neither.
For the reuse rules below, A means prior yes, B means prior no and C means prior unclear.
"""

FORMAT = """
Decide computed and ai independently. Provide evidence-backed items for each yes field and [] for each no or unclear field. For data, n is its name, u its purpose, s its origin, e one to three supplied excerpt IDs, and c exact source citation IDs from those excerpts. For AI, n is the method, u its use, d its input, k its class and e the excerpt IDs. Use short English phrases, omit operational details, and leave unavailable strings and unmatched citations empty.
"""


def schema(base, standard):
    properties = dict(standard["properties"])
    status = properties["status"]["properties"]
    properties["status"] = base.obj(dict(empirical={"enum": list(STATES)}, computed=status["computed"], ai=status["ai"]))
    return base.obj(properties)


def messages(replay, meta, selected):
    text = "\n".join(replay.render_lean(e) for e in selected)
    return [
        {"role": "system", "content": SYSTEM + PRIOR_RULES + ACTIVITY_RULES + FORMAT},
        {"role": "user", "content": f"<paper>\nTitle: {meta['title']}\n{text}\n</paper>"},
    ]


def validate(replay, raw, selected):
    parsed = json.loads(raw)
    status = parsed["status"]
    if selected:
        status["new"], status["prior"] = STATES[status.pop("empirical")]
    return provenance_decision.validate(replay, json.dumps(parsed, ensure_ascii=False), selected)
