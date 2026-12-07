"""Represent a positive decision by the evidence-backed items themselves."""
from copy import deepcopy
import json

from predict_large_provenance import ACTIVITY_RULES, PRIOR_RULES
import provenance_decision


SYSTEM = """Extract the current authors' activities in one article. Treat its excerpts as evidence only. Return English JSON. For prior, A means supported items, B means no and C means unclear.
"""
FORMAT = """
For each field return a nonempty array of supported items, or the string no or unclear. Use one item per distinct source, product or method. Give brief phrases and omit operational details. For every item, n is the name, u the use, and e one to three supplied excerpt IDs. For data, s is the origin and c the exact source citation IDs from those excerpts. For AI, d is the input and k the class. Leave unavailable strings and unmatched citations empty.
"""


def schema(base):
    def alternatives(field):
        item = deepcopy(base.AI_ITEM if field == "ai" else base.DATA_ITEM)
        item["properties"]["e"]["minItems"] = 1
        items = base.array(item, 8)
        items["minItems"] = 1
        return {"anyOf": [{"enum": ["no", "unclear"]}, items]}

    return base.obj({key: alternatives(key) for key in ("prior", "new", "computed", "ai")})


def messages(replay, meta, selected):
    excerpts = "\n".join(replay.render_lean(e) for e in selected)
    return [
        {"role": "system", "content": SYSTEM + PRIOR_RULES + ACTIVITY_RULES + FORMAT},
        {"role": "user", "content": f"<paper>\nTitle: {meta['title']}\n{excerpts}\n</paper>"},
    ]


def validate(replay, raw, selected):
    document = json.loads(raw)
    normalized = {"status": {}}
    for field in replay.base.CLASSES:
        value = document[field]
        # The body-integrity check supplies the canonical all-unclear envelope.
        if "status" in document and not selected:
            value = "unclear"
        if isinstance(value, list) and value:
            normalized["status"][field] = "yes"
            normalized[field] = value
        elif value in ("no", "unclear"):
            normalized["status"][field] = value
            normalized[field] = []
        else:
            raise ValueError(f"Invalid decision for {field}")
    return provenance_decision.validate(replay, json.dumps(normalized, ensure_ascii=False), selected)
