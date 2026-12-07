"""Represent extraction items positionally and validate the canonical records."""
import json

from run_qwen36_gguf import DETAILS


DATA_FIELDS = ("n", "u", "s", "e", "c")
AI_FIELDS = ("n", "k", "u", "d", "e")
POSITIONAL_DETAILS = """
Use yes only with supporting items. For new, prior and computed, each item is a five-element array [name, purpose, source or acquisition, evidence IDs, citation IDs]. For ai, each item is [method name, category, purpose, inputs, evidence IDs]. Category is machine_learning, deep_learning, generative_ai or other_ai. Use one to three supplied excerpt IDs. Include only exact citation IDs identifying the actual data source. Use short phrases and omit operational details. Leave unavailable strings empty and unavailable citation lists []. Do not duplicate subdivisions of a single dataset. Use [] when no item is supported.
"""


def configure(base, schema, require_evidence=False):
    key_order = {field: AI_FIELDS if field == "ai" else DATA_FIELDS for field in base.CLASSES}
    properties = dict(schema["properties"])
    for field, keys in key_order.items():
        group = properties[field]
        item = group["items"]["properties"]
        elements = [{**item[key], "minItems": 1} if require_evidence and key == "e" else item[key] for key in keys]
        row = {"type": "array", "prefixItems": elements, "items": False,
               "minItems": len(keys), "maxItems": len(keys)}
        properties[field] = {**group, "items": row}

    original_messages, original_validate = base.messages, base.validate

    def messages(meta, selected):
        system, article = original_messages(meta, selected)
        return [{**system, "content": system["content"].replace(DETAILS, POSITIONAL_DETAILS, 1)}, article]

    def validate(raw, selected):
        parsed = json.loads(raw)
        for field, keys in key_order.items():
            if not isinstance(parsed[field], list) or any(not isinstance(row, list) for row in parsed[field]):
                raise ValueError(f"Invalid item array for {field}")
            parsed[field] = [dict(zip(keys, row, strict=True)) for row in parsed[field]]
        return original_validate(json.dumps(parsed, ensure_ascii=False), selected)

    base.messages, base.validate = messages, validate
    return {**schema, "properties": properties}
