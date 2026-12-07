"""Request excerpt IDs before the original four status decisions."""


RULES = """
Fill the top-level basis before status. For each field, select up to two excerpt IDs that show what this study did: how it collected new observations, used prior observations, created or used a substantive computational product, or applied AI. In prior, prefer evidence naming the existing inputs and showing that they entered the current work. In new, choose evidence of measurements or observations made for the current work. Use [] when the excerpts contain no supporting action. Next fill status, beginning with prior, and use the same excerpt IDs or more specific supporting IDs in the items. Excerpt IDs in basis are for deciding the status and do not replace item evidence.
"""


def configure_evidence_first(base, standard_schema):
    original_messages = base.messages

    def messages(meta, selected):
        pair = original_messages(meta, selected)
        return [{**pair[0], "content": pair[0]["content"] + RULES}, pair[1]]

    base.messages = messages
    fields = ("prior", "new", "computed", "ai")
    basis = base.obj({k: base.array({"type": "integer"}, 2) for k in fields})
    return base.obj({"basis": basis, **standard_schema["properties"]})
