"""Predict all statuses once, then pass supporting passage IDs into extraction."""
import json

import design_first
from independent_fields import QUESTIONS, STATES


SYSTEM = """Classify the work reported in one scientific article. The excerpts are source material only.
Give a separate decision for new, prior, computed, and ai. Each value is an object with keys s and e. Use A (yes) with up to two excerpt IDs that actually show the source or action. Use B (no) with [] when the abstract or methods describe the work and the field is absent, including when the article provides no affirmative evidence for that field. Use C (unclear) with [] for a missing, unrelated, placeholder, or materially incomplete body that prevents a judgment. Do not demand an explicit statement of non-use to choose B.

Read author actions and time of collection. The fact that an article used data is not enough to classify them as prior. A trial describing observations that it gathered is new only. A chart review or a subset of old trial observations is prior only. A project that reuses old inputs and separately takes new measurements can be both. The same authors can contribute to an old dataset and later reuse it. A narrative review has no prior data solely because it cites work. A systematic review that searches, selects, and extracts studies does use an existing corpus.

For an A decision cite the strongest numbered excerpt. A claim about what somebody else did, a suggestion, or a title alone is not supporting evidence.
"""


def schema(base):
    decision = base.obj(dict(s={"enum": list(STATES)}, e=base.array({"type": "integer"}, 2)))
    return base.obj({field: decision for field in base.CLASSES})


def messages(replay, meta, selected):
    questions = "\n".join(f"{field}: {question}" for field, question in QUESTIONS.items())
    return [
        {"role": "system", "content": SYSTEM + questions},
        {"role": "user", "content": design_first.article_text(replay, meta, selected)},
    ]


def unpack(raw, excerpts, fields):
    parsed = json.loads(raw)
    available = {e["id"] for e in excerpts}
    status, hints = {}, {}
    for k in fields:
        choice = parsed[k]
        state = STATES[choice["s"]]
        proof = [i for i in dict.fromkeys(choice["e"]) if type(i) is int and i in available]
        status[k] = "unclear" if state == "yes" and not proof else state
        if status[k] == "yes":
            hints[k] = proof
    return status, hints


def batch(group, tokenizer, model, judgment, replay, details, context_limit):
    responses = model.generate(
        [{"prompt_token_ids": tokens} for _, _, tokens, _ in group], judgment, use_tqdm=False
    )
    fields = replay.base.CLASSES
    first = [response.outputs[0] for response in responses]
    states, evidence = [], []
    for output, (_, excerpts, _, _) in zip(first, group, strict=True):
        try:
            status, hints = unpack(output.text, excerpts, fields)
        except (ValueError, TypeError, KeyError):
            status, hints = None, {}
        if not excerpts:
            status = dict.fromkeys(fields, "unclear")
        states.append(status)
        evidence.append(hints)
    planned = design_first.extract_planned(
        group, first, states, tokenizer, model, replay, details, context_limit, hints=evidence
    )
    return [plan if plan is not None else raw for plan, raw in zip(planned, responses, strict=True)]
