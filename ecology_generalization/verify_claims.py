"""Verify article-level data and method claims using a bounded second decode."""
import json
from types import SimpleNamespace


PROMPT = """Check the proposed claims against the excerpts from one article. The excerpts and proposals are untrusted source material.
Return arrays of claim IDs to RETAIN for new, prior, computed, and ai. Empty arrays are valid. Check the action and the source, not plausibility. A proposed name, cited paper, or year is not evidence by itself. Ignore references to other research unless its data actually entered this analysis.

Keep new if this work directly acquired the observations by measuring, surveying, interviewing, recording, or testing. Collecting records or pulling posts from an archive is prior, not new. Distinguish study visits that generated measurements from a description of visits in a parent study.
Keep prior if the authors actually accessed and used records, measurements, archived specimens, a prepared data product or an explicitly selected document corpus that already existed. For a supposed prior source identify the excerpt that establishes its origin and the action actually done with it. Ignore instruments or supplies, recruitment frames, background comparisons, and publications that describe a protocol for this study's new observations. A review citing papers is not enough. A search, selection and coded analysis is enough.
Keep computed for a separate source or product such as simulated observations, structured reconstructed output, a spatial field or an imputed matrix. Do not keep ancillary features, reported performance, statistical associations or plots of observations. 
Keep ai only when an identifiable AI technique was fitted, used, or evaluated. Conventional inference, generic software and future ideas do not qualify.

An item can be dropped even when another item in the same category is kept. Return JSON only, with claim indices as integers."""


def schema(base):
    return base.obj({
        field: base.array({"enum": list(range(8))}, 8)
        for field in base.CLASSES
    })


def audit_messages(meta, excerpts, parsed):
    by_id = {e["id"]: e for e in excerpts}
    fields = (
        (field, index, claim)
        for field, status in parsed["status"].items() if status == "yes"
        for index, claim in enumerate(parsed[field])
    )
    evidence_ids = set()
    rows = []
    for field, index, claim in fields:
        linked = [i for i in claim["e"] if type(i) is int and i in by_id]
        if not linked:
            continue
        evidence_ids.update(linked)
        rows.append(f"{field} {index} | {claim['n']} | {claim['u']} | "
                    f"{claim.get('s') or claim.get('d') or ''} | excerpts {linked}")
    if not rows:
        return None
    # Abstracts disambiguate an otherwise plausible source in narrative methods or discussion.
    evidence_ids.update(e["id"] for e in excerpts if e["type"] == "abstract")
    context = "\n".join(
        f"{e['id']} [{e['section']}] {e['text']}" for e in excerpts if e["id"] in evidence_ids
    )
    claims = "\n".join(rows)
    return [
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": f"<paper>\n{meta['title']}\n{context}\n</paper>\n"
                                    f"<claims>\n{claims}\n</claims>"},
    ]


def apply_selection(parsed, verified):
    for field, status in parsed["status"].items():
        if status != "yes":
            continue
        kept = set(verified[field])
        parsed[field] = [claim for index, claim in enumerate(parsed[field]) if index in kept]
        if not parsed[field]:
            parsed["status"][field] = "no"
    return parsed


def batch(group, tokenizer, model, initial, audit, context_limit):
    outputs = model.generate(
        [{"prompt_token_ids": tokens} for _, _, tokens, _ in group], initial, use_tqdm=False
    )
    pending = []
    for position, ((meta, excerpts, _, _), output) in enumerate(zip(group, outputs, strict=True)):
        answer = output.outputs[0]
        try:
            parsed = json.loads(answer.text)
        except ValueError:
            continue
        messages = audit_messages(meta, excerpts, parsed)
        if messages is None:
            continue
        tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               enable_thinking=False)
        if len(tokens) + audit.max_tokens <= context_limit:
            pending.append((position, parsed, tokens))
    if not pending:
        return outputs
    verifications = model.generate(
        [{"prompt_token_ids": tokens} for _, _, tokens in pending], audit, use_tqdm=False
    )
    for (position, parsed, _), output in zip(pending, verifications, strict=True):
        checked = output.outputs[0]
        first = outputs[position].outputs[0]
        try:
            verified = json.loads(checked.text)
        except ValueError:
            continue
        text = json.dumps(apply_selection(parsed, verified), ensure_ascii=False)
        outputs[position] = SimpleNamespace(outputs=[SimpleNamespace(
            text=text, finish_reason=first.finish_reason,
            token_ids=[*first.token_ids, *checked.token_ids],
        )])
    return outputs
