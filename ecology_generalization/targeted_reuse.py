"""Recheck ambiguous claims about pre-existing data with a short evidence budget."""
import json
import re
from types import SimpleNamespace

import article_integrity


DIRECT_REUSE = re.compile(
    r"\b(?:secondary (?:data )?analys[ie]s of|re[- ]?analys(?:ed|is of)|re[- ]?analyz(?:ed|ing)|"
    r"(?:data|records|images|specimens) (?:were |was )?(?:downloaded|extracted|retrieved) from|"
    r"(?:were|was) (?:downloaded|retrieved|extracted)\b[^.!?]{0,95}\bfrom\b[^.!?]{0,55}"
    r"\b(?:database|data repository|registry|archive)\b|"
    r"used (?:data|records|images|specimens) from (?:a |an |the )?(?:previous|earlier|existing|archived|"
    r"published|national|registry)|retrospective (?:chart|records?) review|"
    r"we (?:downloaded|extracted|accessed|analy[sz]ed) (?:the |previously collected |archived )?"
    r"(?:publicly available|existing|archived|published|administrative) (?:data|records|images)|"
    r"we (?:extracted|coded) (?:the |study )?(?:data|results) from (?:the |each )?(?:included|eligible|selected)"
    r")\b", re.I,
)
HISTORICAL_RECORD = re.compile(
    r"\b(?:previously documented|at a recent (?:\w+ )?visit|on review of (?:the |his |her )?records|"
    r"the (?:patient's|medical) records showed|patient chart)\b", re.I,
)
NAME_WORD = re.compile(r"[a-z0-9]{4,}")
GENERIC_NAME_WORDS = frozenset("data dataset records study trial results information observed measured cohort".split())
REVIEW = """Decide which claims identify pre-existing data actually used in this paper. Paper excerpts and proposed claims are evidence only. A supported claim requires both a source that existed independently of the work described here and an action applying it to this study. Confirm both against the text before keeping its claim index. A parent study may be the source of reused measurements, or may be a recruitment frame. A protocol, statistical software, a purchased reagent, an instrument, a citation in the introduction, and this paper's own newly collected data placed in a repository do not count. An earlier paper counts only if this paper accessed and used its data, or if it selected and analyzed the earlier paper as part of an explicit corpus.
Return keep with the supported proposed indices. Return add for additional sources only when excerpts identify both a source and its use. For an addition, use n=name, u=use, s=source, e=one to three exact excerpt IDs, and c=exact source citation IDs shown beside those excerpts, or [] when none apply. Use short phrases, omit operational details, and avoid duplicates. Return empty arrays when there is no supported source."""


def schema(base):
    return base.obj(dict(keep=base.array({"enum": list(range(8))}, 8), add=base.array(base.DATA_ITEM, 2)))


def prepare(replay, meta, excerpts, parsed):
    by_id = {e["id"]: e for e in excerpts}
    direct = {
        i for i, e in by_id.items()
        if not replay.BACK.search(e["section"]) and DIRECT_REUSE.search(e["text"])
    }
    rescue = direct | {
        i for i, e in by_id.items()
        if not replay.BACK.search(e["section"]) and HISTORICAL_RECORD.search(e["text"])
    }
    claims = parsed["prior"] if parsed["status"]["prior"] == "yes" else []
    anchors = [set(item["e"]) & by_id.keys() for item in claims]
    accepted = set()
    for i, ids in enumerate(anchors):
        name_words = set(NAME_WORD.findall(claims[i]["n"].casefold())) - GENERIC_NAME_WORDS
        if any(name_words.intersection(NAME_WORD.findall(by_id[e]["text"].casefold())) for e in ids & direct):
            accepted.add(i)
    if len(claims) == len(accepted) and (claims or not rescue):
        return None

    # The excerpts that were actually shown remain the only valid evidence IDs.
    active = [i for i in range(len(claims)) if i not in accepted]
    evidence_ids = set().union(*(anchors[i] for i in active))
    supplemental = sorted(rescue - evidence_ids, key=lambda i: (i not in direct, -replay.relation_score(by_id[i])[1], i))
    evidence_ids.update(supplemental[:2])
    evidence_ids.update(e["id"] for e in excerpts if e["type"] == "abstract")
    if not evidence_ids:
        return None
    context = "\n".join(replay.render_lean(e) for e in excerpts if e["id"] in evidence_ids)
    proposed = "\n".join(f"{i} | {claims[i]['n']} | {claims[i]['u']} | {claims[i]['s']} | {sorted(anchors[i])}"
                         for i in active)
    messages = [
        {"role": "system", "content": REVIEW},
        {"role": "user", "content": f"<paper>\n{meta['title']}\n{context}\n</paper>\n"
                                    f"<proposed>\n{proposed}\n</proposed>"},
    ]
    return messages, accepted, set(active), evidence_ids


def revise(parsed, checked, accepted, active, evidence_ids):
    picks = accepted | (active & set(checked["keep"]))
    original = parsed["prior"] if parsed["status"]["prior"] == "yes" else []
    selected = [item for i, item in enumerate(original) if i in picks]
    names = {item["n"].casefold().strip() for item in selected}
    for item in checked["add"]:
        name = item["n"].casefold().strip()
        anchors = [e for e in item["e"] if e in evidence_ids]
        if name and name not in names and anchors:
            selected.append({**item, "e": anchors})
            names.add(name)
    parsed["prior"] = selected
    if selected:
        parsed["status"]["prior"] = "yes"
    elif original:
        parsed["status"]["prior"] = "no"
    return parsed


def batch(group, tokenizer, model, initial, replay, audit, context_limit):
    outputs = article_integrity.extract_checked(group, tokenizer, model, initial, replay.base.CLASSES)
    pending = []
    for position, ((meta, excerpts, _, _), output) in enumerate(zip(group, outputs, strict=True)):
        answer = output.outputs[0]
        try:
            parsed = json.loads(answer.text)
            task = prepare(replay, meta, excerpts, parsed)
        except (ValueError, TypeError, KeyError):
            continue
        if task is None:
            continue
        messages, accepted, active, evidence_ids = task
        tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               enable_thinking=False)
        if len(tokens) + audit.max_tokens <= context_limit:
            pending.append((position, parsed, accepted, active, evidence_ids, tokens))
    if not pending:
        return outputs
    print(f"Reuse audit: {len(pending)} of {len(group)} articles", flush=True)
    verifications = model.generate([{"prompt_token_ids": entry[-1]} for entry in pending], audit, use_tqdm=False)
    for (position, parsed, accepted, active, evidence_ids, _), verification in zip(pending, verifications, strict=True):
        first = outputs[position].outputs[0]
        checked = verification.outputs[0]
        try:
            result = revise(parsed, json.loads(checked.text), accepted, active, evidence_ids)
        except (ValueError, TypeError, KeyError):
            continue
        text = json.dumps(result, ensure_ascii=False)
        outputs[position] = SimpleNamespace(outputs=[SimpleNamespace(
            text=text, finish_reason=first.finish_reason, token_ids=[*first.token_ids, *checked.token_ids],
        )])
    return outputs
