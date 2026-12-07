"""Keep the most informative contiguous sentences inside selected excerpts."""
import math
import re

from provenance_decision import AI_ACTION, COMPUTE_ACTION, SOURCE_ACTION
from source_cues import SOURCE, is_source_cue


MAX_CHARS = 440
SOURCE_WINDOW_CHARS = 550
SENTENCE_BOUNDARY = re.compile(
    r"(?<!\b[A-Z]\.)(?<!\bet al\.)(?<!\bFig\.)(?<!\bDr\.)(?<=[.?!])(?=\s+[A-Z])"
)
STUDY_ORIGIN = re.compile(
    r"\b(?:parent|prior|previous|earlier|original) (?:stud(?:y|ies)|trials?|cohorts?|"
    r"interventions?|research projects?)\b|\b(?:originally|previously|earlier) "
    r"(?:reported|enrolled|recruited|published|collected|described)\b|"
    r"\b(?:secondary analys[ie]s|retrospective review|archived (?:samples|records)|"
    r"subsample|subgroup analysis|follow.up (?:of|from))\b", re.I | re.ASCII,
)
REVIEW_CORPUS = re.compile(
    r"\b(?:systematic review|meta.analysis|search (?:strateg(?:y|ies)|terms|criteria)|"
    r"screen(?:ed|ing) (?:[\w-]+ ){0,3}(?:articles|records|publications|titles|abstracts)|"
    r"(?:literature|scoping) search|bibliographic databases?)\b", re.I | re.ASCII,
)


def trim(replay, excerpt, preserve_sources=False, max_chars=MAX_CHARS, cap_source_windows=False):
    text = excerpt["text"]
    if excerpt["type"] == "abstract" or len(text) <= max_chars:
        return excerpt
    has_source_signal = preserve_sources and bool(
        is_source_cue(replay, excerpt) or SOURCE_ACTION.search(text)
        or STUDY_ORIGIN.search(text) or REVIEW_CORPUS.search(text)
    )
    if has_source_signal and not cap_source_windows:
        return excerpt
    effective_max = SOURCE_WINDOW_CHARS if (has_source_signal and cap_source_windows) else max_chars
    if len(text) <= effective_max:
        return excerpt

    boundaries = [0, *(m.start() for m in SENTENCE_BOUNDARY.finditer(text)), len(text)]
    if len(boundaries) == 2:
        return excerpt

    head = excerpt["section"]
    not_back = not replay.BACK.search(head)
    prior_base = 1.15 * bool(replay.HEAD_METHOD.search(head)) + .55 * bool(replay.RESULT.search(head))
    prior_base -= 1.25 * (not not_back) + .3 * (excerpt["type"] == "body_figure_div")
    src_head_bonus = 1.8 * bool(replay.SOURCE_WORDS.search(head))
    has_cites = bool(excerpt["citations"])

    n_sent = len(boundaries) - 1
    sent_a = []
    sent_b = []
    sent_cues = []
    sent_origin = []
    for idx in range(n_sent):
        seg = text[boundaries[idx]:boundaries[idx + 1]]
        sent_a.append([frozenset(m.group().lower() for m in p.finditer(seg)) for p in replay.ACTION])
        sent_b.append([frozenset(m.group().lower() for m in p.finditer(seg)) for p in replay.base.PATTERNS])
        c_src = bool(not_back and SOURCE.search(seg))
        c_sact = bool(SOURCE_ACTION.search(seg))
        mask = (
            (1 if c_src else 0)
            | (2 if c_sact else 0)
            | (4 if COMPUTE_ACTION.search(seg) else 0)
            | (8 if AI_ACTION.search(seg) else 0)
        )
        sent_cues.append(mask)
        sent_origin.append(
            c_src or c_sact or bool(STUDY_ORIGIN.search(seg) or REVIEW_CORPUS.search(seg))
        )

    require_origin = has_source_signal and any(sent_origin)
    best_key = None
    best_span = None
    for i in range(n_sent):
        left = boundaries[i]
        a_sets = [set(), set(), set(), set()]
        b_sets = [set(), set(), set(), set()]
        cue_mask = 0
        origin_hit = False
        for j in range(i, n_sent):
            right = boundaries[j + 1]
            if right - left > effective_max:
                break
            sa = sent_a[j]
            sb = sent_b[j]
            for k in range(4):
                if sa[k]:
                    a_sets[k].update(sa[k])
                if sb[k]:
                    b_sets[k].update(sb[k])
            cue_mask |= sent_cues[j]
            origin_hit = origin_hit or sent_origin[j]
            if require_origin and not origin_hit:
                continue

            a0, a1, a2, a3 = len(a_sets[0]), len(a_sets[1]), len(a_sets[2]), len(a_sets[3])
            b0, b1, b2, b3 = len(b_sets[0]), len(b_sets[1]), len(b_sets[2]), len(b_sets[3])
            s0 = prior_base + 1.35 * math.log1p(b0) + 1.65 * min(2, a0)
            s1 = prior_base + 1.35 * math.log1p(b1) + 1.65 * min(2, a1) + src_head_bonus + .5 * bool(has_cites and a1)
            s2 = prior_base + 1.35 * math.log1p(b2) + 1.65 * min(2, a2)
            s3 = prior_base + 1.5 * math.log1p(b3) + 1.15 * bool(a3 and b3)
            cues_cnt = (cue_mask & 1) + ((cue_mask >> 1) & 1) + ((cue_mask >> 2) & 1) + ((cue_mask >> 3) & 1)
            win_score = max(s0, s1, s2, s3) + .15 * (s0 + s1 + s2 + s3) + .85 * cues_cnt
            cand_key = (round(win_score, 9), right - left, -left)
            if best_key is None or cand_key > best_key:
                best_key = cand_key
                best_span = (left, right)

    if best_span is None:
        return excerpt
    left, right = best_span
    snippet = text[left:right]
    new_start = excerpt["start"] + left
    new_end = excerpt["start"] + right
    citations = {
        key: citation for key, citation in excerpt["citations"].items()
        if ("start" in citation and new_start <= citation["start"] < citation["end"] <= new_end)
        or ("start" not in citation and (marker := citation["marker"]) and marker in snippet)
    }
    return {**excerpt, "text": snippet, "citations": citations,
            "start": new_start, "end": new_end}
