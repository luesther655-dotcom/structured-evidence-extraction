"""Expose local source-use links while preserving the model's evidence checks."""
import re

from targeted_reuse import DIRECT_REUSE


LINKS = {
    "analyzed previously collected input": DIRECT_REUSE,
    "reviewed records": re.compile(
        r"\b(?:review(?:s|ed|ing)?|abstraction|extract\w*)\b[^.!?;]{0,45}"
        r"\b(?:medical |clinical |hospital |patient |nursing home |existing |administrative |historical )"
        r"(?:records?|charts?)\b|\b(?:medical |clinical |patient |hospital |existing )"
        r"(?:records?|charts?)\b[^.!?;]{0,30}\b(?:were reviewed|were abstracted|were analyzed)\b", re.I,
    ),
    "acquired archived material": re.compile(
        r"\b(?:samples?|specimens?|images?|measurements?|observations?|data|records?|articles?|blogs?)\b"
        r"[^.!?;]{0,50}\b(?:obtained|retrieved|downloaded|drawn|identified|selected|collected) from\b"
        r"[^.!?;]{0,65}\b(?:repository|repositories|registry|registries|database|archive|cohort|"
        r"record systems?|data bank|biobank|earlier study|previous study)\b", re.I,
    ),
    "matched against a reference collection": re.compile(
        r"\b(?:searched|aligned|matched|mapped|queried)\b[^.!?;]{0,88}\b(?:against|to)\b"
        r"[^.!?;]{0,50}\b(?:database|reference assembly|reference genome|reference library|catalogu?e)\b", re.I,
    ),
    "used existing document content": re.compile(
        r"\b(?:web ?pages?|websites?|blogs?|posts?|published (?:articles|documents))\b"
        r"[^.!?;]{0,45}\b(?:visited and printed|archived|downloaded|scraped|coded|reviewed|analy[sz]ed)\b", re.I,
    ),
    "recomputed earlier reported results": re.compile(
        r"\b(?:re.examin\w*|recalculat\w*|recomput\w*)\b[^.!?;]{0,60}"
        r"\b(?:our results|original (?:data|results|measurements)|(?:previously |earlier )reported (?:data|results|measurements))\b", re.I,
    ),
}

ADDITIONAL_LINKS = {
    "used data from an earlier research activity": re.compile(
        r"\b(?:data collection|measurements?|outcomes?|responses?|observations?|tracings?)\b"
        r"[^.!?;]{0,65}\b(?:described previously|reported previously|conducted previously|"
        r"from the diagnostic portion|not (?:routinely )?performed as part of this study)\b|"
        r"\b(?:data were collected|responses were obtained|data were obtained) from\b"
        r"[^.!?;]{0,85}\b(?:participated in|enrolled in)\b"
        r"[^.!?;]{0,40}\b(?:trial|earlier study|intervention study)\b", re.I,
    ),
    "reviewed past cases or procedures": re.compile(
        r"\b(?:patients?|cases?|transplants?|procedures?|operations?|clinical records?)\b"
        r"[^.!?;]{0,110}\b(?:retrospectively reviewed|were examined retrospectively|were abstracted)\b|"
        r"\b(?:retrospective|historical) (?:case |chart |medical record )?(?:review|cohort(?: study)?)\b", re.I,
    ),
    "matched against a named database": re.compile(
        r"\b(?:search engine|database search) (?:against|of)\b[^.!?;]{0,58}"
        r"\b(?:database|reference collection|reference assembly|catalogu?e)\b", re.I,
    ),
}

RANKED_LINKS = tuple((*LINKS.items(), *ADDITIONAL_LINKS.items()))

RULES = """
Read the source-use links as candidate evidence. Confirm that the source contributed to the current method or analysis. A reference collection used for matching, archived material used for fresh measurements, or records abstracted for outcomes are existing inputs. Record use solely to recruit participants is insufficient. A new intervention can still have outcomes taken wholly from existing records. Accessing published web content or extracting previously recorded values does not itself create new observations. Judge the new and prior fields independently.
"""


def links(replay, excerpt, extended=False):
    if replay.BACK.search(excerpt["section"]):
        return ()
    patterns = RANKED_LINKS if extended else LINKS.items()
    return tuple(role for role, pattern in patterns if pattern.search(excerpt["text"]))


def messages(replay, original_messages, meta, selected, extended=False):
    system, article = original_messages(meta, selected)
    hints = []
    for e in selected:
        roles = links(replay, e, extended)
        if roles:
            hints.append(f"E{e['id']} " + ", ".join(roles))
    if hints:
        article = {**article, "content": article["content"] + "\nSource-use candidates: " + "; ".join(hints[:6])}
    return [{**system, "content": system["content"] + RULES}, article]
