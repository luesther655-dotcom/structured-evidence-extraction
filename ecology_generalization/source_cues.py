"""Recognize passages that may link pre-existing data to the current study."""
import re


SOURCE = re.compile(
    r"\b(?:data|observations?|records?|measurements?|samples?|specimens?|sera|serum|tissues?|blogs?) "
    r"(?:for (?:this|the) (?:study|analysis) )?"
    r"(?:are|come|came|were drawn|were taken|were obtained|were retrieved|were identified) from\b|"
    r"\b(?:use[ds]|analy[sz]ed|pooled|examined|selected) (?:the )?"
    r"(?:baseline|historical|existing|prior|earlier|archived|secondary|published) "
    r"(?:data|records|observations|measurements|estimates|images|specimens|blogs|web ?pages)\b|"
    r"\b(?:data|characteristics|outcomes|scores|results|variables|samples?|specimens?|sera|serum|tissues?|"
    r"structures?|sequences?|coordinates|genomes?)\b[^.!?;]{0,48}"
    r"\b(?:taken|abstracted|extracted|obtained|retrieved|downloaded)\b[^.!?;]{0,36}\bfrom\b[^.!?;]{0,75}"
    r"\b(?:records?|charts?|registry|database|repository|biobank|bank|archive|"
    r"supplement(?:ary|al)? table|dataset|nursing homes?)\b|"
    r"\b(?:medical|clinical|nursing[- ]home|patient|hospital) (?:records?|charts?)"
    r" (?:also )?were (?:reviewed|abstracted|examined)\b|"
    r"\bcharts? of [\w -]{1,35}patients?\b[^.!?;]{0,65}\bwere (?:retrospectively )?(?:reviewed|abstracted)\b|"
    r"\brecorded [\w -]{0,25}in a(?:n earlier| previous)? study\b|"
    r"\b(?:review of (?:medical|clinical) records|chart abstraction|nurse abstractors)\b|"
    r"\b(?:web ?pages?|websites?|blogs?) (?:were )?(?:visited and printed|crawled|scraped|archived)\b|"
    r"\bre-examin\w* our results\b[^.!?;]{0,65}\berror in the calculations\b|"
    r"\bpresented to our institution with a [\w -]{0,28}history\b|"
    r"\b(?:retrospective|secondary) (?:data )?analys[ie]s\b[^.!?;]{0,34}"
    r"\b(?:conducted|performed|used|based|of)\b|"
    r"\b(?:we|the authors|this study)[^.!?;]{0,50}\b(?:searched|conducted a search of|reviewed)\b"
    r"[^.!?;]{0,45}\b(?:published literature|bibliographic databases?|selected records)\b|"
    r"\b(?:mapped|aligned|searched) (?:the |sequencing |raw )?(?:reads|files|spectra) (?:to|against)\b[^.!?;]{0,65}"
    r"\b(?:reference genome|assembly|genome database|UniProt|database)\b|"
    r"\b(?:reads?|sequences?|contigs?|transcripts?) (?:were )?(?:mapped|aligned) to\b[^.!?;]{0,65}"
    r"\b(?:reference genome|genome|assembly|transcriptome|Ensembl|GRCh\d+)\b", re.I | re.ASCII,
)

RULES = """
The marker [possible source] identifies wording worth checking for pre-existing data. Determine whether the authors actually used that source. Existing observations from the same research team still qualify when the reported work reanalyzes them. Enter both new and prior if the work combines new measurements with an earlier source. For example, reanalyzing baseline responses from an earlier intervention is prior; adding a new assessment to that reanalysis is also new. When an existing dataset or reference assembly directly informs an analysis, report the specific source and purpose. Merely citing a source or following a published protocol is insufficient.
"""


def is_source_cue(replay, excerpt):
    return not replay.BACK.search(excerpt["section"]) and bool(SOURCE.search(excerpt["text"]))


def messages(replay, base_messages, meta, selected):
    pair = base_messages(meta, selected)
    context = "\n".join(
        ("[possible source] " if is_source_cue(replay, e) else "") + replay.render_lean(e)
        for e in selected
    )
    return [
        {**pair[0], "content": pair[0]["content"] + RULES},
        {**pair[1], "content": f"<paper>\nTitle: {meta['title']}\n{context}\n</paper>"},
    ]
