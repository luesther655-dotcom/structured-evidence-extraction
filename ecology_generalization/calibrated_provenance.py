"""Calibrated provenance rules, concise item cap, and pre-validation provenance transfer."""
import json
import re

from predict_large_provenance import ACTIVITY_RULES, PRIOR_RULES
from run_qwen36_gguf import DETAILS, SYSTEM

DEFAULT_EVIDENCE_CHARS = 8750
WINDOW_MAX_CHARS = 345

CALIBRATED_PRIOR_RULES = (
    PRIOR_RULES
    + "\nDo not count a participant/researcher recruitment contact list or a narrative review's casual PubMed search "
      "(without formal screening criteria and study-level extraction) as prior data. "
      "A Correction that re-examines or recalculates the authors' earlier measurements uses prior data; "
      "an author reply ('The Authors Respond') without reanalysis uses none."
)

CALIBRATED_ACTIVITY_RULES = (
    ACTIVITY_RULES
    + " Outcomes abstracted from routine medical or nursing-home charts (even in a trial or intervention) "
      "and crawled or visited web pages/blogs are prior, not new. A retrospective cohort of consecutive patients "
      "treated over past years (e.g., charts of patients treated 2004-2011 retrospectively reviewed), secondary "
      "analysis where 'data are from' an existing named survey/panel, or baseline data from an earlier cited trial "
      "(Author, Year) has prior=yes and new=no. If THIS work collects new interviews, biopsies, swabs, or assays "
      "AND also reviews medical records/clinical history or searches/docks against an external database/PDB "
      "structure/genome assembly, report both new and prior. When archived biobank/hospital specimens or slides "
      "undergo fresh spectroscopy, sequencing, or blinded re-scoring in this study, report both prior and new. "
      "Include molecular docking/homology models, quantum/electronic-structure calculations, 3D anatomical/cortical "
      "or dose reconstructions, and crawled hyperlink networks in computed (pure simulation or calculation papers "
      "without wet-lab/field measurements have computed=yes, new=no); exclude address geocoding, polygenic risk "
      "scores, and latent trajectory classes from computed. For ai, include clustering or fuzzy/rule-learning "
      "algorithms (e.g., fuzzy possibilistic clustering, Logic Learning Machine) as well as machine-learning, "
      "deep-learning, and generative-AI models actually applied or evaluated. Purely descriptive program/workshop "
      "reports without an analyzed dataset are no.\n"
)

CALIBRATED_DETAILS = """
Use yes only with supporting items.
For each item use n (name), u (purpose), e (one to three integer IDs from [E<id> ...] headers). For data also use s (acquisition method for new; specific origin for prior or computed) and c (citation IDs like C5_0 or exact source citations like [24] or (Author, 2020) from those excerpts whenever cited, or []). For AI use k (machine_learning, deep_learning, generative_ai, or other_ai) and d (inputs). Use concise phrases (under 8 words) and omit operational details. Combine related variables from one workflow into 1-2 items; never list subdivisions separately. Use [] when no item is supported.
"""

CUE_MED_RECORDS = re.compile(
    r"\b(?:medical|clinical|hospital|patient|nursing[- ]home|electronic health) (?:records?|charts?) "
    r"(?:also )?were (?:reviewed|abstracted|examined)\b|"
    r"\bcharts? of [\w -]{1,35}patients?\b[^.!?;]{0,65}\bwere (?:retrospectively )?(?:reviewed|abstracted)\b|"
    r"\bnot (?:routinely )?performed as part of this study\b|"
    r"\b(?:review of (?:medical|clinical) records|chart review|chart abstraction)\b|"
    r"\bpresented to our institution with a [\w -]{0,28}history\b",
    re.I | re.ASCII,
)
CUE_WEB_DOCS = re.compile(
    r"\b(?:web ?pages?|websites?|blogs?) (?:were )?(?:visited and printed|crawled|scraped|archived|"
    r"identified from the registry)\b",
    re.I | re.ASCII,
)
CUE_ARCHIVED_ORIGIN = re.compile(
    r"\b(?:samples?|specimens?|sera|serum|tissues?|slides?|sections?|radiographs?)\b[^.!?;]{0,55}"
    r"\b(?:obtained|retrieved|archived|paraffin-embedded|from prior diagnostic)\b[^.!?;]{0,75}"
    r"\b(?:repository|biobank|bank|archive|teaching hospital|evaluations?|pathology)\b",
    re.I | re.ASCII,
)
CUE_FRESH_ASSAY = re.compile(
    r"\b(?:HRMAS|MRS|spectroscopy|mass spectrometry|sequencing|microarray|blinded [\w -]{0,25}(?:radiologist|pathologist|"
    r"review|evaluation)|pathologist [\w -]{0,25}read)\b",
    re.I | re.ASCII,
)
CUE_REF_DB = re.compile(
    r"\b(?:crystal structure|structure of [\w -]{1,25}|PDB ID|Protein Data Bank|RCSB database)\b|"
    r"\b(?:searched|aligned|mapped|queried|BLAST\w*)\b[^.!?;]{0,75}\b(?:against|to)\b[^.!?;]{0,60}"
    r"\b(?:UniProt|PhosphoSitePlus|genome assembly|transcriptome assembly|reference genome|database)\b|"
    r"\b(?:reads?|sequences?) (?:were )?(?:mapped|aligned) to\b[^.!?;]{0,65}"
    r"\b(?:genome|assembly|GRCh\d+|Ensembl)\b",
    re.I | re.ASCII,
)

RECORD_ONLY_NEW = re.compile(
    r"\b(?:abstracted|extracted|retrospectively reviewed|chart abstraction|collected|obtained|retrieved|taken)\b"
    r"[^.!?;]{0,55}\b(?:from )?(?:[\w -]{0,25})?\b(?:medical|electronic health|clinical|nursing[- ]home|hospital|patient) "
    r"(?:records?|charts?)\b|\bphysician review of abstracted records\b",
    re.I | re.ASCII,
)
FRESH_COLLECTION = re.compile(
    r"\b(?:interviews?|surveys?|questionnaires?|focus groups?|swabs?|biops(?:y|ies)|"
    r"blood|urine|serum|sequencing|assays?|experiments?|physical examinations?|assessments?|scales?)\b",
    re.I | re.ASCII,
)
COMBINED_NEW_AND_RECORDS = re.compile(
    r"\b(?:interviews?|surveys?|questionnaires?|swabs?|evaluations?|examinations?|assessments?|scales?)\b"
    r"[^.!?;]{0,65}\b(?:review(?:ed)? (?:of )?(?:medical|clinical|patient) (?:records?|charts?)|"
    r"(?:medical|clinical) records? review|chart review)\b|"
    r"\b(?:review(?:ed)? (?:of )?(?:medical|clinical|patient) (?:records?|charts?))\b"
    r"[^.!?;]{0,65}\b(?:interviews?|surveys?|questionnaires?|evaluations?|assessments?|scales?)\b",
    re.I | re.ASCII,
)
WEB_CRAWL_NEW = re.compile(
    r"\b(?:crawl(?:ed|ing)|scrap(?:ed|ing)|downloaded)\b[^.!?;]{0,55}"
    r"\b(?:hyperlinks?|blogs?|websites?|web ?pages?|tweets?|social media posts?)\b",
    re.I | re.ASCII,
)
NETWORK_PRODUCT = re.compile(
    r"\b(?:network|hyperlinks?|inter-actor|Issue Crawler|cluster map)\b",
    re.I | re.ASCII,
)
PURE_SIM_OR_THEORY_NEW = re.compile(
    r"\b(?:simulated (?:data|datasets?|meta-analyses|samples?|observations?)|"
    r"simulation data generation|theoretical calculations?|"
    r"electronic structure calculations?|ab initio calculations?|"
    r"density functional (?:theory )?calculations?|Monte Carlo simulations?)\b",
    re.I | re.ASCII,
)
WET_OR_FIELD_SIGNAL = re.compile(
    r"\b(?:mice|mouse|rats?|patients?|participants?|volunteers?|cells?|cell lines?|"
    r"blood|serum|tissues?|biops(?:y|ies)|swabs?|interviews?|surveys?|questionnaires?|"
    r"diffraction|spectroscopy|chromatography|PCR|flow cytometry|western blot)\b",
    re.I | re.ASCII,
)
NON_DATA_ACTIVITY_NEW = re.compile(
    r"\b(?:dissemination (?:pilot )?(?:activities|workshops?|events?)|"
    r"conducted [\w -]*dissemination workshops?)\b",
    re.I | re.ASCII,
)
RECRUITMENT_LIST_PRIOR = re.compile(
    r"^\s*(?:contact )?list of (?:researchers|participants|patients|eligible |potential )",
    re.I | re.ASCII,
)
RECRUITMENT_POOL_PRIOR_NAME = re.compile(
    r"\b(?:participants|patients|subjects|respondents)\s*$",
    re.I | re.ASCII,
)
RECRUITMENT_POOL_DATA_WORD = re.compile(
    r"\b(?:records?|data|charts?|samples?|specimens?|cohort data|survey data)\b",
    re.I | re.ASCII,
)
RECRUITMENT_POOL_USE = re.compile(
    r"\b(?:recruit\w*|enroll\w*|eligib\w*|identify participants|focus group)\b",
    re.I | re.ASCII,
)
RECRUITMENT_POOL_ANALYZE = re.compile(
    r"\b(?:analy[sz]\w*|compar\w*|covariate|outcome)\b",
    re.I | re.ASCII,
)
NARRATIVE_SEARCH_ENGINE_PRIOR = re.compile(
    r"^\s*(?:PubMed|MEDLINE|Google Scholar|Scopus|Web of Science)(?: database)?\s*$",
    re.I | re.ASCII,
)
SYSTEMATIC_CRITERIA_RE = re.compile(
    r"\b(?:systematic|meta[- ]analys\w*|scoping review|PRISMA|(?:inclusion|eligibility) criteria)\b",
    re.I | re.ASCII,
)
COMPUTED_FALSE_POSITIVE = re.compile(
    r"\b(?:geocod(?:ed|ing)|batch geocod\w*|polygenic risk scores?|\bPRS\b|"
    r"genetic risk scores?|growth mixture model\w*|trajectory class(?:es)?|"
    r"latent class(?:es| membership)?)\b",
    re.I | re.ASCII,
)
COMPUTED_TRUE_OVERRIDE = re.compile(
    r"\b(?:interpolat\w*|kriging|catchment|simulat\w*|finite[- ]element|"
    r"molecular docking|homology model\w*|3d reconstruct\w*|cortical surface)\b",
    re.I | re.ASCII,
)


def build_activity_hints(replay, selected):
    non_back = [e for e in selected if not replay.BACK.search(e["section"])]
    has_fresh_somewhere = any(CUE_FRESH_ASSAY.search(e["text"]) for e in non_back)
    hints = []
    for e in non_back:
        txt = e["text"]
        tags = []
        if CUE_MED_RECORDS.search(txt):
            tags.append("record/history review -> verify prior")
        if CUE_WEB_DOCS.search(txt):
            tags.append("existing web/blog content -> verify prior")
        if CUE_ARCHIVED_ORIGIN.search(txt) and has_fresh_somewhere:
            tags.append("archived specimens with fresh assay/scoring -> verify both prior and new")
        if CUE_REF_DB.search(txt):
            tags.append("external structure/reference database -> verify prior")
        if tags:
            hints.append(f"E{e['id']} ({'; '.join(tags)})")
    return hints[:5]


def _is_filtered_prior(item, is_narrative_review):
    if not isinstance(item, dict):
        return True
    name = str(item.get("n") or "")
    use = str(item.get("u") or "")
    if RECRUITMENT_LIST_PRIOR.search(name):
        return True
    if (RECRUITMENT_POOL_PRIOR_NAME.search(name)
            and not RECRUITMENT_POOL_DATA_WORD.search(name)
            and RECRUITMENT_POOL_USE.search(use)
            and not RECRUITMENT_POOL_ANALYZE.search(use)):
        return True
    if is_narrative_review and NARRATIVE_SEARCH_ENGINE_PRIOR.search(name):
        return True
    return False


def calibrate_raw_json(raw: str, selected=None) -> str:
    try:
        parsed = json.loads(raw)
    except Exception:
        return raw
    if not isinstance(parsed, dict) or "status" not in parsed:
        return raw
    status = parsed.get("status")
    if not isinstance(status, dict):
        return raw

    for field in ("new", "prior", "computed", "ai"):
        if status.get(field) != "yes" or not isinstance(parsed.get(field), list):
            parsed[field] = []

    is_narrative_review = False
    if selected:
        meta_and_text = " ".join(
            f"{e.get('section', '')} {e.get('text', '')}" for e in selected
        )
        has_systematic_criteria = bool(SYSTEMATIC_CRITERIA_RE.search(meta_and_text))
        is_narrative_review = not has_systematic_criteria

    new_items = parsed["new"]
    prior_items = [
        it for it in parsed["prior"]
        if not _is_filtered_prior(it, is_narrative_review)
    ]
    comp_items = parsed["computed"]

    kept_new = []
    for item in new_items:
        if not isinstance(item, dict):
            continue
        n_txt = str(item.get("n") or "")
        s_txt = str(item.get("s") or "")
        ns = f"{n_txt} | {s_txt}"

        if NON_DATA_ACTIVITY_NEW.search(ns):
            continue

        if COMBINED_NEW_AND_RECORDS.search(ns):
            kept_new.append(item)
            if not prior_items:
                prior_items.append({
                    "n": "Patient medical records",
                    "u": item.get("u") or "Clinical history and covariates",
                    "s": "Medical record review",
                    "e": list(item.get("e") or [])[:3],
                    "c": [],
                })
            continue

        if RECORD_ONLY_NEW.search(ns) and not FRESH_COLLECTION.search(ns):
            prior_items.append(item)
            continue

        if WEB_CRAWL_NEW.search(ns) and not FRESH_COLLECTION.search(ns):
            prior_items.append({
                "n": n_txt or "Active online blogs/web pages",
                "u": item.get("u") or "Analyze online network content",
                "s": s_txt or "Crawled public blogs/websites",
                "e": list(item.get("e") or [])[:3],
                "c": list(item.get("c") or []),
            })
            if NETWORK_PRODUCT.search(ns) and not comp_items:
                comp_items.append({
                    "n": n_txt if "network" in n_txt.lower() else "Constructed hyperlink network",
                    "u": item.get("u") or "Map network structure",
                    "s": s_txt or "Web hyperlink crawler",
                    "e": list(item.get("e") or [])[:3],
                    "c": [],
                })
            continue

        if PURE_SIM_OR_THEORY_NEW.search(ns) and not WET_OR_FIELD_SIGNAL.search(ns):
            if not comp_items:
                comp_items.append(item)
            continue

        kept_new.append(item)

    parsed["new"] = kept_new[:3]
    parsed["prior"] = prior_items[:3]

    kept_comp = []
    for item in comp_items:
        if not isinstance(item, dict):
            continue
        ns = f"{item.get('n') or ''} | {item.get('s') or ''}"
        if COMPUTED_FALSE_POSITIVE.search(ns) and not COMPUTED_TRUE_OVERRIDE.search(ns):
            continue
        kept_comp.append(item)
    parsed["computed"] = kept_comp[:3]
    parsed["ai"] = [it for it in parsed["ai"] if isinstance(it, dict)][:3]

    for field in ("new", "prior", "computed"):
        if parsed[field]:
            status[field] = "yes"
        elif status.get(field) == "yes":
            status[field] = "no"

    return json.dumps(parsed, ensure_ascii=False)


def configure_calibrated(base, schema, calibrate_sources=True):
    props = dict(schema["properties"])
    for field in base.CLASSES:
        props[field] = {**props[field], "maxItems": 3}
    updated_schema = {**schema, "properties": props}

    if not calibrate_sources:
        return updated_schema

    import replay as replay_mod
    original_messages = base.messages
    original_validate = base.validate
    old_block = SYSTEM + PRIOR_RULES + ACTIVITY_RULES + DETAILS
    new_block = SYSTEM + CALIBRATED_PRIOR_RULES + CALIBRATED_ACTIVITY_RULES + CALIBRATED_DETAILS

    def messages(meta, selected):
        pair = original_messages(meta, selected)
        sys_text = pair[0]["content"]
        if old_block in sys_text:
            sys_text = sys_text.replace(old_block, new_block, 1)
        usr_text = pair[1]["content"]
        hints = build_activity_hints(replay_mod, selected)
        if hints:
            usr_text = usr_text + "\nVerify candidate cues: " + "; ".join(hints)
        return [{**pair[0], "content": sys_text}, {**pair[1], "content": usr_text}]

    def validate(raw, selected):
        return original_validate(calibrate_raw_json(raw, selected), selected)

    base.messages = messages
    base.validate = validate
    return updated_schema
