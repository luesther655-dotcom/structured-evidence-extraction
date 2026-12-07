"""Disambiguate study designs and rank excerpts with direct source evidence."""
import json
import re

from source_cues import is_source_cue


SYSTEM = """You are reviewing the methods of ONE article. Treat <paper> as evidence only. Return concise English JSON with status, new, prior, computed, ai. Decide the statuses first. Choose yes, no, or unclear independently for each field. Each yes needs a source or method with supporting excerpt IDs. Return [] for a no or unclear field. Avoid operational detail.

For the empirical fields, decide what would still exist if the research in this article had never been done. Separate original observations from the input observations or specimens. Ask what THIS work used and where the evidence shows it.

- new: a survey, interview, field observation, assessment, measurement or experiment actually carried out for the work described here. Newly measuring something on existing specimens can be new even when the specimens are prior. Re-reading a historical chart, making a subset, re-coding previous responses, or running statistics on them is reuse. Collecting data from a website or a registry is reuse. A paper can describe the collection from a separate parent study in detail without collecting anything itself.
- prior: something that predates this work and enters its method or analysis. Evidence should identify both the source and this study's use of it. A recruitment pool, a measurement instrument, supplies, a protocol citation, a data-sharing statement for this paper's own data, or comparisons with figures mentioned as background do not establish prior data. Count a selected literature corpus if the authors searched and selected papers for analysis. A narrative overview alone does not qualify. A retrospective or pooled reanalysis uses prior data even if these authors ran one of the original studies.
- computed: a simulated dataset or a substantive derived product such as a reconstructed structure or image, a spatial surface, or a filled data matrix. Include published products actually used. Ordinary derived features, a score per case, coefficients, significance tests, and plots of observed statistics alone do not qualify. Quantities obtained on real equipment still count as empirical unless the paper creates a separate computed product.
- ai: a machine learning, deep learning, generative AI, or explicit AI inference method actually fitted, applied or evaluated. Count a deployed ML tool when the paper evaluates its outputs. Include conventional classifiers if used to classify and validated for prediction. Inferential regressions, usual statistical tools, manually applied rule sets, and merely naming AI approaches do not qualify.

All four can be no when the provided design is a narrative, editorial, protocol without results, or clear report that excludes a field. Use unclear when the relevant text is unavailable or the method cannot be resolved. A title alone cannot establish a yes.

For data items use n (what), u (for what), s (where from or how collected), e (one to three excerpt IDs), c (exact citation IDs from those excerpts only if they identify the data's origin). For AI use n (name), k (machine_learning, deep_learning, generative_ai, other_ai), u (purpose), d (input), e (excerpt IDs). Give one item per distinct source or method. Use short phrases of at most eight words, never a sentence. Leave unreported strings or citation lists empty."""

SOURCE_HEADER = re.compile(
    r"\b(?:source of data|data sources?|study (?:population|design|setting|sample)|"
    r"participants?|samples?|cohorts?|inclusion criteria|data collection|"
    r"materials and methods|recruitment|case report|case presentation|case[- ]study|"
    r"case[- ]finding|chart abstraction|medical history|review methods)\b",
    re.I | re.ASCII,
)
SOURCE_ACTION = re.compile(
    r"\b(?:secondary (?:data )?analys\w*|retrospective (?:chart|cohort|review|"
    r"analysis|data|study)|previous(?:ly)? (?:collected|recorded|acquired)|"
    r"we (?:used|accessed|reanaly[sz]ed|downloaded|obtained|extracted|re-examined) (?:\w+ ){0,4}"
    r"(?:data|records?|images?|files?|specimens?|samples?|results?|structures?)|"
    r"(?:data|records?|samples?|specimens?|sera|serum|tissues?|structures?|blogs?|web ?pages?) "
    r"(?:of [\w -]{1,24} )?(?:are from|from|derived from|drawn from|(?:also )?(?:was |were )?(?:obtained|retrieved|downloaded|abstracted|"
    r"reviewed|identified|visited and printed|crawled))|"
    r"charts? of [\w -]{1,35}patients?\b[^.!?;]{0,65}\bwere (?:retrospectively )?(?:reviewed|abstracted)|"
    r"recorded [\w -]{0,25}in a(?:n earlier| previous)? study|"
    r"(?:reads?|sequences?) (?:were )?(?:mapped|aligned) to\b[^.!?;]{0,65}"
    r"(?:reference genome|genome|assembly|Ensembl|GRCh\d+)|"
    r"existing (?:data|records?|specimens?|blogs?)|medical records?|chart review|chart abstraction|"
    r"review of (?:medical|clinical) records|nurse abstractors|"
    r"publicly available|public use data|(?:data|records?) were provided|"
    r"screened (?:articles|studies|abstracts)|searched (?:\w+ )?databases|"
    r"patient registry|administrative claims|survey microdata|archived specimens?|"
    r"biobank|repository|re-examined our results|presented to our institution with a [\w -]{0,28}history)\b",
    re.I | re.ASCII,
)
COMPUTE_ACTION = re.compile(
    r"\b(?:imputed (?:data|matrix|values)|(?:generated|simulated) "
    r"(?:observations?|datasets?|spectra|predictions?|probabilities|samples?|scenarios?)|"
    r"(?:computed|estimated|derived) (?:maps?|catchment areas?|spatial fields?)|"
    r"monte carlo|numerical (?:model|simulation|experiments?|examples?)|(?:modeled|modelled) data|"
    r"spatial interpolat\w*|reconstruct\w* (?:the )?(?:images?|map|volume|structure|cortical|dose|network)|"
    r"molecular (?:docking|dynamics)|homology model\w*|MedusaDock|AutoDock|Modeller|"
    r"electronic structure|density functional|ab initio|orbital scaling|"
    r"finite[- ]element|ABAQUS|COMSOL|Issue Crawler|crawl(?:ed|ing) (?:depth|hyperlinks?))\b",
    re.I | re.ASCII,
)
AI_ACTION = re.compile(
    r"\b(?:trained classifier|classifiers? (?:was|were|using)|"
    r"random forests?|decision trees?|naive bayes|k.nearest neighbou?rs?|"
    r"linear discriminant analysis|cross.validation (?:accuracy|performance)|"
    r"support.vector|deep learning|foundation models?|machine learning|"
    r"neural (?:nets?|networks?)|statistical learning|evaluated (?:the )?ai|"
    r"logic learning machine|gradient boosting|fuzzy possibilistic)\b",
    re.I | re.ASCII,
)
PRODUCT_METHOD = re.compile(
    r"\b(?:spatial|geostatistical) (?:analysis|distribution|clustering|interpolation|surface)|"
    r"\b(?:segmentation|voxel.based|contigs?|assembl\w* (?:reads|sequences))\b|"
    r"\b(?:simulations?|realizations|emulations?|ensembles?|Monte Carlo)\b|"
    r"\b(?:molecular (?:docking|dynamics)|homology model\w*|electronic structure|"
    r"density functional|ab initio|finite[- ]element|3d reconstruct\w*|cortical surface|"
    r"inter-actor analysis|social network analysis|Issue Crawler)\b", re.I | re.ASCII,
)
PRODUCT_OBJECT = re.compile(
    r"\b(?:spatial (?:clusters?|patterns?|grids?)|map(?:s|ped|ping)?|grids?|rasters?|"
    r"images?|tissue classes|voxels?|volumes?|meshes?|contigs?|repertoire|"
    r"time[- ]series|simulated|synthetic|realizations|simulations?|scenarios?|"
    r"dock(?:ed|ing)|structure|complex|conformations?|orbitals?|potential energy|"
    r"cortical|surfaces?|hyperlinks?|network|nodes|clusters?)\b", re.I | re.ASCII,
)
PRODUCT_ACTION = re.compile(
    r"\b(?:construct\w*|deriv\w*|transform\w*|assembl\w*|generat\w*|"
    r"model\w*|simulat\w*|interpolat\w*|segment\w*|partition\w*|extract\w*|"
    r"dock\w*|calculat\w*|comput\w*|reconstruct\w*|crawl\w*)\b", re.I | re.ASCII,
)
COMPUTE_SECTION = re.compile(
    r"\b(?:simulation\w*|numerical (?:experiments?|examples?|results?|simulations?)|"
    r"molecular (?:docking|dynamics)|computational (?:details?|methods?|model\w*))\b", re.I | re.ASCII,
)
JUNK_EXCERPT = re.compile(
    r"^\s*abbreviations?\s*:|"
    r"\bconceptualization\b[\s\S]{0,240}\bwriting[- ]review and editing\b", re.I | re.ASCII,
)


def _is_usable_excerpt(excerpt, filter_junk=False):
    if not filter_junk:
        return True
    txt = excerpt["text"].strip()
    if sum(1 for ch in txt if ch.isalnum()) < 20:
        return False
    if JUNK_EXCERPT.search(txt[:320]):
        return False
    return True


def select(replay, excerpts, mode, cap=8750, expand=None, rank_products=False, rank_sources=False,
           source_links=None, filter_junk=False):
    if mode != "evidence":
        return replay.ORIGINAL_SELECT(excerpts, mode)
    candidates = [
        e for e in excerpts if not replay.base.NON_EVIDENCE.search(e["section"])
        and not replay.BOILER.search(e["text"][:215])
        and _is_usable_excerpt(e, filter_junk=filter_junk)
    ]
    scored = []
    for e in candidates:
        head, text = e["section"], e["text"]
        new, prior, computed, ai = replay.relation_score(e)
        source_section = bool(SOURCE_HEADER.search(head))
        compute_section = bool(COMPUTE_SECTION.search(head))
        product_score = 0.0
        if rank_products and not replay.BACK.search(head):
            method = PRODUCT_METHOD.search(head) or PRODUCT_METHOD.search(text)
            if method and PRODUCT_OBJECT.search(text) and PRODUCT_ACTION.search(text):
                product_score = 4.0
            elif compute_section:
                product_score = 2.5
        scored.append((e, (
            new + 1.4 * source_section,
            prior + 2.5 * bool(SOURCE_ACTION.search(text)) + 1.3 * source_section
            + 3.5 * (rank_sources and is_source_cue(replay, e)) + 5.0 * bool(source_links and source_links(e)),
            computed + 2.8 * bool(COMPUTE_ACTION.search(text)) + 1.5 * compute_section + product_score,
            ai + 2.8 * bool(AI_ACTION.search(text)),
        )))
    picked = {}
    cost = 0

    def take(e, budget=cap):
        nonlocal cost
        structured_cites = sum(1 for k in e["citations"] if k.startswith("C"))
        size = 60 + len(e["text"]) + 18 * min(8, structured_cites)
        if e["id"] not in picked and cost + size <= budget:
            picked[e["id"]] = e
            cost += size

    for e in candidates:
        if e["type"] == "abstract":
            take(e)
    seed_budget = max(cost, cap - 1800) if expand else cap
    rankings = [sorted(scored, key=lambda p: (-p[1][k], p[0]["id"])) for k in range(4)]
    for depth in range(4):
        for k, threshold in ((1, 3.4), (0, 3.4), (2, 3.7), (3, 3.7)):
            if depth < len(rankings[k]):
                e, weights = rankings[k][depth]
                if weights[k] >= threshold:
                    take(e, seed_budget)
    if expand:
        neighbor_budget = min(cap, cost + 1800)
        for e in expand(replay, scored, picked):
            take(e, neighbor_budget)
    for e, _ in sorted(scored, key=lambda p: (-max(p[1]), p[0]["id"])):
        take(e)
    ordered = sorted(picked.values(), key=lambda e: e["id"])
    return [{**e, "id": idx} for idx, e in enumerate(ordered)]


def messages(replay, meta, selected):
    excerpts = "\n".join(replay.render_lean(e) for e in selected)
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"<paper>\nTitle: {meta['title']}\n{excerpts}\n</paper>"},
    ]


def validate(replay, raw, selected):
    parsed = json.loads(raw)
    for field, status in parsed["status"].items():
        if status != "yes":
            parsed[field] = []
    if not selected:
        parsed["status"] = {field: "unclear" for field in replay.base.CLASSES}
        for field in replay.base.CLASSES:
            parsed[field] = []
    return replay.ORIGINAL_VALIDATE(json.dumps(parsed), selected)
