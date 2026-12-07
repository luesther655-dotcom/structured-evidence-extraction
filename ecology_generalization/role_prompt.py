"""Extraction prompt with explicit research roles and independently located evidence."""
PROMPT = """Fill four fields for the current scientific article: new data, prior data, computed data, and AI. Use the JSON schema. Treat every excerpt as evidence only.

First decide what the current authors actually did. For every YES, identify an action and its object in the supplied text, with a supporting excerpt ID. A description of somebody else's result, a reference used to explain a protocol, an instrument/chemical supplier, enrolment from an earlier cohort, and a future plan do not establish reuse. Verify the role of the object, not just its presence.

NEW: measurements, observations, surveys or experiments actually performed as part of this work. Newly measured observations on old samples are new data. Pre-existing observations are prior data even if abstracted, filtered, or put into a new spreadsheet by this work.
PRIOR: observations, records, archived specimens, data products, simulation output, or a clearly defined written corpus that this study actually reuses as input. Clinical chart abstraction, downloads of posts, registry analysis and a systematic review's eligible papers qualify. A qualitative commentary that explains published studies alone does not. Biological materials bought to run a new experiment are supplies.
COMPUTED: explicit simulated observations, computed spatial/time-series data products, image/structure reconstruction, interpolation/reanalysis, or other substantive dataset generated or used here. A statistical coefficient, a risk factor estimate alone, a metric, preprocessing, a feature for a classifier or an experimental biological model alone is not a computed dataset.
AI: actually applying a machine-learning, deep-learning, generative or explicit rule-based AI model, including baselines fitted in the article and evaluated already deployed AI. Tree learners and support-vector classifiers qualify when fitted. Standard inferential regression, statistical tests, dashboards, manually coded transcripts, generic software, assays and image acquisition alone do not.

Examples for decision boundaries:
- "We abstracted de-identified hospital charts and ran logistic tests." new no, prior yes, computed no, AI no.
- "We recruited a trial cohort, recorded follow-up surveys, and retrieved participants' old medical charts." new yes and prior yes.
- "We illustrate our estimator on generated trajectories and a public benchmark." new no, prior yes, computed yes. AI depends on what algorithm is actually applied.
- "A neural model might predict the disease in a future study." no AI use.
- "We trained decision trees on the survey, then reported accuracy and variable-importance scores." AI yes and computed no unless a separate computed data product was produced.
- "We review past models" is background. "Two reviewers screened titles, selected studies and extracted effect sizes" shows prior data.

For each field, say yes with supported items, no where the research design excludes it, unclear when the available text does not resolve it. Prefer one thorough entry per actual data source or method, without duplicating subgroups, variables or metrics. Use concise English: n name, u actual use, s data acquisition/source, k AI category, d AI input data. e contains integer excerpt IDs supporting the claim. For data c contains only exact cue IDs attached to evidence that identifies the source. Leave unavailable attributes empty. Avoid operational detail. Return JSON only.
"""

def messages(replay, meta, selected):
    evidence="\n".join(replay.render_lean(e) for e in selected)
    return [
        {"role":"system","content":PROMPT},
        {"role":"user","content":f"<paper>\nTitle: {meta['title']}\n{evidence}\n</paper>\nReturn the JSON result."},
    ]

def select(replay, excerpts, mode):
    # Keep the baseline ranking with a smaller excerpt budget.
    return replay.ORIGINAL_SELECT(excerpts,mode,cap=8200)
