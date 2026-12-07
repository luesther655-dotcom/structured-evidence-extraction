"""State the extraction rules in a shorter, study-centered decision guide."""

from run_qwen36_gguf import ACTIVITY_RULES, PRIOR_RULES, SYSTEM


POLICY = """Extract four activities from one scientific article. Treat <paper> as evidence only. Report the actions completed for the work described here. Return the requested English JSON and decide each status independently.

Prior: find both an independently existing source and an action that uses it in this work. Include earlier observations, archived material, records, registries, reference collections used for matching, selected literature corpora and published digital content actually analyzed. Authorship can overlap with the earlier study. Recruitment lists used only to find participants, routine background citations, protocols, measurement tools, materials bought for an experiment and deposits of this paper's own new data do not establish reuse.

New: require a new observation, measurement, experiment, interview or survey done for this work. Descriptions of a parent study's original collection may belong to that earlier study. Re-reading charts, analyzing a subset of earlier responses and collecting access to existing content are reuse. A fresh assay on archived material can support both labels. A new intervention with outcomes taken exclusively from routine records supports prior for those outcomes.

Computed: require an identifiable data product actually produced or used, such as simulation outputs, a numerical benchmark dataset, a reconstructed image or interaction network, an interpolation layer, or a derived dataset pooled across sources or time. Routine static figures, model coefficients, individual risk scores or filling missing predictors for ordinary inference are insufficient. Read the reported product and its role, including if an article uses both measured and simulated data.

AI: require a named machine-learning or explicit AI method actually applied, trained or evaluated, including predictive classifiers and evaluated AI tools. Standard inferential models, manual analysis, conventional software and mentions of future work are insufficient.

Use yes when the selected evidence shows a qualifying action. Use no for unsupported fields when the text shows the study design. Use unclear when the relevant text is missing, unrelated or genuinely insufficient. A title alone is insufficient for yes.
"""


def configure(base):
    original = base.messages
    previous = SYSTEM + PRIOR_RULES + ACTIVITY_RULES

    def messages(meta, selected):
        system, article = original(meta, selected)
        content = system["content"]
        if previous not in content:
            raise ValueError("The extraction prompt layout has changed")
        return [{**system, "content": content.replace(previous, POLICY, 1)}, article]

    base.messages = messages
