"""Validate article-level candidate claims against their supporting passages."""
import re

REVIEW = re.compile(r"\b(?:in this (?:review|perspective|commentary)|this (?:review|perspective|commentary) "
                    r"(?:reviews?|explores?|summari[sz]es?|discusses?|examines?|considers?)|"
                    r"(?:in this article,? |here,? )we (?:will |briefly )?(?:review|summari[sz]e|discuss|consider)|"
                    r"throughout this review|review of (?:recent |the )?(?:literature|research)|review article)\b",re.I)
REVIEW_METHOD = re.compile(r"\b(?:systematic (?:literature |scoping )?review|meta.analysis|"
                           r"inclusion criteria|eligibility criteria|screened (?:titles|abstracts|articles|studies)|"
                           r"literature search|searched (?:PubMed|Medline|Scopus|databases?)|"
                           r"(?:we|reviewers) (?:screened|coded|extracted) (?:studies|articles|records|data))\b",re.I)
OWN_EMPIRICAL = re.compile(r"\b(?:we (?:conducted|performed|collected|measured|recruited|enrolled|generated|"
                           r"trained|tested|developed|downloaded|analy[sz]ed)|"
                           r"our (?:study|experiment|analysis|survey|dataset) (?:used|included|applied))\b",re.I)
METHOD = re.compile(r"method|procedure|material|study design|data source|sample|statistical analysis",re.I)
SOCIAL = re.compile(r"\b(?:twitter|tweets?|reddit|weibo|facebook posts?|public posts?|social media posts?)\b",re.I)
CLINICAL_HISTORY = re.compile(r"\b(?:chart review|retrospective(?:ly)? (?:review|extract|analy[sz])|"
                              r"used routinely|collected routinely|"
                              r"(?:from|in) (?:existing |pre-existing )?(?:medical|electronic health) records)\b",re.I)
ACTUAL_DATA = re.compile(r"\b(?:data|dataset|records?|scores?|observations?|measurements?|outcomes?|results?|"
                         r"samples?|specimens?|corpus|cohort|datafiles?|files?|images?|surveys?|registry|database)\b", re.I)
READ_DATA = re.compile(r"\b(?:we (?:used|analy[sz]ed|downloaded|obtained|extracted|merged)|"
                       r"used (?:data|records|a dataset|the dataset)|"
                       r"(?:data|records|cohort|images|samples) (?:were |was )?(?:obtained|downloaded|extracted|derived|provided|from|retrieved)|"
                       r"existing records|archived|past records|chart reviews?|retrospectiv\w*|"
                       r"public(?:ly available)? (?:data|dataset|database)|"
                       r"selected (?:studies|articles|manuals)|(?:search|screen)\w* (?:the literature|studies|articles)|"
                       r"(?:published|pre.existing|routine|administrative|transplant) (?:data|files|records))\b", re.I)
MATERIAL = re.compile(r"\b(?:antibod\w*|kits?|reagents?|(?:cell|mouse) lines?|cells|mice|drugs?|"
                      r"plasmids?|stove|instrument|apparatus|devices?|software|platform|assay|"
                      r"cooking intervention|program|questionnaire|survey instrument)\b",re.I)
LITERATURE = re.compile(r"\b(?:previous(?:ly)? (?:studies|research|described|reported)|"
                        r"prior (?:work|studies)|other studies|background|"
                        r"review(?:ed|s)? (?:the )?literature)\b",re.I)
UNPRODUCTIVE = re.compile(r"\b(?:phase difference|inverse cumulative percentage|sentiment score|"
                           r"evidential sentiment aggregation|features?|feature encoding|performance (?:metric|estimate|result)|"
                           r"(?:accuracy|precision|recall|stability|delay) (?:scores?|metrics?)|"
                           r"regression (?:coefficients?|results?)|p.value|summary statistics)\b",re.I)
SUBSTANTIVE = re.compile(r"\b(?:simulat\w* (?:data|dataset|observations?|samples?|matrices|fields?|scenarios?)|"
                           r"synthetic (?:data|datasets?|samples?)|reconstruct\w* (?:image|map|volume|model|data)|"
                           r"simulat\w*|reanalys\w*|downscal\w*|spatial interpolation|"
                           r"modeled (?:risk|data)|risk estimates|quantitative microbial risk assessment|QMRA|numerical (?:data|results)|"
                           r"computed (?:map|field|data)|reconstructed (?:image|model|volume))\b", re.I)
EXPLICIT_DATA = re.compile(r"\b(?:data|datasets?|corpus|database|records?|bank|registry|benchmark|specimens?)\b",re.I)
AI = re.compile(r"\b(?:machine learning|deep learning|neural|ai|learn(?:ed|ing)|random forest|"
                  r"support vector|SVM|LSTM|CNN|temporal convolution|TCN|classifi(?:er|cation)|"
                  r"generative|language model|fuzzy|dempster|sentiment|gradient boosting|"
                  r"k.nearest|nonlinear regressor|elastic.net|early.warning|EWS|deterioration risk alerts?|trained|reinforcement)\b",re.I)

def evidence_text(item):
    return " ".join(e["text"] for e in item["evidence"])

def article_review(selected):
    abstract = " ".join(e["text"] for e in selected if e["type"]=="abstract")
    rest = " ".join(e["text"] for e in selected if e["type"]!="abstract")
    return bool(REVIEW.search(abstract+" "+rest[:1100])
                and not REVIEW_METHOD.search(abstract+" "+rest)
                and not any(OWN_EMPIRICAL.search(e["text"]) and METHOD.search(e["section"])
                            for e in selected))

def check(extraction, selected):
    removed = []
    transferred = []
    review = article_review(selected)
    for kind in ("new","prior","computed","ai"):
        kept = []
        for item in extraction[kind]["items"]:
            name = item["name"]
            cited = evidence_text(item)
            src = " ".join(v for v in (name,item.get("source"),item.get("use")) if v)
            basis = cited+" "+src
            reason = None
            if review:
                reason = "narrative_review"
            elif kind=="new":
                if SOCIAL.search(name) or (CLINICAL_HISTORY.search(cited) and not OWN_EMPIRICAL.search(cited)):
                    prior = extraction["prior"]["items"]
                    if not any(x["name"].casefold()==name.casefold() or
                               (SOCIAL.search(name) and SOCIAL.search(x["name"])) for x in prior):
                        prior.append(item)
                    transferred.append(name)
                    continue
            elif kind=="prior":
                # A material or device alone is not usable provenance for previously produced data.
                clear_reuse = bool(READ_DATA.search(cited))
                if MATERIAL.search(name) and not clear_reuse and not re.search(r"specimens?|literature|papers?|articles?", name, re.I):
                    reason = "material_or_instrument"
                elif not ACTUAL_DATA.search(name) and not clear_reuse:
                    reason = "no_dataset_in_claim"
                elif not clear_reuse and LITERATURE.search(cited) and not OWN_EMPIRICAL.search(cited):
                    reason = "background_material"
                elif not clear_reuse and re.search(r"\b(?:parent trial|parent study|parent c.rct|c.rct data)\b",src,re.I):
                    if re.search(r"parent (?:trial|study|c.rct)|framework|participating households", cited,re.I):
                        reason = "study_design_only"
            elif kind=="computed":
                if UNPRODUCTIVE.search(name) and not re.search(r"synthetic|simulat|map|reconstruct",name,re.I):
                    reason = "routine_output"
                elif not SUBSTANTIVE.search(basis):
                    reason = "no_computational_data_product"
            elif not AI.search(name+" "+cited):
                reason = "no_ai_method"
            if reason:
                removed.append(reason)
            else:
                kept.append(item)
        extraction[kind]["items"] = kept
        if kept:
            extraction[kind]["status"] = "yes"
        elif review or extraction[kind]["status"]=="yes":
            extraction[kind]["status"] = "no"
    return dict(guard_removed=len(removed),guard_transferred=len(transferred))
