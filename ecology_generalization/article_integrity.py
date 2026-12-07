"""Find empty, placeholder, and clearly unrelated article bodies."""
import re
import json
from types import SimpleNamespace
import unicodedata


WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
COMMON = {
    "the", "and", "for", "from", "with", "this", "these", "those", "were", "are", "was",
    "effect", "effects", "new", "study", "studies", "use", "using", "between", "among",
    "associated", "association", "research", "review", "analysis", "data", "based",
}
FRONT_MATTER = re.compile(
    r"journal pre.proof|accepted manuscript|uncorrected proof|please cite this article|"
    r"this is a pdf file|all rights reserved|please scroll down|editorial comment",
    re.I,
)
FILLER = re.compile(
    r"lorem ipsum dolor sit amet|maecenas sodales semper euismod|"
    r"sed ut perspiciatis unde omnis iste natus error|"
    r"neque porro quisquam est qui dolorem ipsum|"
    r"nemo enim ipsam voluptatem quia voluptas|"
    r"quisque non maximus augue",
    re.I,
)
LATIN = {
    "aenean", "aliquam", "blandit", "commodo", "consectetur", "curabitur", "donec", "duis",
    "egestas", "eleifend", "enim", "facilisi", "facilisis", "faucibus", "feugiat",
    "imperdiet", "integer", "lacus", "lectus", "ligula", "luctus", "maecenas", "magna",
    "massa", "mollis", "nec", "nulla", "nullam", "orci", "pharetra", "placerat",
    "posuere", "praesent", "pulvinar", "purus", "quisque", "rhoncus", "rutrum", "sagittis",
    "sapien", "scelerisque", "sed", "semper", "suscipit", "tellus", "tempor", "tincidunt",
    "tristique", "ultrices", "urna", "vel", "vestibulum", "vitae", "vivamus", "vulputate",
}


def words(value):
    if not isinstance(value, str):
        return []
    return WORD.findall(unicodedata.normalize("NFKC", value).casefold())


def terms(value):
    return salient(words(value))


def salient(sequence):
    return {word for word in sequence if len(word) >= 3 and word not in COMMON}


def coverage(query, reference):
    return len(query & reference) / max(1, len(query))


def bigrams(value):
    sequence = words(value)
    return set(zip(sequence, sequence[1:]))


def metadata_signals(record):
    body = record["content"]
    article = record.get("records", {}).get("article", {})
    title = article.get("title-en") or article.get("title") or ""
    summary = article.get("abstract-en") or article.get("abstract") or ""
    body_title = body.get("title") or ""
    paragraphs = [
        (p, (p.get("paragraph") or "").strip()) for p in body.get("paragraphs", [])
    ]
    paragraphs = [(p, text) for p, text in paragraphs if text]
    relevant = [
        (p, text) for p, text in paragraphs if not FRONT_MATTER.search(text[:200])
    ]
    intro = " ".join(text[:1500] for _, text in relevant[:10])
    abstract = " ".join(text for p, text in relevant if p.get("type") == "abstract")[:9500]
    title_terms = terms(title)
    body_title_terms = terms(body_title) if not FRONT_MATTER.search(body_title) else set()
    intro_words = words(intro)
    early_terms = salient(intro_words)
    word_count = len(intro_words)
    summary_bigrams = bigrams(summary)
    abstract_words = words(abstract)
    abstract_bigrams = set(zip(abstract_words, abstract_words[1:]))
    latin_count = sum(word in LATIN for word in intro_words)
    correction = {"correction", "corrigendum", "erratum"}
    return {
        "body_word_count": word_count,
        "has_filler_phrase": any(FILLER.search(text) for _, text in paragraphs),
        "latin_fraction": latin_count / max(1, word_count),
        "title_terms": len(title_terms),
        "body_title_terms": len(body_title_terms),
        "title_coverage": coverage(title_terms, body_title_terms),
        "title_intro_coverage": coverage(title_terms, early_terms),
        "body_title_intro_coverage": coverage(body_title_terms, early_terms),
        "summary_bigrams": len(summary_bigrams),
        "abstract_bigrams": len(abstract_bigrams),
        "usable_abstract": len(abstract_words) >= 32 and not FILLER.search(abstract)
            and sum(word in LATIN for word in abstract_words) / len(abstract_words) < 0.10,
        "abstract_coverage": coverage(summary_bigrams, abstract_bigrams),
        "correction_title": bool(correction & title_terms and correction & body_title_terms),
    }


def classify(record):
    s = metadata_signals(record)
    if not s["body_word_count"]:
        return "empty"
    if s["has_filler_phrase"] and s["latin_fraction"] >= 0.12 and not s["usable_abstract"]:
        return "placeholder"
    if (s["correction_title"] and s["title_coverage"] <= 0.15
            and s["title_intro_coverage"] <= 0.10 and s["body_title_terms"] >= 6):
        return "unrelated"
    if (s["title_terms"] >= 4 and s["body_title_terms"] >= 3
            and s["title_coverage"] <= 0.10 and s["title_intro_coverage"] <= 0.19
            and s["body_title_intro_coverage"] >= 0.38 and s["abstract_bigrams"] >= 95
            and s["abstract_coverage"] < 0.08):
        return "unrelated"
    if (s["title_terms"] >= 4 and s["body_title_terms"] >= 3
            and s["title_coverage"] <= 0.10 and s["title_intro_coverage"] <= 0.47
            and s["body_title_intro_coverage"] >= 0.65 and s["abstract_bigrams"] >= 95
            and s["summary_bigrams"] >= 95 and s["abstract_coverage"] < 0.05):
        return "unrelated"
    return None


def extract_checked(group, tokenizer, model, params, fields, retry_length_stops=False):
    pending = [(i, tokens) for i, (meta, _, tokens, _) in enumerate(group)
               if not meta.get("body_issue")]
    output = [None] * len(group)
    if pending:
        predictions = model.generate(
            [{"prompt_token_ids": tokens} for _, tokens in pending], params, use_tqdm=False,
        )
        for (index, _), prediction in zip(pending, predictions, strict=True):
            output[index] = prediction
        if retry_length_stops:
            stalled = [(index, tokens) for index, tokens in pending
                       if output[index].outputs[0].finish_reason == "length"]
            if stalled:
                retry = params.clone()
                retry.repetition_penalty = max(1.08, retry.repetition_penalty)
                print(f"Retrying {len(stalled)} truncated generations", flush=True)
                predictions = model.generate(
                    [{"prompt_token_ids": tokens} for _, tokens in stalled], retry, use_tqdm=False,
                )
                for (index, _), prediction in zip(stalled, predictions, strict=True):
                    if prediction.outputs[0].finish_reason != "length":
                        output[index] = prediction
    empty = {k: [] for k in fields}
    empty["status"] = dict.fromkeys(fields, "unclear")
    for index, response in enumerate(output):
        if response is None:
            judgment = SimpleNamespace(text=json.dumps(empty), token_ids=[], finish_reason="stop")
            output[index] = SimpleNamespace(outputs=[judgment])
    return output
