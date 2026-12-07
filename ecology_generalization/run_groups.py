"""Execute one extraction implementation on a frozen manifest or a production shard."""
import argparse
from functools import partial
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parent.parent
if (ROOT/"ecology_iteration").is_dir():
    sys.path.insert(0,str(ROOT/"ecology_iteration"))
import replay
import article_integrity
import compact_judgment
import design_first
import independent_fields
import provenance_decision
import role_prompt
import source_evidence
import targeted_reuse
import verify_claims

SOURCE_RELATION_VARIANTS = ("activity_source_relations", "activity_relation_rerank")
WINDOW_VARIANTS = ("activity_passage_windows", "activity_guarded_windows", "activity_calibrated_windows", *SOURCE_RELATION_VARIANTS)
PRODUCT_SOURCE_VARIANTS = ("activity_product_source", "activity_joint_empirical", "activity_evidence_first", *WINDOW_VARIANTS)

def configure_variant(variant, evidence_chars=None, ablation=None):
    if ablation is not None and (variant not in ("activity_guarded_windows", "activity_calibrated_windows") or
                                 ablation not in ("product", "source", "window")):
        raise ValueError("Ablation requires a guarded or calibrated evidence-window method")
    if evidence_chars is None:
        evidence_chars = 8750
    base=replay.base
    base.render=replay.render_lean
    base.messages=replay.ORIGINAL_MESSAGES
    base.select=replay.ORIGINAL_SELECT
    base.validate=replay.validate_guarded
    if variant=="role_evidence":
        base.messages=lambda meta, selected: role_prompt.messages(replay,meta,selected)
        base.select=lambda excerpts, mode: role_prompt.select(replay,excerpts,mode)
    elif variant in ("provenance_decision", "verify_claims", "design_first", "independent_fields", "compact_judgment"):
        prompt={"design_first":design_first,"independent_fields":independent_fields,
                "compact_judgment":compact_judgment}.get(variant,provenance_decision)
        base.messages=lambda meta, selected: prompt.messages(replay,meta,selected)
        base.select=lambda excerpts, mode: provenance_decision.select(replay,excerpts,mode)
        base.validate=lambda raw, selected: provenance_decision.validate(replay,raw,selected)
        if variant=="design_first":
            return design_first.judge_schema(base)
        if variant=="compact_judgment":
            return compact_judgment.schema(base)
    elif variant in ("source_evidence", "source_evidence_guarded"):
        base.messages=lambda meta, selected: source_evidence.messages(replay,meta,selected)
        base.validate=lambda raw, selected: source_evidence.validate(
            replay,raw,selected,guarded=variant=="source_evidence_guarded"
        )
        return source_evidence.schema(base)
    elif variant in ("activity_evidence", "activity_reuse_audit", "activity_neighbor_evidence", "activity_product_evidence",
                    "activity_items", "activity_source_cues", *PRODUCT_SOURCE_VARIANTS):
        from run_qwen36_gguf import configure
        schema=configure()
        expansion=None
        relation_links=None
        rerank_relations=variant=="activity_relation_rerank"
        if variant in SOURCE_RELATION_VARIANTS:
            import source_relations
            relation_links=partial(source_relations.links,replay,extended=rerank_relations)
        if variant=="activity_neighbor_evidence":
            from neighbor_evidence import related
            expansion=related
        base.select=lambda excerpts,mode:provenance_decision.select(
            replay,excerpts,mode,cap=evidence_chars,expand=expansion,
            rank_products=variant in ("activity_product_evidence", *PRODUCT_SOURCE_VARIANTS) and ablation != "product",
            rank_sources=variant in ("activity_source_cues", *PRODUCT_SOURCE_VARIANTS) and ablation != "source",
            source_links=relation_links if rerank_relations else None,
            filter_junk=(variant == "activity_calibrated_windows" and ablation != "product"),
        )
        if variant in WINDOW_VARIANTS and ablation != "window":
            import passage_windows
            original_select=base.select
            keep_sources=variant!="activity_passage_windows"
            is_cal = variant == "activity_calibrated_windows"
            win_chars = 345 if is_cal else passage_windows.MAX_CHARS
            base.select=lambda excerpts,mode:[
                e if relation_links and relation_links(e)
                else passage_windows.trim(replay,e,preserve_sources=keep_sources,max_chars=win_chars,cap_source_windows=is_cal)
                for e in original_select(excerpts,mode)
            ]
        if variant=="activity_items":
            import activity_items
            base.messages=lambda meta,selected:activity_items.messages(replay,meta,selected)
            base.validate=lambda raw,selected:activity_items.validate(replay,raw,selected)
            schema=activity_items.schema(base)
        elif variant=="activity_joint_empirical":
            import joint_empirical
            base.messages=lambda meta,selected:joint_empirical.messages(replay,meta,selected)
            base.validate=lambda raw,selected:joint_empirical.validate(replay,raw,selected)
            schema=joint_empirical.schema(base,schema)
        if variant in ("activity_source_cues", *PRODUCT_SOURCE_VARIANTS) and ablation != "source":
            import source_cues
            original_messages=base.messages
            base.messages=lambda meta,selected:source_cues.messages(replay,original_messages,meta,selected)
        if variant == "activity_calibrated_windows":
            from calibrated_provenance import configure_calibrated
            schema = configure_calibrated(base, schema, calibrate_sources=(ablation != "source"))
        if variant in SOURCE_RELATION_VARIANTS:
            annotated_messages=base.messages
            base.messages=lambda meta,selected:source_relations.messages(
                replay,annotated_messages,meta,selected,extended=rerank_relations
            )
        if variant=="activity_evidence_first":
            from evidence_first import configure_evidence_first
            schema=configure_evidence_first(base,schema)
        return schema
    return replay.ORIGINAL_SCHEMA

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--model",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--variant",choices=[
        "current","role_evidence","source_evidence","source_evidence_guarded",
        "provenance_decision","verify_claims","design_first","independent_fields","compact_judgment","integrity_current",
        "activity_evidence","activity_reuse_audit","activity_neighbor_evidence","activity_product_evidence","activity_items",
        "activity_source_cues",*PRODUCT_SOURCE_VARIANTS,
    ],required=True)
    parser.add_argument("--label",help="Name for comparisons using a different checkpoint or runtime")
    parser.add_argument("--context",type=int,default=32768)
    parser.add_argument("--max-output",type=int,default=1600)
    parser.add_argument("--evidence-chars",type=int,default=None)
    parser.add_argument("--compact-json",action="store_true")
    parser.add_argument("--compact-policy",action="store_true")
    parser.add_argument("--positional-items",action="store_true")
    parser.add_argument("--require-item-evidence",action="store_true")
    parser.add_argument("--max-concurrent-sequences",type=int)
    parser.add_argument("--max-batched-tokens",type=int)
    draft=parser.add_mutually_exclusive_group()
    draft.add_argument("--mtp-draft-tokens",type=int)
    draft.add_argument("--suffix-draft-tokens",type=int)
    parser.add_argument("--mamba-ssm-cache-dtype",choices=("float32","float16"))
    parser.add_argument("--runtime-stats",action="store_true")
    parser.add_argument("--retry-length-stops",action="store_true")
    parser.add_argument("--tensor-parallel",type=int,default=1)
    parser.add_argument("--gpu-fraction",type=float,default=.90)
    parser.add_argument("--text-only",action="store_true")
    parser.add_argument("--eager",action="store_true")
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    args=parser.parse_args()
    if not 0<=args.shard<args.shards:
        parser.error("invalid shard")
    if not 0<args.max_output<args.context:
        parser.error("invalid generation or context budget")
    if args.max_concurrent_sequences is not None and args.max_concurrent_sequences < 1:
        parser.error("maximum concurrent sequences must be positive")
    if args.max_batched_tokens is not None and args.max_batched_tokens < 1:
        parser.error("maximum batched tokens must be positive")
    if args.mtp_draft_tokens is not None and args.mtp_draft_tokens < 1:
        parser.error("the MTP draft length must be positive")
    if args.suffix_draft_tokens is not None and args.suffix_draft_tokens < 1:
        parser.error("the suffix draft length must be positive")
    default_chars = 8750
    if args.evidence_chars is None:
        args.evidence_chars = default_chars
    if args.evidence_chars < 1 or (args.evidence_chars != default_chars and not args.variant.startswith("activity_")):
        parser.error("a positive alternate evidence budget is supported by activity variants")
    if args.positional_items and args.variant not in WINDOW_VARIANTS:
        parser.error("positional items require an evidence-window variant")
    if args.compact_policy and args.variant not in WINDOW_VARIANTS:
        parser.error("the compact decision guide requires an evidence-window variant")
    if args.require_item_evidence and not args.positional_items:
        parser.error("mandatory evidence requires positional items")
    if args.retry_length_stops and (args.variant == "activity_reuse_audit" or
                                  not (args.variant == "integrity_current" or args.variant.startswith("activity_"))):
        parser.error("length-stop retries require a direct extraction variant")
    manifest=json.loads(args.manifest.read_text(encoding="utf-8")) if args.manifest else None
    if manifest:
        groups=manifest["groups"]
        if len(groups)!=5 or any(len(g)!=20 for g in groups.values()) or len({i for g in groups.values() for i in g})!=100:
            parser.error("expected 5 disjoint groups of 20")
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    schema=configure_variant(args.variant,args.evidence_chars)
    base=replay.base
    if args.positional_items:
        import compact_tuples
        schema=compact_tuples.configure(base,schema,require_evidence=args.require_item_evidence)
    if args.compact_policy:
        import compact_policy
        compact_policy.configure(base)
    benchmark=args.manifest is not None
    context=args.context
    max_items=args.max_concurrent_sequences or (8 if benchmark else 32)
    posted_batch=20 if benchmark else 250*args.tensor_parallel
    tokenizer=AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    def render_tokens(messages, **kwargs):
        return tokenizer.apply_chat_template(messages, return_dict=False, **kwargs)
    token_interface=SimpleNamespace(apply_chat_template=render_tokens)
    text_only={"limit_mm_per_prompt":{"image":0,"video":0}} if args.text_only else {}
    structured=({"structured_outputs_config":{"backend":"xgrammar","disable_any_whitespace":True}}
                if args.compact_json else {})
    draft_method="suffix" if args.suffix_draft_tokens is not None else "mtp"
    draft_tokens=args.suffix_draft_tokens or args.mtp_draft_tokens
    speculative=({"speculative_config":{"method":draft_method,"num_speculative_tokens":draft_tokens}}
                 if draft_tokens is not None else {})
    scheduler=({"max_num_batched_tokens":args.max_batched_tokens} if args.max_batched_tokens else {})
    state_cache=({"mamba_ssm_cache_dtype":args.mamba_ssm_cache_dtype} if args.mamba_ssm_cache_dtype else {})
    started=time.perf_counter()
    model=LLM(model=args.model,dtype="bfloat16",max_model_len=context,gpu_memory_utilization=args.gpu_fraction,
              tensor_parallel_size=args.tensor_parallel,enable_prefix_caching=True,enforce_eager=args.eager,
              seed=1130,max_num_seqs=max_items,disable_log_stats=not args.runtime_stats,
              **text_only,**structured,**speculative,**scheduler,**state_cache)
    init_seconds=time.perf_counter()-started
    args.output.mkdir(parents=True,exist_ok=True)
    config=dict(mode="evidence",compare=False,benchmark=benchmark,smoke=args.smoke,limit=None,
                context=context,max_output=args.max_output,gpu_fraction=args.gpu_fraction,
                tensor_parallel=args.tensor_parallel,eager=args.eager,
                batch=posted_batch,model=args.model,input=args.input,shard=args.shard,shards=args.shards)
    if args.variant=="independent_fields":
        params=SamplingParams(temperature=0,max_tokens=1,
                              allowed_token_ids=independent_fields.letter_ids(tokenizer))
    else:
        status_tokens={"design_first":70,"compact_judgment":180}
        params=SamplingParams(temperature=0,max_tokens=status_tokens.get(args.variant,config["max_output"]),
                              structured_outputs=StructuredOutputsParams(json=schema))
    custom_generate=None
    assess_document=None
    if args.variant=="verify_claims":
        audit=SamplingParams(temperature=0,max_tokens=160,
                             structured_outputs=StructuredOutputsParams(json=verify_claims.schema(base)))
        custom_generate=partial(verify_claims.batch,audit=audit,context_limit=context)
    elif args.variant in ("design_first","independent_fields","compact_judgment"):
        details=SamplingParams(temperature=0,max_tokens=1200 if args.variant=="design_first" else 900,
                               structured_outputs=StructuredOutputsParams(json=design_first.detail_schema(base)))
        handler={"design_first":design_first,"independent_fields":independent_fields,
                 "compact_judgment":compact_judgment}[args.variant].batch
        custom_generate=partial(handler,replay=replay,details=details,context_limit=context)
    elif args.variant=="activity_reuse_audit":
        assess_document=article_integrity.classify
        audit=SamplingParams(temperature=0,max_tokens=300,
                             structured_outputs=StructuredOutputsParams(json=targeted_reuse.schema(base)))
        custom_generate=partial(targeted_reuse.batch,replay=replay,audit=audit,context_limit=context)
    elif args.variant=="integrity_current" or args.variant.startswith("activity_"):
        assess_document=article_integrity.classify
        custom_generate=partial(article_integrity.extract_checked,fields=base.CLASSES,
                                retry_length_stops=args.retry_length_stops)
    work=manifest["groups"] if benchmark else {f"evidence_{args.shard}":None}
    if args.smoke:
        first=next(iter(work))
        work={first:work[first]}
    for name, ids in work.items():
        if ids is not None:
            base.BENCHMARK_IDS=ids
        dest=args.output/f"{name}.jsonl"
        print(f"{args.variant} {name} starting",flush=True)
        base.run_variant(argparse.Namespace(**config,output=dest),token_interface,model,params,
                         init_seconds,generate_batch=custom_generate,assess_document=assess_document)
        metrics=dest.with_suffix(".metrics.json")
        results=json.loads(metrics.read_text(encoding="utf-8"))
        results.update(algorithm=args.label or args.variant,prefix_cache=True,
                       max_concurrent_sequences=max_items,compact_json=args.compact_json,mtp_draft_tokens=args.mtp_draft_tokens,
                       suffix_draft_tokens=args.suffix_draft_tokens,
                       positional_items=args.positional_items,
                       compact_policy=args.compact_policy,
                       require_item_evidence=args.require_item_evidence,
                       max_batched_tokens=args.max_batched_tokens,
                       mamba_ssm_cache_dtype=args.mamba_ssm_cache_dtype,
                       retry_length_stops=args.retry_length_stops,
                       evidence_chars=args.evidence_chars if args.variant.startswith("activity_") else None)
        metrics.write_text(json.dumps(results,indent=2),encoding="utf-8")

if __name__=="__main__":
    main()
