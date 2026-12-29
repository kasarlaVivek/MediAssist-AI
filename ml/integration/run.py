"""Phase 5 CPU integration; GPU artifacts are optional and validated on import."""
import argparse
import json
from pathlib import Path
from ml.rag.core import read_json
from .symptoms import expand
from .pipeline import run_pipeline, MODALITY

def save(path,data):
    with Path(path).open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")

def optional(path):
    return read_json(path) if path else None

def main():
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest="command",required=True)
    x=subs.add_parser("expand")
    for name in ("draft","proposals","output"):
        x.add_argument("--"+name,required=True)
    x.add_argument("--previous-review")
    f=subs.add_parser("review-first")
    for name in ("draft","proposals","evaluation","output"):
        f.add_argument("--"+name,required=True)
    f.add_argument("--previous-review")
    a=subs.add_parser("assess")
    a.add_argument("--case-id",required=True)
    a.add_argument("--modality",default=MODALITY)
    a.add_argument("--output",required=True)
    for name in ("image","checkpoint","vlm","draft","review","original-draft","proposals","context"):
        a.add_argument("--"+name)
    args=p.parse_args()
    try:
        if args.command=="expand":
            d,r,prov=expand(read_json(args.draft),read_json(args.proposals),optional(args.previous_review))
            out=Path(args.output)
            out.mkdir(parents=True,exist_ok=False)
            save(out/"draft.json",d);save(out/"review_template.json",r);save(out/"provenance.json",prov)
            print(f"Saved {out}; pending simulated review. Inspect original notes and edit review_template.json.")
        elif args.command=="review-first":
            from .review_first import create_review_bundle,queue_view
            from .replay_review import replay_evaluation
            original=read_json(args.draft)
            bundle=create_review_bundle(original,read_json(args.proposals))
            replay=replay_evaluation(read_json(args.evaluation),bundle["model"])
            d,r,prov=expand(original,bundle,optional(args.previous_review))
            queue=queue_view(original,bundle,prov)
            out=Path(args.output)
            out.mkdir(parents=True,exist_ok=False)
            for name,value in (("review_proposals.json",bundle),("draft.json",d),("review_template.json",r),
                               ("provenance.json",prov),("review_queue.json",queue),("review_queue_evaluation.json",replay)):
                save(out/name,value)
            print(f"Saved {out}; queue gate={replay['synthetic_review_queue_gate_passed']}; pending simulated review; no new GPU calls.")
        else:
            # Malformed artifact is scoped to its branch; load errors are explicit.
            def artifact(path):
                if path is None: return None
                try: return read_json(path)
                except (OSError,ValueError,TypeError): return {"unreadable_artifact":True}
            r=run_pipeline(args.output,args.case_id,args.modality,args.image,args.checkpoint,
                artifact(args.vlm),artifact(args.draft),artifact(args.review),artifact(args.original_draft),
                artifact(args.proposals),artifact(args.context))
            save(Path(args.output)/"assessment.json",r)
            print(f"Saved {args.output}/assessment.json; status={r['status']}")
    except (OSError,ValueError,TypeError,KeyError,AttributeError) as exc:
        p.exit(2,"Phase 5 input or output error ("+type(exc).__name__+"); check bindings and paths; use a fresh output directory.\n")
if __name__=="__main__":
    main()
