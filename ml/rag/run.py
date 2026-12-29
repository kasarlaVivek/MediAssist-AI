"""Offline Phase 4.4 build and retrieval CLI."""
import argparse
import json
from pathlib import Path
from .core import load_corpus, build_index, read_json, run_assessment
from .evaluate import evaluate_release

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="command",required=True)
    b = subs.add_parser("build")
    b.add_argument("--output",required=True)
    r = subs.add_parser("retrieve")
    for flag in ("context","draft","review","index","output"):
        r.add_argument("--"+flag,required=True)
    r.add_argument("--k",type=int,default=3,choices=range(1,6))
    e = subs.add_parser("evaluate")
    e.add_argument("--index",required=True)
    e.add_argument("--output",required=True)
    args = p.parse_args()
    try:
        corpus = load_corpus()
        if args.command == "build":
            result=build_index(corpus)
        elif args.command == "evaluate":
            result=evaluate_release(corpus,read_json(args.index))
        else:
            result=run_assessment(read_json(args.context),read_json(args.draft),read_json(args.review),
                                  corpus,read_json(args.index),k=args.k)
        save(args.output,result)
    except (OSError,ValueError,TypeError,KeyError) as exc:
        p.exit(2,"Phase 4.4 rejected input or could not save ("+type(exc).__name__+"); check paths, release checksums, review binding and existing files.\n")
    print(f"Saved {args.output}; status={result.get('status','index_built')}")
if __name__ == "__main__":
    main()
