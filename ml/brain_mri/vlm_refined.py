"""Phase 8.2.1 image-conditioned constrained choices; no clinical interpretation."""
import argparse
import hashlib
import json
from pathlib import Path
from . import vlm
from .data import CHANNELS,read_json,sha_file,write_json
from .run import fresh_dir
from ml.vlm.adapter import MedGemma,read_config

PROTOCOL="phase8.2.1-mri-visual-v2"
LABELS={"visible_difference":"visible difference","no_clear_visible_difference":"no clear visible difference",
        "outline_visible":"outline visible","outline_not_clear":"outline not clear"}

def observe(adapter,image,question):
    prompt,yes,no=vlm.QUESTIONS[question]
    votes=[]
    for reverse in (False,True):
        mapping={"A":no if reverse else yes,"B":yes if reverse else no,"U":"unknown"}
        query=(f"Look only at the rendered image pixels. {prompt} A: {LABELS[mapping['A']]}; "
               f"B: {LABELS[mapping['B']]}; U: uncertain or cannot tell. "
               "Choose exactly one letter. If unclear, choose U. Do not infer medical findings.")
        attempts=[]
        value=None
        for _ in range(2):
            try:
                raw,meta=adapter.generate_image_choice(image,query,max_new_tokens=16)
                token=raw if isinstance(raw,str) and raw in mapping else None
                valid=(token is not None and meta.get("constrained") is True and
                       meta.get("termination_reason")=="choice_eos" and meta.get("token_limit_reached") is False)
                reason="accepted" if valid else "invalid_choice_or_termination"
                attempts.append({"status":reason,"response":token,"model":meta,
                    "returned_length":len(raw) if isinstance(raw,str) else None,
                    "returned_sha256":hashlib.sha256(raw.encode()).hexdigest() if isinstance(raw,str) else None})
                if valid:
                    value=mapping[token]
                    break
            except Exception as exc:
                attempts.append({"status":"generation_failed","exception_type":type(exc).__name__})
        votes.append({"mapping":mapping,"status":"completed" if value is not None else "unresolved",
                      "mapped":value,"attempts":attempts})
    if all(v["status"]=="completed" for v in votes) and votes[0]["mapped"]==votes[1]["mapped"]:
        proposal=votes[0]["mapped"]
        status="model_abstained" if proposal=="unknown" else "pending_review"
    else:
        proposal=None
        status="unresolved"
    return {"question_id":question,"question":prompt,"status":status,"proposal":proposal,"votes":votes}

def summary(records):
    obs=[o for r in records for o in r["observations"]]
    votes=[v for o in obs for v in o["votes"]]
    attempts=[a for v in votes for a in v["attempts"]]
    return {"observations":len(obs),"pending_review":sum(o["status"]=="pending_review" for o in obs),
            "abstained":sum(o["status"]=="model_abstained" for o in obs),
            "unresolved":sum(o["status"]=="unresolved" for o in obs),
            "votes":len(votes),"valid_votes":sum(v["status"]=="completed" for v in votes),
            "generation_attempts":len(attempts),"generation_failures":sum(a["status"]=="generation_failed" for a in attempts),
            "rejected_attempts":sum(a["status"]=="invalid_choice_or_termination" for a in attempts),
            "retried_votes":sum(len(v["attempts"])>1 for v in votes),
            "factuality_evaluated":False}

def compare_baseline(base,records,provenance):
    if base.get("schema_version")!=vlm.PROTOCOL or base.get("provenance")!=provenance:
        raise ValueError("Baseline provenance differs from this run.")
    def keys(rows):
        return {(r["image"],o["question_id"]):(r["image_sha256"],o) for r in rows for o in r["observations"]}
    a,b=keys(base["records"]),keys(records)
    if set(a)!=set(b):
        raise ValueError("Baseline observation set differs.")
    hashes=all(a[k][0]==b[k][0] for k in a)
    votes=[v for _,o in a.values() for v in o["votes"]]
    return {"same_source_and_questions":True,"same_rendered_png_bytes":hashes,
            "baseline_valid_votes":sum(v["status"]=="completed" for v in votes),"baseline_votes":len(votes),
            "baseline_pending_review":sum(o["status"]=="pending_review" for _,o in a.values()),
            "baseline_observations":len(a),"comparison_scope":"format and review coverage only, not factuality"}

def run(root,manifest,checkpoint,evaluation,inference,output,baseline,adapter=None):
    x,z,provenance=vlm.verify_source(root,manifest,checkpoint,evaluation,inference)
    base=read_json(baseline)
    if base.get("schema_version")!=vlm.PROTOCOL or base.get("provenance")!=provenance:
        raise ValueError("Baseline provenance differs from this run.")
    if adapter is None: adapter=MedGemma(read_config()).load()
    output=fresh_dir(output)
    records=[]
    for index in sorted({x.shape[2]//2,z}):
        for c in (0,3):
            image,window=vlm.render_slice(x,index,c)
            name=f"axial_{index}_{CHANNELS[c]}.png"
            path=output/name
            image.save(path)
            records.append({"axial_index":index,"sequence":CHANNELS[c],"display_window":window,
                            "image":name,"image_sha256":sha_file(path),
                            "observations":[observe(adapter,image,q) for q in vlm.QUESTIONS]})
    counts=summary(records)
    comparison=compare_baseline(base,records,provenance)
    comparison["baseline_sha256"]=sha_file(baseline)
    # A formatting success or unanimous restricted answer is not factuality evidence.
    gate={"all_votes_valid":counts["valid_votes"]==counts["votes"] and counts["votes"]>0,
          "at_least_one_proposal":counts["pending_review"]>0,
          "same_rendered_png_bytes":comparison["same_rendered_png_bytes"],
          "clinical_validation":False,"human_review_required":True}
    report={"schema_version":PROTOCOL,"status":"review_required","provenance":provenance,
            "review_required":True,"clinical_validation":False,"warning":vlm.WARNING,
            "selection":"same fixed Phase 8.2 slices and questions","records":records,"summary":counts,
            "baseline_comparison":comparison,"format_gate":gate}
    write_json(output/"vlm_observations.json",report)
    write_json(output/"review_template.json",{"schema_version":"phase8.2-review-v1",
        "observations_sha256":sha_file(output/"vlm_observations.json"),"reviewer_mode":"research_review",
        "decisions":[{"image":row["image"],"question_id":o["question_id"],"decision":"unreviewed"}
                    for row in records for o in row["observations"] if o["status"]=="pending_review"]})
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","manifest","checkpoint","evaluation","inference","output","baseline"):
        p.add_argument("--"+k,required=True)
    report=run(**vars(p.parse_args()))
    print(json.dumps({k:report[k] for k in ("summary","baseline_comparison","format_gate")},indent=2))

if __name__=="__main__":main()
