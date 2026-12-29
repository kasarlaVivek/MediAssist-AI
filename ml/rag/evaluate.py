"""Repeatable small synthetic benchmark; compares ungated lexical vs gated lexical."""
from datetime import date
from ml.clinical.service import prepare_case, confirm_case
from .core import (ROOT, digest, read_json, retrieve_topic, run_assessment,
                   verify_index, CORPUS_SHA256)

BENCHMARK_PATH = ROOT/"examples"/"phase4_4"/"evaluation_cases.json"
EVALUATION_DATE = date(2026,12,24)

def fixture(example):
    draft = prepare_case({"data_mode":"synthetic","case_id":"SYN-"+example["id"],
                          "modality":"clinical_context_only","image_case_relation":"no_image",
                          "symptom_notes":[{"text":n,"source":"clinician_entered"} for n in example["notes"]],
                          "history":example["history"]})
    review = {"draft_id":draft["draft_id"],"reviewed_context":True,"reviewer_mode":"synthetic_demo",
              "decisions":[{"candidate_id":r["candidate_id"],
                            "action":"accept" if r["candidate"] is not None else "unresolved"}
                           for r in draft["candidates"]]}
    return confirm_case(draft,review),draft,review

def metrics(rows,k):
    positives = [r for r in rows if r["relevant_passages"]]
    negatives = [r for r in rows if not r["relevant_passages"]]
    def mean(values):
        return sum(values)/len(values) if values else None
    return {"positive_queries":len(positives),"no_evidence_queries":len(negatives),
            "recall_at_k":mean([len(set(r["hits"])&set(r["relevant_passages"]))/len(r["relevant_passages"]) for r in positives]),
            "precision_at_k":mean([len(set(r["hits"])&set(r["relevant_passages"]))/k for r in positives]),
            "precision_among_returned":mean([len(set(r["hits"])&set(r["relevant_passages"]))/len(r["hits"]) if r["hits"] else 0 for r in positives]),
            "mrr_at_k":mean([next((1/i for i,p in enumerate(r["hits"],1) if p in r["relevant_passages"]),0) for r in positives]),
            "no_evidence_abstention_rate":mean([int(not r["hits"]) for r in negatives])}

def evaluate_release(corpus,index,k=3):
    verify_index(corpus,index)
    if digest(corpus)!=CORPUS_SHA256:
        raise ValueError("Unapproved corpus.")
    bench=read_json(BENCHMARK_PATH)
    ids={p["passage_id"]:p for p in corpus["passages"]}
    sources={s["source_id"]:s for s in corpus["sources"]}
    methods={"ungated_bm25":[],"topic_gated_bm25":[]}
    valid=total=0
    for example in bench["cases"]:
        c,d,r=fixture(example)
        topics=[t["concept"] for t in c["retrieval_context"]["symptom_terms"]]+c["retrieval_context"]["history_topics"]
        if topics != ([example["expected_topic"]] if example["expected_topic"] else []):
            raise ValueError("Unexpected intake benchmark output.")
        assessment=run_assessment(c,d,r,corpus,index,k,EVALUATION_DATE)
        baseline=retrieve_topic(corpus,index,topics[0],k,EVALUATION_DATE,False)["matches"] if topics else []
        gated=[h for row in assessment["topic_results"] for h in row["matches"]]
        for method,hits in (("ungated_bm25",baseline),("topic_gated_bm25",gated)):
            methods[method].append({"id":example["id"],"topic":example["expected_topic"],"relevant_passages":example["relevant_passages"],"hits":[h["passage_id"] for h in hits]})
        cards={card["citation_id"]:card for card in assessment["evidence_cards"]}
        for section in assessment["grounded_report"]["sections"]:
            for statement in section["statements"]:
                total+=1
                ref=statement["citation_ids"][0]
                if ref in ids and ref in cards:
                    p=ids[ref]; s=sources[p["source_id"]]; card=cards[ref]
                    valid+=int(statement["citation_ids"]==[ref] and statement["text"]==p["paraphrase"]==card["summary"] and card["url"]==s["url"] and card["section"]==p["section"] and card["passage_sha256"]==digest(p))
    return {"status":"benchmark_completed","evaluation_date":EVALUATION_DATE.isoformat(),"k":k,
            "cases":len(bench["cases"]),"benchmark_sha256":digest(bench),"corpus_sha256":digest(corpus),
            "methods":{m:{"metrics":metrics(rows,k),"queries":rows} for m,rows in methods.items()},
            "citation_integrity":{"valid_statements":valid,"total_statements":total,"rate":valid/total if total else None},
            "limitations":[bench["annotation"],"Fixed snapshot date for reproducibility; actual retrieval enforces current snapshot-age policy.",
                           "Citation integrity verifies identical curated paraphrases and source metadata, not clinical accuracy or independent claim support.",
                           "Precision@k counts missing slots as non-relevant; recall and MRR use positive cases only."]}
