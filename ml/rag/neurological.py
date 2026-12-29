"""Phase 9.2: bounded, local, source-linked neurological retrieval.
Only confirmed structured topics drive queries; free text and imaging are excluded.
"""
from datetime import date
from pathlib import Path
from ml.rag import core

CORPUS_PATH=core.ROOT/"examples"/"phase9_2"/"corpus.json"
CORPUS_SHA="27cabe00d291c218b42e7ab36b0c31b290aa9b7bc8cbcb7f1e984a79f14c1651"
QUERIES={
    "headache":"headache headaches","seizure":"seizure seizures","nausea_vomiting":"nausea vomiting",
    "vision_change":"vision visual sight eyesight","weakness":"weakness strength muscle","speech_change":"speech communication",
    "cognitive_change":"cognitive memory thinking cognition","balance_change":"balance coordination walking gait",
    "sensory_change":"sensation sensory","drowsiness":"drowsiness alertness wakefulness",
    "prior_brain_imaging":"MRI imaging CT","prior_brain_biopsy":"biopsy tissue",
    "prior_neurological_exam":"neurological examination"
}
SCHEMA="phase9.2-neuro-evidence-v1"
ALGORITHM=core.ALGORITHM
WARNING="General educational paraphrases for simulated professional review only. They do not establish diagnosis, risk, urgency, treatment, or cause in this fictional case. BM25 scores are retrieval relevance, not medical probabilities."
STATUS_LABELS=("present","absent","unknown","not_assessed")

def corpus():
    c=core.read_json(CORPUS_PATH)
    if core.digest(c)!=CORPUS_SHA or c["schema_version"]!="phase9.2-neurological-corpus-v1":
        raise ValueError("Neurological corpus checksum mismatch.")
    sources={s["source_id"]:s for s in c["sources"]}
    passages={p["passage_id"]:p for p in c["passages"]}
    if len(sources)!=len(c["sources"]) or len(passages)!=len(c["passages"]):
        raise ValueError("Duplicate source or passage IDs.")
    for p in passages.values():
        if p["source_id"] not in sources or not set(p["topics"])<=set(QUERIES):
            raise ValueError("Invalid neurological passage registry.")
    for s in sources.values():
        if core.digest([p for p in c["passages"] if p["source_id"]==s["source_id"]])!=s["passages_sha256"]:
            raise ValueError("Source passage digest mismatch.")
    return c

def retrieve(ctx,as_of=None):
    c=corpus();index=core.build_index(c);today=as_of or date.today()
    sources={s["source_id"]:s for s in c["sources"]};byid={p["passage_id"]:p for p in c["passages"]}
    rows=[]
    for kind,items,key,state in (("symptom",ctx.symptoms,"concept","presence"),("history",ctx.history,"topic","status")):
        for i,item in enumerate(items):
            topic=getattr(item,key);presence=getattr(item,state)
            record={"kind":kind,"row_index":i,"topic":topic,"presence":presence,"matches":[],"withheld_passage_ids":[]}
            if presence!="present":
                record["status"]="not_queried_"+presence
            elif topic not in QUERIES:
                record["status"]="outside_corpus_scope"
            else:
                eligible=[p for p in c["passages"] if topic in p["topics"]]
                disputed=[p for p in eligible if p["review_state"]!="source_checked" or sources[p["source_id"]]["review_state"]!="source_checked_not_clinician_validated"]
                stale=[p for p in eligible if not core.source_current(sources[p["source_id"]],today,c["max_source_age_days"])]
                excluded={p["passage_id"] for p in stale+disputed}
                record["withheld_passage_ids"]=sorted(excluded)
                if disputed:
                    record["status"]="source_review_required"
                else:
                    ranked=core.rank(index,QUERIES[topic],{p["passage_id"] for p in eligible}-excluded,2)
                    for pid,score in ranked:
                        p=byid[pid]
                        record["matches"].append({"passage_id":pid,"bm25_score":score,"heading":p["heading"],"paraphrase":p["paraphrase"],"source":sources[p["source_id"]]})
                    record["status"]=("partial_stale" if stale else "retrieved") if ranked else ("stale_sources" if stale else "no_evidence")
            rows.append(record)
    present=[r for r in rows if r["presence"]=="present"]
    matched=sum(bool(r["matches"]) for r in present)
    complete=sum(r["status"]=="retrieved" for r in present)
    status="no_present_topics" if not present else "retrieved" if complete==len(present) else "partial_evidence" if matched else "no_evidence"
    return {"schema_version":SCHEMA,"status":status,"corpus_version":c["version"],"corpus_sha256":CORPUS_SHA,
            "index_sha256":core.digest(index),"algorithm":ALGORITHM,"as_of":today.isoformat(),
            "topics":rows,"summary":{"present_topics":len(present),"topics_with_matches":matched,
                                       "complete_topics":complete,"not_queried_count":len(rows)-len(present)},
            "clinical_review_required":True,"clinical_validation":False,"warning":WARNING,
            "generation":"deterministic_curated_paraphrase_assembly_no_llm"}
