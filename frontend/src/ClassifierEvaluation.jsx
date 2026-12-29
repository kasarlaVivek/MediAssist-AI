export default function ClassifierEvaluation({evaluation:e}){
 if(!e)return null
 const pct=v=>typeof v==='number'?(100*v).toFixed(2)+'%':'Not available'
 return <section className="model-card classifier-evaluation" aria-label="Internal research evaluation">
  <h3>Internal research evaluation</h3>
  <p>Same-source held-out known-tumor cohort; not external clinical validation.</p>
  <dl><div><dt>Patient-level macro F1</dt><dd>{pct(e.patient_macro_f1)} · {e.patient_count} patients</dd></div>
   <div><dt>Slice accuracy</dt><dd>{pct(e.slice_accuracy)} · {e.slice_count} slices</dd></div>
   <div><dt>Review threshold coverage</dt><dd>{pct(e.coverage)} · {e.accepted_slices} accepted slices</dd></div>
   <div><dt>Accuracy among accepted slices</dt><dd>{pct(e.accuracy_among_accepted)}</dd></div></dl>
  <p>Held-out results describe the cohort, not the probability that an individual finding is correct. No tumor-free controls or malignancy labels.</p>
 </section>
}
