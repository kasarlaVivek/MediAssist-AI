import {NextSteps} from './Symptoms'
import Guide from './Guide'
import {Findings} from './Studio'
import {useEffect,useState} from 'react'
import {human,concepts,sources,presence,changeSymptom,modalities} from './clinical'
import {readArtifact,reportPath,downloadText} from './api'
import {ReportIdentity,displayReportId} from './ReportIdentity'

export function Status({value}) {
 const okay=['available','answered','reviewed','reviewed_suggestions','retrieved','validated_declared_modality','present_not_loaded','local_corpus_validated','approved_artifacts_present'].includes(value)
 const attention=/rejected|failed|missing|unavailable|uncertain|unresolved|partial|review_required|withheld|abstain|conflict|manual_review/.test(value||'')
 return <span className={'status '+(okay?'ok':attention?'attention':'neutral')}>{human(value)}</span>
}
export function Select({label,value,options,onChange,disabled=false}) {
 return <label>{label}<select aria-label={label} value={value??''} onChange={e=>onChange(e.target.value)} disabled={disabled}>{options.map(o=><option key={typeof o==='string'?o:o.value} value={typeof o==='string'?o:o.value}>{typeof o==='string'?human(o):o.label}</option>)}</select></label>
}
export function Field({label,value,onChange,...props}) {
 return <label>{label}<input value={value??''} onChange={e=>onChange(e.target.value)} {...props}/></label>
}
export function SymptomFields({value,onChange}) {
 const set=(key,v)=>onChange(changeSymptom(value,key,v))
 const absent=value.presence==='absent'
 return <div className="field-grid">
 <Select label="Symptom" options={concepts} value={value.concept} onChange={v=>set('concept',v)}/>
 {value.concept==='other'&&<Field label="Other symptom label" maxLength={120} value={value.other_label} onChange={v=>set('other_label',v)}/>}
 <Select label="Presence" options={presence} value={value.presence} onChange={v=>set('presence',v)}/>
 <Select label="Site" options={['breast','axilla','general','other','unknown']} value={value.site} onChange={v=>set('site',v)}/>
 <Select label="Laterality" options={['left','right','bilateral','unknown','not_applicable']} value={value.laterality} disabled={value.site==='general'} onChange={v=>set('laterality',v)}/>
 <Field label="Relative onset" value={value.onset} maxLength={120} disabled={absent} onChange={v=>set('onset',v||null)}/>
 <Field label="Duration (number)" type="number" min={1} max={10000} disabled={absent} value={value.duration?.value} onChange={v=>set('duration',v?{value:Number(v),unit:value.duration?.unit||'weeks'}:null)}/>
 <Select label="Duration unit" options={['hours','days','weeks','months','years']} value={value.duration?.unit||'weeks'} disabled={!value.duration||absent} onChange={v=>set('duration',{...value.duration,unit:v})}/>
 <Select label="Severity" options={['mild','moderate','severe','unknown','not_assessed']} value={value.severity} disabled={absent} onChange={v=>set('severity',v)}/>
 <Select label="Progression" options={['improving','stable','worsening','unknown','not_assessed']} value={value.progression} disabled={absent} onChange={v=>set('progression',v)}/>
 <Select label="Source" options={sources} value={value.source} onChange={v=>set('source',v)}/>
 </div>
}
export function ArtifactInput({label,onChange,artifact,optional=true,validated=false}) {
 const [error,setError]=useState('')
 return <div className="upload-small"><label>{label} {optional&&<small>(optional)</small>}<input type="file" accept=".json,application/json" onChange={async e=>{const f=e.target.files?.[0];e.target.value='';if(!f)return;onChange(null);setError('');try{onChange(await readArtifact(f))}catch(err){setError(err.message)}}}/></label>
 {artifact&&<div className="row between"><span className="mini">{validated?'JSON validated · review queue ready':'JSON loaded · server validation pending'}</span><button className="text-button" onClick={()=>onChange(null)}>Remove</button></div>}
 {error&&<p role="alert" className="error">{error}</p>}</div>
}
export function ImagePreview({file}) {
 const [url,setUrl]=useState('')
 useEffect(()=>{if(!file)return;const u=URL.createObjectURL(file);setUrl(u);return()=>URL.revokeObjectURL(u)},[file])
 return file&&url?<img className="image-preview" src={url} alt="Selected research specimen preview"/>:null
}
export function Heatmap({api,id,kind,label}) {
 const [state,setState]=useState({loading:true})
 useEffect(()=>{let active=true,url;setState({loading:true});api(reportPath(id)+'/artifacts/'+kind,'GET',undefined,'blob').then(blob=>{if(active){url=URL.createObjectURL(blob);setState({url})}}).catch(e=>{if(active)setState({error:e.message})});return()=>{active=false;if(url)URL.revokeObjectURL(url)}},[api,id,kind])
 return <div className="heatmap"><h4>{label}</h4>{state.loading?<p className="muted">Loading visualization…</p>:state.error?<p role="alert" className="error">{state.error}</p>:<><img src={state.url} alt={label}/><a className="text-button" href={state.url} download={kind+'.png'}>Download PNG</a></>}</div>
}
export function ModelCards({models}) {
 return <div className="model-grid">{modalities.filter(m=>m.id!=='clinical_context_only').map(m=><div className={'model-card '+(!m.supported?'upcoming':'')} key={m.id}><div className="row between"><strong>{m.name}</strong><span className={'dot '+(m.supported?'active':'')}/></div><p>{m.type}</p><Status value={m.supported?(models?.classifier?.checkpoint_status==='present_not_loaded'?'present_not_loaded':'missing'):'planned'}/></div>)}<div className="model-card"><div className="row between"><strong>Brain glioma</strong><span className={'dot '+(models?.phase85_mri?.checkpoint_status==='approved_artifacts_present'?'active':'')}/></div><p>Four-sequence MRI · U-Net</p><Status value={models?.phase85_mri?.checkpoint_status||'unavailable'}/></div></div>
}
function safeLink(url){try{const u=new URL(url);return u.protocol==='https:'&&!u.username&&!u.password&&['www.cancer.gov','cancer.gov'].includes(u.hostname)?u.href:null}catch{return null}}
export function Evidence({evidence}) {
 return <><div className="row between"><h3>Medical evidence</h3><Status value={evidence?.status}/></div>
 <p className="muted">General educational evidence, not a patient-specific diagnosis or care recommendation.</p>
 {(evidence?.topic_results||[]).map(t=><div className="row between topic" key={t.topic}><span>{human(t.topic)}</span><Status value={t.status}/></div>)}
 {(evidence?.evidence_cards||[]).map(card=><article className="evidence-card" key={card.citation_id}><div className="row between"><span className="ref">{card.citation_id}</span><small>{card.publisher}</small></div><h4>{card.heading}</h4><p>{card.summary}</p><small>{card.title} · {card.published_or_updated} · {card.jurisdiction}</small>{safeLink(card.url)&&<a href={safeLink(card.url)} target="_blank" rel="noopener noreferrer">Open source ↗</a>}</article>)}
 {!evidence?.evidence_cards?.length&&<p className="muted">No evidence cards returned.</p>}
 {evidence?.context_review_flags&&<details><summary>Evidence review flags</summary><dl>{Object.entries(evidence.context_review_flags).map(([k,v])=><div key={k}><dt>{human(k)}</dt><dd>{Array.isArray(v)?v.join(', ')||'None':String(v)}</dd></div>)}</dl></details>}
 </>
}
export function Report({report,api,id,raw,created}) {
 const img=report.image_analysis||{}, classifier=img.classifier||{}, clinical=report.clinical_analysis||{}, llm=report.llm_symptom_analysis||{}, review=report.review||{}, c=clinical.context||{}, scores=classifier.model_scores||{}
 return <div className="report print-report">
 <section className="panel"><div className="row between wrap"><div><p className="eyebrow">Assessment result</p><h2>Breast / clinical research assessment</h2><ReportIdentity report={report} id={id} workflow="breast_research"/></div><div className="actions no-print"><button className="secondary" onClick={()=>downloadText(raw,displayReportId(report,id,'breast_research')+'.json')}>Download report JSON</button><button className="secondary" onClick={()=>window.print()}>Print report</button></div></div><Status value={report.status}/><p className="notice">Professional review required · {human(report.pairing_status)}. Research outputs only; no fused diagnosis or clinical probability.</p>{created&&<button className="text-button" onClick={()=>downloadText(created,'api_result-'+id+'.json')}>Download API result JSON</button>}</section>
 <Findings report={report}/>
 <div className="report-grid"><section className="panel"><div className="row between"><h3>Image classifier</h3><Guide compact api={api} start={3} label="Explain classification and model scores"/><Status value={classifier.status}/></div>
 {classifier.status==='available'?<><p className="prediction-label">Experimental model finding · patch classification</p><h2 className="prediction">{human(classifier.experimental_prediction)}</h2><p className="muted">Review output: {human(classifier.review_output)} · Epoch {classifier.checkpoint_epoch}</p>{Object.entries(scores).map(([k,v])=><div className="score" key={k}><div className="row between"><strong>{human(k)}</strong><strong>{(v*100).toFixed(2)}%</strong></div><div className="track"><div className={k==='malignant'?'amber-bar':'teal-bar'} style={{width:Math.max(0,Math.min(100,v*100))+'%'}}/></div></div>)}<p className="muted">Uncalibrated model scores, not diagnostic probabilities.</p><Status value={classifier.uncertainty?.status}/></>:<p>Classifier output not available.</p>}
 <details><summary>Input and provenance</summary><dl><div><dt>Input</dt><dd>{human(img.input?.status)}</dd></div><div><dt>Declared modality</dt><dd>{human(report.declared_image_modality)}</dd></div><div><dt>Image size</dt><dd>{img.input?.image_size?.join(' × ')||'Not supplied'}</dd></div><div><dt>Image SHA-256</dt><dd className="hash">{img.input?.image_sha256||'Not supplied'}</dd></div><div><dt>Checkpoint SHA-256</dt><dd className="hash">{classifier.checkpoint_sha256||'Not supplied'}</dd></div></dl></details></section>
 <section className="panel"><div className="row between"><h3>MedGemma observations</h3><Status value={img.vlm?.status}/></div>{(img.vlm?.observations||[]).map((v,i)=><p key={i}>{v}</p>)}<p className="muted">{img.vlm?.model?.model_id||'No imported VLM result'}</p><p className="notice">{img.vlm?.warning||'VLM results require an existing GPU bundle for the exact image.'}</p></section></div>
 <section className="panel"><div className="row between"><h3>Explainability</h3><Status value={img.gradcam?.status}/></div><p className="muted">Grad-CAM illustrates coarse class evidence, not tumor boundaries.</p>{img.gradcam?.status==='available'&&<><Heatmap api={api} id={id} kind="gradcam-comparison" label="Grad-CAM comparison"/><Heatmap api={api} id={id} kind="gradcam-overlay" label="Aligned original overlay"/></>}</section>
 <div className="report-grid"><section className="panel"><div className="row between"><h3>Clinical context</h3><Status value={clinical.status}/></div>
 {c.presenting_concern&&<p>{c.presenting_concern}</p>}<p className="muted">Fictional age: {c.age??'Not supplied'}</p>
 {(c.symptoms||[]).map(s=><div className="row between topic" key={s.candidate_id}><div><strong>{human(s.symptom.concept)}</strong><small className="block">{[s.symptom.laterality,s.symptom.duration&&s.symptom.duration.value+' '+s.symptom.duration.unit,s.symptom.severity,s.symptom.progression].filter(Boolean).map(human).join(' · ')}</small></div><Status value={s.symptom.presence}/></div>)}
 <h4>History</h4>{(c.history||[]).map((h,i)=><div key={i} className="topic"><Status value={h.status}/> <strong>{human(h.topic)}</strong><p>{h.statement}</p></div>)}
 <details><summary>Saved model suggestions for this demo</summary><Status value={llm.status}/>{(llm.proposal_links||[]).map(p=><p className="mini" key={p.candidate_id}>{p.candidate_id} ← {p.original_note_id} · {human(p.review_tier)}</p>)}</details></section>
 <section className="panel"><h3>Review findings</h3>{(review.flags||[]).map(f=><p className="notice" key={f}>{human(f)}</p>)}<h4>Unresolved candidates</h4>{(review.unresolved_candidates||[]).map(u=><p key={u.candidate_id}>{u.candidate_id} — {human(u.reason)}</p>)}<p>Symptom conflicts: {review.symptom_conflicts?.length??0} · History conflicts: {review.history_conflicts?.length??0}</p>{review.missing_fields?.length>0&&<p>Missing: {review.missing_fields.map(human).join(', ')}</p>}<p className="muted">Final clinical interpretation: not generated.</p></section></div>
 <section className="panel"><Evidence evidence={report.medical_evidence}/></section>
 <NextSteps report={report}/><details className="panel"><summary>Limitations</summary><p>{report.warning}</p><ul>{(report.limitations||[]).map(x=><li key={x}>{x}</li>)}</ul></details>
 </div>
}
