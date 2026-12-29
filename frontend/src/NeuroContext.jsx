import {useState} from 'react'
import {human} from './clinical'

const concepts=['headache','seizure','nausea_vomiting','vision_change','weakness','speech_change','cognitive_change','balance_change','sensory_change','drowsiness','other']
const histories=['prior_brain_imaging','prior_brain_biopsy','prior_neurological_exam','past_neurological_condition','family_history','medication','allergy','other']
const presence=['present','absent','unknown','not_assessed']
const sources=['clinician_entered','patient_reported_to_clinician','unknown']
const blankSymptom=()=>({concept:'headache',other_label:null,presence:'unknown',timing:null,severity:'not_assessed',progression:'not_assessed',laterality:'unknown',source:'unknown'})
const blankHistory=()=>({topic:'prior_brain_imaging',status:'unknown',statement:'',timing:null,source:'unknown'})
function Select({label,value,options,onChange}) {
 return <label>{label}<select value={value} onChange={e=>onChange(e.target.value)}>{options.map(x=><option key={x} value={x}>{human(x)}</option>)}</select></label>
}
export default function NeuroContext({before=false,report,onSave,onClear,onRetrieve,modality="brain_mri"}) {
 const ev=report.medical_evidence
 const saved=report.clinical_context?.input
 const summary=report.clinical_context?.summary
 const [age,setAge]=useState(saved?.age??''),[concern,setConcern]=useState(saved?.presenting_concern??'')
 const [symptoms,setSymptoms]=useState(saved?.symptoms??[]),[history,setHistory]=useState(saved?.history??[])
 const [confirmed,setConfirmed]=useState(false)
 const [editing,setEditing]=useState(!saved),[clearing,setClearing]=useState(false)
 const invalid=report.clinical_context?.status==='stored_context_invalid'
 const canSave=Boolean(age!==''||concern.trim()||symptoms.length||history.length)
 function update(setter,i,patch){setConfirmed(false);setter(old=>old.map((r,j)=>j===i?{...r,...patch}:r))}
 function change(setter,value){setConfirmed(false);setter(value)}
 function submit(e){
  e.preventDefault()
  if(!confirmed||!canSave||invalid)return
  onSave({case_id:report.research_case_id,data_mode:'synthetic',modality,image_case_relation:'synthetic_unlinked',reviewed_context:true,reviewer_mode:'synthetic_demo',
   age:age===''?null:Number(age),presenting_concern:concern.trim()||null,
   symptoms:symptoms.map(s=>({...s,other_label:s.concept==='other'?s.other_label?.trim()||null:null,timing:s.timing?.trim()||null})),
   history:history.map(h=>({...h,statement:h.statement.trim(),timing:h.timing?.trim()||null})),
   expected_revision:report.neurological_revision??null},...(e.nativeEvent?.submitter?.value==="retrieve"?[true]:[]))
 }
 return <>
  <section className="panel"><h2>Neurological clinical context</h2>
  <p className="context-guide">{saved?'Review the saved fictional history. Changes invalidate previous evidence.':'Optional: add fictional symptoms, confirm your review, then retrieve sources for symptoms marked present.'} Your entries cannot change the image result.</p>
   <p className="notice">Fictional adult context only. It is not linked to the MRI subject. Do not enter identifying or real patient information. The image estimate does not change with symptoms.</p>
   {invalid&&<p className="notice" role="alert">Stored context failed integrity checks. The original MRI report is still available; do not overwrite the damaged context.</p>}
   {saved&&<div className="neuro-saved"><p><strong>Confirmed synthetic context</strong> · Age: {saved.age??'Not provided'}</p>{saved.presenting_concern&&<p>{saved.presenting_concern}</p>}
    {saved.symptoms.length>0&&<div className="table-scroll"><table><thead><tr><th>Symptom</th><th>Presence</th><th>Timing</th><th>Severity / progression</th><th>Side / source</th></tr></thead><tbody>{saved.symptoms.map((s,i)=><tr key={i}><td>{s.other_label||human(s.concept)}</td><td>{human(s.presence)}</td><td>{s.timing||'—'}</td><td>{human(s.severity)} / {human(s.progression)}</td><td>{human(s.laterality)} / {human(s.source)}</td></tr>)}</tbody></table></div>}
    {saved.history.length>0&&<div className="table-scroll"><table><thead><tr><th>History</th><th>Status</th><th>Statement / timing</th><th>Source</th></tr></thead><tbody>{saved.history.map((h,i)=><tr key={i}><td>{human(h.topic)}</td><td>{human(h.status)}</td><td>{h.statement}{h.timing?' · '+h.timing:''}</td><td>{human(h.source)}</td></tr>)}</tbody></table></div>}
    {summary&&<><p><strong>Symptom inventory:</strong> {summary.symptom_counts.present} present · {summary.symptom_counts.absent} absent · {summary.symptom_counts.unknown} unknown · {summary.symptom_counts.not_assessed} not assessed.</p><p><strong>History inventory:</strong> {Object.values(summary.history_counts).reduce((a,b)=>a+b,0)} entries.</p><p className="mini">{summary.warning}</p></>}
    {!editing&&<div className="actions left neuro-edit"><button className="secondary" onClick={()=>setEditing(true)}>Edit neurological context</button><button className="danger" onClick={()=>setClearing(true)}>Remove context only</button></div>}
    {clearing&&<div className="notice neuro-edit">Remove the saved fictional context? The original image report and saved visualizations will remain.<div className="actions left"><button className="secondary" onClick={()=>setClearing(false)}>Cancel removal</button><button className="danger" onClick={()=>onClear({case_id:report.research_case_id,expected_revision:report.neurological_revision})}>Confirm remove context</button></div></div>}</div>}
   {editing&&!invalid&&<form className="neuro-form" onSubmit={submit}>
    <div className="field-grid"><label>Fictional adult age (optional)<input type="number" min="18" max="120" step="1" value={age} onChange={e=>change(setAge,e.target.value)}/></label>
     <label>Presenting concern (optional)<textarea maxLength={500} value={concern} onChange={e=>change(setConcern,e.target.value)}/></label></div>
    <div className="row between"><h3>Symptoms</h3><button type="button" className="secondary" disabled={symptoms.length>=20} onClick={()=>change(setSymptoms,[...symptoms,blankSymptom()])}>Add neurological symptom</button></div>
    {symptoms.map((s,i)=><div className="neuro-row" key={i}>
     <div className="field-grid"><Select label={'Symptom '+(i+1)} value={s.concept} options={concepts} onChange={v=>update(setSymptoms,i,{concept:v,other_label:v==='other'?'':null})}/>
     {s.concept==='other'&&<label>Other symptom label<input required maxLength={120} value={s.other_label||''} onChange={e=>update(setSymptoms,i,{other_label:e.target.value})}/></label>}
     <Select label="Presence" value={s.presence} options={presence} onChange={v=>update(setSymptoms,i,v==='present'?{presence:v}:{presence:v,timing:null,severity:'not_assessed',progression:'not_assessed',laterality:'unknown'})}/>
     {s.presence==='present'&&<><label>Relative timing<input maxLength={120} placeholder="e.g. 2 weeks" value={s.timing||''} onChange={e=>update(setSymptoms,i,{timing:e.target.value})}/></label>
     <Select label="Severity" value={s.severity} options={['mild','moderate','severe','unknown','not_assessed']} onChange={v=>update(setSymptoms,i,{severity:v})}/>
     <Select label="Progression" value={s.progression} options={['improving','stable','worsening','unknown','not_assessed']} onChange={v=>update(setSymptoms,i,{progression:v})}/>
     <Select label="Laterality" value={s.laterality} options={['left','right','bilateral','unknown','not_applicable']} onChange={v=>update(setSymptoms,i,{laterality:v})}/></>}
     <Select label="Source" value={s.source} options={sources} onChange={v=>update(setSymptoms,i,{source:v})}/></div>
     <button type="button" className="secondary" onClick={()=>change(setSymptoms,symptoms.filter((_,j)=>i!==j))}>Remove symptom {i+1}</button></div>)}
    <div className="row between"><h3>Clinical history</h3><button type="button" className="secondary" disabled={history.length>=20} onClick={()=>change(setHistory,[...history,blankHistory()])}>Add history entry</button></div>
    {history.map((h,i)=><div key={i} className="neuro-row"><div className="field-grid">
     <Select label={'History topic '+(i+1)} value={h.topic} options={histories} onChange={v=>update(setHistory,i,{topic:v})}/>
     <Select label="History status" value={h.status} options={presence} onChange={v=>update(setHistory,i,{status:v})}/>
     <label>History statement<textarea required maxLength={500} value={h.statement} onChange={e=>update(setHistory,i,{statement:e.target.value})}/></label>
     <label>Relative history timing<input maxLength={120} value={h.timing||''} onChange={e=>update(setHistory,i,{timing:e.target.value})}/></label>
     <Select label="History source" value={h.source} options={sources} onChange={v=>update(setHistory,i,{source:v})}/></div>
     <button type="button" className="secondary" onClick={()=>change(setHistory,history.filter((_,j)=>i!==j))}>Remove history {i+1}</button></div>)}
    <p className="mini">Unlisted symptoms are not assumed absent. Free text is retained, not interpreted. Resolve duplicate or contradictory entries before confirmation.</p>
    <label className="check"><input type="checkbox" checked={confirmed} onChange={e=>setConfirmed(e.target.checked)}/> I reviewed these fictional entries and confirm they are unrelated to the MRI subject.</label>
    <div className="actions left"><button className="primary" type="submit" disabled={!confirmed||!canSave}>{before?'Analyze with symptoms':'Confirm and save context'}</button><button className="secondary" type="submit" value="retrieve" disabled={!confirmed||!canSave}>{before?'Analyze and retrieve evidence':'Save context and retrieve evidence'}</button>{saved&&<button type="button" className="secondary" onClick={()=>{setAge(saved.age??'');setConcern(saved.presenting_concern??'');setSymptoms(saved.symptoms);setHistory(saved.history);setConfirmed(false);setEditing(false)}}>Cancel edit</button>}</div>
   </form>}
  </section>
  {!before&&<section className="panel"><h2>Medical evidence</h2>
  <p className="context-guide">{!saved?'Confirm the context first to enable source lookup.':ev?.summary?'Check the linked sources for each matched symptom. A missing match does not rule out a condition.':'Retrieve supporting references for the current revision.'}</p>
   <p className="mini">General educational evidence from a local curated corpus. Only confirmed present structured topics are queried; no MRI pixels or free text enter retrieval. No diagnosis or treatment recommendation.</p>
   {!saved||invalid?<p className="muted">Confirm valid neurological context first.</p>:editing?<p className="muted">Save or cancel the edit before retrieving or viewing evidence.</p>:<>
    <div className="actions left neuro-edit"><button className="primary" onClick={()=>onRetrieve({case_id:report.research_case_id,expected_revision:report.neurological_revision})}>Retrieve neurological evidence</button></div>
    <p><strong>Status:</strong> {human(ev?.status||'ready_for_retrieval')}</p>
    {ev?.warning&&<p className="notice">{ev.warning}</p>}
    {ev?.summary&&<><p>{ev.summary.topics_with_matches} of {ev.summary.present_topics} present topics matched · {ev.summary.not_queried_count} non-present entries skipped.</p><p className="mini">Corpus: {ev.corpus_version} · Retrieved: {ev.as_of} · Clinical review required.</p></>}
    {ev?.topics?.map((row,i)=><div className={row.matches.length?"neuro-row":"neuro-skipped"} key={i}><h3>{human(row.topic)} <span className="mini">· {human(row.kind)} · {human(row.status)}</span></h3>
     {row.matches.map(m=><div className="neuro-evidence" key={m.passage_id}><strong>{m.heading}</strong><p>{m.paraphrase}</p><p className="mini">{m.source.publisher} · <a href={m.source.url} target="_blank" rel="noopener noreferrer">{m.source.title}</a> · {m.passage_id}</p><details className="no-print"><summary>Source verification details</summary><p className="mini">Checked: {m.source.retrieved_on||"Not supplied"} · {human(m.source.review_state)}</p></details></div>)}
     </div>)}
   </>}
  </section>}
 </>
}
