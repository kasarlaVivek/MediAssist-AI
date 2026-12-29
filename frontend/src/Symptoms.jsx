import {useState,useEffect,useRef} from 'react'
import guide from './guidance.json'
import {downloadText} from './api'

const priority=['emergency','urgent','appointment']
const title={emergency:'Call local emergency services now',urgent:'Seek urgent medical advice today',appointment:'Arrange a clinical review'}
const duration={unknown:'Not sure',today:'Started today',days:'Several days',weeks:'Weeks or longer'}
const course={unknown:'Not sure',same:'About the same',better:'Improving',worse:'Getting worse',recurring:'Keeps returning'}

export function guidanceFor(selected){
 return [...new Set(selected)].map(k=>guide.questions[k]).filter(Boolean)
  .map(([,label,id,level,text])=>({label,level,text,source:guide.sources[id]}))
  .sort((a,b)=>priority.indexOf(a.level)-priority.indexOf(b.level))
}
function Sources({items}){
 return <div className="source-links">{[...new Map(items.map(x=>x.source))].map(([name,url])=>
  <a href={url} target="_blank" rel="noreferrer" key={url}>NHS · {name} ↗</a>)}</div>
}
function Guidance({items}){
 if(!items.length)return null
 const emergency=items[0].level==='emergency'
 return <div className={'guidance '+items[0].level}>
  <h3>{title[items[0].level]}</h3>
  {items.filter(x=>!emergency||x.level==='emergency').map(x=><p key={x.label}><strong>{x.label}</strong> — {x.text}</p>)}
  {emergency&&items.some(x=>x.level!=='emergency')&&<p>Other selections: {items.filter(x=>x.level!=='emergency').map(x=>x.label).join(', ')}</p>}
  <Sources items={items}/>
 </div>
}
function Safety(){
 return <aside className="safety"><strong>When to get emergency help</strong>
 <p>Call local emergency services now for sudden weakness, face droop, trouble speaking, a sudden extremely painful headache or a first seizure. Stroke signs need emergency help even if they recently stopped. Do not wait for an app result.</p>
 <Sources items={guidanceFor(['sudden','severe','first_fit'])}/></aside>
}

export function NextSteps({report}){
 const breast=!report.segmentation&&!report.classifier
 const symptoms=breast?report.clinical_analysis?.context?.symptoms?.map(x=>x.symptom):report.clinical_context?.input?.symptoms
 const present=(symptoms||[]).filter(x=>x?.presence==='present').map(x=>x.concept)
 const related=present.map(x=>({axillary_lump:'breast_lump',nipple_change:'breast_skin_change'})[x]||x)
 if(present.includes('headache')){
  if(present.some(x=>['weakness','seizure'].includes(x)))related.push('severe')
  if(present.includes('vision_change'))related.push('vomiting')
 }
 if(present.includes('breast_pain')&&present.includes('fever'))related.push('shivering')
 const items=guidanceFor(related)
 return <section className="panel steps12">
  <h3>What to do with this result</h3>
  <p>{breast?!report.image_analysis?.classifier?.experimental_prediction?'Clinical notes alone cannot establish a diagnosis. Discuss new changes with a clinician.':'This result describes the submitted tissue sample. Have new breast changes evaluated even if a patch is classified as benign.':'These brain models cannot determine whether a person has a tumor. A qualified clinician needs to review the full scan and symptoms.'}</p>
  {breast?<Sources items={guidanceFor(['breast_lump'])}/>:<Safety/>}
  {items.length>0&&<><p>General references for the confirmed fictional entries. Image scores did not select these sources.</p><Guidance items={items}/></>}
  <p className="mini">This is not a complete symptom check. An unlisted symptom or missing match does not mean it is safe to wait.</p>
 </section>
}

export function SymptomReport({report}){
 const a=report.answers
 return <section className="panel print-report">
  <p className="eyebrow">Symptom assessment · {report.report_id?'Fictional case':'Browser only'}</p>
  <h2>{a.topic==='neuro'?'Neurological symptoms':'Breast changes'}</h2>
  {report.report_id&&<p className="report-id">{report.report_id}</p>}
  <p>{duration[a.duration]} · {course[a.course]}</p>
  <Guidance items={report.guidance}/>
  {report.guidance[0]?.level!=='emergency'&&<><h3>Prepare for a conversation with a clinician</h3>
  <p>Note when this started, how often it happens, what has changed and any medicines you take. {a.course==='worse'?'Tell the clinician that symptoms are worsening. ':''}If symptoms are severe, rapidly worsening or worrying, seek urgent medical help.</p></>}
  <p className="notice">This guide matches selected topics to educational references. It cannot diagnose a cause, rule out cancer or assess every emergency. No image model was used.</p>
  <div className="actions left no-print"><button className="secondary" onClick={()=>window.print()}>Print or save PDF</button>
  {report.report_id&&<button className="secondary" onClick={()=>downloadText(JSON.stringify(report,null,2),report.report_id+'.json')}>Export JSON</button>}</div>
 </section>
}

export default function Symptoms({api,back}){
 const [topic,setTopic]=useState(''),[selected,setSelected]=useState([]),[time,setTime]=useState('unknown'),[trend,setTrend]=useState('unknown')
 const [result,setResult]=useState(null),[confirmed,setConfirmed]=useState(false),[saving,setSaving]=useState(false),[error,setError]=useState('')
 const items=guidanceFor(selected)
 const alertRef=useRef(null)
 const priorityLevel=items[0]?.level
 useEffect(()=>{
  if(priorityLevel==='emergency'||priorityLevel==='urgent')alertRef.current?.scrollIntoView?.({block:'nearest'})
 },[priorityLevel,result])
 function choose(next){setTopic(next);setSelected([]);setTime('unknown');setTrend('unknown');setConfirmed(false);setError('');setResult(null)}
 function toggle(k){
  setSelected(old=>old.includes(k)?old.filter(id=>id!==k&&guide.questions[id][5]!==k):[...old,k])
 }
 const answers={topic,selected,duration:time,course:trend}
 async function save(){
  setSaving(true);setError('')
  try{setResult((await api('/api/v1/symptoms/assessments','POST',{...answers,fictional:true})).value)}
  catch(e){setError(e.message)}finally{setSaving(false)}
 }
 return <div className="symptom-page">
  <div className="row between no-print"><button className="text-button" onClick={back}>← Services</button>
  {topic&&<button className="secondary" disabled={saving} onClick={()=>choose('')}>Clear answers</button>}</div>
  {topic!=='breast'&&priorityLevel!=='emergency'&&<Safety/>}
  {result?<><SymptomReport report={result}/>
   {!api&&<p className="no-print">Your answers are private. Print or save a PDF to keep a copy.</p>}
   {api&&!result.report_id&&<div className="panel no-print"><label className="check"><input type="checkbox" checked={confirmed} onChange={e=>setConfirmed(e.target.checked)}/>These answers describe a fictional demonstration. Save this example to my reports.</label>
    <button className="primary" disabled={!confirmed||saving} onClick={save}>Save fictional example</button></div>}
   {result.report_id&&<p role="status">Saved in My reports.</p>}
   {error&&<p role="alert">{error}</p>}
   {!result.report_id&&<button className="secondary no-print" disabled={saving} onClick={()=>{setConfirmed(false);setResult(null)}}>Edit answers</button>}
  </>:<section className="panel">
   <h2>Choose a symptom group</h2>
   <p>For adults. This guide cannot check every emergency. {api?'Only confirmed fictional examples can be saved.':'Answers stay in this tab.'}</p>
   <div className="row wrap">{[['breast','Breast changes'],['neuro','Neurological symptoms']].map(([id,name])=><button key={id} className={topic===id?'primary':'secondary'} aria-pressed={topic===id} onClick={()=>{if(topic!==id)choose(id)}}>{name}</button>)}</div>
   {topic&&<>
    <h3>Select all that apply</h3>
    {Object.entries(guide.questions).filter(([,q])=>q[0]===topic&&(!q[5]||selected.includes(q[5]))).map(([id,q])=>
     <label className={'check symptom-choice '+(q[5]?'followup':'')} key={id}><input type="checkbox" checked={selected.includes(id)} onChange={()=>toggle(id)}/>{q[1]}</label>)}
    <div ref={alertRef} aria-live="assertive">{items.length>0&&items[0].level!=='appointment'&&<Guidance items={items.filter(x=>x.level===items[0].level)}/>}</div>
    {items[0]?.level!=='emergency'&&<div className="field-grid">{[['When did this start?',duration,time,setTime],['How is it changing?',course,trend,setTrend]].map(([label,opts,value,set])=><label key={label}>{label}<select value={value} onChange={e=>set(e.target.value)}>{Object.entries(opts).map(([v,name])=><option key={v} value={v}>{name}</option>)}</select></label>)}</div>}
    <p>For symptoms outside this list, seek advice from a healthcare professional. If you may be having an emergency, call local emergency services.</p>
    <button className="primary" disabled={!selected.length} onClick={()=>setResult({answers,guidance:items})}>Review guidance and sources</button>
   </>}
  </section>}
 </div>
}
