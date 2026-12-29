import {QuickSymptoms,AssistanceNotice,Suggestion} from './AssistedReview'
import {Services,Welcome} from './Services'
import Symptoms,{SymptomReport} from './Symptoms'
import Guide from './Guide'
import {BeforeAnalysis,attachReviewed} from './BeforeAnalysis'
import {useEffect,useMemo,useState} from 'react'
import {client,API_BASE,rawField,reportPath,imageBase64,encode,downloadText,checkQueueSource} from './api'
import {blankCase,blankSymptom,modalities,sources,presence,categories,topics,human,reviewFor} from './clinical'
import {Status,Select,Field,SymptomFields,ArtifactInput,ImagePreview,ModelCards,Evidence,Report} from './components'
import demo from './syntheticCase.json'
import MriWorkspace from './MriWorkspace'
import BrainClassifierWorkspace from './BrainClassifierWorkspace'
import {displayReportId} from './ReportIdentity'
import ClassifierEvaluation from './ClassifierEvaluation'
import {brainClassifierPath,mriReportPath} from './api'

import {Dashboard,Profiles} from './Studio'
import Examples from './Examples'
const steps=['Case & image','Add symptoms','Review','Assessment']
const endpoint='/api/v1'
function Header({connected,onLock,guest,profile}) {
 return <header className="topbar"><div className="brand"><span className="brand-mark">+</span><div><strong>MediAssist AI</strong><small>Clinical research workspace</small></div></div><div className="row wrap"><span className={'connection '+(connected?'online':'')}><span className="dot"/> {profile?'Private profile':guest?'Visitor session':connected?'API connected':'Research demo'}</span>{connected&&<button className="secondary" onClick={onLock}>{profile?'Sign out':guest?'End visit':'Lock workspace'}</button>}</div></header>
}
export default function App() {
 const [token,setToken]=useState(''),[session,setSession]=useState(null),[error,setError]=useState(''),[busy,setBusy]=useState(false)
 const [personal,setPersonal]=useState(false)
 async function visit(profileKey,service='learn'){
  setBusy(true);setError('');setToken('')
  try{
   const key=(await client('')(profileKey?'/api/v1/profiles/login':'/api/v1/guest','POST',profileKey?{key:profileKey}:undefined)).value.token
   const models=(await client(key)('/api/v1/models')).value
   setSession({token:key,models,guest:true,profile:!!profileKey,service})
  }catch(e){setError(e.message)}finally{setBusy(false)}
 }
 async function connect(e,service){e.preventDefault();setBusy(true);setError('');try{if(token.trim().length<32)throw Error('Enter the operator token (at least 32 characters).');const models=(await client(token.trim())(endpoint+'/models')).value;if(models.phase!==6||models.data_mode!=='synthetic')throw Error('Expected a Phase 6 synthetic research API.');setSession({token:token.trim(),models,service});setToken('')}catch(e){setError(e.message)}finally{setBusy(false)}}
 return <><Header guest={session?.guest} profile={session?.profile} connected={!!session} onLock={()=>{if(session?.guest) client(session.token)('/api/v1/guest','DELETE').catch(()=>{});setSession(null);setToken('');setError('')}}/>{session?<Workspace session={session}/>:personal?<main className="welcome"><h1>Symptom assessment</h1><Symptoms back={()=>setPersonal(false)}/></main>:<Welcome choose={()=>{setToken('');setPersonal(true)}} busy={busy} visit={visit} error={error}>{reports=><>
 <Profiles visit={(key,created)=>visit(key,created?'learn':'reports')} busy={busy} expanded={reports}/>
 <details><summary>Upload research files (operator access)</summary>
 <form className="sign-form" onSubmit={e=>connect(e)}><p className="muted">Use authorized research images only. Never upload patient records.</p><p className="endpoint">{API_BASE}</p><label>Operator token<input type="password" autoComplete="off" spellCheck="false" value={token} onChange={e=>setToken(e.target.value)} required minLength={32}/></label><button className="primary" disabled={busy}>{busy?'Connecting…':'Connect workspace'}</button><p className="mini">Token stays in browser memory only. Lock or refresh to clear the session.</p></form></details></>}</Welcome>}</>
}
function Workspace({session}) {
 const api=useMemo(()=>client(session.token),[session.token])
 const [mode,setMode]=useState(session.service||'upload')
 const sampleFlow=session.guest||mode==='learn'
 const [symptomReport,setSymptomReport]=useState(null)
 const [models,setModels]=useState(session.models),[view,setView]=useState('new'),[step,setStep]=useState(0),[form,setForm]=useState(blankCase),[image,setImage]=useState(null),[vlm,setVlm]=useState(null),[withClinical,setWithClinical]=useState(session.service!=='image'),[consent,setConsent]=useState(false)
 const [assistant,setAssistant]=useState(null),[custom,setCustom]=useState(false)
 const [original,setOriginal]=useState(null),[draft,setDraft]=useState(null),[source,setSource]=useState(null),[proposals,setProposals]=useState(null),[queue,setQueue]=useState(null),[decisions,setDecisions]=useState({}),[confirmed,setConfirmed]=useState(false),[verified,setVerified]=useState(null),[evidence,setEvidence]=useState(null)
 const [busy,setBusy]=useState(''),[error,setError]=useState(''),[result,setResult]=useState(null),[history,setHistory]=useState([]),[deleteId,setDeleteId]=useState(null)
 const [classSelection,setClassSelection]=useState(null),[mriSelection,setMriSelection]=useState(null),[historyFilter,setHistoryFilter]=useState('all'),[historySearch,setHistorySearch]=useState('')
 const set=(k,v)=>setForm(f=>({...f,[k]:v}))
 const clearReview=()=>{setAssistant(null);setOriginal(null);setDraft(null);setSource(null);setProposals(null);setQueue(null);setDecisions({});setConfirmed(false);setVerified(null);setEvidence(null)}
 const reset=()=>{setCustom(false);setForm(blankCase());setImage(null);setVlm(null);setConsent(false);setWithClinical(mode!=='image');clearReview();setResult(null);setStep(0);setView('new');setError('')}
 const operation=async(label,fn)=>{setBusy(label);setError('');try{await fn()}catch(e){setError(e.message||'Operation failed.')}finally{setBusy('')}}
 function changeModality(id){setForm(f=>({...f,modality:id,image_case_relation:id==='clinical_context_only'?'no_image':'synthetic_unlinked'}));setImage(null);setVlm(null);if(id==='clinical_context_only')setWithClinical(true);clearReview()}
 const exactDemoLoaded=JSON.stringify(form)===JSON.stringify(demo)
 function copyDemo(){return JSON.parse(JSON.stringify(demo))}
 function loadDemo(){setForm(copyDemo());setImage(null);setVlm(null);setWithClinical(true);clearReview();setConsent(false);setError('');setStep(0)}
 function loadDemoIntake(){setForm(copyDemo());setWithClinical(true);clearReview();setError('')}
 function nextCase(){setError('');if(!/^SYN-[A-Z0-9-]{1,40}$/.test(form.case_id)){setError('Use a fictional case ID beginning SYN- followed by uppercase letters, digits or hyphens.');return}if(!consent){setError('Confirm synthetic research use first.');return}if(form.modality==='breast_histopathology'&&!image){setError('Select an authorized histopathology patch, or choose clinical context only.');return}clearReview();setStep(withClinical?1:3)}
 const setList=(key,i,v)=>setForm(f=>({...f,[key]:f[key].map((x,j)=>i===j?v:x)}))
 const add=(key,v)=>setForm(f=>({...f,[key]:[...f[key],v]}))
 const remove=(key,i)=>setForm(f=>({...f,[key]:f[key].filter((_,j)=>i!==j)}))
 function initDraft(d){setDraft(d);setDecisions({});setConfirmed(false);setVerified(null);setEvidence(null)}
 function guidedBody(){
  return {sample:guidedSample,review:reviewFor(draft.value,decisions),...(custom?{custom:{case:form,fictional:consent}}:{})}
 }
 function prepare(){operation('Preparing suggestions',async()=>{
  if(custom&&!consent)throw Error('Confirm that this example is fictional.')
  if(form.symptom_notes.some(n=>!n.text.trim()))throw Error('Fill in or remove each empty note.')
  const r=custom?await api(endpoint+'/guided/prepare','POST',{case:form,fictional:consent}):await api(endpoint+'/clinical/intake','POST',form)
  const d=rawField(r.text,'draft')
  clearReview();setOriginal(d);setAssistant(r.value.assistant)
  if(r.value.automatic_queue){
   const auto=rawField(r.text,'automatic_queue')
   initDraft(rawField(encode(auto),'draft'))
   setProposals(rawField(encode(auto),'review_proposals'))
   setQueue(auto.value.review_queue)
  }else initDraft(d)
  setStep(2)
 })}
 function makeQueue(){operation('Checking saved suggestions…',async()=>{checkQueueSource(original,source);const res=await api(endpoint+'/clinical/review-queue','POST',{draft:original,source_proposals:source});setAssistant(null);setProposals(rawField(res.text,'review_proposals'));initDraft(rawField(res.text,'draft'));setQueue(res.value.review_queue)})}
 function clinicalPayload(){return {draft,review:reviewFor(draft.value,decisions),...(proposals?{original_draft:original,proposals}:{})}}
 function verify(){operation('Validating clinical review…',async()=>{if(!confirmed)throw Error('Confirm explicit simulated review.');if(sampleFlow){
    const r=await api(endpoint+'/guided/preview','POST',guidedBody())
    setVerified(r.value);setEvidence(r.value.rag);setStep(3);return
   }
   const cl=clinicalPayload();const result=await api(endpoint+'/clinical/review','POST',cl);const ev=await api(endpoint+'/evidence','POST',cl);setVerified(result.value);setEvidence(ev.value.rag);setStep(3)})}
 async function createAssessment(){
  if(sampleFlow)return guidedRun();if(!consent)throw Error('Synthetic confirmation required.')
  const body={data_mode:'synthetic',case_id:form.case_id,modality:form.modality,...(image?{image_base64:await imageBase64(image)}:{}),...(vlm?{vlm_bundle:vlm}:{}),...(withClinical?{clinical:clinicalPayload()}:{})}
  const created=await api(endpoint+'/assessments','POST',body);const id=created.value.assessment_id
  try{const res=await api(reportPath(id));setResult({id,report:res.value,raw:res.text,created:created.text});setView('result')}catch{throw Error('Assessment created ('+id+'), but report could not be loaded. Open history to retrieve it.')}
 }
 function assess(){operation('Running local assessment…',async()=>{if(withClinical&&!verified)throw Error('Complete clinical review first.');await createAssessment()})}
 function reviewAndAssess(){operation('Validating review and running local assessment…',async()=>{
  if(!confirmed||Object.keys(decisions).length!==draft.value.candidates.length)throw Error('Complete explicit review first.')
  if(sampleFlow)return guidedRun()
  const r=await api(endpoint+'/clinical/review','POST',clinicalPayload())
  setVerified(r.value);await createAssessment()
 })}
 async function fetchHistory(){
  const paths=[endpoint+'/assessments',endpoint+'/mri/assessments',...(models.phase95_classifier?[endpoint+'/brain-classifier/assessments']:[])]
  const workflows=['breast_research','brain_mri']
  if(models.phase95_classifier)workflows.push('brain_classifier')
  if(models.symptom_reports){paths.push(endpoint+'/symptoms/assessments');workflows.push('symptoms')}
  const responses=await Promise.allSettled(paths.map(p=>api(p)))
  const rows=responses.flatMap((r,i)=>r.status==='fulfilled'?r.value.value.assessments.map(h=>({...h,workflow:workflows[i]})):[])
  setHistory(rows.sort((a,b)=>(Date.parse(b.saved_at)||0)-(Date.parse(a.saved_at)||0)||a.assessment_id.localeCompare(b.assessment_id)));setView('history')
  if(responses.some(r=>r.status==='rejected'))setError('Some report history is unavailable. Showing only the sources that responded; refresh to retry.')
 }
 const historyLoad=()=>operation('Loading assessment history…',fetchHistory)
 const open=(id)=>operation('Opening assessment…',async()=>{const res=await api(reportPath(id));setResult({id,report:res.value,raw:res.text});setView('result')})
 function deleteReport(){operation('Deleting assessment…',async()=>{await api(deleteId.workflow==='symptoms'?endpoint+'/symptoms/assessments/'+deleteId.assessment_id:deleteId.workflow==='brain_mri'?mriReportPath(deleteId.assessment_id):deleteId.workflow==='brain_classifier'?brainClassifierPath(deleteId.assessment_id):reportPath(deleteId.assessment_id),'DELETE');setDeleteId(null);setResult(null);await fetchHistory()})}
 function decide(row,action){setDecisions(d=>({...d,[row.candidate_id]:{action,...(action==='replace'?{replacement:row.candidate||assistant?.suggestions?.[row.candidate_id]||blankSymptom()}:{})}}));setConfirmed(false);setVerified(null)}
 const nav=(v)=>{setError('');if(v==='mri')setMriSelection(null);if(v==='brainclass')setClassSelection(null);setView(v)}
 const visibleHistory=history.filter(h=>(historyFilter==='all'||h.workflow===historyFilter)&&[h.research_case_id,displayReportId(h,h.assessment_id,h.workflow)].some(x=>x?.toLowerCase().includes(historySearch.trim().toLowerCase())))
 const [guidedSample,setGuidedSample]=useState('breast-a')
 async function guidedRun(){
  const r=await api(endpoint+'/guided/run','POST',guidedBody())
  const id=r.value.assessment_id
  const res=await api(reportPath(id))
  setResult({id,report:res.value,raw:res.text});setStep(0);setView('result')
 }
 function runExample(sample,context){
  setCustom(sample==='custom')
  if(sample==='custom'){
   clearReview();setConsent(false);setGuidedSample(context);setWithClinical(true)
   setForm({...blankCase(),case_id:'SYN-'+context.toUpperCase()})
   setStep(1);return
  }
  if(sample==='review')return operation('Loading example notes...',async()=>{
   const r=await api(endpoint+'/guided')
   setGuidedSample(context);clearReview();setForm(copyDemo());initDraft(rawField(r.text,'draft'));setQueue(r.value.review_queue);setStep(2)
  })
  operation('Analyzing sample. A 3D scan may take a minute.',async()=>{
   const {value}=await api(endpoint+'/examples/'+sample,'POST')
   const id=value.assessment_id
   if(context)setError(await attachReviewed(api,id,context))
   if(value.report_workflow==='brain_mri'){setMriSelection(id);setView('mri')}
   else if(value.report_workflow==='brain_classifier'){setClassSelection(id);setView('brainclass')}
   else {
    const res=await api(reportPath(id))
    setResult({id,report:res.value,raw:res.text});setView('result')
   }
  })
 }
 useEffect(()=>{if(session.service==='reports')historyLoad()},[])
 function chooseService(id){
  if(id==='reports')return historyLoad()
  if(id==='symptoms')return nav('symptoms')
  reset();setMode(id);setWithClinical(id!=='image')
 }
 function openSaved(h){if(h.workflow==='symptoms')return operation('Opening guidance',async()=>{
  const r=await api(endpoint+'/symptoms/assessments/'+h.assessment_id)
  setSymptomReport(r.value);setView('symptomReport')
 });if(h.workflow==='brain_mri'){setMriSelection(h.assessment_id);setView('mri')}else if(h.workflow==='brain_classifier'){setClassSelection(h.assessment_id);setView('brainclass')}else open(h.assessment_id)}
 return <div className={session.guest?"layout guest-layout":"layout"}><aside className="sidebar"><button className={view==='services'?'nav selected':'nav'} disabled={!!busy} onClick={()=>nav('services')}>All services</button><button className={view==='symptoms'?'nav selected':'nav'} disabled={!!busy} onClick={()=>nav('symptoms')}>Symptom assessment</button><button className={view==='new'?'nav selected':'nav'} onClick={()=>session.guest?chooseService('learn'):(mode==='learn'||custom)?chooseService('upload'):nav('new')} disabled={!!busy}>{session.guest?'Sample cases':'New assessment'}</button><button className={view==='history'?'nav selected':'nav'} onClick={historyLoad} disabled={!!busy}>Assessment history</button>{!session.guest&&<><button className={view==='mri'?'nav selected':'nav'} onClick={()=>nav('mri')} disabled={!!busy}>◉ Brain MRI</button><button className={view==='brainclass'?'nav selected':'nav'} disabled={!!busy} onClick={()=>nav('brainclass')}>◉ Brain tumor type</button></>}{result&&<button className={view==='result'?'nav selected':'nav'} onClick={()=>nav('result')} disabled={!!busy}>▧ Current report</button>}<Guide api={api}/><details className="tech-menu"><summary>Technical details</summary><button className={view==='models'?'nav selected':'nav'} onClick={()=>operation('Checking models…',async()=>{setModels((await api(endpoint+'/models')).value);setView('models')})} disabled={!!busy}>◉ Model registry</button></details></aside>
 <main className="workspace"><div className="page-heading no-print"><div><h1>{view==='services'?'What would you like to do?':view==='symptoms'?'Symptom assessment':view==='symptomReport'?'Symptom report':view==='new'?((sampleFlow)?(step===1?'Add symptoms':step===2?'Review suggestions':step===3?'Confirm assessment':mode==='image'?'Analyze an image':mode==='combined'?'Image + symptoms':'Sample cases'):'New assessment'):view==='history'?'Assessment history':view==='models'?'Model registry':view==='mri'?'Brain MRI assessment':view==='brainclass'?'Brain tumor classification':'Assessment report'}</h1></div>{!session.guest&&view==='new'&&<button className="secondary" onClick={reset} disabled={!!busy}>Reset case</button>}{view==='result'&&<button className="secondary" onClick={historyLoad} disabled={!!busy}>View history</button>}</div>
 {busy&&<div className="notice progress" role="status">{busy} Please keep this page open.</div>}{error&&<div className="error-banner" role="alert">{error}</div>}
 <fieldset className="workspace-fieldset" disabled={!!busy}>
 {view==='services'&&<Services select={chooseService} disabled={!!busy}/>}
 {view==='symptoms'&&<Symptoms api={api} back={()=>nav('services')}/>}
 {view==='symptomReport'&&symptomReport&&<SymptomReport report={symptomReport}/>}
 {view==='mri'&&<MriWorkspace showSamples={()=>runExample('mri')} guest={session.guest} api={api} token={session.token} onBusy={setBusy} initialId={mriSelection}/>}
 {view==='brainclass'&&<BrainClassifierWorkspace guest={session.guest} api={api} onBusy={setBusy} initialId={classSelection}/>}
 {view==='new'&&(sampleFlow)&&step===0&&<Examples mode={mode} api={api} profile={session.profile} busy={!!busy} run={runExample}/>}
 {view==='new'&&!session.guest&&['image','combined'].includes(mode)&&step===0&&<section className="panel"><h2>{mode==='image'?'Medical image analysis':'Comprehensive assessment'}</h2><p>Use the breast tissue form below or choose a brain workflow. {mode==='combined'?'Add fictional neurological symptoms in the scan report.':''}</p><div className="row wrap"><button className="secondary" onClick={()=>nav('mri')}>Upload MRI volume</button><button className="secondary" onClick={()=>nav('brainclass')}>Upload tumor slice</button></div></section>}
 {view==='new'&&((!session.guest&&mode!=='learn')||step>=1)&&<><div className="steps" aria-label="Assessment workflow">{steps.map((s,i)=>sampleFlow&&i===0?null:<div key={s} className={i===step?'current':i<step?'done':''}><span>{i<step?'✓':sampleFlow?i:i+1}</span>{s}</div>)}</div>
 {step===0&&<><section className="panel"><div className="row between wrap"><h2>Case setup</h2><button className="secondary" onClick={loadDemo}>Load synthetic demo</button></div>{exactDemoLoaded&&<p className="notice" role="status">Exact synthetic demo loaded: age 42, 1 structured symptom, 4 separate notes and 2 history entries.</p>}<p className="muted">Select an image type or try a built-in example.</p><button className="secondary" onClick={()=>chooseService('learn')}>Browse sample cases</button><div className="modality-grid">{modalities.map(m=><button type="button" key={m.id} className={'modality '+(form.modality===m.id?'chosen':'')} disabled={!m.supported} onClick={()=>changeModality(m.id)}><strong>{m.name}</strong><span>{m.type}</span><small>{m.supported?(m.id==='clinical_context_only'?'Available':'Enabled'):'Planned · unavailable'}</small></button>)}<button type="button" className="modality" onClick={()=>nav('mri')}><strong>Brain glioma</strong><span>MRI · four sequences</span><small>Four-sequence region estimate</small></button><button type="button" className="modality" onClick={()=>nav('brainclass')}><strong>Brain tumor type</strong><span>T1-CE MRI · 2D slice</span><small>Three-class classifier</small></button></div><Field label="Synthetic case ID" value={form.case_id} maxLength={44} onChange={v=>set('case_id',v)}/><label className="check"><input type="checkbox" checked={consent} onChange={e=>setConsent(e.target.checked)}/> I confirm this is fictional clinical data and an authorized research image, not a real patient case.</label></section>
 {form.modality==='breast_histopathology'&&<section className="panel"><h2>Research image</h2><p className="muted">PNG or JPEG, up to 10 MiB. Use a known breast histopathology patch.</p><label className="upload">Select image<input type="file" accept="image/png,image/jpeg,.png,.jpeg,.jpg" onChange={e=>{const f=e.target.files?.[0];setImage(null);setVlm(null);if(f?.size>10485760||f?.size===0){setError('Choose a nonempty image under 10 MiB.');return}if(f)setImage(f)}}/></label><ImagePreview file={image}/>{image&&<p className="mini">{image.name} · {(image.size/1024).toFixed(0)} KiB</p>}<details className="advanced"><summary>Advanced image options</summary><ArtifactInput key={image?.name||'none'} label="Saved image observations (vlm.json)" artifact={vlm} onChange={setVlm}/><p className="mini">Optional saved observations. Matching demo observations load automatically.</p></details><label className="check"><input type="checkbox" checked={withClinical} onChange={e=>setWithClinical(e.target.checked)}/> Add symptoms or notes (optional)</label></section>}
 <div className="actions"><button className="primary" onClick={nextCase}>Continue →</button></div></>}
 {step===1&&<><section className="panel"><div className="row between wrap"><h2>Clinical intake</h2>{!custom&&form.modality==='breast_histopathology'&&<button type="button" className="secondary" onClick={loadDemoIntake}>Replace with exact demo intake</button>}</div>{custom&&<p>Breast sample {guidedSample==='breast-a'?'A':'B'} is ready. No file upload needed.</p>}{exactDemoLoaded&&<p className="notice" role="status">Exact synthetic demo loaded: age 42, 1 structured symptom, 4 separate notes and 2 history entries.</p>}<p className="muted">Use fictional information only. Age and reason for the visit are optional.</p><div className="field-grid"><Field label="Fictional age" type="number" min={0} max={120} value={form.age} onChange={v=>set('age',v===''?null:Number(v))}/><Field label="Presenting concern" maxLength={500} value={form.presenting_concern} onChange={v=>set('presenting_concern',v||null)}/></div></section>
 <section className="panel"><QuickSymptoms items={form.symptoms} update={items=>set('symptoms',items)}/><details className="advanced"><summary>More symptom details ({form.symptoms.length})</summary><div className="row between"><h2>Structured symptoms</h2><button className="secondary" disabled={form.symptoms.length>=40} onClick={()=>add('symptoms',blankSymptom())}>+ Add symptom</button></div>{!form.symptoms.length&&<p className="muted">No structured symptoms entered.</p>}{form.symptoms.map((s,i)=><div className="subpanel" key={i}><div className="row between"><strong>Symptom {i+1}</strong><button className="text-button" onClick={()=>remove('symptoms',i)}>Remove</button></div><SymptomFields value={s} onChange={v=>setList('symptoms',i,v)}/></div>)}</details></section>
 <section className="panel"><div className="row between"><h2>Symptom notes</h2><button className="secondary" disabled={form.symptom_notes.length>=40} onClick={()=>add('symptom_notes',{text:'',source:'unknown'})}>+ Add note</button></div><p className="muted">Type one symptom per note. For example, "I feel tired all day". Select Review symptoms to see suggestions.</p>{form.symptom_notes.map((n,i)=><div className="subpanel" key={i}><label>Fictional note {i+1}<textarea placeholder="Example: I feel tired all day" maxLength={500} rows={2} value={n.text} onChange={e=>setList('symptom_notes',i,{...n,text:e.target.value})}/></label><details className="advanced"><summary>Note source (optional)</summary><Select label="Source" options={sources} value={n.source} onChange={v=>setList('symptom_notes',i,{...n,source:v})}/></details><button className="text-button" onClick={()=>remove('symptom_notes',i)}>Remove note</button></div>)}</section>
 <section className="panel"><div className="row between"><h2>Clinical history (optional)</h2><button className="secondary" disabled={form.history.length>=40} onClick={()=>add('history',{category:'other',topic:'unspecified',statement:'',source:'clinician_entered',timing:null,status:'unknown'})}>+ Add history</button></div>{form.history.map((h,i)=><div className="subpanel" key={i}><div className="field-grid"><Select label="Category" options={categories} value={h.category} onChange={v=>setList('history',i,{...h,category:v,topic:'unspecified'})}/><Select label="Topic" options={['unspecified',...(topics[h.category]?[topics[h.category]]:[])]} value={h.topic} onChange={v=>setList('history',i,{...h,topic:v})}/><Select label="Status" options={presence} value={h.status} onChange={v=>setList('history',i,{...h,status:v})}/><Field label="Relative timing" maxLength={120} value={h.timing} onChange={v=>setList('history',i,{...h,timing:v||null})}/><Select label="Source" options={sources} value={h.source} onChange={v=>setList('history',i,{...h,source:v})}/></div><label>History statement<textarea maxLength={500} rows={2} value={h.statement} onChange={e=>setList('history',i,{...h,statement:e.target.value})}/></label><button className="text-button" onClick={()=>remove('history',i)}>Remove history</button></div>)}</section>{custom&&!form.symptoms.length&&!form.symptom_notes.length&&<p className="muted">Select a symptom or add a note to continue with this sample.</p>}{custom&&<div className="notice"><label className="check"><input type="checkbox" checked={consent} onChange={e=>setConsent(e.target.checked)}/>I confirm this is a fictional example with no personal information.</label><p className="mini">The demo computer processes these notes. Confirmed examples are saved to your assessment history.</p></div>}<div className="actions"><button className="secondary" onClick={()=>setStep(0)}>Back</button><button className="primary" disabled={custom&&(!consent||(!form.symptoms.length&&!form.symptom_notes.length))} onClick={prepare}>Review symptoms →</button></div></>}
 {step===2&&draft&&<><section className="panel"><h2>Check the suggested symptoms</h2><AssistanceNotice queue={queue} assistant={assistant}/>{!sampleFlow&&<details className="advanced"><summary>Advanced review options</summary><p>For research operators. Import only suggestions created for this exact case. Changing suggestions clears your review decisions.</p><button className="secondary" onClick={()=>downloadText(encode(original),"draft.json")}>Export original draft</button><ArtifactInput label="Saved suggestions (llm_proposals.json)" artifact={source} validated={!!queue} onChange={v=>{setError('');if(proposals){initDraft(original);setProposals(null);setQueue(null)}setSource(v)}}/><div className="actions left"><button className="secondary" disabled={!source} onClick={makeQueue}>Check imported suggestions</button>{proposals&&<button className="text-button" onClick={()=>{initDraft(original);setProposals(null);setQueue(null);setSource(null)}}>Review without saved suggestions</button>}</div></details>}{queue&&<details><summary>Original notes and saved suggestions</summary>{queue.notes.map(n=><div className="subpanel" key={n.original_note_id}><strong>{n.original_note_id}</strong><p>{n.original_note.text}</p>{n.items.map(q=><p key={q.source_candidate_id}>{q.span.text} — {human(q.tier)} {q.review_candidate_id?'· '+q.review_candidate_id:'· not linked'}</p>)}</div>)}</details>}</section>
 <section className="panel"><div className="row between"><h2>Review symptoms</h2><span role="status" className="mini">{Object.keys(decisions).length} / {draft.value.candidates.length} reviewed</span></div>{draft.value.candidates.map(row=><article className="subpanel" key={row.candidate_id}><div className="row between"><strong>{row.origin==='structured'?'Symptom '+Number(row.candidate_id.split('-').at(-1)):'Note '+Number(row.candidate_id.split('-').at(-1))} - {row.candidate?human(row.candidate.concept):'Review this note'}</strong><Status value={decisions[row.candidate_id]?.action||'pending_review'}/></div>{row.source_note&&<blockquote>{row.source_note.text}</blockquote>}{row.candidate?<p className="muted">{[row.candidate.presence,row.candidate.site,row.candidate.laterality,row.candidate.severity,row.candidate.progression,row.candidate.source,row.candidate.onset,row.candidate.other_label].filter(Boolean).map(human).join(' · ')} {row.candidate.duration&&' · '+row.candidate.duration.value+' '+row.candidate.duration.unit}</p>:assistant?.suggestions?.[row.candidate_id]?<Suggestion suggestion={assistant.suggestions[row.candidate_id]} apply={()=>decide(row,'replace')}/>:<p className="notice">No clear match. Enter the details manually or leave this note unresolved.</p>}<Select label={'Decision for '+row.candidate_id} value={decisions[row.candidate_id]?.action||''} options={[{value:'',label:'Choose an action'},...(row.candidate?[{value:'accept',label:'Use as shown'}]:[]),{value:'replace',label:'Edit details'},{value:'unresolved',label:'Unsure - leave unresolved'},{value:'discard',label:'Leave out'}]} onChange={v=>{if(v)decide(row,v);else{setDecisions(d=>{const next={...d};delete next[row.candidate_id];return next});setConfirmed(false)}}}/>{decisions[row.candidate_id]?.action==='replace'&&<SymptomFields value={decisions[row.candidate_id].replacement} onChange={v=>{setDecisions(d=>({...d,[row.candidate_id]:{action:'replace',replacement:v}}));setConfirmed(false)}}/>}</article>)}
 <details open><summary>Clinical history and presenting concern</summary><p>{draft.value.case.presenting_concern||"Not supplied"}</p>{draft.value.case.history.map((h,i)=><p key={i}>{human(h.category)} · {human(h.status)} · {h.statement} · {h.timing||"Timing not supplied"} · {human(h.source)}</p>)}</details><label className="check"><input type="checkbox" checked={confirmed} onChange={e=>setConfirmed(e.target.checked)}/> I reviewed the complete original notes, symptom decisions and entered history in this simulated research case.</label></section><div className="actions"><button className="secondary" onClick={()=>{clearReview();setStep(sampleFlow&&!custom?0:1)}}>{sampleFlow&&!custom?'Cancel review':'Edit intake'}</button><button className="primary" disabled={!confirmed||Object.keys(decisions).length!==draft.value.candidates.length} onClick={verify}>Preview verified evidence</button><button className="secondary" disabled={!confirmed||Object.keys(decisions).length!==draft.value.candidates.length} onClick={reviewAndAssess}>Confirm and analyze</button></div></>}
 {step===3&&<><section className="panel"><h2>Ready for assessment</h2><dl><div><dt>Case</dt><dd>{form.case_id}</dd></div><div><dt>Modality</dt><dd>{human(form.modality)}</dd></div><div><dt>Image</dt><dd>{sampleFlow?(guidedSample==='breast-b'?'Sample B':'Sample A'):image?.name||'Not supplied'}</dd></div><div><dt>Clinical review</dt><dd>{human(verified?.clinical?.status||'not_supplied')}</dd></div><div><dt>Note review</dt><dd>{queue?'Saved suggestions reviewed':verified&&Object.keys(assistant?.suggestions||{}).length?'Local suggestions reviewed':verified?'Reviewed manually':'No notes'}</dd></div><div><dt>Saved image observations</dt><dd>{sampleFlow?(guidedSample==='breast-b'?'Not supplied':'Saved observations for sample A'):vlm?'Loaded, validation pending':'Automatic for matching examples'}</dd></div></dl><p className="notice">Image analysis and clinical evidence remain independent. This assessment cannot diagnose or rule out cancer.</p><div className="actions"><button className="secondary" onClick={()=>{if(withClinical){setVerified(null);setEvidence(null);setConfirmed(false);setStep(2)}else setStep(0)}}>Back</button><button className="primary" onClick={assess}>Run assessment</button></div></section>{evidence&&<section className="panel"><Evidence evidence={evidence}/></section>}</>}
 </>}
 {view==='models'&&<section className="panel"><h2>Model and modality availability</h2><p className="muted">Checkpoint presence indicates a file is available, not that weights are validated. Brain MRI availability is checked independently inside the MRI workspace.</p><ModelCards models={models}/>{models.phase95_classifier&&<div className="model-card"><h3>Brain tumor-type classifier (T1-CE 2D)</h3><Status value={models.phase95_classifier.status}/><p>Glioma, meningioma, pituitary tumor; separate research bundle.</p><ClassifierEvaluation evaluation={models.phase95_classifier.evaluation}/></div>}<div className="subpanel"><h3>Shared components</h3>{['gradcam','medgemma_image','medgemma_text','rag'].map(k=><div className="row between topic" key={k}><strong>{human(k)}</strong><Status value={models[k]?.status}/></div>)}</div><button className="secondary" onClick={()=>operation('Checking models…',async()=>setModels((await api(endpoint+'/models')).value))}>Refresh availability</button></section>}
 {view==='history'&&<section className="panel"><div className="row between"><h2>Saved assessments</h2><button className="secondary" onClick={historyLoad}>Refresh</button></div><Dashboard rows={history} api={api}/><div className="field-grid"><label>Search case or report ID<input value={historySearch} onChange={e=>setHistorySearch(e.target.value)} placeholder="Search IDs"/></label><label>Workflow<select value={historyFilter} onChange={e=>setHistoryFilter(e.target.value)}><option value="all">All workflows</option><option value="symptoms">Symptoms only</option><option value="breast_research">Breast / clinical context</option><option value="brain_mri">Brain MRI</option><option value="brain_classifier">Brain tumor type</option></select></label></div>
 {visibleHistory.length===0?<p>No matching assessments.</p>:<div className="table-scroll"><table><thead><tr><th>Report ID / case</th><th>Workflow</th><th>Saved (local time)</th><th>Status</th><th>Actions</th></tr></thead><tbody>{visibleHistory.map(h=><tr key={h.workflow+h.assessment_id}><td><strong className="report-id">{displayReportId(h,h.assessment_id,h.workflow)}</strong><small className="block">{h.research_case_id||'Unavailable'}</small></td><td>{h.workflow==='symptoms'?'Symptom assessment':h.workflow==='brain_mri'?'Brain MRI':h.workflow==='brain_classifier'?'Brain tumor type':'Breast / clinical'}</td><td>{h.saved_at&&!Number.isNaN(Date.parse(h.saved_at))?new Date(h.saved_at).toLocaleString():'Unavailable'}</td><td><Status value={h.status}/></td><td><div className="row"><button className="text-button" onClick={()=>openSaved(h)}>Open</button><button className="danger" onClick={()=>setDeleteId(h)}>Delete</button></div></td></tr>)}</tbody></table></div>}{deleteId&&<div className="notice"><p>Delete {displayReportId(deleteId,deleteId.assessment_id,deleteId.workflow)} and its stored visualizations? Exported copies remain.</p><div className="row"><button className="secondary" onClick={()=>setDeleteId(null)}>Cancel</button><button className="danger" onClick={deleteReport}>Confirm deletion</button></div></div>}</section>}
 {view==='result'&&result&&<Report {...result} api={api}/>}
 </fieldset><footer>Research use only · Synthetic clinical context · Not a clinical diagnosis</footer></main></div>
}
