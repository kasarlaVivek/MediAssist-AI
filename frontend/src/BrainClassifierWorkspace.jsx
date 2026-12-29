import {NextSteps} from './Symptoms'
import Guide from './Guide'
import {BeforeAnalysis,attachReviewed} from './BeforeAnalysis'
import {Findings} from './Studio'
import {useEffect,useState} from 'react'
import {brainClassifierPath,imageBase64,downloadText} from './api'
import {ReportIdentity,displayReportId} from './ReportIdentity'
import {Status,ImagePreview} from './components'
import {human} from './clinical'
import NeuroContext from './NeuroContext'
import ClassifierEvaluation from './ClassifierEvaluation'
const BASE='/api/v1/brain-classifier'
function Artifact({api,id,kind,label}){
 const [data,setData]=useState({})
 useEffect(()=>{
  let live=true,url;setData({})
  api(brainClassifierPath(id)+'/artifacts/'+kind,'GET',undefined,'blob').then(blob=>{
   if(live){url=URL.createObjectURL(blob);setData({url})}
  }).catch(e=>{if(live)setData({error:e.message})})
  return()=>{live=false;if(url)URL.revokeObjectURL(url)}
 },[api,id,kind])
 return <div className="model-card"><h3>{label}</h3>{data.url?<img className="mri-preview" src={data.url} alt={label}/>:<p className="muted">{data.error||'Loading…'}</p>}</div>
}
export default function BrainClassifierWorkspace({api,onBusy,initialId,guest}){
 const [model,setModel]=useState(null),[result,setResult]=useState(null),[error,setError]=useState(''),[caseId,setCaseId]=useState('SYN-CLASS-001'),[file,setFile]=useState(null),[confirmed,setConfirmed]=useState(false),[mode,setMode]=useState('approved_held_out')
 const [imageView,setImageView]=useState('both')
 const ready=model?.status==='research_bundle_verified'
 useEffect(()=>{let live=true;api(BASE+'/models').then(r=>{if(live)setModel(r.value)}).catch(e=>{if(live)setError(e.message)});return()=>{live=false}},[api])
 useEffect(()=>{if(!initialId)return;let live=true;api(brainClassifierPath(initialId)).then(r=>{if(live)setResult({id:initialId,report:r.value,raw:r.text})}).catch(e=>{if(live)setError(e.message)});return()=>{live=false}},[api,initialId])
 async function operation(label,fn){onBusy(label);setError('');try{await fn()}catch(e){setError(e.message)}finally{onBusy('')}}
 function submit(e,context){
  e?.preventDefault()
  if(!ready||!confirmed||!file||!/^SYN-[A-Z0-9-]{1,40}$/.test(caseId)){setError('Complete the synthetic input declaration first.');return}
  operation('Running local brain tumor-type classifier…',async()=>{
   const c=await api(BASE+'/assessments','POST',{case_id:caseId,data_mode:'synthetic',input_mode:mode,declare_known_tumor_t1ce:true,image_base64:await imageBase64(file)})
   const warning=await attachReviewed(api,c.value.assessment_id,context)
   if(warning)setError(warning)
   try{const r=await api(brainClassifierPath(c.value.assessment_id));setResult({id:c.value.assessment_id,report:r.value,raw:r.text})}catch{throw Error('Report created; reopen it using Assessment history.')}
  })
 }
 async function contextAction(kind,payload,withEvidence=false){
  await operation('Updating independent neurological context…',async()=>{
   const id=result.id,url=brainClassifierPath(id)
   const r=await api(url+'/'+kind,'POST',payload)
   setResult({id,report:r.value,raw:r.text})
   if(withEvidence){
    try{const e=await api(url+'/neurological-evidence','POST',{case_id:r.value.research_case_id,expected_revision:r.value.neurological_revision});setResult({id,report:e.value,raw:e.text})}
    catch(e){throw Error('Context saved; evidence retrieval failed. Retry evidence only. '+e.message)}
   }
  })
 }
 const report=result?.report,cl=report?.classifier
 return <div className={result?'report print-report':'report'}>
  {error&&<p role="alert" className="error-banner">{error}</p>}
  {!result?guest?<p>Opening sample...</p>:<section className="panel no-print"><div className="row between wrap"><h2>Brain tumor-type research classifier</h2><Status value={model?.status||'checking'}/></div>
   <p className="notice">Three known-tumor types only: glioma, meningioma and pituitary tumor. No normal class, no benign/malignant or grade prediction. Independent of four-sequence U-Net segmentation. Do not enter real patient records.</p>
   {ready&&<ClassifierEvaluation evaluation={model.evaluation}/>}
   {!ready&&<p className="muted">Install a completed Phase 9.5 Colab bundle with a passed research evaluation gate to enable classification.</p>}
   <form className="mri-form" onSubmit={submit}>
    <div className="field-grid"><label>Synthetic case ID<input value={caseId} maxLength={44} required onChange={e=>setCaseId(e.target.value)}/></label><label>Input mode<select value={mode} onChange={e=>{setMode(e.target.value);setConfirmed(false)}}><option value="approved_held_out">Exact held-out normalized T1-CE PNG</option><option value="compatible_research">Other declared compatible T1-CE research PNG</option></select></label></div>
    {mode==='compatible_research'&&<p className="notice">Unvalidated outside the labeled research cohort. Select only a known tumor-containing T1 contrast-enhanced MRI slice normalized with the Phase 9.5 preprocessing. Modality and tumor presence are not independently verified.</p>}
    <label>Known tumor T1-CE slice (.png)<input type="file" accept=".png,image/png" onChange={e=>{const f=e.target.files?.[0];setFile(null);setConfirmed(false);if(f&&(/\.png$/i.test(f.name)&&f.size>0&&f.size<=5*1024*1024))setFile(f);else if(f)setError('Use a normalized grayscale 512 × 512 PNG under 5 MiB.')}} required/></label>
    <ImagePreview file={file}/>
    <label className="check"><input type="checkbox" checked={confirmed} onChange={e=>setConfirmed(e.target.checked)}/> I confirm this is an authorized research T1-CE known-tumor slice with the specified preprocessing, not a clinical record or FLAIR/whole-volume input.</label>
    <div className="actions left"><button className="primary" disabled={!ready||!file||!confirmed}>Run tumor-type classification</button><button className="secondary" type="button" onClick={()=>operation('Checking classifier bundle…',async()=>setModel((await api(BASE+'/models')).value))}>Refresh model status</button></div>
   </form>
   <BeforeAnalysis api={api} caseId={caseId} mri={false} disabled={!ready||!file||!confirmed||!/^SYN-[A-Z0-9-]{1,40}$/.test(caseId)} run={context=>submit(null,context)}/>
  </section>:<>
   <Findings report={report}/>
   {!guest&&<div className="row between no-print"><p className="muted">Independent slice classifier report</p><button className="secondary" onClick={()=>{setResult(null);setFile(null);setConfirmed(false);setImageView('both')}}>New slice assessment</button></div>}
   <section className="panel"><div className="row between"><h2>Brain tumor-type assessment</h2><Guide api={api} compact start={1} label="Explain tumor types"/><Status value={cl.status}/></div><ReportIdentity report={report} id={result.id} workflow="brain_classifier"/>
    <div className="finding-card"><div><p className="prediction-label">Experimental model finding</p><h2 className="prediction">{cl.experimental_prediction?human(cl.experimental_prediction):'Abstained — review required'}</h2><p className="muted">EfficientNet-B0 · known-tumor T1-CE slice</p></div><div className="model-card"><p>Input review</p><Status value={report.input_review.status}/><p>Three trained tumor types only</p></div></div>
    {Object.entries(cl.model_scores).map(([k,v])=><div className="score" key={k}><div className="row between"><strong>{human(k)}</strong><strong>{(v*100).toFixed(2)}%</strong></div><div className="track"><div className="teal-bar" style={{width:Math.min(100,Math.max(0,v*100))+'%'}}/></div></div>)}
    <p className="notice">{report.warning} The fixed {(cl.review_threshold*100).toFixed(0)}% review threshold is a research abstention rule, not a validated clinical threshold. High scores can still be incorrect.</p>
    <details><summary>Model provenance</summary><dl><div><dt>Checkpoint SHA-256</dt><dd className="hash">{cl.checkpoint_sha256}</dd></div><div><dt>Manifest SHA-256</dt><dd className="hash">{cl.manifest_sha256}</dd></div><div><dt>Validation-fitted temperature</dt><dd>{cl.temperature}</dd></div></dl></details>
    <div className="actions left no-print"><button className="secondary" onClick={()=>downloadText(result.raw,displayReportId(report,result.id,'brain_classifier')+'.json')}>Export JSON report</button><button className="secondary" onClick={()=>window.print()}>Print report</button></div>
   </section>
   <section className="panel"><h2>Image analysis and explainability</h2>
    {report.explainability.status==='available'&&<div className="slice-tabs no-print" aria-label="Image view">{['both','input','gradcam'].map(v=><button key={v} type="button" className={imageView===v?'primary':'secondary'} aria-pressed={imageView===v} onClick={()=>setImageView(v)}>{v==='both'?'Side by side':v==='input'?'Input only':'Grad-CAM only'}</button>)}</div>}
    <div className={'report-grid classifier-images '+(imageView==='both'?'':'single-image')}>
     <div className={imageView==='gradcam'&&report.explainability.status==='available'?'screen-hidden':''}><Artifact api={api} id={result.id} kind="preview" label="Normalized T1-CE research slice"/></div>
     {report.explainability.status==='available'&&<div className={imageView==='input'?'screen-hidden':''}><Artifact api={api} id={result.id} kind="gradcam" label={'Grad-CAM — '+human(report.explainability.target_class)}/></div>}
    </div><p className="notice">{report.explainability.warning} {report.explainability.status!=='available'?'No positive explanation map available.':'Red indicates relative model attribution; it may be diffuse or extend outside relevant anatomy. It is not tumor localization.'}</p></section>
   <ClassifierEvaluation evaluation={report.model_evaluation}/>
   <NeuroContext key={result.id+':'+(report.neurological_revision||'none')} report={report} modality="brain_t1ce_2d_slice" onSave={(p,withEvidence)=>contextAction('neurological-context',p,withEvidence)} onRetrieve={p=>contextAction('neurological-evidence',p)} onClear={p=>contextAction('neurological-context/clear',p)}/>
   <NextSteps report={report}/><details className="panel"><summary>Independent assessment scope</summary><p>No segmentation or context from another report is transferred to this slice. The optional fictional context above and its educational evidence do not change the image scores. A shared fictional case ID does not prove patient linkage.</p></details>
  </>}
 </div>
}
