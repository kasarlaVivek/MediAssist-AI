import {NextSteps} from './Symptoms'
import Guide from './Guide'
import {BeforeAnalysis,attachReviewed} from './BeforeAnalysis'
import {Findings} from './Studio'
import {useEffect,useState} from 'react'
import {mriUpload,mriAttachSource,mriReportPath,downloadText} from './api'
import {Status} from './components'
import {human} from './clinical'
import NeuroContext from './NeuroContext'
import {ReportIdentity,displayReportId} from './ReportIdentity'
import {MriFinding,SliceViewer} from './MriVisualization'

const base='/api/v1/mri'
function Preview({api,id,seg,visualization,onAttach}) {
 const [preview,setPreview]=useState({})
 useEffect(()=>{
  let live=true,url
  setPreview({})
  api(mriReportPath(id)+'/artifacts/segmentation-preview','GET',undefined,'blob').then(blob=>{
   if(live){url=URL.createObjectURL(blob);setPreview({url})}
  }).catch(e=>{if(live)setPreview({error:e.message})})
  return()=>{live=false;if(url)URL.revokeObjectURL(url)}
 },[api,id])
 return <section className="panel"><h2>Image analysis · FLAIR segmentation preview</h2>
  {preview.url?<><img className="mri-preview" src={preview.url} alt="FLAIR slice, experimental region overlay and binary predicted mask"/><a href={preview.url} download="preview.png">Download preview PNG</a></>:<p className="muted">{preview.error||'Loading preview…'}</p>}
  <SliceViewer key={id} api={api} id={id} seg={seg} visualization={visualization} onAttach={onAttach}/>
  <p className="notice">The segmentation covers the experimental whole annotated region, including edema. It is not an exact tumor boundary or a clinical finding.</p>
 </section>
}
export default function MriWorkspace({api,token,onBusy,initialId,guest,showSamples}) {
 const [model,setModel]=useState(null),[error,setError]=useState(''),[caseId,setCaseId]=useState('SYN-MRI-001'),[file,setFile]=useState(null),[consent,setConsent]=useState(false),[result,setResult]=useState(null),[history,setHistory]=useState([]),[deleteId,setDeleteId]=useState(null)
 const [inputMode,setInputMode]=useState('approved_held_out')
 const [showUpload,setShowUpload]=useState(!initialId)
 const ready=model?.checkpoint_status==='approved_artifacts_present'
 useEffect(()=>{
  let live=true
  api(base+'/models').then(r=>{if(live)setModel(r.value)}).catch(e=>{if(live)setError(e.message)})
  return()=>{live=false}
 },[api])
 useEffect(()=>{
  if(!initialId)return
  let live=true
  setShowUpload(false)
  api(mriReportPath(initialId)).then(r=>{if(live)setResult({id:initialId,report:r.value,raw:r.text})}).catch(e=>{if(live){setError(e.message);setShowUpload(true)}})
  return()=>{live=false}
 },[api,initialId])
 async function operation(label,fn){
  onBusy(label);setError('')
  try{await fn()}catch(e){setError(e.message||'MRI operation failed.')}finally{onBusy('')}
 }
 async function open(id){const r=await api(mriReportPath(id));setResult({id,report:r.value,raw:r.text});setShowUpload(false)}
 async function refresh(){setHistory((await api(base+'/assessments')).value.assessments)}
 function submit(e,context){
  e?.preventDefault()
  if(!ready){setError('Approved MRI artifacts are not available.');return}
  if(!consent){setError('Confirm authorized research use first.');return}
  operation('Running local CPU MRI segmentation…',async()=>{const r=await mriUpload(token,caseId,file,undefined,inputMode);const warning=await attachReviewed(api,r.assessment_id,context);await open(r.assessment_id);await refresh();if(warning)setError(warning)})
 }
 function downloadMask(){operation('Retrieving mask…',async()=>{
  const blob=await api(mriReportPath(result.id)+'/artifacts/segmentation-mask','GET',undefined,'gzip')
  const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='prediction.nii.gz';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)
 })}
 async function saveContext(payload,withEvidence){
  await operation(withEvidence?"Saving context and retrieving evidence…":"Saving neurological context…",async()=>{
   const url=mriReportPath(result.id)
   const r=await api(url+"/neurological-context","POST",payload)
   setResult({id:result.id,report:r.value,raw:r.text})
   if(withEvidence){
    try{
     const e=await api(url+"/neurological-evidence","POST",{case_id:r.value.research_case_id,expected_revision:r.value.neurological_revision})
     setResult({id:result.id,report:e.value,raw:e.text})
    }catch(e){throw Error("Context saved; evidence retrieval failed. Retry evidence only. "+e.message)}
   }
  })
 }
 const seg=result?.report.segmentation,hybrid=result?.report.hybrid
 return <div className={result?"report print-report":"report"}>
  {error&&<p className="error-banner" role="alert">{error}</p>}
  {!guest&&result&&<div className="row between no-print"><p className="muted">Saved assessment · context and evidence can be updated independently.</p><button className="secondary" onClick={()=>{setResult(null);setFile(null);setConsent(false);setShowUpload(true)}}>New MRI assessment</button></div>}
  {!guest&&showUpload&&<section className="panel no-print">{showSamples&&<div className="row between wrap"><strong>No scan file?</strong><button type="button" className="secondary" onClick={showSamples}>Analyze the built-in MRI</button></div>}<p>For your own research scan, select the original four-sequence .nii.gz file. Keep it compressed. A ZIP archive or screenshot cannot replace it.</p><div className="row between wrap"><h2>Brain glioma MRI · research segmentation</h2><Status value={ready?'approved_artifacts_present':model?.checkpoint_status||'checking'}/></div>
   <p className="muted">Four co-registered MRI sequences in one NIfTI volume: FLAIR, T1w, T1gd, T2w. Local CPU U-Net; research only. A reduced 8-bit FLAIR display cache may be retained; the original upload is not retained.</p>
   <form className="mri-form" onSubmit={submit}>
    <label>Research input mode<select value={inputMode} onChange={e=>{setInputMode(e.target.value);setConsent(false);setError('')}}><option value="approved_held_out">Original approved held-out sample</option><option value="compatible_research" disabled={!model?.compatible_research_upload}>Other compatible research MRI</option></select></label>
    {inputMode==='compatible_research'&&<p className="notice">Experimental for unseen data; use a de-identified, skull-stripped, co-registered four-channel NIfTI-1 gzip volume (near 1 mm, MSD channel order). Geometry checks cannot verify sequence identity or clinical suitability.</p>}
    <div className="field-grid"><label>Synthetic case ID<input value={caseId} onChange={e=>setCaseId(e.target.value)} maxLength={44} required/></label>
    <label>Original MRI (.nii.gz)<input type="file" accept=".nii.gz" onChange={e=>{const selected=e.target.files?.[0]
     setConsent(false)
     if(selected&&!/\.nii\.gz$/i.test(selected.name)){
      e.target.value=''
      setFile(null)
      setError('Choose the original .nii.gz scan or use the built-in MRI above. Keep the scan compressed.')
      return
     }
     setFile(selected||null)
     setError('')}} required/></label></div>
    {file&&<p className="mini">{file.name} · {(file.size/1048576).toFixed(1)} MiB</p>}
    <label className="check"><input type="checkbox" checked={consent} onChange={e=>setConsent(e.target.checked)}/> {inputMode==='compatible_research'?'I confirm authorized de-identified research use, skull stripping, spatial co-registration, millimetre units and exact channel order FLAIR, T1w, T1gd, T2w. No real patient records.':'I confirm this is an authorized original MSD research volume, not a real patient case entered into the system.'}</label>
    {!ready&&<p className="notice">MRI is disabled until the exact Phase 8.1 checkpoint, manifest and evaluation files are available. Breast workflow is unaffected.</p>}
    <div className="actions left"><button type="submit" className="primary" disabled={!ready||!file||!consent}>Run MRI segmentation</button><button type="button" className="secondary" onClick={()=>operation('Checking MRI model…',async()=>setModel((await api(base+'/models')).value))}>Refresh model status</button></div>
   </form>
   <BeforeAnalysis api={api} caseId={caseId} mri={true} disabled={!ready||!file||!consent||!/^SYN-[A-Z0-9-]{1,40}$/.test(caseId)} run={context=>submit(null,context)}/>
  </section>}
  {result&&seg&&<>
   <Findings report={result.report}/>
   <section className="panel"><div className="row between wrap"><h2>Experimental segmentation report</h2><Guide api={api} compact start={2} label="Explain MRI sequences"/><Status value={seg.status}/></div><ReportIdentity report={result.report} id={result.id} workflow="brain_mri"/>
    {result.report.input_review?.mode==='compatible_research'&&<p className="notice"><strong>Compatible research input: format checks passed.</strong> Performance on this scan is unvalidated. Historical observations are not transferred.</p>}
    <MriFinding seg={seg} visualization={result.report.mri_visualization}/>
    <p className="muted">Case {result.report.research_case_id} · four-sequence MRI · CPU inference. An empty estimate cannot exclude disease.</p>
    <div className="actions left"><button className="secondary" onClick={downloadMask}>Download NIfTI mask</button><button className="secondary" onClick={()=>downloadText(result.raw,displayReportId(result.report,result.id,'brain_mri')+'.json')}>Export JSON report</button><button className="secondary" onClick={()=>window.print()}>Print report</button></div>
   </section>
   <Preview api={api} id={result.id} seg={seg} visualization={result.report.mri_visualization} onAttach={source=>operation("Attaching exact MRI for visualization…",async()=>{const r=await mriAttachSource(token,result.id,source);setResult({id:result.id,report:r.value,raw:r.text})})}/>
   <section className="panel"><h2>Historical MedGemma and hybrid review</h2><Status value={hybrid?.status}/><p className="notice">Original proposals remain unverified. Conflicts are not presented as accepted findings. No live MedGemma inference. Clinical context remains independent of the image observations.</p>
    {hybrid?.records?.length>0?<><p>{hybrid.proxy_conflicts} proxy conflicts · {hybrid.human_confirmed_observations} human-confirmed observations</p><div className="table-scroll"><table><thead><tr><th>Sequence / slice</th><th>Original observation</th><th>Verification</th><th>Pixel proxy MAE</th></tr></thead><tbody>{hybrid.records.flatMap(row=>row.audits.map(a=><tr key={row.sequence+row.axial_index+a.question_id}><td>{row.sequence} · {row.axial_index}</td><td>{human(a.original_proposal)}</td><td><Status value={a.audit_status}/></td><td>{row.metrics.mirrored_pixel_mae?.toFixed(2)??'—'}</td></tr>))}</tbody></table></div><p className="muted">{hybrid.note}</p></>:<p className="muted">No matching validated historical observation bundle for this MRI input.</p>}
   </section>
   <NeuroContext key={result.id+":"+(result.report.neurological_revision||"none")} report={result.report} onSave={saveContext} onRetrieve={payload=>operation("Retrieving neurological evidence…",async()=>{const r=await api(mriReportPath(result.id)+"/neurological-evidence","POST",payload);setResult({id:result.id,report:r.value,raw:r.text})})} onClear={payload=>operation("Removing neurological context…",async()=>{const r=await api(mriReportPath(result.id)+"/neurological-context/clear","POST",payload);setResult({id:result.id,report:r.value,raw:r.text})})}/>
   <NextSteps report={result.report}/><details className="panel"><summary>Scope and limitations</summary><p>{result.report.warning}</p><ul>{result.report.limitations.map(x=><li key={x}>{x==="No calibration, clinical data, RAG, VLM, treatment, or clinical-grade segmentation."?"Segmentation model alone has no calibration, clinical data, RAG, VLM or treatment capability; not clinical-grade segmentation.":x}</li>)}</ul><p>Neurological clinical context is independent of the segmentation. Neurological evidence is retrieved separately from the confirmed fictional context. Breast-specific rules are never applied to MRI cases.</p></details>
  </>}
  <section className="panel no-print"><div className="row between"><h2>MRI assessment history</h2><button className="secondary" onClick={()=>operation('Loading MRI history…',refresh)}>Refresh</button></div>
   {!history.length?<p className="muted">No MRI reports loaded. Refresh to retrieve saved reports.</p>:<div className="table-scroll"><table><thead><tr><th>Report ID / case</th><th>Status</th><th>Actions</th></tr></thead><tbody>{history.map(h=><tr key={h.assessment_id}><td><strong className="report-id">{displayReportId(h,h.assessment_id,'brain_mri')}</strong><small className="block">{h.research_case_id||'Unavailable'}</small></td><td><Status value={h.status}/></td><td><div className="row"><button className="text-button" onClick={()=>operation('Opening MRI report…',()=>open(h.assessment_id))}>Open</button><button className="danger" onClick={()=>setDeleteId(h.assessment_id)}>Delete</button></div></td></tr>)}</tbody></table></div>}
   {deleteId&&<div className="notice">Delete the selected MRI report and its stored images/mask?<div className="actions left"><button className="secondary" onClick={()=>setDeleteId(null)}>Cancel</button><button className="danger" onClick={()=>operation('Deleting MRI report…',async()=>{await api(mriReportPath(deleteId),'DELETE');if(result?.id===deleteId){setResult(null);setShowUpload(true);setFile(null);setConsent(false)};setDeleteId(null);await refresh()})}>Confirm deletion</button></div></div>}
  </section>
 </div>
}
