import {useState,useEffect} from 'react'
import {client,reportPath,mriReportPath,brainClassifierPath} from './api'
import {human} from './clinical'

export function Profiles({visit,busy,expanded}){
 const [key,setKey]=useState(''),[issued,setIssued]=useState(''),[error,setError]=useState(''),[creating,setCreating]=useState(false)
 async function create(){
  setCreating(true);setError('')
  try{const r=await client('')('/api/v1/profiles','POST');setIssued(r.value.key)}
  catch{setError('Profiles are unavailable. You can still try a temporary visit on the demo server.')}
  finally{setCreating(false)}
 }
 return <section className="panel profiles" hidden={!expanded}><h2>My reports</h2>
 <p>Your private key opens your saved cases. Keep it safe and never share it.</p>
 {issued?<><label>Save this key privately<input readOnly onFocus={e=>e.target.select()} value={issued}/></label>
 <button className="primary" disabled={busy} onClick={()=>visit(issued,true)}>I saved my key · enter profile</button></>:<>
 <button className="secondary" disabled={creating||busy} onClick={create}>Create a private profile</button>
 <label>Returning user<input type="password" placeholder="Paste your profile key" autoComplete="off" value={key} onChange={e=>setKey(e.target.value.trim())}/></label>
 <button className="primary" disabled={busy||!key} onClick={()=>visit(key)}>Open my profile</button></>}
 {error&&<p role="alert">{error}</p>}</section>
}

export function Preview({sample,api,label}){
 const [src,setSrc]=useState('')
 useEffect(()=>{
  let active=true,url
  setSrc('')
  api('/api/v1/examples/'+sample+'/preview','GET',undefined,'blob').then(blob=>{
   if(active){url=URL.createObjectURL(blob);setSrc(url)}
  }).catch(()=>{})
  return ()=>{active=false;if(url)URL.revokeObjectURL(url)}
 },[sample,api])
 return <div className="sample-picture">{src?<img src={src} alt={label+' research preview'}/>:<span>Research sample</span>}</div>
}

const paths={breast_research:reportPath,brain_mri:mriReportPath,brain_classifier:brainClassifierPath}
const names={symptoms:'Symptom assessment',breast_research:'Breast tissue',brain_mri:'MRI segmentation',brain_classifier:'Tumor type'}
export function Findings({report,compact=false}){
 const cl=report.image_analysis?.classifier||report.classifier
 const seg=report.segmentation
 const scores=Object.values(cl?.model_scores||{}).filter(Number.isFinite)
 const top=scores.length?Math.max(...scores):null
 const mri=Number.isFinite(seg?.predicted_foreground_voxels)
 const exactSlice=report.input_review?.status==='exact_held_out_slice'&&cl?.manifest_sha256==='cb981b5929c0cc8991770573d393de8ef60a94738481566b069d59c14aa54558'
 const gliomaReference=exactSlice&&[
  '5afe39615e8c6ddd30eb6c2684ca6b0dbb794b35a1032a49ee4a3221d31822bb',
  '4476d1260b40bd47c01997bb2d5735cd0198b112bbd0067f6474e9a0dfc7d5e7'
 ].includes(report.input_review.pixel_sha256)
 const review=cl?.status?.includes('abstain')||cl?.review_output==='abstain'||(top!==null&&top<(cl?.review_threshold??cl?.uncertainty?.review_threshold??0))
 const title=mri?'Region estimate':review?'Review needed':cl?.experimental_prediction?human(cl.experimental_prediction):'Review summary'
 return <section className="summary11">
 <div><p className="eyebrow">{mri?'Segmented voxels':top!==null?'Highest model score':'Context only'}</p>
 <strong>{mri?seg.predicted_foreground_voxels.toLocaleString('en-US'):top!==null?(100*top).toFixed(1)+'%':'—'}</strong>
 {top!==null&&<meter min="0" max="1" value={top} aria-label="Top model score"/>}</div>
 <div><h3>{title}</h3>
 <p>{gliomaReference?'Dataset label: Glioma. '+(cl.experimental_prediction&&cl.experimental_prediction!=='glioma'?'The prediction differs from the dataset label. Review the image with a specialist.':'This example is from a known tumor case.'):mri?'The mask estimates an annotated region that can include edema. It cannot determine tumor type.':top!==null?'A model score is not the chance of having cancer. Review the highlighted image regions and limitations.':'Review the supplied information and evidence below.'}</p>
 {!compact&&<small>Research only · {report.image_analysis?.vlm?.status==='answered'?'Saved MedGemma observations imported for this image':'No live MedGemma inference'} · Expert review required</small>}</div>
 </section>
}

export function Dashboard({rows,api}){
 const [ids,setIds]=useState(['','']),[reports,setReports]=useState([]),[error,setError]=useState('')
 useEffect(()=>{
  let active=true
  setReports([]);setError('')
  const pair=ids.map(id=>rows.find(r=>r.report_id===id))
  if(pair.every(Boolean))Promise.all(pair.map(r=>api(paths[r.workflow](r.assessment_id)))).then(results=>{
   if(active)setReports(results.map(r=>r.value))
  }).catch(()=>{if(active)setError('Could not load this pair. Refresh history and try again.')})
  return ()=>{active=false}
 },[ids,api,rows])
 const first=rows.find(r=>r.report_id===ids[0])
 return <div className="analytics no-print"><div className="counts">
 {Object.entries(names).map(([type,name])=>{
  const count=rows.filter(h=>h.workflow===type).length
  return <div key={type}><strong>{count}</strong> {name}<meter aria-label={name+' share'} min="0" max={rows.length||1} value={count}/></div>
 })}</div>
 {Object.keys(paths).some(k=>rows.filter(r=>r.workflow===k).length>1)&&<details><summary>Compare two reports</summary><p>Choose two runs from the same workflow. Case IDs may repeat. Differences between examples do not show disease progression.</p>
 <div className="pair">{ids.map((id,i)=><div key={i}><label>Report {i+1}<select aria-label={'Report '+(i+1)} value={id} disabled={i===1&&!first} onChange={e=>setIds(i?[ids[0],e.target.value]:[e.target.value,''])}>
 <option value="">Choose a report</option>
 {rows.filter(r=>paths[r.workflow]&&r.report_id&&(!i||(r.workflow===first?.workflow&&r.report_id!==first?.report_id))).map(r=><option key={r.report_id} value={r.report_id}>{r.research_case_id} · {r.report_id.slice(-8)}</option>)}</select></label>
 {reports[i]&&<Findings report={reports[i]} compact/>}</div>)}</div>{error&&<p role="alert">{error}</p>}</details>}
 </div>
}
