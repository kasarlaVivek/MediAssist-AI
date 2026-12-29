import {useState, useRef, useEffect} from 'react'
import {createPortal} from 'react-dom'
import NeuroContext from './NeuroContext'
import {brainClassifierPath,mriReportPath} from './api'

export function Modal({label,close,children}){
 const ref=useRef(null)
 useEffect(()=>{
  const d=ref.current
  d.showModal()
  return ()=>d.close()
 },[])
 return createPortal(<dialog ref={ref} className="learn-modal" aria-label={label} onCancel={close} onSubmit={e=>e.stopPropagation()}>
  <div className="learn-heading"><strong>{label}</strong><button type="button" className="secondary" onClick={close}>Close</button></div>
  {children}
 </dialog>, document.body)
}

export function BeforeAnalysis({api,caseId,mri,run,disabled}){
 const [show,setShow]=useState(false),[checking,setChecking]=useState(false),[error,setError]=useState('')
 async function confirm(payload,evidence=false){
  setChecking(true)
  setError('')
  try{
   await api('/api/v1/context/check','POST',payload)
  }catch(e){
   setError(e.message);setChecking(false);return
  }
  setChecking(false);setShow(false);run({payload,evidence})
 }
 return <>
  <button type="button" className="secondary" disabled={disabled} onClick={()=>{setError('');setShow(true)}}>Add symptoms before analysis</button>
  {show&&<Modal label={mri?'Brain MRI · optional context':'Tumor type · optional context'} close={()=>setShow(false)}>
   <fieldset disabled={checking} className="workspace-fieldset">
    <NeuroContext before report={{research_case_id:caseId}} modality={mri?'brain_mri':'brain_t1ce_2d_slice'} onSave={confirm}/>
   </fieldset>
   {error&&<p className="error-banner" role="alert">{error}</p>}
  </Modal>}
 </>
}

export async function attachReviewed(api,id,context){
 if(!context)return ''
 const {payload,evidence}=context
 const path=(payload.modality==='brain_mri'?mriReportPath:brainClassifierPath)(id)
 let saved
 try{
  saved=await api(path+'/neurological-context','POST',payload)
 }catch{return 'Image report created. Check the context section before retrying the save.'}
 if(evidence){
  try{
   await api(path+'/neurological-evidence','POST',{case_id:payload.case_id,expected_revision:saved.value.neurological_revision})
  }catch{return 'Symptoms saved. Retry evidence retrieval in the report.'}
 }
 return ''
}
