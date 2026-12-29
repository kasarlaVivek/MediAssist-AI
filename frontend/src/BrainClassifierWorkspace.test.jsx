// @vitest-environment jsdom
import React from 'react'
import {afterEach,it,expect,vi} from 'vitest'
import {cleanup,fireEvent,render,screen,waitFor} from '@testing-library/react'
import BrainClassifierWorkspace from './BrainClassifierWorkspace'
import App from './App'
afterEach(()=>{cleanup();vi.unstubAllGlobals()})
const id='d'.repeat(32)
const report={research_case_id:'SYN-CLASS-001',report_id:'MA-BRAINCLASS-'+id.toUpperCase(),classifier:{status:'score_above_review_threshold',experimental_prediction:'glioma',model_scores:{meningioma:.1,glioma:.8,pituitary_tumor:.1},review_threshold:.65},input_review:{status:'exact_held_out_slice'},explainability:{status:'no_positive_cam',warning:'Not a boundary'},warning:'Research only'}
it('disabled until bundle is available and known-tumor input confirmed',async()=>{
 const api=vi.fn().mockResolvedValue({value:{status:'missing_invalid_or_failed_research_bundle'}})
 render(<BrainClassifierWorkspace api={api} onBusy={()=>{}}/>)
 await screen.findByText(/Install a completed Phase 9.5/)
 expect(screen.getByRole('button',{name:'Run tumor-type classification'}).disabled).toBe(true)
})
it('runs separate 2D classifier and shows model scores without segmentation claim',async()=>{
 const api=vi.fn((path,method)=>{
  if(path.endsWith('/models'))return Promise.resolve({value:{status:'research_bundle_verified'}})
  if(path.endsWith('/assessments')&&method==='POST')return Promise.resolve({value:{assessment_id:id}})
  if(path.endsWith('/'+id))return Promise.resolve({value:report,text:JSON.stringify(report)})
  if(path.endsWith('/preview'))return Promise.resolve(new Blob(['fixture'],{type:'image/png'}))
  throw Error('Unexpected '+path)
 })
 vi.stubGlobal('URL',class extends URL{static createObjectURL(){return 'blob:fixture'}static revokeObjectURL(){}})
 render(<BrainClassifierWorkspace api={api} onBusy={()=>{}}/>)
 await screen.findByText('Research bundle verified')
 fireEvent.change(screen.getByLabelText('Known tumor T1-CE slice (.png)'),{target:{files:[new File(['fixture'],'heldout.png',{type:'image/png'})]}})
 const run=screen.getByRole('button',{name:'Run tumor-type classification'})
 expect(run.disabled).toBe(true)
 fireEvent.click(screen.getByRole('checkbox'))
 fireEvent.submit(run.closest('form'))
 await screen.findByText('MA-BRAINCLASS-'+id.toUpperCase())
 expect(screen.getByText('80.00%')).toBeTruthy()
 expect(api).toHaveBeenCalledWith('/api/v1/brain-classifier/assessments','POST',expect.objectContaining({data_mode:'synthetic',declare_known_tumor_t1ce:true,input_mode:'approved_held_out'}))
 expect(api.mock.calls.some(([url])=>url.startsWith('/api/v1/mri/'))).toBe(false)
})
it('shared history opens the classifier report via its own route',async()=>{
 const models={phase:6,data_mode:'synthetic',classifier:{checkpoint_status:'present_not_loaded'},phase95_classifier:{status:'research_bundle_verified'}}
 const res=v=>({ok:true,status:200,text:async()=>JSON.stringify(v)})
 const fetch=vi.fn((url)=>{
  if(url.endsWith('/api/v1/models'))return Promise.resolve(res(models))
  if(url.endsWith('/brain-classifier/models'))return Promise.resolve(res(models.phase95_classifier))
  if(url.endsWith('/brain-classifier/assessments'))return Promise.resolve(res({assessments:[{assessment_id:id,research_case_id:'SYN-CLASS-001',report_id:report.report_id,status:'research_review_required'}]}))
  if(url.endsWith('/brain-classifier/assessments/'+id))return Promise.resolve(res(report))
  if(url.endsWith('/assessments'))return Promise.resolve(res({assessments:[]}))
  if(url.endsWith('/preview'))return Promise.resolve({ok:false,status:404})
  throw Error('Unexpected '+url)
 })
 vi.stubGlobal('fetch',fetch);render(<App/>);fireEvent.change(screen.getByLabelText('Operator token'),{target:{value:'t'.repeat(32)}});fireEvent.click(screen.getByRole('button',{name:'Connect workspace'}))
 await screen.findByRole('heading',{name:'New assessment'})
 fireEvent.click(screen.getByRole('button',{name:/Assessment history/}))
 await screen.findByText(report.report_id)
 fireEvent.change(screen.getByLabelText('Workflow'),{target:{value:'brain_classifier'}})
 fireEvent.click(screen.getByRole('button',{name:'Open',exact:true}))
 await screen.findByRole('heading',{name:'Brain tumor-type assessment'})
 expect(fetch.mock.calls.some(([u])=>u.endsWith('/brain-classifier/assessments/'+id))).toBe(true)
})
it('saves independent typed context without touching the image scores or MRI route',async()=>{
 const contextual={...report,clinical_context:{status:'synthetic_context_confirmed',input:{age:45,symptoms:[],history:[]}},neurological_revision:'r'}
 const api=vi.fn((path,method)=>{
  if(path.endsWith('/models'))return Promise.resolve({value:{status:'research_bundle_verified'}})
  if(path.endsWith('/neurological-context')&&method==='POST')return Promise.resolve({value:contextual,text:JSON.stringify(contextual)})
  if(path.endsWith('/'+id))return Promise.resolve({value:report,text:JSON.stringify(report)})
  if(path.endsWith('/preview'))return Promise.resolve(new Blob(['fixture'],{type:'image/png'}))
  throw Error('Unexpected '+path)
 })
 vi.stubGlobal('URL',class extends URL{static createObjectURL(){return 'blob:fixture'}static revokeObjectURL(){}})
 render(<BrainClassifierWorkspace api={api} onBusy={()=>{}} initialId={id}/>)
 await screen.findByRole('heading',{name:'Neurological clinical context'})
 fireEvent.change(screen.getByLabelText('Fictional adult age (optional)'),{target:{value:'45'}})
 fireEvent.click(screen.getByRole('checkbox'))
 fireEvent.submit(screen.getByRole('button',{name:'Confirm and save context'}).closest('form'))
 await screen.findByText('Confirmed synthetic context')
 expect(api).toHaveBeenCalledWith('/api/v1/brain-classifier/assessments/'+id+'/neurological-context','POST',expect.objectContaining({modality:'brain_t1ce_2d_slice',image_case_relation:'synthetic_unlinked',age:45}))
 expect(screen.getByText('80.00%')).toBeTruthy()
 expect(api.mock.calls.some(([url])=>url.startsWith('/api/v1/mri/'))).toBe(false)
})
