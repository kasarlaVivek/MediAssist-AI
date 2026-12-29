// @vitest-environment jsdom
import React from 'react'
import {afterEach,it,expect,vi} from 'vitest'
import {cleanup,fireEvent,render,screen} from '@testing-library/react'
import App from './App'
import {mriUpload} from './api'
const token='t'.repeat(32),id='a'.repeat(32)
const model={phase:6,data_mode:'synthetic',classifier:{checkpoint_status:'present_not_loaded'}}
const availability={checkpoint_status:'approved_artifacts_present'}
const r=v=>({ok:true,status:200,text:async()=>JSON.stringify(v),json:async()=>v})
afterEach(()=>{cleanup();vi.unstubAllGlobals()})
async function connect(fetch){
 vi.stubGlobal('fetch',fetch)
 render(<App/>)
 fireEvent.change(screen.getByLabelText('Operator token'),{target:{value:token}})
 fireEvent.click(screen.getByRole('button',{name:'Connect workspace'}))
 await screen.findByRole('heading',{name:'New assessment'})
 fireEvent.click(screen.getByRole('button',{name:/Brain glioma MRI/}))
 await screen.findByRole('heading',{name:'Brain MRI assessment'})
}
it('uses a separate MRI route and does not send breast clinical data',async()=>{
 const report={research_case_id:'SYN-MRI-001',segmentation:{status:'region_estimate_available',predicted_foreground_voxels:12,preview_axial_index:8,canonical_shape:[16,18,16]},
  hybrid:{status:'historical_review_required',proxy_conflicts:1,human_confirmed_observations:0,records:[{sequence:'FLAIR',axial_index:8,metrics:{mirrored_pixel_mae:40},
  audits:[{question_id:'brightness_pattern',original_proposal:'no_clear_visible_difference',audit_status:'proxy_conflict'}]}]},warning:'Research only',limitations:[]}
 const fetch=vi.fn((url,opt)=>{
  if(url.endsWith('/api/v1/models'))return Promise.resolve(r(model))
  if(url.endsWith('/mri/models'))return Promise.resolve(r(availability))
  if(url.includes('/mri/assessments?'))return Promise.resolve(r({assessment_id:id}))
  if(url.endsWith('/segmentation-preview'))return Promise.resolve({ok:true,status:200,headers:{get:()=> 'image/png'},blob:async()=>new Blob(['fixture'])})
  if(url.endsWith('/'+id))return Promise.resolve(r(report))
  if(url.endsWith('/mri/assessments'))return Promise.resolve(r({assessments:[]}))
  throw Error('Unexpected URL '+url)
 })
 vi.stubGlobal('URL',class extends URL{static createObjectURL(){return 'blob:preview'} static revokeObjectURL(){}})
 await connect(fetch)
 expect(screen.getByRole('button',{name:'Run MRI segmentation'}).disabled).toBe(true)
 const f=new File(['fixture'],'BRATS_038.nii.gz')
 fireEvent.change(screen.getByLabelText('Original MRI (.nii.gz)'),{target:{files:[f]}})
 fireEvent.click(screen.getByRole('checkbox',{name:/I confirm/}))
 await screen.findByText('Approved artifacts present')
 fireEvent.submit(screen.getByRole('button',{name:'Run MRI segmentation'}).closest('form'))
 expect(await screen.findByRole('heading',{name:'Experimental segmentation report'})).toBeTruthy()
 expect(screen.getByText('Proxy conflict')).toBeTruthy()
 expect(screen.getByText('No clear visible difference')).toBeTruthy()
 const request=fetch.mock.calls.find(([u])=>u.includes('/mri/assessments?'))
 expect(request[1].body).toBe(f)
 expect(request[1].headers['Content-Type']).toBe('application/octet-stream')
 expect(request[0]).toContain('declare_msd_input=yes')
})
it('keeps MRI disabled when approved files are missing',async()=>{
 await connect(vi.fn(u=>Promise.resolve(r(u.endsWith('/mri/models')?{checkpoint_status:'missing_or_invalid_dependencies_or_artifacts'}:model))))
 expect(await screen.findByText(/MRI is disabled until/)).toBeTruthy()
 expect(screen.getByRole('button',{name:'Run MRI segmentation'}).disabled).toBe(true)
})
it('rejects bad ID, non-NIfTI upload and remote destination before fetch',async()=>{
 const fetch=vi.fn();vi.stubGlobal('fetch',fetch)
 await expect(mriUpload(token,'bad',new File(['a'],'x.nii.gz'))).rejects.toThrow()
 await expect(mriUpload(token,'SYN-1',new File(['a'],'x.png'))).rejects.toThrow()
 await expect(mriUpload(token,'SYN-1',new File(['a'],'x.nii.gz'),'https://example.com')).rejects.toThrow()
 expect(fetch).not.toHaveBeenCalled()
})
it('compatible research mode requires new declaration and marks the report unvalidated',async()=>{
 const report={research_case_id:'SYN-MRI-001',input_review:{mode:'compatible_research'},segmentation:{status:'region_estimate_available',predicted_foreground_voxels:12,preview_axial_index:8,canonical_shape:[64,64,32]},hybrid:{status:'not_available_for_this_input'},warning:'Research only',limitations:[]}
 const fetch=vi.fn((url,opt)=>{
  if(url.endsWith('/api/v1/models'))return Promise.resolve(r(model))
  if(url.endsWith('/mri/models'))return Promise.resolve(r({...availability,compatible_research_upload:true}))
  if(url.includes('/mri/assessments?'))return Promise.resolve(r({assessment_id:id}))
  if(url.endsWith('/segmentation-preview'))return Promise.resolve({ok:true,status:200,headers:{get:()=> 'image/png'},blob:async()=>new Blob(['fixture'])})
  if(url.endsWith('/'+id))return Promise.resolve(r(report))
  if(url.endsWith('/mri/assessments'))return Promise.resolve(r({assessments:[]}))
  throw Error('Unexpected URL '+url)
 })
 vi.stubGlobal('URL',class extends URL{static createObjectURL(){return 'blob:preview'} static revokeObjectURL(){}})
 await connect(fetch)
 await screen.findByText('Approved artifacts present')
 const f=new File(['fixture'],'new.nii.gz')
 fireEvent.change(screen.getByLabelText('Original MRI (.nii.gz)'),{target:{files:[f]}})
 fireEvent.click(screen.getByRole('checkbox',{name:/I confirm/}))
 fireEvent.change(screen.getByLabelText('Research input mode'),{target:{value:'compatible_research'}})
 expect(screen.getByRole('button',{name:'Run MRI segmentation'}).disabled).toBe(true)
 fireEvent.click(screen.getByRole('checkbox',{name:/I confirm authorized/}))
 fireEvent.submit(screen.getByRole('button',{name:'Run MRI segmentation'}).closest('form'))
 expect(await screen.findByText(/Compatible research input: format checks passed/)).toBeTruthy()
 const req=fetch.mock.calls.find(([url])=>url.includes('/mri/assessments?'))
 expect(req[0]).toContain('input_mode=compatible_research');expect(req[0]).toContain('declare_compatible_input=yes')
 expect(req[1].body).toBe(f)
})
it('opens an existing compatible MRI report and saves context without uploading MRI again',async()=>{
 let report={research_case_id:'SYN-MRI-086',input_review:{mode:'compatible_research'},segmentation:{status:'region_estimate_available',predicted_foreground_voxels:12,preview_axial_index:8,canonical_shape:[64,64,32]},hybrid:{status:'not_available_for_this_input'},warning:'Research only',limitations:[],clinical_context:{status:'not_entered'}}
 const fetch=vi.fn((url,opt)=>{
  if(url.endsWith('/api/v1/models'))return Promise.resolve(r(model))
  if(url.endsWith('/mri/models'))return Promise.resolve(r({...availability,compatible_research_upload:true}))
  if(url.endsWith('/segmentation-preview'))return Promise.resolve({ok:true,status:200,headers:{get:()=> 'image/png'},blob:async()=>new Blob(['fixture'])})
  if(url.endsWith('/neurological-context')){
   report={...report,neurological_revision:'a'.repeat(64),clinical_context:{input:JSON.parse(opt.body),status:'synthetic_context_confirmed'}}
   return Promise.resolve(r(report))
  }
  if(url.endsWith('/neurological-evidence')){
   report={...report,medical_evidence:{status:'retrieved',topics:[],summary:{topics_with_matches:1,present_topics:1,not_queried_count:0}}}
   return Promise.resolve(r(report))
  }
  if(url.endsWith('/neurological-context/clear')){
   report={...report,neurological_revision:null,clinical_context:{status:'not_entered'},medical_evidence:{status:'not_requested_no_confirmed_context'}}
   return Promise.resolve(r(report))
  }
  if(url.endsWith('/'+id))return Promise.resolve(r(report))
  if(url.endsWith('/mri/assessments'))return Promise.resolve(r({assessments:[{assessment_id:id,research_case_id:'SYN-MRI-086',status:'research_review_required'}]}))
  throw Error('Unexpected URL '+url)
 })
 vi.stubGlobal('URL',class extends URL{static createObjectURL(){return 'blob:preview'} static revokeObjectURL(){}})
 await connect(fetch)
 fireEvent.click(screen.getByRole('button',{name:'Refresh',exact:true}))
 await screen.findByText('SYN-MRI-086')
 fireEvent.click(screen.getByRole('button',{name:'Open',exact:true}))
 await screen.findByRole('heading',{name:'Neurological clinical context'})
 fireEvent.click(screen.getByRole('button',{name:'Add neurological symptom'}))
 fireEvent.change(screen.getByLabelText('Presence'),{target:{value:'present'}})
 fireEvent.click(screen.getByRole('checkbox',{name:/I reviewed/}))
 fireEvent.submit(screen.getByRole('button',{name:'Confirm and save context'}).closest('form'))
 await screen.findByText(/Confirmed synthetic context/)
 const req=fetch.mock.calls.find(([url])=>url.endsWith('/neurological-context'))
 expect(req[0]).toContain('/mri/assessments/'+id)
 expect(JSON.parse(req[1].body)).toMatchObject({case_id:'SYN-MRI-086',modality:'brain_mri',symptoms:[{concept:'headache',presence:'present'}]})
 expect(fetch.mock.calls.filter(([url])=>url.includes('/mri/assessments?')).length).toBe(0)
 fireEvent.click(screen.getByRole('button',{name:'Retrieve neurological evidence'}))
 await screen.findByText(/1 of 1 present topics matched/)
 expect(JSON.parse(fetch.mock.calls.find(([url])=>url.endsWith('/neurological-evidence'))[1].body)).toEqual({case_id:'SYN-MRI-086',expected_revision:'a'.repeat(64)})
 fireEvent.click(screen.getByRole('button',{name:'Remove context only'}))
 fireEvent.click(screen.getByRole('button',{name:'Confirm remove context'}))
 await screen.findByRole('button',{name:'Confirm and save context'})
 expect(fetch.mock.calls.some(([url])=>url.endsWith('/neurological-context/clear'))).toBe(true)
 fireEvent.click(screen.getByRole('button',{name:'Add neurological symptom'}))
 fireEvent.change(screen.getByLabelText('Presence'),{target:{value:'present'}})
 fireEvent.click(screen.getByRole('checkbox',{name:/I reviewed/}))
 fireEvent.click(screen.getByRole('button',{name:'Save context and retrieve evidence'}))
 await screen.findByText(/1 of 1 present topics matched/)
 expect(fetch.mock.calls.filter(([url])=>url.endsWith('/neurological-evidence')).length).toBe(2)
 expect(fetch.mock.calls.filter(([url])=>url.includes('/mri/assessments?')).length).toBe(0)
})
