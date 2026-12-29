// @vitest-environment jsdom
import React from 'react'
import {afterEach,it,expect,vi} from 'vitest'
import {cleanup,fireEvent,render,screen,waitFor} from '@testing-library/react'
import {MriFinding,SliceViewer} from './MriVisualization'
import {mriAttachSource} from './api'
afterEach(()=>{cleanup();vi.unstubAllGlobals()})
const id='a'.repeat(32)
const seg={predicted_foreground_voxels:222605,preview_axial_index:87,canonical_shape:[240,240,155]}
const vis={status:'mask_only',planes:{axial:155,coronal:240,sagittal:240},measurement:{annotation_volume_cm3:222.605,voxel_volume_mm3:1,units_source:'operator_declared_mm',grid_fraction:0.0249}}

it('shows physical annotation volume only when available, never an inferred cancer probability',()=>{
 const {rerender}=render(<MriFinding seg={seg} visualization={vis}/>)
 expect(screen.getByText('Predicted annotation region identified')).toBeTruthy()
 expect(screen.getByText('222.61 cm³')).toBeTruthy()
 expect(screen.getByText(/operator-declared millimetre/)).toBeTruthy()
 rerender(<MriFinding seg={{...seg,predicted_foreground_voxels:0}} visualization={{...vis,measurement:{annotation_volume_cm3:null}}}/>)
 expect(screen.getByText('No region estimated')).toBeTruthy()
 expect(screen.getByText('Not available')).toBeTruthy()
 expect(screen.getByText(/cannot exclude disease/)).toBeTruthy()
})
it('navigates three planes with bounded requests and exact source confirmation',async()=>{
 const api=vi.fn().mockResolvedValue(new Blob(['fixture'],{type:'image/png'})),attach=vi.fn()
 vi.stubGlobal('URL',class extends URL{static createObjectURL(){return 'blob:fixture'}static revokeObjectURL(){}})
 render(<SliceViewer id={id} api={api} seg={seg} visualization={vis} onAttach={attach}/>)
 fireEvent.click(screen.getByRole('button',{name:'Explore MRI slices'}))
 await screen.findByAltText('Axial index 87 — binary predicted mask')
 fireEvent.click(screen.getByRole('button',{name:'Coronal'}))
 await screen.findByAltText('Coronal index 120 — binary predicted mask')
 fireEvent.click(screen.getByRole('button',{name:'Next slice'}))
 await screen.findByAltText('Coronal index 121 — binary predicted mask')
 fireEvent.click(screen.getByRole('button',{name:'Sagittal'}))
 await screen.findByAltText('Sagittal index 120 — binary predicted mask')
 fireEvent.change(screen.getByRole('slider'),{target:{value:'0'}})
 expect(screen.getByRole('button',{name:'Previous slice'}).disabled).toBe(true)
 await screen.findByAltText('Sagittal index 0 — binary predicted mask')
 expect(api).toHaveBeenCalledWith('/api/v1/mri/assessments/'+id+'/visualization/sagittal/0','GET',undefined,'blob')
 const file=new File(['fixture'],'BRATS_009.nii.gz')
 const button=screen.getByRole('button',{name:'Attach original for visualization'})
 fireEvent.change(screen.getByLabelText('Exact original MRI (.nii.gz)'),{target:{files:[file]}})
 expect(button.disabled).toBe(true)
 fireEvent.click(screen.getByRole('checkbox'))
 fireEvent.click(button)
 expect(attach).toHaveBeenCalledWith(file)
})
it('source attachment uses the existing report route and does not run a new assessment',async()=>{
 const fetch=vi.fn().mockResolvedValue({ok:true,text:async()=>JSON.stringify({mri_visualization:{status:'flair_and_mask_available'}})})
 vi.stubGlobal('fetch',fetch)
 const f=new File(['fixture'],'BRATS_009.nii.gz')
 const out=await mriAttachSource('token',id,f,'http://127.0.0.1:8000')
 expect(out.value.mri_visualization.status).toBe('flair_and_mask_available')
 const [url,opt]=fetch.mock.calls[0]
 expect(url).toContain('/mri/assessments/'+id+'/visualization-source?')
 expect(opt.body).toBe(f)
 expect(opt.headers.Authorization).toBe('Bearer token')
 expect(url).not.toContain('/assessments?')
})
