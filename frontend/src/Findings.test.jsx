// @vitest-environment jsdom
import {afterEach,it,expect} from 'vitest'
import {cleanup,render,screen} from '@testing-library/react'
import {Findings} from './Studio'

afterEach(cleanup)
const original={
 research_case_id:'SYN-SLICE-C',
 input_review:{status:'exact_held_out_slice',pixel_sha256:'5afe39615e8c6ddd30eb6c2684ca6b0dbb794b35a1032a49ee4a3221d31822bb'},
 classifier:{manifest_sha256:'cb981b5929c0cc8991770573d393de8ef60a94738481566b069d59c14aa54558',experimental_prediction:'meningioma',model_scores:{meningioma:0.97116}}
}
it('retains the real prediction and reference for a historical report',()=>{
 render(<Findings report={original}/>)
 screen.getByRole('heading',{name:/meningioma/i})
 screen.getByText(/Dataset label: Glioma. The prediction differs/)
})
it('does not infer a reference label from a case name',()=>{
 render(<Findings report={{...original,input_review:{status:'compatible_declared_unvalidated'}}}/>)
 expect(screen.queryByText(/Dataset label/)).toBeNull()
})
