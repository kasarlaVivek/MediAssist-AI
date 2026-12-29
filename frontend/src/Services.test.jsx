// @vitest-environment jsdom
import {afterEach,it,expect,vi} from 'vitest'
import {cleanup,fireEvent,render,screen} from '@testing-library/react'
import {Welcome} from './Services'

afterEach(cleanup)
const click=name=>fireEvent.click(screen.getByRole('button',{name}))

it('starts each sample mode in one click and keeps symptoms private',()=>{
 const visit=vi.fn(),choose=vi.fn()
 render(<Welcome visit={visit} choose={choose}>{()=>null}</Welcome>)
 click('Symptom assessment')
 expect(choose).toHaveBeenCalledOnce()
 expect(visit).not.toHaveBeenCalled()
 click('Analyze an image')
 click('Image + symptoms')
 click('Explore sample cases')
 expect(visit.mock.calls).toEqual([[undefined,'image'],[undefined,'combined'],[undefined,'learn']])
})

it('opens and closes report access without starting a guest visit',()=>{
 const visit=vi.fn()
 render(<Welcome visit={visit}>{open=>open?<label>Profile key<input/></label>:null}</Welcome>)
 const reports=screen.getByRole('button',{name:'My reports'})
 expect(reports.getAttribute('aria-expanded')).toBe('false')
 fireEvent.click(reports)
 expect(reports.getAttribute('aria-expanded')).toBe('true')
 screen.getByLabelText('Profile key')
 fireEvent.click(reports)
 expect(screen.queryByLabelText('Profile key')).toBeNull()
 expect(visit).not.toHaveBeenCalled()
})
