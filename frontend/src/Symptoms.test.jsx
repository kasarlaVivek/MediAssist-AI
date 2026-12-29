// @vitest-environment jsdom
import {afterEach,it,expect,vi} from 'vitest'
import {cleanup,fireEvent,render,screen} from '@testing-library/react'
import App from './App'
import Symptoms,{NextSteps} from './Symptoms'
import guide from './guidance.json'

afterEach(()=>{cleanup();vi.unstubAllGlobals()})
const click=text=>fireEvent.click(screen.getByText(text))
it('opens directly and keeps personal answers offline, even at emergency priority',()=>{
 const fetch=vi.fn()
 vi.stubGlobal('fetch',fetch)
 render(<App/>)
 click('Symptom assessment')
 click('Neurological symptoms')
 click('Headache')
 click(/Vomiting or eye/)
 screen.getByRole('heading',{name:'Seek urgent medical advice today'})
 click(/Sudden face droop/)
 screen.getByRole('heading',{name:'Call local emergency services now'})
 expect(screen.queryByText('When did this start?')).toBeNull()
 click('Review guidance and sources')
 screen.getByRole('heading',{name:'Call local emergency services now'})
 expect(screen.queryByText('Save fictional example')).toBeNull()
 expect(fetch).not.toHaveBeenCalled()
})
it('clears dependent answers on changes and saves only after confirmation',async()=>{
 const api=vi.fn(async(_,__,answers)=>({value:{answers,report_id:'MA-SYMPTOMS-X',guidance:[]}}))
 render(<Symptoms api={api}/>)
 click('Breast changes')
 click('Breast pain')
 click(/High temperature/)
 click('Breast pain')
 expect(screen.queryByText(/High temperature/)).toBeNull()
 expect(screen.getByText('Review guidance and sources').disabled).toBe(true)
 click('Neurological symptoms')
 click('Headache')
 click('Review guidance and sources')
 expect(screen.getByText('Save fictional example').disabled).toBe(true)
 expect(api).not.toHaveBeenCalled()
 click(/These answers describe/)
 click('Save fictional example')
 await screen.findByText('Saved in My reports.')
 expect(api).toHaveBeenCalledWith('/api/v1/symptoms/assessments','POST',{topic:'neuro',selected:['headache'],duration:'unknown',course:'unknown',fictional:true})
})
it('keeps confirmed breast guidance independent of a benign image result',()=>{
 render(<NextSteps report={{image_analysis:{classifier:{experimental_prediction:'benign'}},clinical_analysis:{context:{symptoms:[{symptom:{concept:'breast_lump',presence:'present'}},{symptom:{concept:'breast_pain',presence:'absent'}}]}}}}/>)
 screen.getByText(guide.questions.breast_lump[1])
 expect(screen.queryByText(guide.questions.breast_pain[1])).toBeNull()
})
