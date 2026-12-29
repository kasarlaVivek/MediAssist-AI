// @vitest-environment jsdom
// Optional live contract test with authorized/artificial local fixture files only.
// See docs/PHASE_7_DASHBOARD.md. Skips when test environment is not set.
import React from 'react'
import {readFileSync} from 'node:fs'
import {request as httpRequest} from 'node:http'
import {afterEach,describe,it,expect,vi} from 'vitest'
import {cleanup,fireEvent,render,screen,waitFor,within} from '@testing-library/react'
import App from './App'
const env=process.env
const enabled=Boolean(env.PHASE7_TEST_TOKEN&&env.PHASE7_TEST_IMAGE)
afterEach(()=>{cleanup();vi.restoreAllMocks();vi.unstubAllGlobals()})
function upload(label,path,mime) {
 const bytes=readFileSync(path)
 const file=new File([bytes],path.split(/[\\/]/).pop(),{type:mime})
 Object.defineProperty(file,'text',{value:async()=>bytes.toString('utf8')})
 fireEvent.change(screen.getByLabelText(label),{target:{files:[file]}})
}
const click=(name)=>fireEvent.click(screen.getByRole('button',{name}))
const heading=(name)=>screen.findByRole('heading',{name},{timeout:name==='Assessment report'?180000:15000})
describe.runIf(enabled)('live local API UI contract',()=>{
 it('runs the full review-first workflow, exports and reopens/deletes an assessment',async()=>{
  // jsdom cannot render actual blob images, but the React image URL lifecycle is exercised.
  let nextBlob=0
  const revoke=vi.fn()
  vi.stubGlobal('URL',class extends URL {
   static createObjectURL(){return 'blob:local-test-'+(++nextBlob)}
   static revokeObjectURL(url){revoke(url)}
  })
  // Node's fetch rejects jsdom AbortSignal objects; use a real local HTTP
  // transport for this test only. Unit tests verify browser fetch options.
  let createdId
  vi.stubGlobal('fetch',(url,options={})=>new Promise((resolve,reject)=>{
   const request=httpRequest(url,{method:options.method||'GET',headers:options.headers},res=>{
    const chunks=[];res.on('data',c=>chunks.push(c));res.on('end',()=>{
     const data=Buffer.concat(chunks)
     if(options.method==='POST' && res.statusCode===201 && new URL(url).pathname==='/api/v1/assessments') createdId=JSON.parse(data.toString()).assessment_id
     resolve({status:res.statusCode,ok:res.statusCode>=200&&res.statusCode<300,
      text:async()=>data.toString(),json:async()=>JSON.parse(data.toString()),
      blob:async()=>new Blob([data]),headers:{get:k=>res.headers[k]}})
    })
   });request.on('error',reject);request.setTimeout(300000,()=>request.destroy(Error('timeout')));request.end(options.body)
  }))
  const anchor=vi.spyOn(HTMLAnchorElement.prototype,'click').mockImplementation(()=>{})
  render(<App/>)
  fireEvent.change(screen.getByLabelText('Operator token'),{target:{value:env.PHASE7_TEST_TOKEN}})
  click('Connect workspace')
  await heading('New assessment')
  click('Load synthetic demo')
  fireEvent.click(screen.getByRole('checkbox',{name:/I confirm/}))
  upload('Select image',env.PHASE7_TEST_IMAGE,'image/png')
  click('Continue →');click('Review symptoms →')
  await heading('Check the suggested symptoms')
  screen.getByText(/Saved suggestions match/)
  await screen.findByLabelText('Decision for note-006',{}, {timeout:30000})
  for(const id of ['structured-001','note-001','note-002','note-003']) fireEvent.change(screen.getByLabelText('Decision for '+id),{target:{value:'accept'}})
  for(const id of ['note-004','note-005','note-006']) fireEvent.change(screen.getByLabelText('Decision for '+id),{target:{value:'unresolved'}})
  fireEvent.click(screen.getByRole('checkbox',{name:/I reviewed/}))
  click('Preview verified evidence')
  await heading('Ready for assessment')
  expect(screen.getAllByText('Partial evidence',{exact:true}).length).toBeGreaterThan(0)
  click('Run assessment')
  await heading('Assessment report')
  click('Download report JSON');expect(anchor).toHaveBeenCalled()
  // Wait for the delayed download cleanup before restoring jsdom's URL.
  const downloadUrl=anchor.mock.contexts.at(-1).href
  await waitFor(()=>expect(revoke).toHaveBeenCalledWith(downloadUrl),{timeout:5000})
  const opts={headers:{Authorization:'Bearer '+env.PHASE7_TEST_TOKEN}}
  const base=import.meta.env.VITE_API_BASE_URL||'http://127.0.0.1:8000'
  expect(createdId).toMatch(/^[a-f0-9]{32}$/)
  const id=createdId
  const result=await (await fetch(base+'/api/v1/assessments/'+id,opts)).json()
  expect(result.image_analysis.classifier.status).toBe('available')
  expect(result.image_analysis.vlm.status).toBe('answered')
  expect(result.clinical_analysis.status).toBe('reviewed_with_unresolved')
  expect(result.llm_symptom_analysis.status).toBe('reviewed_suggestions')
  expect(result.medical_evidence.status).toBe('partial_evidence')
  if(env.PHASE7_TEST_EXPECTED) {
   const prior=JSON.parse(readFileSync(env.PHASE7_TEST_EXPECTED,'utf8'))
   for(const key of ['clinical_analysis','llm_symptom_analysis','medical_evidence']) expect(result[key]).toEqual(prior[key])
  }
  console.log('Live image branch statuses:',Object.fromEntries(Object.entries(result.image_analysis).map(([k,v])=>[k,v.status])))
  click('View history');await heading('Assessment history')
  const reportId='MA-BREAST-'+id.toUpperCase()
  const row=(await screen.findByText(reportId)).closest('tr')
  fireEvent.click(within(row).getByRole('button',{name:'Open'}));await heading('Assessment report')
  click('View history');await heading('Assessment history')
  fireEvent.click(within((await screen.findByText(reportId)).closest('tr')).getByRole('button',{name:'Delete'}))
  click('Confirm deletion')
  await waitFor(()=>expect(screen.queryByText(reportId)).toBeNull())
  click('Lock workspace');expect(screen.getByLabelText('Operator token').value).toBe('')
 },240000)
})
