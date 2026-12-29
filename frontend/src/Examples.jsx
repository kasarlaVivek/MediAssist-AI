import Guide from './Guide'
import {BeforeAnalysis,attachReviewed} from './BeforeAnalysis'
import {Preview} from './Studio'
﻿import {useState} from 'react'

const examples=[
 {name:'Breast tissue',description:'See which areas influenced the result.',choices:[['breast-a','Image A · saved observations'],['breast-b','Image B · no saved observations']]},
 {name:'Brain MRI',description:'Explore a 3D scan without uploading files.',choices:[['mri','3D research scan']]},
 {name:'Brain tumor type',description:'Compare three types in known tumor cases.',choices:[['slice-a','Slice A · meningioma'],['slice-b','Slice B · pituitary tumor'],['slice-c','Slice C · glioma']]}
]

function Example({item,run,busy,api,mode}){
 const [choice,setChoice]=useState(item.choices[0][0])
 return <section className="panel example-card">
  <Preview api={api} sample={choice} label={item.name}/><div className="row between"><h2>{item.name}</h2><Guide compact api={api} label={'Explain '+item.name} start={choice==='mri'?2:choice.startsWith('slice')?1:0}/></div><p>{item.description}</p>
  {item.choices.length===1?<strong>{item.choices[0][1]}</strong>:
   <select aria-label={item.name+' example'} value={choice} onChange={e=>setChoice(e.target.value)} disabled={busy}>
    {item.choices.map(([id,label])=><option value={id} key={id}>{label}</option>)}
   </select>}
  {mode!=='combined'&&<button className="primary" disabled={busy} onClick={()=>run(choice)}>Analyze {item.name==='Brain MRI'?'brain MRI':item.name.toLowerCase()}</button>}
  {mode!=='image'&&(choice.startsWith('breast-')?<><button className="primary" disabled={busy} onClick={()=>run('custom',choice)}>Choose symptoms or type notes</button><button className="secondary" disabled={busy} onClick={()=>run('review',choice)}>Use prefilled notes</button></>:
   <BeforeAnalysis api={api} disabled={busy} caseId={'SYN-'+choice.toUpperCase()} mri={choice==='mri'} run={context=>run(choice,context)}/>)}
 </section>
}

export default function Examples({run,busy,api,profile,mode}){
 return <>
  <p className="case-intro">{mode==='combined'?'Review fictional symptoms alongside the image. They do not change the image score.':mode==='image'?'Choose a sample below to analyze.':'Choose a sample. Use the info button for an explanation.'}</p>
  <div className="example-grid">{examples.map(item=><Example mode={mode} api={api} key={item.name} item={item} run={run} busy={busy}/>)}</div>
  <p className="mini">{profile?'Fictional cases are saved in My reports.':'Temporary visit. Export reports before leaving or refreshing.'} Sessions expire after 30 minutes of inactivity.</p>
  <details className="panel"><summary>Which files do I need?</summary>
   <p>No files are needed for the examples or the symptom guide. For your own research images, use the format shown in operator access.</p>
   <p>A microscope image is a single picture. Segmentation needs a complete 3D MRI with four aligned image sequences. Use the original .nii.gz volume. Keep it compressed and do not put it inside a ZIP archive. A screenshot or a renamed photo cannot replace it.</p>
   <p>The tumor-type model uses a single prepared contrast-enhanced MRI slice from a known tumor case. It cannot screen for a tumor in an ordinary photograph or a healthy scan.</p>
  </details>
 </>
}
