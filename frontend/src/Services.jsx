import {useState} from 'react'

const services=[
 ['image','Analyze an image','Try a tissue sample, brain scan or tumor slice.','M3 7V3h4m10 0h4v4M3 17v4h4m10 0h4v-4M3 12h5l2-5 4 10 2-5h5'],
 ['symptoms','Symptom assessment','Check warning signs and next steps. No scan needed.','M9 5H5v16h14V5h-4M9 3h6v4H9zM8 12l1 1 2-2m2 1h3M8 17l1 1 2-2m2 1h3'],
 ['combined','Image + symptoms','Add fictional symptoms to a sample case.','M12 3H4v14h8M4 13l4-4 3 3M13 9h7v12H9v-4m7-5v6m-3-3h6'],
 ['learn','Explore sample cases','Six examples and a visual guide','M12 6C9 4 5 4 2 5v14c3-1 7-1 10 1 3-2 7-2 10-1V5c-3-1-7-1-10 1v14'],
 ['reports','My reports','Keep my history across visits','M5 3h10l4 4v14H5zM14 3v5h5M9 12h6m-6 4h5']
]

export function Services({select,disabled,expanded}){
 return <div className="service-grid">{services.map(([id,name,desc,icon])=>
  <button key={id} type="button" disabled={disabled} className={'service-link '+id}
   aria-label={name} aria-describedby={'hint-'+id} onClick={()=>select(id)}
   aria-expanded={id==='reports'?expanded:undefined}>
   <svg aria-hidden="true" viewBox="0 0 24 24"><path d={icon}/></svg>
   <strong>{name}</strong>
   <small id={'hint-'+id}>{id==='reports'&&expanded===undefined?'Open or export saved cases':desc}</small>
   <b aria-hidden="true">{id==='reports'&&expanded?'−':'→'}</b>
  </button>)}</div>
}

export function Welcome({visit,busy,children,choose,error}){
 const [reports,setReports]=useState(false)
 function select(id){
  if(id==='symptoms')return choose()
  if(id==='reports'){
   setReports(!reports)
   if(!reports)requestAnimationFrame(()=>document.getElementById('access12')?.focus())
   return
  }
  visit(undefined,id)
 }
 return <main className="welcome">
  <div className="welcome-intro">
   <h1>What would you like to do?</h1>
   <p>Start with a sample or check symptoms privately. No sign-in needed.</p>
  </div>
  <Services disabled={busy} select={select} expanded={reports}/>
  {busy&&<div role="status" className="notice">Opening your workspace…</div>}
  {error&&<p className="error-banner" role="alert">{error}</p>}
  <div id="access12" tabIndex="-1" className="access12">
   {children(reports)}
  </div>
  <p className="mini">Research demo only. No diagnosis or cancer screening. Use fictional cases for saved reports.</p>
 </main>
}
