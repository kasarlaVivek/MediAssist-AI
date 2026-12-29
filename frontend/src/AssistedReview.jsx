import {blankSymptom,changeSymptom,concepts,human} from './clinical'

export function QuickSymptoms({items,update}){
 function toggle(concept){
  const existing=items.findIndex(s=>s.concept===concept&&s.presence==='present')
  if(existing>=0)update(items.filter(s=>s.concept!==concept||s.presence!=='present'))
  else update([...items,{...changeSymptom(blankSymptom(),'concept',concept),presence:'present',source:'unknown'}])
 }
 return <div className="quick-notes">
  <h3>Which symptoms are present?</h3>
  <p>Choose any that apply to this fictional example. You can also type a note below.</p>
  <div className="row wrap">{concepts.filter(c=>c!=='other').map(c=>{
    const active=items.some(s=>s.concept===c&&s.presence==='present')
    const label={axillary_lump:'Underarm lump',breast_skin_change:'Breast skin changes'}[c]||human(c)
    return <button type="button" key={c} className={active?'primary':'secondary'}
      aria-pressed={active} disabled={!active&&items.length>=40} onClick={()=>toggle(c)}>{active?'✓ ':''}{label}</button>
  })}</div>
 </div>
}

export function AssistanceNotice({assistant,queue}){
 if(queue)return <p>Saved suggestions match this example. Check each one against the original notes.</p>
 const count=Object.keys(assistant?.suggestions||{}).length
 return <>
  <p>Read the original note, choose a decision for each item and confirm your review.</p>
  {count>0&&<p className="notice">Local AI suggested {count===1?'one topic':count+' topics'}. Check whether each symptom is present, absent or unknown. Confirm each suggestion before it enters the report.</p>}
  {assistant?.status==='manual'&&<p className="muted">For notes with several symptoms, use Edit intake to enter one per note.</p>}
  {['busy','unavailable'].includes(assistant?.status)&&<p role="status">Local AI is unavailable. Select Edit details to enter a symptom yourself, or leave the note unresolved.</p>}
 </>
}

export function Suggestion({suggestion,apply}){
 return <div className="notice">
  <p>Suggested topic · <strong>{human(suggestion.concept)}</strong></p>
  <button className="secondary" type="button" onClick={apply}>Check and edit suggestion</button>
 </div>
}
