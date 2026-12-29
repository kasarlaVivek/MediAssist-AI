export const concepts=['breast_lump','breast_pain','breast_swelling','breast_skin_change','nipple_discharge','nipple_change','axillary_lump','fever','fatigue','unexplained_weight_loss','other']
export const sources=['clinician_entered','patient_reported_to_clinician','unknown']
export const presence=['present','absent','unknown','not_assessed']
export const categories=['past_condition','procedure','family_history','medication','allergy','examination','prior_investigation','other']
export const topics={procedure:'prior_breast_biopsy',family_history:'family_breast_cancer',prior_investigation:'prior_breast_imaging',past_condition:'prior_breast_condition'}
export const modalities=[
 {id:'breast_histopathology',name:'Breast',type:'Histopathology',supported:true},
 {id:'clinical_context_only',name:'Clinical context',type:'No image',supported:true},
]
export const human = x => typeof x === 'string' ? x.replaceAll('_',' ').replace(/^./,s=>s.toUpperCase()) : 'Not supplied'
export const blankCase=()=>({data_mode:'synthetic',case_id:'SYN-DEMO-001',modality:'breast_histopathology',image_case_relation:'synthetic_unlinked',age:null,presenting_concern:null,symptoms:[],symptom_notes:[],history:[]})
export const blankSymptom=()=>({concept:'breast_pain',other_label:null,presence:'unknown',site:'breast',laterality:'unknown',onset:null,duration:null,severity:'not_assessed',progression:'not_assessed',source:'clinician_entered'})
export function changeSymptom(s,key,value) {
 const next={...s,[key]:value}
 if(key==='concept') {
  next.other_label=value==='other'?'':null
  next.site=value.startsWith('breast_')||value.startsWith('nipple_')?'breast':value==='axillary_lump'?'axilla':value==='other'?'unknown':'general'
  next.laterality=next.site==='general'?'not_applicable':'unknown'
 }
 if(next.site==='general') next.laterality='not_applicable'
 if(next.presence==='absent') Object.assign(next,{onset:null,duration:null,severity:'not_assessed',progression:'not_assessed'})
 return next
}
export function reviewFor(draft,decisions) {
 return {draft_id:draft.draft_id,reviewed_context:true,reviewer_mode:'synthetic_demo',decisions:draft.candidates.map(row=>{
  const d=decisions[row.candidate_id]
  if(!d?.action) throw Error('Choose a review action for every candidate.')
  if(d.action==='accept'&&!row.candidate) throw Error('An unparsed note cannot be accepted.')
  return {candidate_id:row.candidate_id,action:d.action,...(d.action==='replace'?{replacement:d.replacement}:{})}
 })}
}
