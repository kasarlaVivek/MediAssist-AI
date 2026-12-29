// Preserve JSON number tokens in hash-bound artifacts; do not JSON.stringify parsed artifacts.
const RAW = Symbol('raw-json')
export function rawObject(text) {
  const clean = text.replace(/^\uFEFF/, '').trim()
  const parsed = JSON.parse(clean)
  if (!parsed || Array.isArray(parsed) || typeof parsed !== 'object') throw Error('Select a JSON object file.')
  return { [RAW]: clean, value: parsed }
}
export function encode(value) {
  if (value && value[RAW] !== undefined) return value[RAW]
  if (Array.isArray(value)) return '[' + value.map(encode).join(',') + ']'
  if (value && typeof value === 'object') return '{' + Object.entries(value).filter(([,v]) => v !== undefined).map(([k,v]) => JSON.stringify(k) + ':' + encode(v)).join(',') + '}'
  return JSON.stringify(value)
}
// Extract exact top-level object value from an already validated response.
export function rawField(text, field) {
  JSON.parse(text)
  let i = 0
  const ws = () => { while (/\s/.test(text[i] || 'x')) i++ }
  function stringEnd() {
    i++
    while (i < text.length) {
      if (text[i++] === '"') return
      if (text[i-1] === '\\') i++
    }
    throw Error('Malformed JSON response.')
  }
  function valueEnd() {
    if (text[i] === '"') return stringEnd()
    if ('{['.includes(text[i])) {
      let depth = 0
      do {
        if (text[i] === '"') { stringEnd(); continue }
        if ('{['.includes(text[i])) depth++
        if ('}]'.includes(text[i])) depth--
        i++
      } while (depth && i < text.length)
    } else {
      while (i < text.length && !/[,}\]\s]/.test(text[i])) i++
    }
  }
  ws(); if (text[i++] !== '{') throw Error('Expected object response.')
  while (i < text.length) {
    ws(); if (text[i] === '}') break
    let start = i; stringEnd(); const key = JSON.parse(text.slice(start, i))
    ws(); i++; ws(); start = i; valueEnd()
    if (key === field) return rawObject(text.slice(start, i))
    ws(); if (text[i++] !== ',') break
  }
  throw Error('Missing required API artifact.')
}
export async function readArtifact(file) {
  if (!file || !file.size || file.size > 2 * 1024 * 1024) throw Error('Choose a JSON file under 2 MiB.')
  try { return rawObject(await file.text()) } catch { throw Error('Invalid JSON object file.') }
}
const queueErrors = {
  LLM_QUEUE_WRONG_SCHEMA:'Wrong proposal version. Upload the original Phase 5.3 GPU proposals (phase5.3-context-selection-v4), not Phase 5 or 5.2.',
  LLM_QUEUE_DRAFT_MISMATCH:'These proposals belong to a different clinical draft. Reload the unchanged synthetic demo, or generate Phase 5.3 proposals for the current exported draft.'
}
export function checkQueueSource(draft, source) {
  if (source?.value?.schema_version !== 'phase5.3-context-selection-v4') throw Error(queueErrors.LLM_QUEUE_WRONG_SCHEMA)
  if (!draft?.value?.draft_id || source.value.original_draft_sha256 !== draft.value.draft_id) throw Error(queueErrors.LLM_QUEUE_DRAFT_MISMATCH)
}
export async function imageBase64(file) {
  if (!file?.size || file.size > 10 * 1024 * 1024) throw Error('Choose an image under 10 MiB.')
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onerror = () => reject(Error('Unable to read image.'))
    reader.onload = () => resolve(String(reader.result).split(',')[1])
    reader.readAsDataURL(file)
  })
}
export const API_BASE = import.meta.env.VITE_HOSTED === 'true' ? window.location.origin : (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/$/, '')
export function localBase(base) {
  const url = new URL(base)
  if (url.protocol === 'https:' && url.origin === window.location.origin && url.href === url.origin + '/') return url.origin
  if (url.protocol !== 'http:' || !['localhost','127.0.0.1'].includes(url.hostname) || url.username || url.password || url.pathname !== '/' || url.search || url.hash) throw Error('Use the same HTTPS site or a local loopback API.')
  return url.origin
}
const errors = {400:'Invalid JSON. Use original, unmodified artifacts.',401:'Invalid operator token. Lock and reconnect.',404:'Report or artifact not found.',409:'Context was changed. Reopen the report before editing.',413:'Upload exceeds the API limit.',415:'Unsupported request format.',422:'API rejected the case, review or artifact binding. Verify the original files and decisions.',429:'Another assessment is running. Retry after it finishes.',503:'API unavailable or local operator token not configured.',507:'Report storage is full. Delete an earlier assessment.'}
export function client(token, base = API_BASE) {
  const origin = localBase(base)
  async function request(path, method='GET', body, kind='json') {
    if (!/^\/api\/v1\/[a-z0-9/-]+$/.test(path)) throw Error('Invalid local API path.')
    let response
    try {
      response = await fetch(origin+path, {method, headers:{...(token?{Authorization:'Bearer '+token}:{}),...(body === undefined ? {} : {'Content-Type':'application/json'})}, body:body===undefined?undefined:encode(body), redirect:'error', cache:'no-store', credentials:'omit', referrerPolicy:'no-referrer', signal:AbortSignal.timeout(method==='POST' && (path.endsWith('/assessments')||path.startsWith('/api/v1/examples/')||path.startsWith('/api/v1/guided/')||path.endsWith('/clinical/intake')) ? 300000 : 30000)})
    } catch { throw Error('Local API connection failed or timed out. Check the backend; do not blindly retry a timed-out assessment — refresh history first.') }
    if (!response.ok) {
      if(path==='/api/v1/context/check'&&response.status===422) throw Error('Check your fictional case ID, age, symptom details and history for missing or duplicate entries.')
      if(path==='/api/v1/profiles/login') throw Error('Unable to open profile. Check your private key and the demo host.')
      if(path==='/api/v1/guest') throw Error(response.status===429?'All demo sessions are busy. Try again later.':'Visitor mode requires the college demo launcher.')
      if(token.startsWith('guest-')&&response.status===401) throw Error('Session expired. End this visit and start again.')
      if(path.startsWith('/api/v1/examples/')&&response.status===429) throw Error('The server is busy or your visit reached its eight-run limit. Try again later.')
      if (response.status === 422 && path === '/api/v1/clinical/review-queue') {
        let detail
        try { detail = JSON.parse(await response.text()).detail } catch {}
        if (typeof detail === 'string' && Object.hasOwn(queueErrors,detail)) throw Error(queueErrors[detail])
        throw Error('The server could not validate the original Phase 5.3 proposal contents. Use the unmodified GPU JSON for this exact draft, or continue with manual review.')
      }
      throw Error(errors[response.status] || 'Local API error (HTTP '+response.status+').')
    }
    if (response.status === 204) return null
    if (kind === 'blob' || kind === 'gzip') {
      if (!response.headers.get('content-type')?.startsWith(kind === 'gzip' ? 'application/gzip' : 'image/png')) throw Error('Unexpected visualization format.')
      return response.blob()
    }
    const text = await response.text()
    return { value: JSON.parse(text), text }
  }
  return request
}
export function reportPath(id) {
  if (!/^[a-f0-9]{32}$/.test(id)) throw Error('Invalid assessment identifier.')
  return '/api/v1/assessments/'+id
}
export function downloadText(text, filename) {
  const url = URL.createObjectURL(new Blob([text],{type:'application/json'}))
  const link=document.createElement('a'); link.href=url;link.download=filename;link.click()
  setTimeout(()=>URL.revokeObjectURL(url),1000)
}

// MRI binary uploads use a distinct contract, not the breast image JSON route.
export async function mriUpload(token,caseId,file,base=API_BASE,inputMode="approved_held_out") {
  if (!/^SYN-[A-Z0-9-]{1,40}$/.test(caseId)) throw Error('Enter a valid synthetic case ID.')
  if (!file?.size || file.size>128*1024*1024 || !file.name.toLowerCase().endsWith('.nii.gz')) throw Error('Use a nonempty original .nii.gz file up to 128 MiB.')
  const origin=localBase(base)
  if(!['approved_held_out','compatible_research'].includes(inputMode)) throw Error('Invalid MRI research input mode.')
  const params=new URLSearchParams({case_id:caseId,data_mode:'synthetic',declare_msd_input:'yes',input_mode:inputMode,...(inputMode==='compatible_research'?{declare_compatible_input:'yes'}:{})})
  let response
  try {
    response=await fetch(origin+'/api/v1/mri/assessments?'+params,{method:'POST',
      headers:{Authorization:'Bearer '+token,'Content-Type':'application/octet-stream'},body:file,
      cache:'no-store',credentials:'omit',redirect:'error',referrerPolicy:'no-referrer',signal:AbortSignal.timeout(600000)})
  } catch { throw Error('MRI request failed or timed out. Refresh MRI history before retrying.') }
  if(!response.ok) {
    if(response.status===422) throw Error(inputMode==='compatible_research'?'MRI rejected: input must satisfy standardized four-sequence geometry, bounded NIfTI format, and no exact original cohort match. Use approved mode for eligible original samples.':'MRI input rejected. Use an exact original held-out MSD file from the approved manifest.')
    if(response.status===503) throw Error('Approved MRI checkpoint, manifest or evaluation is missing or invalid.')
    throw Error(errors[response.status]||'Local MRI API error (HTTP '+response.status+').')
  }
  return response.json()
}
export function mriReportPath(id) {
  if(!/^[a-f0-9]{32}$/.test(id)) throw Error('Invalid MRI assessment ID.')
  return '/api/v1/mri/assessments/'+id
}

// Exact-file attachment for an existing MRI report; never runs segmentation.
export async function mriAttachSource(token,id,file,base=API_BASE) {
 if(!file?.size||file.size>128*1024*1024||!file.name.toLowerCase().endsWith('.nii.gz'))throw Error('Choose the exact original .nii.gz file up to 128 MiB.')
 const path=mriReportPath(id)+'/visualization-source?data_mode=synthetic&declare_msd_input=yes'
 let response
 try{
  response=await fetch(localBase(base)+path,{method:'POST',headers:{Authorization:'Bearer '+token,'Content-Type':'application/octet-stream'},body:file,cache:'no-store',credentials:'omit',redirect:'error',referrerPolicy:'no-referrer',signal:AbortSignal.timeout(120000)})
 }catch{throw Error('MRI source attachment timed out or failed. Reopen the saved report before retrying.')}
 if(!response.ok)throw Error(response.status===422?'Source rejected: use the exact unchanged MRI file associated with this saved report.':errors[response.status]||'MRI source attachment failed.')
 const text=await response.text();return {value:JSON.parse(text),text}
}

export function brainClassifierPath(id) {
 if(!/^[a-f0-9]{32}$/.test(id))throw Error('Invalid classifier assessment ID.')
 return '/api/v1/brain-classifier/assessments/'+id
}
