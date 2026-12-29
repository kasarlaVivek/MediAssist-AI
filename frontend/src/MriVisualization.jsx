import {useEffect,useState} from 'react'
import {mriReportPath} from './api'
import {human} from './clinical'

export function MriFinding({seg,visualization}) {
 const count=seg.predicted_foreground_voxels
 const measurement=visualization?.measurement
 const cm3=measurement?.annotation_volume_cm3
 const units=measurement?.units_source
 return <>
  <div className="finding-card">
   <div><p className="prediction-label">Experimental model finding</p><h2 className="prediction">{count>0?'Predicted annotation region identified':'No region estimated'}</h2>
    <p className="muted">U-Net segmentation · Not a cancer classification. {count>0?'The predicted region includes edema.':'An empty estimate cannot exclude disease.'}</p></div>
   <div className="model-card region-volume"><p>Estimated annotation volume</p><h2>{Number.isFinite(cm3)?cm3.toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2})+' cm³':'Not available'}</h2>
    <small>{Number.isFinite(cm3)?(units==='operator_declared_mm'?'Based on operator-declared millimetre units':'Based on NIfTI spatial geometry'):'Spatial units or mask geometry could not be verified.'}</small></div>
  </div>
  <p className="notice">The region is a research estimate, not an exact tumor boundary or cancer-cell volume. Tumor type, grade, malignancy and diagnostic probabilities are not determined.</p>
  <details className="advanced-details no-print"><summary>Advanced segmentation details</summary><Technical seg={seg} measurement={measurement}/></details>
  <div className="print-only"><h3>Segmentation details</h3><Technical seg={seg} measurement={measurement}/></div>
 </>
}
function Technical({seg,measurement}) {
 return <dl className="technical-dl">
  <div><dt>Estimated annotation voxels</dt><dd>{seg.predicted_foreground_voxels.toLocaleString()}</dd></div>
  <div><dt>Canonical axial index (largest predicted area; midpoint if empty)</dt><dd>{seg.preview_axial_index}</dd></div>
  <div><dt>Canonical dimensions</dt><dd>{seg.canonical_shape.join(' × ')}</dd></div>
  {Number.isFinite(measurement?.voxel_volume_mm3)&&<div><dt>Voxel volume</dt><dd>{measurement.voxel_volume_mm3.toFixed(4)} mm³</dd></div>}
  {Number.isFinite(measurement?.grid_fraction)&&<div><dt>Predicted fraction of full MRI grid (including background)</dt><dd>{(measurement.grid_fraction*100).toFixed(2)}%</dd></div>}
  <div><dt>Physical units provenance</dt><dd>{human(measurement?.units_source||'unverified_spatial_units')}</dd></div>
 </dl>
}

export function SliceViewer({api,id,seg,visualization,onAttach}) {
 const [expanded,setExpanded]=useState(false),[plane,setPlane]=useState('axial'),[index,setIndex]=useState(seg.preview_axial_index),[frame,setFrame]=useState({})
 const [file,setFile]=useState(null),[confirmed,setConfirmed]=useState(false)
 const available=visualization?.planes&&visualization.status!=='mask_unavailable'
 const count=available?visualization.planes[plane]:0
 const sourceReady=visualization?.status==='flair_and_mask_available'
 useEffect(()=>{
  if(!expanded||!available)return
  let live=true,url
  setFrame({loading:true})
  const timer=setTimeout(()=>api(mriReportPath(id)+'/visualization/'+plane+'/'+index,'GET',undefined,'blob').then(blob=>{
   if(live){url=URL.createObjectURL(blob);setFrame({url,plane,index,sourceReady})}
  }).catch(e=>{if(live)setFrame({error:e.message})}),100)
  return()=>{live=false;clearTimeout(timer);if(url)URL.revokeObjectURL(url)}
 },[api,id,expanded,plane,index,available,sourceReady])
 if(!available)return <p className="mini">Interactive navigation is unavailable for this saved report.</p>
 function changePlane(value){setPlane(value);setIndex(value==='axial'?Math.min(seg.preview_axial_index,visualization.planes[value]-1):Math.floor(visualization.planes[value]/2))}
 return <div className="slice-viewer no-print">
  <button className="secondary" onClick={()=>setExpanded(!expanded)} aria-expanded={expanded}>{expanded?'Close slice viewer':'Explore MRI slices'}</button>
  {expanded&&<>
   <div className="row between wrap"><h3>Canonical MRI slice viewer</h3><span className="status neutral">{sourceReady?'FLAIR + mask':'Mask only'}</span></div>
   <div className="slice-tabs" role="group" aria-label="Viewing plane">{['axial','coronal','sagittal'].map(p=><button key={p} className={plane===p?'primary':'secondary'} aria-pressed={plane===p} onClick={()=>changePlane(p)}>{human(p)}</button>)}</div>
   <label>Slice index: {index} / {count-1}<input type="range" min="0" max={count-1} step="1" value={index} onChange={e=>setIndex(Number(e.target.value))}/></label>
   <div className="actions left"><button className="secondary" disabled={index===0} onClick={()=>setIndex(i=>i-1)}>Previous slice</button><button className="secondary" disabled={index===count-1} onClick={()=>setIndex(i=>i+1)}>Next slice</button><button className="secondary" onClick={()=>changePlane('axial')}>Largest-area preview</button></div>
   <div className="slice-frame" aria-live="polite">{frame.url&&frame.plane===plane&&frame.index===index&&frame.sourceReady===sourceReady?<img src={frame.url} alt={human(plane)+' index '+index+' — '+(sourceReady?'FLAIR, predicted overlay and mask':'binary predicted mask')}/>:<p>{frame.error||'Loading selected slice…'}</p>}</div>
   <p className="mini">Canonical array indices; 8-bit visualization only, not a diagnostic image or physical ruler.</p>
   {!sourceReady&&<div className="subpanel"><h3>Enable FLAIR overlay for this saved report</h3><p className="muted">Earlier versions retained only the mask and a fixed preview. Attach the exact original MRI file to enable all-plane FLAIR overlays. This does not create a new report or rerun the model. Only a reduced 8-bit display cache is retained.</p>
    <label>Exact original MRI (.nii.gz)<input type="file" accept=".nii.gz" onChange={e=>{setFile(e.target.files?.[0]||null);setConfirmed(false)}}/></label>
    <label className="check"><input type="checkbox" checked={confirmed} onChange={e=>setConfirmed(e.target.checked)}/> I confirm this is the authorized original research volume for this report, not a real patient record.</label>
    <button className="primary" disabled={!file||!confirmed} onClick={()=>onAttach(file)}>Attach original for visualization</button>
   </div>}
  </>}
 </div>
}
