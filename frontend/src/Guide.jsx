import {useState} from 'react'
import {Modal} from './BeforeAnalysis'
import {Preview} from './Studio'

const groups={
 'Slides and slices':[
  ['breast-a','Histopathology slide','A thin piece of tissue prepared for a microscope. Here you see a digital patch from a slide. The breast model classifies individual patches.'],
  ['slice-a','MRI slice','One cross-section through a scan. The tumor-type model uses one specially prepared contrast-enhanced slice from a known tumor case.'],
  ['mri','MRI volume','A stack of slices with spatial information. The segmentation model uses four aligned volumes. A .nii.gz file stores compressed NIfTI data.']
 ],
 'Tumor types':[
  ['slice-a','Meningioma','Starts in the membranes covering the brain and spinal cord. This example is labeled meningioma in the dataset.'],
  ['slice-b','Pituitary tumor','Starts in the pituitary gland at the base of the brain. This gland helps control hormones.'],
  ['slice-c','Glioma','A group of tumors associated with glial cells in the brain or spinal cord.']
 ],
 'MRI sequences':[
  ['mri-t1','T1','A view that helps show anatomy before contrast.'],
  ['mri-t1ce','T1-CE / T1gd','T1 after a gadolinium contrast agent. Some areas appear brighter after contrast.'],
  ['mri-t2','T2','Fluid often appears bright in this view.'],
  ['mri','FLAIR','A sequence that suppresses the bright signal from cerebrospinal fluid. Compare the central fluid spaces with T2.']
 ]
}
const terms=[
 ['Benign and malignant','Benign means noncancerous. Malignant means cancerous. These are the breast model’s two research labels.'],
 ['Type and grade','Type describes the kind of tumor. Grade describes features associated with how it may behave. This classifier does not assign grades.'],
 ['Classification','The model scores a fixed set of labels for one image. The three brain labels do not include a healthy class.'],
 ['Segmentation','The model marks an estimated region on the scan. This mask may include swelling (edema). It does not identify a tumor type.'],
 ['Mask and overlay','A mask marks selected positions. An overlay draws those positions on the original image.'],
 ['Voxel','One element of a 3D image. Voxel count can be converted to a volume only when the spacing and units are known.'],
 ['Axial, coronal and sagittal','Three ways to view the same volume: horizontal sections, front-facing sections and side-facing sections.'],
 ['Grad-CAM','A heatmap of regions that influenced the classifier. The colors do not establish a tumor boundary.'],
 ['Model score','A number used to rank labels for this image. It does not measure cancer risk.'],
 ['Abstention','The model withholds a label when its score is below the review threshold.'],
 ['Clinical context','Reviewed fictional symptoms and history. They guide the evidence lookup without changing image scores.'],
 ['RAG and evidence','Retrieval-augmented generation uses references to ground answers. Here the app retrieves curated educational passages for confirmed topics.'],
 ['VLM and MedGemma','A vision-language model processes images and text. This demo imports saved, matched observations. Classifiers and segmentation run live.']
]
const sections=[...Object.keys(groups),'Glossary']
export default function Guide({api,start=0,label='Visual guide & glossary',compact=false}){
 const [open,setOpen]=useState(false),[page,setPage]=useState(start),[query,setQuery]=useState('')
 const group=sections[page]
 const matches=terms.filter(row=>row.join(' ').toLowerCase().includes(query.trim().toLowerCase()))
 return <>
  <button type="button" className={compact?'info-button no-print':'nav no-print'} title={label} aria-label={label} onClick={()=>{setPage(start);setOpen(true)}}>{compact?'ⓘ':label}</button>
  {open&&<Modal label="Visual guide & glossary" close={()=>setOpen(false)}>
   <nav className="learn-tabs" aria-label="Guide sections">{sections.map((title,i)=><button key={title} className={i===page?'primary':'secondary'} aria-pressed={i===page} onClick={()=>setPage(i)}>{title}</button>)}</nav>
   {page===3?<><label>Find a term<input type="search" placeholder="Try voxel or Grad-CAM" value={query} onChange={e=>setQuery(e.target.value)}/></label>
    {!matches.length&&<p>No matches. Try a shorter word.</p>}
    {matches.map(([name,text])=><article className="definition" key={name}><h3>{name}</h3><p>{text}</p></article>)}</>:
    <><p>{['A slide comes from a tissue sample. A slice comes from a scan. Each model needs a specific input.','These are reference labels from three separate research examples. A single picture cannot establish a diagnosis or grade.','Same scan, same slice, four different signals. Brightness is scaled separately for each preview.'][page]}</p>
    <div className={'learn-grid view-'+page}>{groups[group].map(([sample,name,text])=><article key={sample}>
     <Preview api={api} sample={sample} label={name}/><h3>{name}</h3><p>{text}</p>
    </article>)}</div></>}
   {page===1&&<p className="mini">MRI examples adapted from <a href="https://doi.org/10.6084/m9.figshare.1512427.v5" target="_blank" rel="noreferrer">Jun Cheng, Brain Tumor Dataset</a> (normalized slices, <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noreferrer">CC BY 4.0</a>).</p>}
   <footer>Further reading · {[
    ['Pathology','https://www.cancer.gov/about-cancer/diagnosis-staging/diagnosis/pathology-reports-fact-sheet'],
    ['Meningioma','https://www.cancer.gov/publications/dictionaries/cancer-terms/def/meningioma'],
    ['Glioma','https://www.cancer.gov/publications/dictionaries/cancer-terms/def/glioma'],
    ['Pituitary tumors','https://www.cancer.gov/types/pituitary/what-are-pituitary-tumors'],
    ['MRI sequences','https://web.stanford.edu/class/rad229/Notes/A1-Background1.pdf#page=42']
   ].map(([name,url])=><a key={name} href={url} target="_blank" rel="noreferrer">{name}</a>)}</footer>
  </Modal>}
 </>
}
