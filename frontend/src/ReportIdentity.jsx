export function displayReportId(report,id,workflow) {
 return report.report_id || (id?'MA-'+(workflow==='brain_mri'?'BRAIN':workflow==='brain_classifier'?'BRAINCLASS':'BREAST')+'-'+id.toUpperCase():'Unavailable')
}
export function ReportIdentity({report,id,workflow}) {
 return <div className="report-identity"><span className="mini">Report ID</span><strong className="report-id">{displayReportId(report,id,workflow)}</strong><span className="mini">Case: {report.research_case_id||'Unavailable'} · {workflow==='brain_mri'?'Brain MRI':workflow==='brain_classifier'?'Brain tumor type (T1-CE slice)':'Breast / clinical research'}</span></div>
}
