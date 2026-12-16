"""Typeset separate Chinese supplementary tables from the new measured CSVs."""
import argparse
import csv
from pathlib import Path
import time
from common import fresh_out,sha,finish

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tables',type=Path,required=True)
    p.add_argument('--out')
    a=p.parse_args()
    started=time.perf_counter()
    out=fresh_out(a.out,'supplement')
    from docx import Document
    from docx.shared import Cm,Pt,RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    doc=Document()
    section=doc.sections[0]
    section.page_width=Cm(21);section.page_height=Cm(29.7)
    section.left_margin=section.right_margin=Cm(1.8)
    section.top_margin=Cm(1.9);section.bottom_margin=Cm(2)
    for style in ('Normal','Title','Heading 1','Heading 2','Caption'):
        font=doc.styles[style].font
        font.name='Times New Roman'
        font.size=Pt(10.5 if style=='Normal' else 9.5 if style=='Caption' else 14 if style=='Title' else 12)
        font.color.rgb=RGBColor(0,0,0)
        font.bold=style in ('Title','Heading 1','Heading 2')
        font.italic=False
        doc.styles[style].element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'\u5b8b\u4f53')
    doc.styles['Normal'].paragraph_format.line_spacing=1.15
    doc.add_heading('FastLCMM \u4e2d\u6587\u8865\u5145\u6750\u6599',0)
    doc.add_paragraph('\u516c\u5f00\u89c4\u6a21\u57fa\u51c6\u3001\u540c\u8d77\u70b9\u8bbe\u5907\u5bf9\u7167\u4e0e R \u5e76\u884c\u53c2\u7167')
    doc.add_paragraph('\u65b0\u589e\u7ed3\u679c\u5355\u72ec\u62a5\u544a\uff1b\u539f\u6587\u88683\u20139\u7684\u6570\u503c\u4fdd\u7559\u3002\u6240\u6709\u65f6\u95f4\u5747\u4e3a\u672c\u8f6e\u5b9e\u9645\u6d4b\u91cf\uff0c\u5177\u4f53\u8fb9\u754c\u89c1\u8868\u4e0b\u6ce8\u91ca\u3002')
    def rows(name):
        path=a.tables/name
        if not path.exists():return []
        with path.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
    def fmt(value,spec='.2f'):
        if value in (None,'','nan'):return '\u2014'
        return format(float(value),spec)
    def table(headers,data):
        t=doc.add_table(rows=1,cols=len(headers))
        t.style='Table Grid'
        for cell,value in zip(t.rows[0].cells,headers):cell.text=value
        t.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
        for row in data:
            for cell,value in zip(t.add_row().cells,row):cell.text=str(value)
        for row in t.rows:
            row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
            for cell in row.cells:
                for para in cell.paragraphs:
                    para.paragraph_format.space_after=Pt(2)
                    for run in para.runs:run.font.size=Pt(9)
        return t
    data=rows('SUPPLEMENT_S1_PUBLIC_SCALE.csv')
    if data:
        doc.add_heading('S1 \u516c\u5f00\u751f\u6210\u6570\u636e\u7684\u89c4\u6a21\u57fa\u51c6',1)
        first=data[0]
        seed_note = '\u89c1\u8f93\u5165\u6e05\u5355'
        doc.add_paragraph(f"\u8f93\u5165\u4e3a{int(first['N']):,}\u4e2a\u5206\u6790\u5355\u4f4d\u3001{int(first['L']):,}\u884c\u3001{first['M']}\u6307\u6807\uff0c\u5c0f\u65f6\u503c0\u201372\uff0c\u4e2d\u4f4d\u6bcf\u5355\u4f4d30\u884c\u3002\u751f\u6210\u5668\u4e0d\u8bfb\u53d6SICdb\u8bb0\u5f55\uff1bseed={first.get('seed',seed_note)}\u3002")
        table(['K','\u6b65\u9aa4\u79d2','BIC','\u6700\u5927\u7edd\u5bf9\u603bscore','\u6700\u5c0f\u7c7bn','RSS GiB','GPU MiB'],[
            [r['K'],fmt(r['fit_sec']),fmt(r['BIC'],'.3f'),fmt(r['max_abs_total_score'],'.2e'),
             r['min_class_n'],fmt(r['RSS_GiB'],'.3f'),fmt(r['GPU_MiB'],'.1f')] for r in data])
        doc.add_paragraph('\u8865\u5145\u8868S1\uff1aGPU float64\uff0cCPU\u5355\u7ebf\u7a0b\u3002K=1\u4e3a\u4e00\u6b21\u521d\u59cb\u5316\uff1bK=2\u20135\u540420\u8d77\u70b9/\u5916\u5c4250\uff0c\u987a\u5e8f\u4f7f\u7528\u8f83\u4f4eK\u7ed3\u679c\u5e76\u4fdd\u7559\u66ff\u4ee3\u89e3\u3002\u6b65\u9aa4\u65f6\u95f4\u4e0d\u542b\u6570\u636e\u751f\u6210\u548c\u72ec\u7acb\u72b6\u6001\u590d\u7b97\uff1b\u8d44\u6e90\u503c\u6765\u81ea\u8be5\u62df\u5408\u8fdb\u7a0b\u6811\u3002',style='Caption')
        best=min(data,key=lambda r:float(r['BIC']))
        doc.add_paragraph(f"\u751f\u6210\u7c7b\u522b\u6570\u4e3a4\uff0c\u7f51\u683c\u5185BIC\u6700\u4f4e\u4e3aK={best['K']}\u3002K=5\u7684\u6700\u5c0f\u786c\u5206\u7c7b\u89c4\u6a21\u4fdd\u7559\u5728\u8868\u4e2d\uff0c\u4e0d\u6309\u7c7b\u522b\u5927\u5c0f\u5220\u53bb\u5019\u9009\u3002\u542bK=1\u7684\u4e00\u6761\u62df\u5408\u94fe\u4e3a{sum(float(r['fit_sec']) for r in data)/60:.2f}\u5206\u949f\uff1b\u6bcf\u4e2a\u7ec8\u70b9\u5747\u7ecf\u539f\u59cb\u884c\u4f3c\u7136\u3001score\u3001\u4fe1\u606f\u77e9\u9635\u53ca\u540e\u9a8c\u7ed3\u679c\u72ec\u7acb\u590d\u7b97\u3002")
        figure=a.tables/'SUPPLEMENT_FIGURE_S1.png'
        if figure.exists():
            doc.add_picture(str(figure),width=Cm(17.2))
            doc.add_paragraph('\u8865\u5145\u56feS1\uff1a\u516c\u5f00\u89c4\u6a21\u6570\u636e\u7684\u5355\u6b65\u62df\u5408\u65f6\u95f4\u3001\u76f8\u5bf9BIC\u4e0e\u6700\u5c0f\u7c7b\u522b\u89c4\u6a21\u3002\u751f\u6210\u673a\u5236\u548c\u6570\u503c\u4e0d\u540c\u4e8eSICdb\u5b9e\u6d4b\uff0c\u7ed3\u679c\u6309\u9884\u8bbe\u534f\u8bae\u76f4\u63a5\u62a5\u544a\u3002',style='Caption')
    device=rows('SUPPLEMENT_S2_PUBLIC_DEVICE.csv')
    parallel=rows('SUPPLEMENT_S3_R_PARALLEL.csv')
    if device or parallel:doc.add_page_break()
    if device:
        doc.add_heading('S2 \u540c\u4e94\u8d77\u70b9\u7684\u516c\u5f00\u6570\u636e CPU/GPU \u5bf9\u7167',1)
        table(['N/L','K/\u8d77\u70b9','CPU\u79d2','GPU\u79d2','CPU/GPU','\u7edd\u5bf9\u0394BIC','ARI'],[
            [f"{r['N']}/{r['L']}",'2/5',fmt(r['cpu_sec']),fmt(r['gpu_sec']),fmt(r['cpu_over_gpu']),
             fmt(r['absolute_BIC_difference'],'.2e'),fmt(r['ARI'],'.3f')] for r in device])
        doc.add_paragraph('\u8865\u5145\u8868S2\uff1a\u540c\u4e00FastLCMM\u5b9e\u73b0\uff0cCPU16\u7ebf\u7a0b\u3001float64\uff0c\u5171\u4eab\u4fdd\u5b58\u7684K=1\u6a21\u578b\uff0cGPU\u9010\u5143\u7d20\u91cd\u653eCPU\u7684\u4e94\u4e2a\u5b9e\u9645\u8d77\u70b9\u3002\u5916\u5c42\u9884\u7b9750\uff0c\u8fdb\u884c\u4e00\u5bf9CPU\u540eGPU\u8ba1\u65f6\uff1b\u8f93\u5165\u51c6\u5907\u53caK=1\u6392\u9664\u5728\u641c\u7d22\u65f6\u95f4\u4e4b\u5916\u3002\u4e24\u7aef\u5206\u522b\u68c0\u67e5\u4fdd\u5b58\u72b6\u6001\u3002',style='Caption')
    if parallel:
        doc.add_heading('S3 R \u5e76\u884c\u53c2\u7167',1)
        doc.add_paragraph('\u6240\u6709\u6a21\u578bK=2\u3002\u5408\u6210linear\uff1aN=500\u3001L=11,752\u3001M=1\uff1b\u5408\u6210linear\u2013linear\uff1aN=500\u3001L=11,766\u3001M=2\uff1bSICdb\u53cc\u6307\u6807\uff1aN=50\u3001L=1,872\u3001M=2\u3002\u524d\u4e24\u987950\u8d77\u70b9\uff0cSICdb\u98795\u8d77\u70b9\uff1b\u8bd5\u641c10\u3001\u7ec8\u62df\u5408100\u3001\u4e00\u7c7b\u521d\u59cb\u5316100\u3002')
        for mode,label in [('model','S3a \u6a21\u578b\u5185\u5e76\u884c'),('starts','S3b \u8d77\u70b9\u5e76\u884c')]:
            subset=[r for r in parallel if r.get('parallel_type')==mode and r.get('state')=='completed']
            if not subset:continue
            doc.add_heading(label,2)
            table(['\u8f93\u5165/N','R\u8bbe\u7f6e','R\u6d41\u7a0b\u79d2','Fast\u79d2','R/Fast','\u5e73\u5747\u8bd5\u641c\u79d2','R/Fast conv','\u0394BIC','ARI'],[
                [{'lcmm_linear':'\u5408\u6210linear','mult_linear_linear':'\u5408\u6210linear\u2013linear','sicdb_core2':'SICdb\u53cc\u6307\u6807'}.get(r.get('method'),r.get('method',''))+'/'+fmt(r.get('N'),'.0f'),('nproc=' if mode=='model' else 'cl=')+fmt(r.get('workers'),'.0f'),
                 fmt(r.get('workflow_sec')),fmt(r.get('Fast_new_workflow_sec')),fmt(r.get('new_paired_Fast_speed_ratio')),
                 fmt(r.get('mean_pilot_elapsed_sec')),fmt(r.get('conv'),'.0f')+'/'+fmt(r.get('Fast_conv'),'.0f'),
                 fmt(r.get('delta_BIC_Fast_minus_R'),'.6f'),fmt(r.get('ARI_R'),'.3f')] for r in subset])
        stopped=[r for r in parallel if r.get('state')!='completed']
        if stopped:
            if all('no R launched' in r.get('reason','') for r in stopped):
                doc.add_paragraph('\u4e09\u9879nproc=16\u914d\u7f6e\u5747\u672a\u542f\u52a8\uff1a\u8fdb\u7a0b\u6811\u5185\u5b58\u9884\u4f30\u7ea64.02 GiB\uff0c\u8d85\u8fc7\u672c\u8f6e\u58f0\u660e\u76843 GiB\u9884\u7b97\u3002\u65e0\u53ef\u62a5\u544a\u768416\u8fdb\u7a0b\u62df\u5408\u8017\u65f6\uff1b\u5b8c\u6574\u9884\u68c0\u8bb0\u5f55\u968f\u6c47\u603bCSV\u4fdd\u7559\u3002')
            else:
                doc.add_paragraph('\u53e6\u6709\u672a\u5b8c\u6210\u914d\u7f6e\uff0c\u539f\u56e0\u4e0e\u6267\u884c\u72b6\u6001\u9010\u9879\u5217\u4e8e\u968f\u9644\u6c47\u603bCSV\uff0c\u4e0d\u8ba1\u5165\u6210\u529f\u7ed3\u679c\u3002')
        doc.add_paragraph('\u8865\u5145\u8868S3a\u3001S3b\uff1a\u4e24\u7ec4\u72ec\u7acb\u914d\u7f6e\uff0c\u4e0d\u5d4c\u5957\u5e76\u884c\u3002R\u6d41\u7a0b\u65f6\u95f4\u542b\u521d\u59cb\u5316\u3001\u96c6\u7fa4\u542f\u52a8\u548c\u9010\u8c03\u7528\u4fdd\u5b58\uff0c\u6392\u9664\u5305\u8f7d\u5165\u53ca\u96c6\u7fa4\u5173\u95ed\uff1bFast\u65f6\u95f4\u4e3a\u5bf9\u5e94\u65b0GPU\u8fd0\u884c\u7684\u5b8c\u6574\u6a21\u578b\u6d41\u7a0b\uff0c\u91c7\u7528\u539f\u88685\u768410\u67085\u65e5\u6e90\u7801\u5f52\u6863\u3002\u5e73\u5747\u8bd5\u641c\u79d2\u4e3a\u5b9e\u9645\u8bd5\u641c\u8c03\u7528\u8017\u65f6\u7684\u7b97\u672f\u5747\u503c\u3002\u539f\u751fgridsearch\u7684cl\u4f7f\u7528\u96c6\u7fa4RNG\u6d41\uff0c\u4e0d\u58f0\u79f0\u4e0e\u4e32\u884c\u62e5\u6709\u76f8\u540c\u6570\u503c\u8d77\u70b9\u3002\u65f6\u95f4\u6bd4\u4ec5\u5728\u4e24\u7aefconv=1\u3001ARI=1\u4e14\u7edd\u5bf9BIC\u5dee\u4e0d\u8d85\u8fc70.001\u65f6\u5217\u51fa\u3002\u6bcf\u914d\u7f6e\u4e00\u6b21\u8fd0\u884c\uff0c\u8d44\u6e90\u505c\u6b62\u6216\u6570\u503c\u4e0d\u5339\u914d\u7ed3\u679c\u4e0d\u66ff\u6362\u539f\u88685\u3002\u516c\u5f00\u89c4\u6a21\u548c\u8bbe\u5907\u6269\u5c55\u91c7\u7528\u5f53\u524d\u6a21\u578b\u6e90\u7801\u3002',style='Caption')
        doc.add_paragraph('\u0394BIC=Fast\u2212R\u3002R\u6a21\u578bseed\u4f9d\u6b21\u4e3a20260719\u300120260613\u548c20260703\uff1b\u4e24\u9879\u5408\u6210Fast\u6cbf\u539f\u534f\u8baeseed=13\uff0cSICdb Fast\u4e3a20260703\u3002R\u65f6\u95f4\u542b\u672b\u7aef\u5bf9\u8c61/\u540e\u9a8c\u5bfc\u51fa\uff0cFast\u7684SICdb\u884c\u6309\u539f\u9a71\u52a8\u6b62\u4e8e\u6a21\u578b\u8fd4\u56de\uff0c\u6392\u9664\u672b\u7aef\u6c47\u603b\u53ca\u540e\u9a8c\u5bfc\u51fa\u3002',style='Caption')
    for section in doc.sections:
        footer=section.footer.paragraphs[0]
        footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
        field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    path=out/'FastLCMM_\u4e2d\u6587\u8865\u5145\u6750\u6599_\u590d\u73b0\u4e0e\u5e76\u884c\u57fa\u51c6_20261023.docx'
    doc.save(path)
    finish(out,started,output=str(path),output_sha256=sha(path),
        input_checksums={p.name:sha(p) for p in a.tables.glob('*.csv')},seed=None,
        tables=len(doc.tables),model_jobs=0,R_jobs=0)

if __name__=='__main__':
    main()
