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
        doc.styles[style].element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'宋体')
    doc.styles['Normal'].paragraph_format.line_spacing=1.15
    doc.add_heading('FastLCMM 中文补充材料',0)
    doc.add_paragraph('公开规模基准、同起点设备对照与 R 并行参照')
    doc.add_paragraph('新增结果单独报告；原文表3–9的数值保留。所有时间均为本轮实际测量，具体边界见表下注释。')
    def rows(name):
        path=a.tables/name
        if not path.exists():return []
        with path.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
    def fmt(value,spec='.2f'):
        if value in (None,'','nan'):return '—'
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
        doc.add_heading('S1 公开生成数据的规模基准',1)
        first=data[0]
        doc.add_paragraph(f"输入为{int(first['N']):,}个分析单位、{int(first['L']):,}行、{first['M']}指标，小时值0–72，中位每单位30行。生成器不读取SICdb记录；seed={first.get('seed','见输入清单')}。")
        table(['K','步骤秒','BIC','最大绝对总score','最小类n','RSS GiB','GPU MiB'],[
            [r['K'],fmt(r['fit_sec']),fmt(r['BIC'],'.3f'),fmt(r['max_abs_total_score'],'.2e'),
             r['min_class_n'],fmt(r['RSS_GiB'],'.3f'),fmt(r['GPU_MiB'],'.1f')] for r in data])
        doc.add_paragraph('补充表S1：GPU float64，CPU单线程。K=1为一次初始化；K=2–5各20起点/外层50，顺序使用较低K结果并保留替代解。步骤时间不含数据生成和独立状态复算；资源值来自该拟合进程树。',style='Caption')
        best=min(data,key=lambda r:float(r['BIC']))
        doc.add_paragraph(f"生成类别数为4，网格内BIC最低为K={best['K']}。K=5的最小硬分类规模保留在表中，不按类别大小删去候选。含K=1的一条拟合链为{sum(float(r['fit_sec']) for r in data)/60:.2f}分钟；每个终点均经原始行似然、score、信息矩阵及后验结果独立复算。")
        figure=a.tables/'SUPPLEMENT_FIGURE_S1.png'
        if figure.exists():
            doc.add_picture(str(figure),width=Cm(17.2))
            doc.add_paragraph('补充图S1：公开规模数据的单步拟合时间、相对BIC与最小类别规模。生成机制和数值不同于SICdb实测，结果按预设协议直接报告。',style='Caption')
    device=rows('SUPPLEMENT_S2_PUBLIC_DEVICE.csv')
    parallel=rows('SUPPLEMENT_S3_R_PARALLEL.csv')
    if device or parallel:doc.add_page_break()
    if device:
        doc.add_heading('S2 同五起点的公开数据 CPU/GPU 对照',1)
        table(['N/L','K/起点','CPU秒','GPU秒','CPU/GPU','绝对ΔBIC','ARI'],[
            [f"{r['N']}/{r['L']}",'2/5',fmt(r['cpu_sec']),fmt(r['gpu_sec']),fmt(r['cpu_over_gpu']),
             fmt(r['absolute_BIC_difference'],'.2e'),fmt(r['ARI'],'.3f')] for r in device])
        doc.add_paragraph('补充表S2：同一FastLCMM实现，CPU16线程、float64，共享保存的K=1模型，GPU逐元素重放CPU的五个实际起点。外层预算50，进行一对CPU后GPU计时；输入准备及K=1排除在搜索时间之外。两端分别检查保存状态。',style='Caption')
    if parallel:
        doc.add_heading('S3 R 并行参照',1)
        doc.add_paragraph('所有模型K=2。合成linear：N=500、L=11,752、M=1；合成linear–linear：N=500、L=11,766、M=2；SICdb双指标：N=50、L=1,872、M=2。前两项50起点，SICdb项5起点；试搜10、终拟合100、一类初始化100。')
        for mode,label in [('model','S3a 模型内并行'),('starts','S3b 起点并行')]:
            subset=[r for r in parallel if r.get('parallel_type')==mode and r.get('state')=='completed']
            if not subset:continue
            doc.add_heading(label,2)
            table(['输入/N','R设置','R流程秒','Fast秒','R/Fast','平均试搜秒','R/Fast conv','ΔBIC','ARI'],[
                [{'lcmm_linear':'合成linear','mult_linear_linear':'合成linear–linear','sicdb_core2':'SICdb双指标'}.get(r.get('method'),r.get('method',''))+'/'+fmt(r.get('N'),'.0f'),('nproc=' if mode=='model' else 'cl=')+fmt(r.get('workers'),'.0f'),
                 fmt(r.get('workflow_sec')),fmt(r.get('Fast_new_workflow_sec')),fmt(r.get('new_paired_Fast_speed_ratio')),
                 fmt(r.get('mean_pilot_elapsed_sec')),fmt(r.get('conv'),'.0f')+'/'+fmt(r.get('Fast_conv'),'.0f'),
                 fmt(r.get('delta_BIC_Fast_minus_R'),'.6f'),fmt(r.get('ARI_R'),'.3f')] for r in subset])
        stopped=[r for r in parallel if r.get('state')!='completed']
        if stopped:
            if all('no R launched' in r.get('reason','') for r in stopped):
                doc.add_paragraph('三项nproc=16配置均未启动：进程树内存预估约4.02 GiB，超过本轮声明的3 GiB预算。无可报告的16进程拟合耗时；完整预检记录随汇总CSV保留。')
            else:
                doc.add_paragraph('另有未完成配置，原因与执行状态逐项列于随附汇总CSV，不计入成功结果。')
        doc.add_paragraph('补充表S3a、S3b：两组独立配置，不嵌套并行。R流程时间含初始化、集群启动和逐调用保存，排除包载入及集群关闭；Fast时间为对应新GPU运行的完整模型流程，采用原表5的10月5日源码归档。平均试搜秒为实际试搜调用耗时的算术均值。原生gridsearch的cl使用集群RNG流，不声称与串行拥有相同数值起点。时间比仅在两端conv=1、ARI=1且绝对BIC差不超过0.001时列出。每配置一次运行，资源停止或数值不匹配结果不替换原表5。公开规模和设备扩展采用当前模型源码。',style='Caption')
        doc.add_paragraph('ΔBIC=Fast−R。R模型seed依次为20260719、20260613和20260703；两项合成Fast沿原协议seed=13，SICdb Fast为20260703。R时间含末端对象/后验导出，Fast的SICdb行按原驱动止于模型返回，排除末端汇总及后验导出。',style='Caption')
    for section in doc.sections:
        footer=section.footer.paragraphs[0]
        footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
        field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    path=out/'FastLCMM_中文补充材料_复现与并行基准_20261023.docx'
    doc.save(path)
    finish(out,started,output=str(path),output_sha256=sha(path),
        input_checksums={p.name:sha(p) for p in a.tables.glob('*.csv')},seed=None,
        tables=len(doc.tables),model_jobs=0,R_jobs=0)

if __name__=='__main__':
    main()
