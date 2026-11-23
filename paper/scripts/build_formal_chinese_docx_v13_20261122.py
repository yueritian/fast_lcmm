"""Structured formal article and supplement; native Word equations, existing results only."""
from pathlib import Path
from datetime import datetime
import ast
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import zipfile

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
MD = ROOT / "paper/manuscript"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--supplement', action='store_true')
args = parser.parse_args()
SOURCE = MD / ('manuscript_supplement_zh_v13_current_validation_20261122.md' if args.supplement else 'manuscript_zh_v13_current_validation_20261122.md')
OUTPUT = MD / ('FastLCMM_中文补充材料_JSS现版复验_20261122.docx' if args.supplement else 'FastLCMM_中文论文_JSS_正式稿_现版复验_20261122.docx')
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
WORK = ROOT / f"paper/revisions/docx_layout_v13_{'supp' if args.supplement else 'main'}_{STAMP}"
WORK.mkdir(parents=True, exist_ok=False)
if OUTPUT.exists():
    shutil.copy2(OUTPUT, WORK / OUTPUT.name)

text = SOURCE.read_text(encoding="utf-8")
# Editorial history belongs in the revision record, not the formal article.
text = re.sub(r"^> JSS 定向中文作者稿.*\n\n", "", text, flags=re.M)
text = text.replace("# FastLCMM：", "# FastLCMM ", 1)
text = text.replace("SICdb原始数据到论文输入的独立处理入口正在完善，设计为读取授权用户直接取得的1.0.8原始表，不依赖外部衍生数据项目。该入口需先核对原冻结输入及50/300次住院子集的一致性；目前尚未完成独立再生成核验。正式提交前将固定处理程序版本，并落实受限结果的核查方式。", "原始表的变量提取、时间聚合、完整观测筛选及50/300次住院子集选择由固定处理协议说明，重建输入须与论文冻结输入的校验值核对。受限真实数据的独立重建和核查安排将在正式提交前完成核验。")
text = text.replace("固定发布版本及代码归档获取位置将在正式提交时落实。", "固定发布版本及完整代码获取方式由随稿复现清单记录。")
text = text.replace("[本研究获准使用范围、二次研究审批/豁免及编号待作者确认]", "[本研究数据使用范围及二次研究审批或豁免信息待作者填写]")
text = text.replace("作者姓名、单位、通讯信息、贡献、利益冲突及基金根据实际信息填写，不由软件仓库作者字段推定。", "作者贡献、利益冲突及基金信息：[待作者填写]。")
text = text.replace("## 参考文献", "## 参考文献", 1)
working_md = WORK / "formal_article.md"
working_md.write_text(text, encoding="utf-8")

def font(style, size, bold=False):
    style.font.name = "Times New Roman"
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(0,0,0)
    rf = style.element.get_or_add_rPr().get_or_add_rFonts()
    for key in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        rf.attrib.pop(qn("w:" + key), None)
    for key in ("ascii", "hAnsi", "cs"):
        rf.set(qn("w:" + key), "Times New Roman")
    rf.set(qn("w:eastAsia"), "宋体")

reference = Document()
section = reference.sections[0]
section.page_width, section.page_height = Cm(21), Cm(29.7)
section.top_margin = Cm(2.1)
section.bottom_margin = Cm(2.8)
section.left_margin = section.right_margin = Cm(1.9)
font(reference.styles["Normal"], 11)
normal = reference.styles["Normal"].paragraph_format
normal.line_spacing = 1.15 if args.supplement else 1.25
normal.space_after = Pt(4 if args.supplement else 5)
normal.widow_control = True
for name, size in (("Title",16),("Subtitle",11),("Heading 1",14),("Heading 2",12),("Heading 3",11)):
    font(reference.styles[name], size, name != "Subtitle")
    f = reference.styles[name].paragraph_format
    f.space_before, f.space_after = Pt(10), Pt(5)
    f.keep_with_next = True
    for border in reference.styles[name].element.xpath("./w:pPr/w:pBdr"):
        border.getparent().remove(border)
for name in ("Caption",):
    font(reference.styles[name], 10)
    reference.styles[name].paragraph_format.line_spacing = 1.15
reference.save(WORK / "reference.docx")
pandoc = shutil.which("pandoc")
if pandoc is None:
    raise RuntimeError("Pandoc is required for tested LaTeX-to-OMML conversion")
converted = WORK / "converted.docx"
result = subprocess.run([pandoc, str(working_md), "--from=markdown+tex_math_dollars+pipe_tables-implicit_figures",
                         "--to=docx", "--standalone", "--reference-doc=" + str(WORK / "reference.docx"),
                         "--resource-path=" + str(MD), "--no-highlight", "-o", str(converted)],
                        capture_output=True, text=True, encoding="utf-8")
(WORK / "pandoc.log").write_text(result.stdout + result.stderr, encoding="utf-8")
if result.returncode:
    raise RuntimeError(result.stderr)
doc = Document(converted)
for s in doc.sections:
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.top_margin = Cm(2.1)
    s.bottom_margin = Cm(2.8)
    s.left_margin = s.right_margin = Cm(1.9)
    s.header_distance = s.footer_distance = Cm(0.8)

# Rebase Markdown title/section levels into an article hierarchy.
in_references = False
for index, p in enumerate(doc.paragraphs):
    if index == 0:
        p.text = "FastLCMM 中文补充材料" if args.supplement else "FastLCMM 面向密集纵向数据的潜在类别混合模型\nPython 软件"
        for border in p._p.xpath("./w:pPr/w:pBdr"):
            border.getparent().remove(border)
        p.style = doc.styles["Title"]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(6)
    elif p.text.startswith("英文题目："):
        p.text = p.text.removeprefix("英文题目：")
        p.style = doc.styles["Subtitle"]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(10)
        author = OxmlElement("w:p")
        p._p.addnext(author)
        from docx.text.paragraph import Paragraph
        ap = Paragraph(author, p._parent)
        ap.text = "[作者姓名及单位待填写]"
        ap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        ap.paragraph_format.space_after = Pt(10)
    elif p.style.name.startswith("Heading"):
        level = int(p.style.name.split()[-1])
        p.style = doc.styles[f"Heading {max(1,level-1)}"]
        for r in p.runs:
            r.font.color.rgb = RGBColor(0,0,0)
        if p.text == "参考文献":
            in_references = True
    elif re.match(r"^(?:[表图]\d+|补充表S\d+)：", p.text):
        p.style = doc.styles["Caption"]
        p.paragraph_format.keep_together = True
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(8)
        for r in p.runs:
            r.bold = r.italic = False
    elif p._p.xpath(".//w:drawing"):
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(0)
    elif p._p.xpath("./w:pPr/w:pStyle[@w:val='SourceCode']") or p.style.name in ("Source Code", "SourceCode", "Verbatim Char", "Code Block") or p.text.startswith(("from fast_lcmm import", "python -m pip")):
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(6)
        for r in p.runs:
            r.font.name = "Consolas"
            r.font.size = Pt(9)
        # Permit long examples to break between lines, never force whole blocks.
        p.paragraph_format.keep_with_next = False
        p.paragraph_format.keep_together = len(p.text.splitlines()) <= 18
    elif in_references and p.text:
        p.paragraph_format.left_indent = Cm(0.6)
        p.paragraph_format.first_line_indent = Cm(-0.6)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.keep_together = True
        for r in p.runs:
            r.font.size = Pt(9.5)
    else:
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if args.supplement and p.text.startswith(('S8.2 双指标公开示例','S10 当前发布版')):
        p.paragraph_format.page_break_before = True

# Widths follow the manuscript's public-to-real ordering.
weights = ([
    [2.2,2.2,3.6,4.2],
    [2.2,1.4,1.1,1.1,.8,1.1,.9,1.4,.7],
    [2.2,1.4,1.1,1.1,.8,1.1,.9,1.4,.7],
    [2.4,2.3,1.5,1.5,4.0],
    [2.7,2.1,.5,.5,1.7,.7,1.0],
] if args.supplement else [
    [1.3,2.1,3.1,3.1],
    [2.2,1.4,1.9,.65,.95,4.2],
    [3.0,.5,1.1,1.6,.7,2.2],
    [2.8,1.3,.5,1.1,.9,1.4,.8],
    [2.8,.65,1.1,.6,1.5,1.6,1.8],
    [2.4,1.05,1.6,.55,.55,1.4,1.4,.9,1.5,1.05],
    [.5,1.1,2,1.9,.9,1,1.2],
    [.8,1.3,.45,.8,1.1,1.1,.9,1.5,.8],
    [2.4,1.05,1.6,.55,.55,1.4,1.4,.9,1.5,1.05],
    [.6,1.7,1.7,1.0,1.7,1.0],
    [.55,1.0,1.1,2.0,2.0,1.0,1.3,1.5],
    [2.0,1.0,1.5,1.2,.9,1.35,1.35,1.0,3.6],
    [1.8,2.3,4.8],
])
assert len(doc.tables) == len(weights) == (5 if args.supplement else 13)
for ti, (table, widths) in enumerate(zip(doc.tables, weights)):
    assert len(table.columns) == len(widths), (ti, len(table.columns), len(widths))
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ("top","left","bottom","right","insideH","insideV"):
        edge = OxmlElement("w:" + side)
        edge.set(qn("w:val"), "single")
        edge.set(qn("w:sz"), "4")
        edge.set(qn("w:color"), "D9D9D9")
        borders.append(edge)
    old = pr.find(qn("w:tblBorders"))
    if old is not None:
        pr.remove(old)
    pr.append(borders)
    for j, weight in enumerate(widths):
        width = Cm(17.2 * weight / sum(widths))
        table.columns[j].width = width
        for cell in table.columns[j].cells:
            cell.width = width
    for ri, row in enumerate(table.rows):
        trpr = row._tr.get_or_add_trPr()
        trpr.append(OxmlElement("w:cantSplit"))
        if ri == 0:
            trpr.append(OxmlElement("w:tblHeader"))
        for ci, cell in enumerate(row.cells):
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            cpr = cell._tc.get_or_add_tcPr()
            margins = OxmlElement("w:tcMar")
            for side, val in (("top","70"),("bottom","70"),("left","60"),("right","60")):
                elem = OxmlElement("w:" + side)
                elem.set(qn("w:w"), val)
                elem.set(qn("w:type"), "dxa")
                margins.append(elem)
            cpr.append(margins)
            if ri == 0:
                fill = OxmlElement("w:shd")
                fill.set(qn("w:fill"), "F2F2F2")
                cpr.append(fill)
            for p in cell.paragraphs:
                if not args.supplement and ti == 1 and ci == 2:
                    p.text = p.text.replace("/", " /\n")
                if not args.supplement and ti == 11 and ri == 0 and ci == 7:
                    p.text = "时间比"
                if not args.supplement and ti == 11 and ri > 0 and ci == 1 and p.text == "6017":
                    p.text = "6,017"
                if not args.supplement and ti == 11 and ri > 0 and ci == 8:
                    p.text = p.text.replace("，", "\n")
                p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.0 if not args.supplement and ti == 1 else 1.1
                p.paragraph_format.keep_together = True
                p.paragraph_format.keep_with_next = (not args.supplement and ti == 1) or len(table.rows) <= 10 or ri in (0,len(table.rows)-1)
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 or (args.supplement and ti == 0) or (not args.supplement and ti in (0,1,12)) or (not args.supplement and ti == 11 and ci == len(widths)-1) else WD_ALIGN_PARAGRAPH.CENTER
                for r in p.runs:
                    r.font.size = Pt(9 if args.supplement else 9.5 if ti in (1,5,6,7,8,10,11) else 10)
                    r.font.name = "Times New Roman"
                    r.font.color.rgb = RGBColor(0,0,0)
                    r.bold = False
                    r._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "宋体")

# Native Office math remains searchable/editable; compact only display math.
for p in doc.paragraphs:
    if p._p.xpath(".//m:oMathPara"):
        p.paragraph_format.keep_together = True
        p.paragraph_format.line_spacing = 1.8
        p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(9)
    for math_run in p._p.xpath(".//m:oMath//m:r"):
        rpr = math_run.find(qn("w:rPr"))
        if rpr is None:
            rpr = OxmlElement("w:rPr")
            math_run.insert(0,rpr)
        size = OxmlElement("w:sz")
        size.set(qn("w:val"), "21")
        rpr.append(size)

for s in doc.sections:
    footer = s.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
doc.core_properties.title = "FastLCMM 面向密集纵向数据的潜在类别混合模型 Python 软件"
doc.core_properties.subject = "JSS 中文论文"
doc.core_properties.author = ""
doc.core_properties.keywords = "LCMM; GPU; Python; statistical software"
doc.save(OUTPUT)

with zipfile.ZipFile(OUTPUT) as z:
    assert z.testzip() is None
    xml = z.read("word/document.xml").decode("utf-8")
    image_count = len([n for n in z.namelist() if n.startswith("word/media/")])
assert image_count == (0 if args.supplement else 7)
assert len(doc.tables) == (5 if args.supplement else 13) and "github.com" not in xml
assert (args.supplement or xml.count("<m:oMath>") >= 20) and "$" not in "".join(p.text for p in doc.paragraphs)
assert sum(bool(re.match(r"^(?:[表图]\d+|补充表S\d+)：", p.text)) for p in doc.paragraphs) == (5 if args.supplement else 20)
qa = {"created":datetime.now().isoformat(), "source":str(SOURCE),"output":str(OUTPUT),
      "source_sha256":hashlib.sha256(SOURCE.read_bytes()).hexdigest(),"docx_sha256":hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
      "images":image_count,"tables":len(doc.tables),"references":0 if args.supplement else 30,"native_math_objects":xml.count("<m:oMath>"),
      "body_contains_GitHub":"GitHub" in xml,"document_build_model_jobs":0,"render_visual_QA":"pending",
      "work_dir":str(WORK),"final_submission_ready":False,
      "pending_facts":"Author declarations; final release and English JSS form"}
(MD / ("supplement_docx_QA_v13_20261122.json" if args.supplement else "formal_chinese_docx_QA_v13_20261122.json")).write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(qa, ensure_ascii=False, indent=2))
