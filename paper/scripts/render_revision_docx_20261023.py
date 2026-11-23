"""Read-only DOCX export and page images with local Office COM and Poppler."""
from pathlib import Path
from datetime import datetime
import argparse,json,os,subprocess,sys,hashlib

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--docx',type=Path,required=True)
p.add_argument('--qa-file',type=Path,required=True)
p.add_argument('--existing-render-dir',type=Path)
a=p.parse_args()
root=Path(__file__).resolve().parents[2]
source=a.docx.resolve()
out=a.existing_render_dir.resolve() if a.existing_render_dir else root/('paper/revisions/word_render_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
if not a.existing_render_dir:out.mkdir(parents=True,exist_ok=False)
deps=Path(sys.executable).parent.parent
os.environ['PATH']=str(deps/'native/poppler/Library/bin')+os.pathsep+os.environ.get('PATH','')
export=out/'word_export.ps1'
export.write_text('''param([string]$DocxPath,[string]$PdfPath,[string]$StatusPath)
$ErrorActionPreference='Stop'
$word=$null
$article=$null
try {
 $word=New-Object -ComObject Word.Application
 $word.Visible=$false
 $word.DisplayAlerts=0
 $word.Options.UpdateLinksAtOpen=$false
 $article=$word.Documents.Open($DocxPath,$false,$true,$false)
 $article.Fields.Update() | Out-Null
 $article.Repaginate()
 $pages=$article.ComputeStatistics(2)
 $article.ExportAsFixedFormat($PdfPath,17,$false,0,0,1,1,0,$true,$true,1,$true,$true,$false)
 @{version=$word.Version;pages=$pages;source_read_only=$true} | ConvertTo-Json | Set-Content -LiteralPath $StatusPath -Encoding utf8
} finally {
 if($null -ne $article){try{$article.Close(0)}catch{Write-Warning $_.Exception.Message}}
 if($null -ne $word){try{$word.Quit()}catch{Write-Warning $_.Exception.Message}}
}
''',encoding='utf-8-sig')
pdf=out/(source.stem+'.pdf')
before=hashlib.sha256(source.read_bytes()).hexdigest()
if not a.existing_render_dir:
 result=subprocess.run(['powershell.exe','-NoProfile','-File',str(export),'-DocxPath',str(source),
  '-PdfPath',str(pdf),'-StatusPath',str(out/'word_status.json')],capture_output=True,encoding='utf-8',errors='replace',timeout=180)
 (out/'word_export.log').write_text(result.stdout+result.stderr,encoding='utf-8')
if not pdf.exists() or not (out/'word_status.json').exists():raise RuntimeError('Read-only export failed; retained '+str(out))
from pdf2image import convert_from_path
paths=convert_from_path(str(pdf),dpi=160,fmt='png',thread_count=1,output_folder=str(out),paths_only=True,output_file='wordpage')
images=[]
for original in paths:
 original=Path(original)
 number=int(original.stem.rsplit('-',1)[1])
 target=out/f'page-{number}.png'
 original.rename(target)
 images.append((number,target))
images.sort()
from PIL import Image,ImageOps,ImageDraw
for offset in range(0,len(images),6):
 subset=images[offset:offset+6]
 canvas=Image.new('RGB',(3*420,2*620),'#d0d0d0')
 draw=ImageDraw.Draw(canvas)
 for index,(number,path) in enumerate(subset):
  with Image.open(path) as im:
   thumb=ImageOps.contain(im,(410,590))
   canvas.paste(thumb,((index%3)*420+5,(index//3)*620+22))
   draw.text(((index%3)*420+8,(index//3)*620+5),f'Page {number}',fill='black')
 canvas.save(out/f'contact-{offset+1}.png')
qa=json.loads(a.qa_file.read_text(encoding='utf-8')) if a.qa_file.exists() else {}
assert before==hashlib.sha256(source.read_bytes()).hexdigest()
qa.update(output=str(source),docx_sha256=before,rendered_pages=len(images),render_dir=str(out),render_pdf=str(pdf),
 page_images=[str(path) for _,path in images],render_visual_QA='pending all-page inspection',render_backend='Read-only Windows Office COM; Poppler',render_dpi=160)
a.qa_file.write_text(json.dumps(qa,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(dict(pages=len(images),render_dir=str(out)),ensure_ascii=False))
