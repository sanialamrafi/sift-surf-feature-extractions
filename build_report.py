from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import json, csv

ROOT=Path(__file__).resolve().parent
RES=ROOT/'results'
summary=json.loads((RES/'experiment_summary.json').read_text(encoding='utf-8'))
rows=list(csv.DictReader((RES/'comparison_results.csv').open(encoding='utf-8')))
repeat=list(csv.DictReader((RES/'repeatability_results.csv').open(encoding='utf-8')))
sweep=list(csv.DictReader((RES/'ratio_sweep_results.csv').open(encoding='utf-8')))
param_sweep=list(csv.DictReader((RES/'sweep_results.csv').open(encoding='utf-8')))
scenes=['Cat','Museum']
views=[('Rotation + scale','rotation_scale','R+S'),('Perspective warp','perspective','Perspective'),('Gaussian noise','noise','Noise')]
methods=['SIFT','SURF','AKAZE','ORB']
def find_result(scene,key,method): return next(r for r in rows if r['scene']==scene and r['view_key']==key and r['method']==method)
def find_rep(scene,key,method): return next(r for r in repeat if r['scene']==scene and r['view_key']==key and r['method']==method)
def shade(cell,fill):
    pr=cell._tc.get_or_add_tcPr(); sh=OxmlElement('w:shd'); sh.set(qn('w:fill'),fill); pr.append(sh)
def margins(cell,top=65,start=75,bottom=65,end=75):
    tcPr=cell._tc.get_or_add_tcPr(); mar=tcPr.first_child_found_in('w:tcMar')
    if mar is None: mar=OxmlElement('w:tcMar'); tcPr.append(mar)
    for k,v in [('top',top),('start',start),('bottom',bottom),('end',end)]:
        el=mar.find(qn('w:'+k))
        if el is None: el=OxmlElement('w:'+k); mar.append(el)
        el.set(qn('w:w'),str(v)); el.set(qn('w:type'),'dxa')
def set_repeat(row):
    trPr=row._tr.get_or_add_trPr(); h=OxmlElement('w:tblHeader'); h.set(qn('w:val'),'true'); trPr.append(h)
def table(doc,headers,data,widths,size=8.1):
    t=doc.add_table(rows=1,cols=len(headers)); t.style='Table Grid'; t.alignment=WD_TABLE_ALIGNMENT.CENTER; t.autofit=False
    for i,x in enumerate(headers):
        c=t.rows[0].cells[i]; c.text=''; p=c.paragraphs[0]; p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after=Pt(0)
        r=p.add_run(str(x)); r.bold=True; r.font.name='Aptos'; r.font.size=Pt(size); r.font.color.rgb=RGBColor(255,255,255); c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER; margins(c); shade(c,'234E62')
    set_repeat(t.rows[0])
    for ri,row in enumerate(data):
        cells=t.add_row().cells
        for ci,x in enumerate(row):
            c=cells[ci]; c.text=''; p=c.paragraphs[0]; p.alignment=WD_ALIGN_PARAGRAPH.LEFT if ci==0 else WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after=Pt(0); p.paragraph_format.keep_together=True
            r=p.add_run(str(x)); r.font.name='Aptos'; r.font.size=Pt(size); r.font.color.rgb=RGBColor(36,42,44); c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER; margins(c)
            if ri%2: shade(c,'F1F5F6')
    for tr in t.rows:
        for ci,w in enumerate(widths): tr.cells[ci].width=Cm(w)
    p=doc.add_paragraph(); p.paragraph_format.space_after=Pt(0); p.paragraph_format.space_before=Pt(0)
    return t
def para(doc,text,after=4,size=None):
    p=doc.add_paragraph(style='Normal'); p.paragraph_format.keep_together=True; p.paragraph_format.space_after=Pt(after); r=p.add_run(text)
    if size: r.font.size=Pt(size)
    return p
def caption(doc,text,above=False):
    p=doc.add_paragraph(); p.paragraph_format.space_before=Pt(3); p.paragraph_format.space_after=Pt(4); p.paragraph_format.keep_with_next=above; p.paragraph_format.keep_together=True
    if not above: p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    r=p.add_run(text); r.italic=True; r.font.name='Aptos'; r.font.size=Pt(8.1); r.font.color.rgb=RGBColor(80,90,94)
    return p
def heading(doc,text,level=1):
    p=doc.add_heading(text,level=level); p.paragraph_format.keep_with_next=True
    for r in p.runs: r.font.color.rgb=RGBColor(0,0,0)
    return p
def image(doc,name,width_cm=16.8):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before=Pt(0); p.paragraph_format.space_after=Pt(0); p.paragraph_format.keep_together=True
    p.add_run().add_picture(str(RES/name),width=Cm(width_cm)); return p
def add_page_field(p):
    p.alignment=WD_ALIGN_PARAGRAPH.RIGHT; r=p.add_run('Page '); r.font.size=Pt(8); r.font.color.rgb=RGBColor(95,95,95)
    fld=OxmlElement('w:fldSimple'); fld.set(qn('w:instr'),'PAGE'); p._p.append(fld)

doc=Document(); sec=doc.sections[0]
sec.top_margin=Cm(1.55); sec.bottom_margin=Cm(1.55); sec.left_margin=Cm(1.9); sec.right_margin=Cm(1.9); sec.footer_distance=Cm(.75)
styles=doc.styles
styles['Normal'].font.name='Aptos'; styles['Normal']._element.rPr.rFonts.set(qn('w:eastAsia'),'Aptos'); styles['Normal'].font.size=Pt(9.8); styles['Normal'].font.color.rgb=RGBColor(32,38,41); styles['Normal'].paragraph_format.space_after=Pt(4); styles['Normal'].paragraph_format.line_spacing=1.05
for name,size in [('Title',22),('Subtitle',11),('Heading 1',14),('Heading 2',10.8)]:
    s=styles[name]; s.font.name='Aptos Display' if name!='Subtitle' else 'Aptos'; s._element.rPr.rFonts.set(qn('w:eastAsia'),s.font.name); s.font.size=Pt(size); s.font.color.rgb=RGBColor(0,0,0)
    if name.startswith('Heading'): s.font.bold=True; s.paragraph_format.space_before=Pt(8); s.paragraph_format.space_after=Pt(3); s.paragraph_format.keep_with_next=True
styles['Title'].font.bold=True; styles['Title'].paragraph_format.space_after=Pt(2)
styles['Subtitle'].font.color.rgb=RGBColor(0,0,0); styles['Subtitle'].paragraph_format.space_after=Pt(6)
tpr=styles['Title']._element.pPr
if tpr is not None:
    bd=tpr.find(qn('w:pBdr'))
    if bd is not None: tpr.remove(bd)
sec.header.paragraphs[0].clear(); add_page_field(sec.footer.paragraphs[0])

p=doc.add_paragraph(style='Title'); p.add_run('Comparing SIFT and SURF Feature Points')
p=doc.add_paragraph(style='Subtitle'); p.add_run('Equal-size matching, detector repeatability and two real scenes')
p=doc.add_paragraph(); p.paragraph_format.space_after=Pt(8)
for label,value in [('Student','RAFI MD SANI ALAM (拉夫)'),('ID','2023145027W'),('Course','Vision Measurement and Control for Robots'),('Project','SIFT/SURF Feature Extractions'),('Date','19 November 2026')]:
    rr=p.add_run(f'{label}: {value}     '); rr.font.size=Pt(9); rr.bold=label in ('Student','ID')
heading(doc,'Main finding')
para(doc,'This report compares SIFT, Mahotas SURF, AKAZE, and ORB on two photographs. Detection counts are reported separately; descriptor matching uses an equal-sized pool for every method within each image pair. Independent rotation and scale sweeps show that Mahotas SURF is strong at the identity setting but loses precision as either transform grows. These results describe the tested implementations and images.')
caption(doc,'Figure 1. The two user-provided scenes used in the study: the cat photograph and the museum display.',above=True)
image(doc,'figure1_two_scenes.jpg',15.8)
heading(doc,'1. How the methods describe a scene')
para(doc,'SIFT and SURF use scale-space feature detection and local descriptors; AKAZE and ORB provide independent detector baselines. SIFT was run with OpenCV 4.11 [6]. Mahotas SURF uses a 64-value descriptor [4]. Standard SURF assigns a dominant orientation [3], but the available OpenCV wheel does not include its non-free implementation [5], so this experiment uses Mahotas SURF.')
table(doc,['Method','Implementation','Role in comparison'],[['SIFT','OpenCV 4.11','Scale and rotation reference'],['SURF','Mahotas 1.4.19','Implementation under study'],['AKAZE','OpenCV 4.11','Independent baseline'],['ORB','OpenCV 4.11','Independent baseline']], [3.0,5.7,8.5],8.0)

doc.add_page_break()
heading(doc,'2. Scenes, transformations and operating point')
para(doc,'Both photographs were converted to 8-bit grayscale and resized to 1,100 pixels in height while preserving their aspect ratios: 919 by 1,100 for the cat and 825 by 1,100 for the museum scene. All four methods received identical image arrays. Each reference produced three known changes: a 22 degree rotation with scale 0.82; a mild four-corner perspective warp; and additive Gaussian noise with standard deviation 12 on the 0-255 intensity scale. The noise uses a fixed seed.')
para(doc,'The raw detector counts are shown below without forcing equal counts. For matching, each scene and transformed-view pair used the same number of descriptors for both methods: the top 1,000 responses from each detector. This removes the point-count advantage from the descriptor comparison. The selection is per image pair, and the methods still retain their own response rankings.')
caption(doc,'Table 1. Full detections on each source image and median extraction time over seven runs.',above=True)
base=[]
for scene in scenes:
    for method in methods:
        r=find_result(scene,'original',method)
        base.append([scene,method,f'{int(float(r["raw_points"])):,}',f'{float(r["median_ms"]):.1f}'])
table(doc,['Scene','Detector','Detected points','Median time (ms)'],base,[4.0,3.4,4.4,5.4],8.0)
para(doc,'SURF was obtained from Mahotas 1.4.19 because this OpenCV build disables its xfeatures2d SURF operator. It is an alternative library implementation of SURF, not OpenCV SURF; timing and output therefore remain implementation-specific [4-5].',after=4)
caption(doc,'Figure 2. Rich keypoint view on the cat scene. Rich circles and orientation spokes show the strongest 120 points in each panel; circle sizes are bounded for legibility.',above=True)
image(doc,'figure2_rich_keypoints.jpg',16.6)

doc.add_page_break()
heading(doc,'3. Detector repeatability')
para(doc,'Repeatability measures the detector before descriptor matching. Each original point is moved by the known transformation and paired to a transformed-view point only when the two are mutual nearest neighbors within 3 pixels. Repeatability is repeated pairs divided by the smaller of the visible original set and transformed set. This score does not use descriptor distances.')
repbody=[]
for scene in scenes:
    for label,key,_ in views:
        for m in methods:
            r=find_rep(scene,key,m)
            repbody.append([scene,label,m,f'{int(float(r["raw_reference"])):,}→{int(float(r["raw_view"])):,}',f'{float(r["repeatability_pct"]):.1f}%',f'{float(r["chance_pct"]):.1f}%',f'{float(r["above_chance_pct"]):.1f}%'])
caption(doc,'Table 2. Repeatability uses unique rounded-pixel locations, 3-pixel mutual matching, and a 20-trial random-shift chance estimate.',above=True)
table(doc,['Scene','Change','Method','Raw points ref→view','Observed','Chance','Above chance'],repbody,[1.7,2.6,1.6,3.7,2.0,1.8,2.4],7.2)
doc.add_page_break()
heading(doc,'4. Descriptor matching with equal feature counts')
para(doc,'For each pair, every method used the same number of top-response unique keypoints, up to 1,000. A match passed when its nearest-to-second-nearest descriptor-distance ratio was below 0.75. A correct match was within 4 pixels of the known transformed location. Rejected pairs are the pool size minus accepted pairs; precision is correct divided by accepted.')
matchbody=[]
for scene in scenes:
    for label,key,_ in views:
        rs=[find_result(scene,key,m) for m in methods]
        matchbody.append([scene,label,str(rs[0]['equal_pool'])]+[f'{r["correct_matches"]}/{float(r["precision_pct"]):.1f}%\n{r["accepted_matches"]} acc. / {r["rejected_matches"]} rej.' for r in rs])
caption(doc,'Table 3. Correct matches and precision from identical-size feature pools.',above=True)
table(doc,['Scene','Changed view','N','SIFT c./prec.; acc./rej.','SURF c./prec.; acc./rej.','AKAZE c./prec.; acc./rej.','ORB c./prec.; acc./rej.'],matchbody,[1.6,2.4,0.8,3.2,3.2,3.2,3.2],6.8)
caption(doc,'Figure 3. Correspondence examples for the cat rotation-and-scale test. Green lines are correct under the known transform; red lines are false matches.',above=True)
image(doc,'figure3_correspondences.jpg',16.6)

doc.add_page_break()
heading(doc,'5. Results and implementation diagnosis')
rot0=next(r for r in param_sweep if r['kind']=='rotation' and float(r['value'])==0 and r['method']=='SURF')
rot90=next(r for r in param_sweep if r['kind']=='rotation' and float(r['value'])==90 and r['method']=='SURF')
scale1=next(r for r in param_sweep if r['kind']=='scale' and float(r['value'])==1 and r['method']=='SURF')
scale2=next(r for r in param_sweep if r['kind']=='scale' and float(r['value'])==2 and r['method']=='SURF')
para(doc,f"SURF precision is {float(rot0['precision_pct']):.1f}% at 0° and {float(rot90['precision_pct']):.1f}% at 90°. At scale 1.0 it is {float(scale1['precision_pct']):.1f}%, falling to {float(scale2['precision_pct']):.1f}% at 2.0×. AKAZE and ORB remain above 90% across the tested rotations, which supports an implementation-specific SURF limitation. SURF also assigns a dominant orientation in the original method [3]. The collapse in rotation trials in this Mahotas implementation suggests it does not reproduce that behavior fully, so this result should be attributed to the implementation, not to the SURF algorithm.")
para(doc,'Repeatability is reported as observed and chance-adjusted values. The chance estimate averages 20 random 40–80 pixel shifts. Duplicate detections at the same rounded pixel are collapsed before scoring, and points outside the valid warped image are excluded. Higher SURF repeatability under some noisy conditions must be read alongside the change in raw detection counts shown in Table 2; chance-adjusted repeatability is provided to expose the effect of dense noisy detections.')
para(doc,'The museum image contains repeated case edges, small artifacts and glass reflections. Repeated lines can make a local descriptor less unique, while the reflective surfaces complicate feature placement. The cat scene has brick, wicker and wood textures; its woven basket supplies many similar local patterns. These scene details help explain why a larger detection count alone is not enough to predict precision.')
caption(doc,'Figure 4. Precision, equal-pool correct-match counts, detector repeatability and source-image extraction time.',above=True)
image(doc,'figure4_comparison_dashboard.png',16.3)
para(doc,'Figure 4 timing compares OpenCV SIFT, AKAZE, and ORB with Mahotas SURF; it is not a general speed ranking.',after=4,size=8)

doc.add_page_break()
heading(doc,'6. Parameter and ratio sweeps')
para(doc,'Single-parameter tests isolate rotation, scale, Gaussian noise, and perspective strength. Rotation was tested at 0°, 15°, 30°, 45°, and 90°; scale at 0.5×, 0.7×, 1.0×, 1.4×, and 2.0×; noise standard deviations at 5, 12, 25, and 40; and perspective strengths from 0.02 to 0.15. Figure 5 reports precision and chance-adjusted repeatability for all four methods.')
caption(doc,'Figure 5. Independent parameter sweeps on the cat scene; each transformation changes one parameter at a time.',above=True)
image(doc,'sweeps.png',16.0)
para(doc,'The ratio threshold was tested at 0.65, 0.75, and 0.85. Precision curves show pure rotation separately from the combined rotation-and-scale baseline, perspective, and noise so the rotation weakness is not hidden in a pooled average. Detailed accepted, rejected, and correct counts are in the submitted CSV.',after=4)
caption(doc,'Figure 6. Lowe ratio-threshold results shown separately for each transformation group.',above=True)
image(doc,'ratio_sweep.png',16.0)

heading(doc,'7. Conclusion and limits')
para(doc,'The experiment shows why a detector count alone cannot measure feature quality. Equal-sized descriptor pools, one-to-one repeatability, chance controls, and independent transformations provide separate views of detection and matching. Mahotas SURF succeeds at identity but degrades under rotation and scale in this setup; OpenCV SIFT, AKAZE, and ORB provide useful comparison baselines. The findings apply to these two images and tested settings.')
heading(doc,'Reproducibility')
para(doc,'The bundle includes both approved photographs, scripts, dependency versions, full detections, equal-pool match results, repeatability and chance measurements, parameter and ratio sweeps, and figure files. In PowerShell run `python -m pip install -r requirements.txt`, `python sift_surf_feature_extractions.py`, then `python build_report.py`. A fixed random seed is used for generated noise and warps.')
para(doc,f"Environment: Python {summary['python_version']}, OpenCV {summary['opencv_version']}, Mahotas {summary['mahotas_version']}. Extraction time is the median of seven runs after one warm-up. Results are specific to this environment and settings.")
heading(doc,'References')
refs=[
'[1] Vision Measurement and Control for Robots, course lecture slides, “Image Processing,” Section 3.3 Feature Extraction - Point Features, pp. 30-35.',
'[2] D. G. Lowe, “Distinctive Image Features from Scale-Invariant Keypoints,” International Journal of Computer Vision, vol. 60, pp. 91-110, 2004. https://doi.org/10.1023/B:VISI.0000029664.99615.94',
'[3] H. Bay, T. Tuytelaars, and L. Van Gool, “SURF: Speeded Up Robust Features,” Computer Vision - ECCV 2006, LNCS 3951, pp. 404-417. https://doi.org/10.1007/11744023_32',
'[4] Mahotas documentation, “Speeded-Up Robust Features (SURF),” https://mahotas.readthedocs.io/en/stable/surf.html',
'[5] OpenCV documentation, “Non-free 2D Features Algorithms,” https://docs.opencv.org/4.4.0/d2/dca/group__xfeatures2d__nonfree.html',
'[6] OpenCV documentation, SIFT feature detection and description, https://docs.opencv.org/4.x/da/df5/tutorial_py_sift_intro.html',
]
for item in refs:
    p=doc.add_paragraph(item); p.paragraph_format.left_indent=Cm(.35); p.paragraph_format.first_line_indent=Cm(-.35); p.paragraph_format.space_after=Pt(2.5); p.paragraph_format.keep_together=True
    for r in p.runs: r.font.size=Pt(7.8)

out=ROOT/'SIFT_SURF_Feature_Extractions_Rafi_Alam.docx'
doc.save(out)
print(out)
