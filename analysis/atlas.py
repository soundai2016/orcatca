"""Create the spectrogram index from measured spectra."""

import base64
import io
import json

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from common import read
from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

navy = "#174e75"
orange = "#ad440b"
dark = "#122936"
gray = "#5c6b76"
teal = "#007267"
from panels import spec, spectral

lo, hi = -119, -50


def atlas(src, cache, dest):
    data = read(src / "acoustic_windows.csv")
    c = canvas.Canvas(str(dest), pagesize=(612, 792), pageCompression=1)
    c.setTitle("Spectrogram index | 201 annotated windows")
    c.setAuthor("Xiaoliang Chen and Le Chang")

    def txt(x, y, s, size=8, color=dark, bold=False, align="left"):
        c.setFillColor(mpl.colors.to_hex(color))
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}[align](
            x, y, str(s)
        )

    def line(x0, y0, x1, y1, color="#d5dfe4", width=0.5):
        c.setStrokeColor(color)
        c.setLineWidth(width)
        c.line(x0, y0, x1, y1)

    def paint(a, x, y, w, h, quality):
        img = Image.fromarray(
            spectral(np.clip((a[::-1] - lo) / (hi - lo), 0, 1), bytes=True)[:, :, :3]
        )
        ioimg = io.BytesIO()
        img.save(ioimg, format="JPEG", quality=quality, subsampling=0, optimize=True)
        ioimg.seek(0)
        c.drawImage(ImageReader(ioimg), x, y, w, h)

    pages = []
    for a, b, title in [
        (1, 52, "Scripps   /   Background"),
        (53, 152, "Scripps   /   Humpback whale"),
        (153, 176, "Calibration   /   Background and humpback whale"),
        (177, 188, "Calibration   /   Killer whale"),
        (189, 201, "Scripps   /   Killer whale"),
    ]:
        pages.extend([(list(range(k, min(k + 15, b + 1))), title) for k in range(a, b + 1, 15)])
    for page, (items, title) in enumerate(pages):
        c.bookmarkPage("page" + str(page))
        c.addOutlineEntry(
            "W%03d to W%03d   " % (items[0], items[-1]) + title, "page" + str(page), 0
        )
        txt(32, 759, "ORCATCA     /     SPECTROGRAM INDEX", 8.2, teal, True)
        txt(580, 759, "W%03d – W%03d" % (items[0], items[-1]), 9, navy, True, "right")
        txt(32, 731, title, 16, navy, True)
        if items[0] <= 152:
            txt(
                32,
                711,
                "Counts give binary flags at the 1% rule for the full calibration (out of 3) and split calibration (out of 30).",
                9,
            )
            txt(
                32,
                698,
                "Orange marks a full binary flag at 1%. “All” counts flags across four objectives, both rules and three seeds (out of 24).",
                9,
            )
        else:
            txt(
                32,
                711,
                "These examples illustrate archive labels. They were selected by identifier before viewing the spectra.",
                9,
            )
            txt(
                32,
                698,
                "Killer whale group codes follow Table S4. No detection outcome is implied for these examples.",
                9,
            )
        line(32, 685, 580, 685)
        for index, n in enumerate(items):
            row, col = divmod(index, 3)
            x = 44 + col * 185
            y = 597 - 115 * row
            r = data.iloc[n - 1]
            held = n <= 152
            txt(x, y + 70, "W%03d" % n, 9, orange if held and r.full_seeds > 0 else navy, True)
            lab = {"Cpe_Elz": "Cape Elizabeth", "Quin_Can": "Quinault Canyon"}.get(
                r.dataset, r.dataset
            )
            if held:
                s = "Full %d/3    Split %d/30    All %d/24" % (
                    r.full_seeds,
                    r.split_flags,
                    r.all_full_flags,
                )
                txt(x + 164, y + 70, s, 7.5, dark, False, "right")
            else:
                s = (
                    ("Scripps" if r.provider == "SIO" else r.provider.replace("_", " "))
                    + "   "
                    + (
                        r.raw_class
                        if r.raw_class != "KW"
                        else r.ecotype
                        if isinstance(r.ecotype, str)
                        else "Unspecified"
                    )
                )
                txt(x + 164, y + 70, s, 7.5, dark, False, "right")
            paint(spec(cache, n), x, y, 164, 63, 65)
            for tick in [0, 2, 4, 6]:
                txt(x - 3, y + tick * 63 / 7.5 - 2, str(tick), 6.9, gray, False, "right")
            for tick in range(6):
                txt(x + tick * 164 / 5, y - 9, str(tick), 6.9, gray, False, "center")
            line(x, y - 15, x + 164, y - 15)
            txt(x, y - 25, lab, 7.5, gray)
            txt(x + 164, y - 25, "%.2f s" % r.start_s, 7.5, gray, False, "right")
        line(32, 99, 580, 99)
        txt(
            32,
            82,
            "Horizontal axis in seconds. Vertical axis in kHz. The time below each plot gives the start in the original file.",
            8.5,
        )
        txt(32, 66, "Log power (dB re FS)", 8.4, navy, True)
        paint(np.tile(np.linspace(lo, hi, 500), (10, 1)), 139, 65, 155, 7, 95)
        for v in [-110, -90, -70, -50]:
            txt(139 + 155 * (v - lo) / (hi - lo), 54, str(v), 7, gray, False, "center")
        txt(315, 66, "Each W number links to acoustic_windows.csv.", 8.4)
        txt(32, 29, "DCLDE 2027     /     NOAA NCEI     /     doi:10.25921/15ey-mh50", 8, gray)
        txt(580, 29, "%02d   /   %02d" % (page + 1, len(pages)), 8, navy, True, "right")
        c.showPage()
    c.save()


def preview(cache, n):
    values = spec(cache, n)
    assert values.shape == (241, 497) and np.isfinite(values).all()
    image = Image.fromarray(
        spectral(np.clip((values[::-1] + 119) / 69, 0, 1), bytes=True)[:, :, :3]
    )
    buf = io.BytesIO()
    image.save(buf, format="WEBP", quality=50, method=5)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def make_index(src, cache, dest):
    data = read(src / "acoustic_windows.csv").sort_values("number")
    assert data.number.tolist() == list(range(1, 202))
    notes = read(src / "inspection_notes.csv").set_index("number").visible_features.to_dict()
    assert len(notes) == 53 and set(notes).issubset(set(data.number))
    rows = []
    for w in data.itertuples():
        n = w.number
        row = dict(
            id=f"W{n:03d}",
            label=w.raw_class,
            provider="Scripps" if w.provider == "SIO" else w.provider,
            file=w.audio,
            sec=round(w.start_s, 4),
            level=round(w.low_decile_db, 1),
            role="Calibration" if w.role == "same_label_source_control" else "Test",
            pop=w.ecotype if isinstance(w.ecotype, str) else "",
            img=preview(cache, n),
        )
        if n in notes:
            row["notes"] = notes[n]
        if n <= 152:
            row.update(full=int(w.full_seeds), split=int(w.split_flags))
        rows.append(row)
    dest.write_text(
        TEMPLATE.replace(
            "/*DATA*/",
            json.dumps(rows, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c"),
        ),
        encoding="utf8",
    )


TEMPLATE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>OrcaTCA · Spectrogram index</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f7;color:#132f40;font:15px/1.45 system-ui,sans-serif}
main{max-width:1100px;margin:auto;padding:25px}header,nav,.row,footer{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
header,footer,.row{justify-content:space-between}h1,h2,p{margin:0}h1{font:600 clamp(25px,4vw,36px)/1.35 Georgia,serif}
b{font-weight:650}small,.note,#count{font-size:13px;color:#506877}header b{color:#006962;letter-spacing:.12em;font-size:13px}
nav{margin:18px 0}button,select{font:inherit;font-weight:550;background:white;color:inherit;border:1px solid #a7bbc6;border-radius:6px;padding:8px 11px;min-height:41px}
select{appearance:none;height:42px;padding:0 28px 0 11px;line-height:normal;font-family:Arial,sans-serif;background:white linear-gradient(45deg,transparent 50%,#185176 51%) right 15px center/5px 5px no-repeat;background-image:linear-gradient(45deg,transparent 50%,#185176 51%),linear-gradient(135deg,#185176 50%,transparent 51%);background-position:right 15px center,right 10px center}button{cursor:pointer}button:hover{background:#e0f0ed}button:focus-visible,select:focus-visible{outline:3px solid #da813e}
#pin{margin-left:auto;background:#006962;border-color:#006962;color:white}
#plots{display:flex;gap:14px;align-items:stretch}article{background:white;padding:20px;border:1px solid #d3dfe3;flex:1;min-width:0;border-radius:10px}
article:only-child{max-width:820px;margin:0 auto}h2{font-size:20px}article p{color:#435d6c;font-size:14px}strong{color:#075c77}
.chart{position:relative;margin:20px 10px 44px 41px}img{display:block;width:100%;aspect-ratio:497/241;background:#061725}
.y,.x,.xl,.yl{position:absolute;font-size:12px;line-height:1}.y{right:calc(100% + 6px);transform:translateY(-50%)}.x{top:calc(100% + 7px);transform:translateX(-50%)}
.yl{top:50%;left:-40px;writing-mode:vertical-lr;transform:translateY(-50%) rotate(180deg)}.xl{top:calc(100% + 23px);width:100%;text-align:center}
.meter{width:46%;min-width:150px}.bar{height:11px;margin:4px 0;background:linear-gradient(90deg,#061725,#0c2638 20%,#1d485f 40%,#53828c 57%,#acbca1 73%,#f4d791 88%,#fff7d1)}
.file{overflow-wrap:anywhere;margin-top:13px;border-top:1px solid #deeaef;padding-top:10px;font:12px/1.5 ui-monospace,monospace}
footer{margin-top:16px}.note{margin-top:8px}.row span{font-variant-numeric:tabular-nums}.tag{color:#007069;font-weight:600;font-size:14px}
@media(max-width:820px){#plots{flex-direction:column}article{padding:13px}#pin{margin-left:0}main{padding:15px}nav{gap:6px}h2{font-size:17px}select,button{font-size:14px}}
.spectral{border-left:3px solid #168179;padding:.25em .8em;margin:.6em 0;font-size:.96rem;line-height:1.45}</style>
<main><header><div><b>ORCATCA</b><h1>Spectrogram index</h1></div><span id="count"></span></header>
<nav>
<select id="filter" aria-label="Window group"><option value="all">All windows</option><option value="notes">Spectral notes</option><option value="yes">Any full flag</option><option value="three">All three full flags</option><option value="split">Any split flag</option><option value="no">No full flag</option><option value="AB">Background</option><option value="HW">Humpback whale</option><option value="KW">Killer whale</option><option value="cal">Calibration examples</option></select>
<button id="prev" aria-label="Previous window">←</button><select id="window" aria-label="Window"></select><button id="next" aria-label="Next window">→</button>
<button id="pin">Pin for comparison</button></nav>
<div id="plots" aria-live="polite"></div>
<footer><div class="meter"><small>Log power (dB re FS)</small><div class="bar"></div><div class="row"><small>−119</small><small>−50</small></div></div>
<small>5 s · 16 kHz · 512-sample Hann window · 10 ms hop</small></footer>
<p class="note">Binary detector, 1% rule. Counts show flags across three fits and 30 split comparisons on the same Scripps non-targets. Population codes follow the archive. Levels are relative to digital full scale.</p>
</main>
<script>
const data=/*DATA*/,by=id=>document.getElementById(id),sel=by('window'),filters=by('filter');
const names={AB:'Background',HW:'Humpback whale',KW:'Killer whale'};
let selected=[],pinned=null;
function insert(parent,name,text,cls=''){
 const el=document.createElement(name);el.className=cls;el.textContent=text;parent.append(el);return el
}
function panel(w,pin){
 const card=insert(by('plots'),'article',''),top=insert(card,'div','','row');
 insert(top,'h2',w.id+' · '+names[w.label]+(w.pop?' · '+w.pop:''));insert(top,'span',(pin?'Pinned  /  ':'')+w.role,'tag');
 insert(card,'p',w.provider+'  ·  starts at '+w.sec.toFixed(3)+' s');
 const plot=insert(card,'div','','chart'),image=insert(plot,'img','');
 image.src='data:image/webp;base64,'+w.img;image.alt=w.id+' spectrogram';
 for(let i=0;i<=3;i++)insert(plot,'span',String(i*2.5),'y').style.top=(100-100*i/3)+'%';
 for(let i=0;i<=5;i++)insert(plot,'span',String(i),'x').style.left=(20*i)+'%';
 insert(plot,'span','kHz','yl');insert(plot,'span','Time (s)','xl');
 const row=insert(card,'div','','row');
 if(w.full!==undefined){insert(row,'strong','Full  '+w.full+'/3');insert(row,'strong','Split  '+w.split+'/30')}
 else insert(row,'small','Reference example');
 insert(row,'span','10th percentile  '+w.level.toFixed(1)+' dB re FS');
 insert(card,'p',w.file,'file');
 if(w.notes)insert(card,'p',w.notes,'spectral')
}
function draw(){
 by('plots').replaceChildren();if(pinned)panel(pinned,true);panel(selected[sel.selectedIndex],false);
 by('pin').textContent=pinned?'Unpin '+pinned.id:'Pin for comparison';
 by('count').textContent=selected.length+' of '+data.length+' windows';
}
function step(d){sel.selectedIndex=(sel.selectedIndex+d+selected.length)%selected.length;draw()}
function update(){
 const k=filters.value;selected=data.filter(w=>k==='all'||(k==='notes'&&w.notes)||k===w.label||(k==='yes'&&w.full>0)||(k==='three'&&w.full===3)||(k==='no'&&w.full===0)||(k==='split'&&w.split>0)||(k==='cal'&&w.role==='Calibration'));
 sel.replaceChildren(...selected.map(w=>new Option(w.id+' · '+w.label,w.id)));draw()
}
filters.onchange=update;sel.onchange=draw;by('next').onclick=()=>step(1);by('prev').onclick=()=>step(-1);
by('pin').onclick=()=>{if(pinned){pinned=null;draw()}else{pinned=selected[sel.selectedIndex];step(1)}};
document.addEventListener('keydown',e=>{if(e.target.tagName==='SELECT')return;if(e.key==='ArrowRight')step(1);if(e.key==='ArrowLeft')step(-1)});
update();
</script></html>"""
