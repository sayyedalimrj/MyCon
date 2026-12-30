"""Generate an offline site-specific pixel report from a generic run without publishing data."""

from pathlib import Path
import argparse, base64, json
from .io_tools import read


def report(run, images, dest):
    evidence = json.loads((run / "evaluation.json").read_text())
    rows = read(run / "sensitivity.csv")
    frames = {}
    for row in read(run / "frames.csv"):
        f = row["image"]
        if Path(f).name != f:
            raise ValueError("Unsafe image name")
        import hashlib

        b = (images / f).read_bytes()
        if hashlib.sha256(b).hexdigest() != row["sha256"]:
            raise ValueError("Image mismatch")
        frames[f] = [
            base64.b64encode(b).decode(),
            base64.b64encode((run / (f + ".png")).read_bytes()).decode(),
        ]
    payload = json.dumps(
        dict(rows=rows, frames=frames, labels=evidence["labels"]), ensure_ascii=False
    ).replace("<", r"\u003c")
    with dest.open("x", encoding="utf8") as fp:
        fp.write(TEMPLATE.replace("/*INPUT*/", payload))


TEMPLATE = """<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MyCON | Pixel</title>
<style>body{background:#102b38;color:white;font:16px/2 Tahoma;margin:3vw auto;max-width:980px;padding:12px}select,button{padding:9px;border-radius:8px}canvas{height:48vh;max-width:100%;object-fit:contain;display:block;margin:auto}td,th{padding:6px;border-bottom:1px solid #456}table{width:100%;text-align:right}span{margin:6px;display:inline-block}small{color:#ade}</style>
<h2>MyCON · مساحت دارای شواهد تصویری</h2>
<select id="photo"></select><input id="alpha" type=range value=60> شدت رنگ
<canvas id="canvas"></canvas><div id="legend"></div>
حداقل نما <select id="views"><option>1</option><option selected>2</option><option>3</option></select>
فاصله از ابر اولیه (میلی‌متر) <select id="tol"><option>50</option><option selected>100</option><option>150</option></select>
<small>سطح‌های مدل به مترمربع اسمی هستند. تأیید مستقل کارگاه لازم است.</small>
<div style="overflow:auto"><table><thead><tr><th>فعالیت</th><th>مدل</th><th>قابل مشاهده</th><th>شاهد</th><th>سهم</th></tr></thead><tbody id="data"></tbody></table></div>
<script>
const d=/*INPUT*/,el=id=>document.getElementById(id),keys=Object.keys(d.frames),c=el('canvas'),ctx=c.getContext('2d',{willReadFrequently:true});
const palette=d.labels.map((v,i)=>v==='unknown'?[115,115,115]:[0,2,4].map(t=>Math.round(128+118*Math.sin(2.4*i+t))));
d.labels.forEach((v,i)=>{let item=document.createElement('span');item.textContent='■ '+v;item.style.color='rgb('+palette[i].join(',')+')';el('legend').append(item)});
keys.forEach(k=>el('photo').add(new Option(k,k)));
let ticket=0;
async function draw(){let mine=++ticket;let [im,mask]=await Promise.all(d.frames[el('photo').value].map(async b=>{let v=new Image();v.src='data:image/png;base64,'+b;await v.decode();return v}));if(mine!==ticket)return;
c.width=im.width;c.height=im.height;ctx.drawImage(mask,0,0);let indices=ctx.getImageData(0,0,c.width,c.height).data;ctx.drawImage(im,0,0);let img=ctx.getImageData(0,0,c.width,c.height),a=el('alpha').value/100;
for(let i=0;i<indices.length;i+=4){let col=palette[indices[i]];for(let j=0;j<3;j++)img.data[i+j]=a*col[j]+(1-a)*img.data[i+j]}ctx.putImageData(img,0,0)}
function show(){el('data').replaceChildren();for(let r of d.rows){if(+r.views!==+el('views').value||1000*r.distance!==+el('tol').value)continue;let row=el('data').insertRow();for(let v of [r.activity,Number(r.design_m2).toFixed(3),Number(r.visible_m2).toFixed(3),r.pct?Number(r.supported_m2).toFixed(3):'—',r.pct?Number(r.pct).toFixed(2)+'%':'—'])row.insertCell().textContent=v}}
el('views').onchange=el('tol').onchange=show;el('alpha').oninput=el('photo').onchange=draw;draw();show()
</script></html>"""
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("run", "images", "dest"):
        p.add_argument("--" + k, type=Path, required=True)
    report(**vars(p.parse_args()))
