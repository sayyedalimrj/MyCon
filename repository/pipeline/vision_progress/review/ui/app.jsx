import {Trial} from './Trial'
import React,{useEffect,useRef,useState,createContext,use,startTransition,ViewTransition} from 'react'
import {createRoot} from 'react-dom/client'
import d from './inputs.json'
const fa=(x,n=2)=>Number(x).toLocaleString('fa-IR',{maximumFractionDigits:n}),signed=v=>v>0?'+'+fa(v):fa(v),pct=x=>fa(x)+'٪'
const cats={later:'آخن',dev:'تنظیم آخن',uc1:'ماکت',uc2:'سازهٔ نمایشی',uc3:'سالن فولادی'}
const sections=['دید سه‌بعدی','سهم شواهد','مصالح','تغییر زمانی','بازبینی','آزمون هندسه','پیشینه','آمادگی دفاع']
const slides=[Room,Ledger,Labels,Pairs,Review,Trial,Research,Defense],Context=createContext(null)
const col=['#63dec3','#94adc4','#5c7695','#f6a868','#cc8ca1']
const parts=[['supported','شاهد هم‌خوان','با متره کنترل شود'],['blind','فاقد دید هندسی کافی','برداشت مجدد از زاویهٔ دیگر'],['unmapped','بدون نگاشت معنایی','تعریف رده یا سند اجرایی مستقل'],['disputed','تعارض بین نماها','کنترل انسداد، تصویر و وضعیت دوربین'],['inconclusive','دیده‌شده و بی‌نتیجه','نمونهٔ مرجع و کنترل جنس']]
const goals=[['سرعت بازسازی','آزمون دو روش روی ۹۶ تصویر و دو بخش بازسازی R8','مقایسهٔ دو ابرنقاط متراکم با مرجع برداشت مستقل'],['درک معنایی','۳۱ اجرای تشخیص مصالح با ۲۷ نمای آزمون','آزمون کور روی پروژهٔ جدید و تفکیک جنس از وضعیت نصب'],['انطباق و مغایرت','آزمون چرخش و تشخیص نشانه‌های قرمز در دو برداشت','ثبت بدون تنظیم دستی و کنترل هندسه با نقاط مستقل و انحراف معلوم'],['زمان‌بندی و داشبورد','۳۴ جزء، ۱۳ فعالیت و فایل XML بازبینی','مترهٔ مستقل، وزن مصوب و آزمون ورود در Microsoft Project']]
function Lead({title,children}){return <div className="lead"><h1>{title}</h1><p>{children}</p></div>}
function Note({children}){return <p className="note">{children}</p>}
function Choice({items,value,set}){return <div className="choices">{items.map(([v,x])=><button key={v} aria-pressed={v===value} onClick={()=>set(v)}>{x}</button>)}</div>}
function decode(s){return new Int16Array(Uint8Array.from(atob(s),x=>x.charCodeAt(0)).buffer)}
const cloud=decode(d.pts),surface=decode(d.surface)
function Scene({model,act}){
 const ref=useRef(),angles=useRef([-.55,.42,1])
 useEffect(()=>{
  let c=ref.current,ctx=c.getContext('2d'),drag,raf,a=angles.current,data=model?surface:cloud
  function redraw(){cancelAnimationFrame(raf);raf=requestAnimationFrame(draw)}
  function draw(){
   if(!data.length){c.width=c.clientWidth;c.height=c.clientHeight;ctx.fillStyle='#dee8f1';ctx.font='16px Vazir';ctx.textAlign='center';ctx.fillText('برای نمای سه‌بعدی، دادهٔ محلی را به ساخت گزارش اضافه کنید.',c.width/2,c.height/2,c.width-24);return}
   let W=c.clientWidth,H=c.clientHeight,k=Math.min(2,window.devicePixelRatio||1)
   if(c.width!==Math.round(W*k)||c.height!==Math.round(H*k)){c.width=W*k;c.height=H*k}
   ctx.setTransform(k,0,0,k,0,0);ctx.clearRect(0,0,W,H)
   let co=Math.cos(a[0]),si=Math.sin(a[0]),b=Math.cos(a[1]),s=Math.sin(a[1]),z=Math.min(W/5750,H/5400)*a[2]
   function pos(x,y,h){return [W/2+(x*co-y*si)*z,H/2-(h*b+(x*si+y*co)*s)*z]}
   ctx.strokeStyle='#31404b';ctx.lineWidth=.55
   for(let j=-3000;j<=3000;j+=500){for(let q=0;q<2;q++){ctx.beginPath();ctx.moveTo(...pos(q?j:-3000,q?-3000:j,-1610));ctx.lineTo(...pos(q?j:3000,q?3000:j,-1610));ctx.stroke()}}
   let colors=['#66809f88','#cc8ca1','#f6a868','#63dec3'],step=W>530?1.8:1.2
   for(let i=0;i<data.length;i+=4){
    let u=data[i],v=data[i+1],h=data[i+2],x=W/2+(u*co-v*si)*z,y=H/2-(h*b+(u*si+v*co)*s)*z,r=data[i+3]
    if(model){let f=act===0||Math.floor(r/10)===act;ctx.fillStyle=f?colors[r%10]:'#60839731';let l=f?step*1.6:step;ctx.fillRect(x,y,l,l)}
    else{ctx.fillStyle='rgba(190,219,235,'+Math.min(.94,.15+r/310)+')';ctx.fillRect(x,y,step,step)}
   }
  }
  c.onpointerdown=e=>{drag=[e.clientX,e.clientY];c.setPointerCapture(e.pointerId)}
  c.onpointermove=e=>{if(!drag)return;a[0]+=(e.clientX-drag[0])*.009;a[1]=Math.min(1.55,Math.max(-1.4,a[1]+(e.clientY-drag[1])*.009));drag=[e.clientX,e.clientY];redraw()}
  c.onpointerup=c.onpointercancel=()=>drag=null
  c.onkeydown=e=>{if(e.key.startsWith('Arrow')){e.preventDefault();e.stopPropagation();a[0]+=e.key==='ArrowRight'?.2:e.key==='ArrowLeft'?-.2:0;a[1]+=e.key==='ArrowUp'?.15:e.key==='ArrowDown'?-.15:0;redraw()}}
  c.zoom=n=>{if(!n){a[0]=-.55;a[1]=.42;a[2]=1}else a[2]=Math.max(.5,Math.min(3,a[2]+n));redraw()}
  let ob=new ResizeObserver(redraw);ob.observe(c);redraw();return()=>{ob.disconnect();cancelAnimationFrame(raf)}
 },[model,act])
 return <div className="scatter"><canvas ref={ref} aria-label="مدل اتاق، چرخش با کشیدن یا کلیدهای جهت" tabIndex="0"/><div className="tools"><button onClick={()=>ref.current.zoom(1/4)} aria-label="بزرگ‌نمایی">＋</button><button onClick={()=>ref.current.zoom(-1/4)} aria-label="کوچک‌نمایی">−</button><button onClick={()=>ref.current.zoom(0)}>بازنشانی</button></div><small>{model?'فیروزه‌ای، شاهد هم‌خوان  ·  نارنجی، تعارض  ·  صورتی، دید بدون نتیجه  ·  آبی، دید ناکافی':'۴۴٬۰۰۰ نقطه از دو بخش یک فیلم  ·  بکشید تا مدل بچرخد'}</small></div>
}
function Room(){
 const [model,set]=useState(false),[act,choose]=useState(7),r=d.ledger.activities[act-1],{go}=use(Context)
 return <div className="split"><div><Lead title="کدام بخش اتاق شاهد اجرا دارد؟">در برداشت اتاق ۱۳، برای هر سطح مدل بررسی کردیم چند نما جنس مورد انتظار را تأیید می‌کنند.</Lead>
 <label>فعالیت برنامه<select value={act} onChange={e=>{choose(+e.target.value);set(true)}}>{d.ledger.activities.map((a,i)=><option key={a.id} value={i+1}>{a.id} · {a.name}</option>)}</select></label>
 <div aria-live="polite"><div className="big">{r.evidence_pct===null?'نامعلوم':pct(r.evidence_pct)}</div><p>{r.evidence_pct===null?(r.unmapped?'ردهٔ معنایی این فعالیت در مدل تعریف نشده است.':'شاهد کافی وجود ندارد.'):fa(r.evidence_m2)+' از '+fa(r.area)+' مترمربع، شاهد تصویری هم‌خوان دارد.'}</p></div>
 <button className="cta" onClick={()=>go(1)}>بررسی سهم ۱۳ فعالیت</button></div>
 <div><Choice items={[[false,'ابرنقاط R8'],[true,'شواهد فعالیت']]} value={model} set={set}/><Scene model={model} act={act}/></div></div>
}
function Ledger(){let s=d.ledger.summary;return <><Lead title="۱۲٫۵۶٪ چه چیزی را نشان می‌دهد؟">سهم شواهد سازگار از ۱۰۰ واحد وزن سناریویی برنامه. وضعیت فیزیکی بقیهٔ کار از این فیلم معلوم نیست.</Lead>
 <div className="band">{parts.map(([k,x],i)=><span key={k} title={x+' '+pct(s[k])} style={{width:s[k]+'%',background:col[i]}}/>)}</div>
 <table><thead><tr><th>وضعیت شواهد</th><th>وزن</th><th>اقدام مناسب</th></tr></thead><tbody>{parts.map(([k,x,t],i)=><tr key={k}><td><i style={{background:col[i]}}/>{x}</td><td>{pct(s[k])}</td><td>{t}</td></tr>)}</tbody></table>
 <Note>برداشت بیشتر به‌تنهایی مشکل ۴۸ واحدِ بدون نگاشت را حل نمی‌کند. فایل بازبینی فقط در ستون Number3 برای شش فعالیت مقدار دارد. درصد فیزیکی برنامه دست‌نخورده است.</Note></>}
function Labels(){return <><Lead title="تشخیص مصالح به چند تصویر مرجع نیاز دارد؟">۲۷ نمای آزمون ثابت ماندند. در هر آزمایش، تصاویر نزدیک‌تر یا مساوی ۹۰ فریم به نمای آزمون را از مراجع آموزشی حذف کردیم.</Lead>
 <div className="split"><div>{d.learning.map(r=><div className="bar" key={r.count}><span>{fa(r.count)} مرجع</span><div><b style={{width:r.mean+'%'}}/></div><em>{pct(r.mean)}</em></div>)}<p className="dim">میانگین اشتراک بر اجتماع شش رده در نواحی برچسب‌دار</p></div><div className="panel"><h2>اثر انتخاب نمونه</h2><p>با ۴ مرجع، امتیاز در ده انتخاب از ۳۵٫۱۶٪ تا ۶۱٫۲۰٪ تغییر کرد. امتیاز ۱۸ مرجع حاصل یک اجرای کامل است.</p><p>در ترکیب کامل، امتیاز تیر فولادی فقط ۳۱٫۱۸٪ بود. میانگین کل این ضعف را پنهان می‌کند.</p></div></div><Note>این آزمون از همان فیلم اتاق انجام شد. کیفیت تشخیصِ یک کارگاه جدید همچنان باید جدا سنجیده شود.</Note></>}
function Pairs(){
 const [id,choose]=useState(13),[g,set]=useState('primary')
 const ar=d.pairs.filter(a=>a.grid===g&&a.kind==='stage'),r=ar[id],stats=d.summary.find(a=>a.kind==='stage'&&a.grid===g&&a.method==='paired')
 let scale=Math.max(...[r.ind_lo,r.ind_hi,r.reference,r.fixed].map(Math.abs),1),x=t=>50+45*t/scale
 return <><Lead title="آیا جهت تغییر قابل گزارش است؟">در هر دو مرحله برای هر جزء یک شعاع یکسان در نظر می‌گیریم. اگر دامنهٔ تغییر به صفر برسد، نتیجه برای بازبینی می‌ماند.</Lead>
 <div className="fields"><label>جفت صحنه<select value={id} onChange={e=>choose(+e.target.value)}>{ar.map((a,i)=><option value={i} key={i}>{cats[a.split]} · {fa(a.start)} تا {fa(a.end)}</option>)}</select></label>
 <label>شعاع‌های آزمون بر حسب میلی‌متر<select value={g} onChange={e=>set(e.target.value)}><option value="primary">۵۰، ۷۵ و ۱۰۰</option><option value="wide">۴۰، ۵۰، ۷۵ و ۱۰۰</option><option value="full">هفت شعاع از ۱۰ تا ۱۰۰</option></select></label></div>
 <div className="split"><div className="range" dir="ltr"><div className="axis"/><strong style={{left:x(r.fixed)+'%'}}>●</strong><b style={{left:x(r.reference)+'%'}}>◆</b><div style={{left:x(r.paired_lo)+'%',width:Math.max(.5,x(r.paired_hi)-x(r.paired_lo))+'%'}} className="line"></div><div className="leg" dir="rtl"><span>● ثابت <bdi>{signed(r.fixed)}</bdi></span><span>◆ مرجع <bdi>{signed(r.reference)}</bdi></span></div></div>
 <div className="panel" aria-live="polite"><h2>{!r.paired?'نیازمند بازبینی':r.paired>0?'افزایش پایدار':'کاهش پایدار'}</h2><p>دامنهٔ تغییر در تعداد اجزای تأییدشده از <bdi>{signed(r.paired_lo)}</bdi> تا <bdi>{signed(r.paired_hi)}</bdi> است. مخرج این جفت {fa(r.n)} جزء است.</p><p>با این شبکه، از ۱۴ جفت، {fa(stats.calls)} جفت جهت پایدار داشتند.</p></div></div>
 <Note>هر ۱۴ مرجع افزایشی بود. آزمون شامل شش جفت ماکت است. این دامنه فقط حساسیت به شعاع را می‌سنجد و فاصلهٔ اطمینان آماری نیست.</Note></>}
function Review(){
 const [n,set]=useState(20),[g,change]=useState('uc3')
 let rows=d.review.filter(a=>a.split===g&&a.percent===n),r=rows[0]
 return <><Lead title="بازبین اول کدام اجزا را ببیند؟">از میان اجزایی که روش ثابت تأیید کرد، چهار روش اولویت‌بندی را با تعداد بازبینی برابر مقایسه کردیم.</Lead>
 <div className="fields"><label>گروه<select value={g} onChange={e=>change(e.target.value)}>{['uc3','later','uc2','uc1'].map(s=><option key={s} value={s}>{cats[s]}</option>)}</select></label><label>ظرفیت بازبینی از مثبت‌های هر صحنه<select value={n} onChange={e=>set(+e.target.value)}>{[5,10,20,30,50].map(x=><option key={x} value={x}>{pct(x)}</option>)}</select></label></div>
 <div className="split"><div>{rows.map((v,i)=><div className="bar" key={i}><span>{['نزدیکی به آستانه','کوچکی قطعه','حساسیت شعاع','تصادفی، امید ریاضی'][i]}</span><div><b style={{width:100*v.flagged_fp/Math.max(1,r.review_count)+'%',background:i===2?col[0]:col[1]}}/></div><em>{fa(v.flagged_fp,1)}</em></div>)}<small>تعداد مثبت‌های کاذب موجود در فهرست بازبینی</small></div>
 <div className="panel" aria-live="polite"><h2>{fa(r.review_count)} مورد قابل بررسی</h2><p>در این گروه از {fa(r.positives)} تأیید اولیه، {fa(r.false_positives)} مورد با مرجع سازگار نبود. با اولویت حساسیت، {fa(rows[2].remaining_fp)} خطا بیرون صف می‌ماند.</p><p>بازبینی شبیه‌سازی شده است. زمان و دقت بازبین انسانی اندازه‌گیری نشد.</p></div></div>
 <Note>در سالن فولادی با ظرفیت ۲۰٪، روش پیشنهادی فقط یک خطای بیشتر از روش سادهٔ اندازه پیدا کرد. هنوز برتری عمومی ثابت نشده است.</Note></>}
function Research(){return <><Lead title="سهم علمی پیشنهادی در برابر پیشینه">اتصال تصویر به BIM و برنامه پیشینه دارد. سؤال ما این است که کِی شواهد برای اعلام تغییر کافی نیست و کجا باید دوباره برداشت کنیم.</Lead><div className="refs">{d.sources.map(([a,y,t,doi,s])=><div key={doi}><a lang="en" dir="ltr" href={'https://doi.org/'+doi} target="_blank" rel="noopener noreferrer" title={t}>{a} · {y} ↗</a><p>{s}</p></div>)}</div><Note>تا ۳۰ دسامبر ۲۰۲۶، دو مقالهٔ آخر برای شمارهٔ ژانویهٔ ۲۰۲۷ فهرست شده‌اند. پیوند هر سطر به مقاله باز می‌شود.</Note></>}
function Defense(){return <><Lead title="چه چیزی برای دفاع باقی مانده؟">هر چهار هدف در نمونهٔ پژوهشی دنبال شده‌اند. شواهد فعلی برای ادعای دقت خودکار از فیلم خام تا پیشرفت قراردادی کافی نیست.</Lead><table><thead><tr><th>هدف پروپوزال</th><th>شاهد حاضر</th><th>آزمون باز</th></tr></thead><tbody>{goals.map(([a,b,c])=><tr key={a}><td>{a}</td><td>{b}</td><td>{c}</td></tr>)}</tbody></table>
 <Note>اولویت کارگاه، دو برداشت تاریخ‌دار با تغییر قابل متره و یک محدودهٔ بدون تغییر است. برای نوبت دوم، وزن، وضعیت و قواعد پذیرش را قبل از دیدن خروجی ثبت کنید.</Note><small>داده‌های پردازش‌شده از <a href="https://doi.org/10.5281/zenodo.20285732">RefSite3D</a> و <a href="https://doi.org/10.5281/zenodo.20386114">IoC3D</a>، اثر Fahrendholz-Heiermann و همکاران، دانشگاه آخن، مجوز <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a></small></>}
function Shell(){
 const [i,set]=useState(0),Panel=slides[i]
 const go=v=>{if(v<0||v>=sections.length)return;startTransition(()=>set(v));window.scrollTo(0,0)}
 useEffect(()=>{const move=e=>{if(['SELECT','CANVAS','INPUT'].includes(e.target.tagName)||e.altKey||e.ctrlKey)return;if(e.key==='ArrowLeft')go(i+1);if(e.key==='ArrowRight')go(i-1)};window.addEventListener('keydown',move);return()=>window.removeEventListener('keydown',move)},[i])
 return <Context value={{go}}><a href="#main" className="skip">رفتن به محتوا</a><header><b dir="ltr">MyCON <small>R5</small></b><span>پایش پیشرفت ساخت</span><button className="fs" onClick={()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen?.().catch(()=>{})}>تمام‌صفحه</button></header>
 <nav aria-label="بخش‌ها">{sections.map((s,k)=><button key={s} onClick={()=>go(k)} aria-current={k===i?'page':undefined}>{s}</button>)}</nav>
 <main id="main"><ViewTransition><section key={i}><Panel/></section></ViewTransition></main>
 <footer><button disabled={i===0} onClick={()=>go(i-1)}>قبلی</button><span>{fa(i+1)} از {fa(sections.length)}　 ·　 سید علی میرجعفری</span><button disabled={i===sections.length-1} onClick={()=>go(i+1)}>بعدی</button></footer></Context>
}
createRoot(document.getElementById('root')).render(<Shell/>)
