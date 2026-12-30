import React,{useState} from 'react'
import d from './trials.json'
const names={sfm:'COLMAP',da3:'DA3-Small'}
function f(n,digits=1){return Number(n).toLocaleString('fa-IR',{maximumFractionDigits:digits})}
function Comparison({source}){
 const rows=d[source].scores
 const counts=d[source].coverage
 const sum=(a,key)=>a.reduce((s,r)=>s+Number(r[key]),0)
 return <>
 <p>در هر پنجره، ۸ موقعیت مرجع اول برای ثبت و ۸ موقعیت بعدی برای آزمون کنار گذاشته شد. تصاویر هر ۱۶ فریم در اختیار هر دو مدل بود. برای خطای مکان فقط پنجره‌های کامل مشترک شمرده شده‌اند.</p>
 <div className="split"><div>{Object.keys(names).map(k=>{
  const a=rows.filter(v=>v.method===k), b=counts.filter(v=>v.method===k)
  const err=Math.sqrt(a.reduce((s,r)=>s+r.rmse_mm**2,0)/a.length)/10
  return <div key={k} className="stat"><strong dir="ltr">{names[k]}</strong>
  <div className="big">{f(err,2)} <small>سانتی‌متر</small></div>
  <div>ریشهٔ میانگین مربع خطای مکان در {f(a.length*8)} موقعیت آزمون</div>
  <div>خروجی برای {f(sum(b,'registered'))} از ۹۶ تصویر</div>
  {source==='matched'&&<div>۶ اجرا در {f(sum(b,'elapsed_s'))} ثانیه، اوج حافظهٔ فرایند {f(Math.max(...b.map(x=>+x.rss_mib)),0)} مگابایت دودویی</div>}</div>
 })}</div><div className="panel"><h2>خطای هر پنجره به سانتی‌متر</h2>
 {counts.filter(r=>r.method==='sfm').map(({scene,start,complete_pair})=><div key={scene+start} className="window"><b dir="ltr">{scene} · {start}</b>
 {complete_pair==='True'?rows.filter(r=>r.scene===scene&&r.start===start).map(r=><div key={r.method} className="bar"><span dir="ltr">{names[r.method]}</span><div><b style={{width:100*r.rmse_mm/Math.max(...rows.map(t=>t.rmse_mm))+'%',background:r.method==='sfm'?'#63dec3':'#f6a868'}}/></div><em>{f(r.rmse_mm/10)}</em></div>):<p>ثبت ناقص در COLMAP، خارج از برآورد خطای مشترک</p>}</div>)}</div></div>
 <p className="note">شاخص مربوط به مکان دوربین در دو توالی عمومی TUM است. در آزمون هم‌اندازه زمان بارگذاری وزن و آماده‌سازی تصویر حذف شد. COLMAP تا بازسازی تنک و DA3 تا خروجی عمق و موقعیت اجرا شد. زمان‌ها معادل تولید دو ابرنقاط متراکم نیستند.</p></>
}
function Landmarks(){
 const [bars,toggle]=useState(true)
 return <><div className="fields"><button onClick={()=>toggle(!bars)} aria-pressed={bars}>{bars?'نشانه‌های قرمز روشن':'فقط هندسه'}</button><span>برای مقایسه، حالت را عوض کنید.</span></div>
 <div className="checks">{d.perturb.filter(r=>r.red===bars).map(r=><div key={r.scan+r.rotation}><span>بخش {f(r.scan)} · چرخش {f(r.rotation)}°</span><strong>{f(r.angle_error)}° خطای جهت</strong><span>{f(r.rmse_m*100)} سانتی‌متر جابه‌جایی RMS</span><b>{r.status==='candidate'?'نامزد بازبینی':'توقف خودکار'}</b></div>)}</div>
 <p className="note">آزمون کنترل‌شده روی دو ابرنقاط اتاق با مقیاس معلوم انجام شد. چرخش، انتقال و مقیاس اعمال شدند. تنها نسبت مقیاس اعمال‌شده به الگوریتم داده شد. هیچ وال‌پستی در کارگاه مستقلاً متر نشده است. وضعیت نامزد به معنی تأیید برای پرداخت نیست.</p></>
}
export function Trial(){
 const [tab,set]=useState('matched')
 return <><div className="lead"><h1>آزمون هندسه و موقعیت دوربین</h1></div>
 <div className="fields"><label>آزمایش <select value={tab} onChange={e=>set(e.target.value)}><option value="matched">ورودی یکسان ۵۰۴ × ۳۷۸</option><option value="results">همهٔ پنجره‌ها با وضوح متفاوت</option><option value="posts">جهت‌یابی با وال‌پست</option></select></label></div>
 {tab==='posts'?<Landmarks/>:<Comparison source={tab}/>}</>
}
