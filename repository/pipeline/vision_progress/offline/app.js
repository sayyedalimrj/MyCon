const $=id=>document.getElementById(id), v=$('v'), map=$('map'), names=['عرشهٔ سقف','دیوار بنایی','بازشو','کف خام','تیر فولادی','قاب فولادی','نامشخص'], colors=['#bb88fa','#e7894a','#48abe2','#d9af30','#18b893','#e7507e','#85979f'];
const fmt=(x,n=1)=>x.toLocaleString('fa-IR',{maximumFractionDigits:n});
const canvas=(w,h)=>Object.assign(document.createElement('canvas'),{width:w,height:h});
let session, frames=[], idx=0, stop=false, source, url, corners=[], phase='empty';
names.slice(0,6).forEach((n,j)=>$('which').add(new Option(n,j)));
function bytes(id){
 let s=$(id).textContent.trim(), a=new Uint8Array(s.length*3/4), off=0;
 for(let i=0;i<s.length;i+=65536){let b=atob(s.slice(i,i+65536));for(let j=0;j<b.length;j++)a[off++]=b.charCodeAt(j)}
 return a.subarray(0,off)
}
async function init(){
 if(session)return;
 ort.env.wasm.numThreads=1;ort.env.wasm.proxy=false;
 ort.env.wasm.wasmPaths={mjs:URL.createObjectURL(new Blob([bytes('mod')],{type:'text/javascript'})),wasm:URL.createObjectURL(new Blob([bytes('wasm')],{type:'application/wasm'}))};
 session=await ort.InferenceSession.create(bytes('weights'),{executionProviders:['wasm']})
}
function unit(a){let d=0;for(let x of a)d+=x*x; d=Math.sqrt(d)||1;for(let j=0;j<a.length;j++)a[j]/=d;return a}
function dot(a,b){let y=0;for(let i=0;i<384;i++)y+=a[i]*b[i];return y}
function classify(z){
 const s=head.w.map((w,j)=>dot(z,w)+head.b[j]), m=Math.max(...s), k=s.indexOf(m);
 if(s.reduce((a,x)=>a+Math.exp(x-m),0)>1/.75)return 6;
 return head.proto[k].some(p=>dot(p,z)>=.65)?k:6
}
const offsets=n=>{let count=Math.ceil(n/24);return [...new Set(Array.from({length:count},(_,i)=>Math.floor(i*(n-32)/(count-1))))]};
async function analyze(t){
 const W=v.videoWidth,H=v.videoHeight,r=32/Math.min(W,H),w=Math.round(W*r),h=Math.round(H*r);
 if(Math.max(w,h)>128)throw Error('برای تصویر بسیار کشیده، یک برش معمولی تهیه کنید.');
 let scale=Math.min(1,1100/Math.max(W,H)),pic=canvas(Math.round(W*scale),Math.round(H*scale));
 pic.getContext('2d').drawImage(v,0,0,pic.width,pic.height);
 const ctx=canvas(7*w,7*h).getContext('2d',{willReadFrequently:true}); ctx.imageSmoothingQuality='high';ctx.drawImage(v,0,0,w*7,h*7);
 const a=ctx.getImageData(0,0,w*7,h*7).data,gray=new Uint8Array(a.length/4);
 let l=0,q=0,d=0, prev=frames.at(-1)?.gray;
 for(let i=0;i<gray.length;i++){
  const g=gray[i]=Math.round(.299*a[4*i]+.587*a[4*i+1]+.114*a[4*i+2]);l+=g;
  if(i>=7*w&&i%(7*w))q+=Math.abs(2*g-gray[i-1]-gray[i-7*w]);
  if(prev)d+=Math.abs(g-prev[i])
 }
 l/=gray.length;q/=gray.length; d=prev?d/gray.length:null;
 const flags=[];if(l<14||l>243)flags.push('نور نامناسب');if(q<1.6)flags.push('بافت ناکافی');
 const valid=!flags.length;if(prev&&d<1.5)flags.push('احتمال تکرار');
 let z=new Float32Array(w*h*384);
 if(valid)for(let y of offsets(h))for(let x of offsets(w)){
  if(stop)return;
  const rgba=ctx.getImageData(7*x,7*y,224,224).data, N=224*224, a=new Float32Array(3*N);
  for(let k=0;k<3;k++)for(let i=0;i<N;i++)a[k*N+i]=(rgba[4*i+k]/255-[.485,.456,.406][k])/[.229,.224,.225][k];
  const out=await session.run({pixel_values:new ort.Tensor('float32',a,[1,3,224,224])}),raw=out.last_hidden_state||Object.values(out)[0];
  if(raw.data.length!==257*384)throw Error('ابعاد مدل ناسازگار است.');
  const patches=Array.from({length:256},(_,i)=>unit(raw.data.subarray(384*(i+1),384*(i+2))));
  for(let j=0;j<32;j++)for(let i=0;i<32;i++){
   let u=Math.max(0,Math.min(15,i*.5-.25)),v0=Math.max(0,Math.min(15,j*.5-.25)),x0=Math.floor(u),y0=Math.floor(v0),off=((y+j)*w+x+i)*384;
   for(let b=0;b<=1;b++)for(let c=0;c<=1;c++){
    const p=patches[16*Math.min(15,y0+b)+Math.min(15,x0+c)], f=(1-Math.abs(x0+c-u))*(1-Math.abs(y0+b-v0));
    for(let k=0;k<384;k++)z[off+k]+=f*p[k]
   }
  }
  await new Promise(resolve=>setTimeout(resolve,1))
 }
 const labels=new Uint8Array(w*h), overlay=canvas(w,h),g=overlay.getContext('2d'),counts=Array(7).fill(0);
 for(let i=0;i<w*h;i++){
  let k=labels[i]=valid?classify(unit(z.subarray(i*384,(i+1)*384))):6;counts[k]++;
  if(k!==6){g.fillStyle=colors[k];g.fillRect(i%w,Math.floor(i/w),1,1)}
 }
 return {t,pic,gray,overlay,w,h,labels,z,valid,flags,counts,brightness:l,detail:q,diff:d}
}
function waitVideo(event,fn){
 return new Promise((resolve,reject)=>{
  const finish=err=>{clearTimeout(timer);v.removeEventListener(event,ok);v.removeEventListener('error',bad);if(err)reject(err);else resolve()};
  const ok=()=>finish(), bad=()=>finish(Error('خواندن فیلم ناموفق بود. کدک و سلامت فایل را بررسی کنید.'));
  let timer=setTimeout(bad,30000);v.addEventListener(event,ok);v.addEventListener('error',bad);fn()
 })
}
function clear(){
 frames=[];idx=0;corners=[];resetSearch();$('result').textContent=$('quality').textContent=$('classes').textContent=$('strip').textContent=$('error').textContent='';
 $('stamp').textContent='در انتظار تصویر';$('bar').value=0;map.hidden=true;$('placeholder').hidden=false;
 for(let id of ['save','prev','next'])$(id).disabled=true;
 $('w').value=$('h').value='';$('which').selectedIndex=0;
}
$('file').onchange=async()=>{
 clear();source=$('file').files[0];$('run').disabled=true;phase='empty';
 if(url)URL.revokeObjectURL(url);
 if(!source)return;
 $('file').disabled=true;$('status').textContent='در حال خواندن فایل…';
 try{
  url=URL.createObjectURL(source);await waitVideo('loadeddata',()=>{v.src=url;v.load()});
  if(!(v.videoWidth&&v.videoHeight&&isFinite(v.duration)&&v.duration>0))throw Error('زمان یا ابعاد نامعتبر است.');
  $('status').textContent=source.name+'  •  '+v.videoWidth+' × '+v.videoHeight+'  •  '+fmt(v.duration)+' ثانیه';$('run').disabled=false;phase='ready'
 }catch(e){$('error').textContent=e.message;$('status').textContent='فایل قابل تحلیل نیست.'}finally{$('file').disabled=false}
};
$('stop').onclick=()=>{stop=true;$('status').textContent='توقف پس از پایان محاسبهٔ جاری…'};
$('run').onclick=async()=>{
 clear();stop=false;phase='running';$('file').disabled=$('run').disabled=$('count').disabled=true;$('stop').disabled=false;
 const n=+$('count').value;
 try{
  $('status').textContent='بارگذاری مدل محلی…';await init();
  for(let i=0;i<n&&!stop;i++){
   $('status').textContent=source.name+'  •  نمای '+fmt(i+1)+' از '+fmt(n);
   let t=v.duration*(i+.5)/n;await waitVideo('seeked',()=>v.currentTime=t);
   const f=await analyze(t);if(stop)break;
   frames.push(f);const b=document.createElement('button'),th=canvas(130,Math.round(130*f.pic.height/f.pic.width));
   th.getContext('2d').drawImage(f.pic,0,0,th.width,th.height);
   const img=new Image();img.src=th.toDataURL('image/jpeg');b.append(img,fmt(t)+' ث');b.onclick=()=>show(i);$('strip').append(b);
   $('bar').value=(i+1)/n;if(!i)show(0);$('next').disabled=idx>=frames.length-1
  }
  phase=stop?'partial':'complete';$('status').textContent=source.name+'  •  '+(stop?'توقف دستی، نتایج ناقص':'تحلیل تمام شد')+'  •  '+fmt(frames.length)+' نما  •  فقط برای بازبینی بصری'
 }catch(e){console.error(e);phase='failed';$('error').textContent=e.message;$('status').textContent='تحلیل ناقص'}
 finally{$('file').disabled=$('run').disabled=$('count').disabled=false;$('stop').disabled=true;$('save').disabled=!frames.length}
};
function show(i){
 idx=i;corners=[];const f=frames[i];$('prev').disabled=!i;$('next').disabled=i===frames.length-1;
 $('stamp').textContent='نمای '+fmt(i+1)+' • '+fmt(f.t,2)+' ثانیه';
 $('quality').textContent='وضوح '+fmt(f.detail)+(f.diff===null?'':' • تغییر '+fmt(f.diff))+'  '+f.flags.join(' • ');
 $('placeholder').hidden=true;map.hidden=false;map.width=f.pic.width;map.height=f.pic.height;
 $('classes').innerHTML='';
 if(custom){
  let pct=f.hits*100/f.labels.length;
  $('classes').textContent=custom+' • مشابه '+fmt(pct)+'٪ • سایر و نامشخص '+fmt(100-pct)+'٪';
 }else $('classes').innerHTML=names.map((n,j)=>{let pct=f.counts[j]*100/f.labels.length;return '<div><span>'+n+'</span><i><em style="background:'+colors[j]+';width:'+pct+'%"></em></i><b>'+fmt(pct)+'٪</b></div>'}).join('');
 Array.from($('strip').children).forEach((b,j)=>b.classList.toggle('picked',i===j));draw()
}
function draw(){
 const f=frames[idx];if(!f)return;
 let g=map.getContext('2d');g.drawImage(f.pic,0,0);g.imageSmoothingEnabled=false;
 if($('mask').checked){g.globalAlpha=$('opacity').value/100;g.drawImage(custom?f.overlay2:f.overlay,0,0,map.width,map.height);g.globalAlpha=1}
 for(let ex of seeds.filter(ex=>ex.idx===idx)){
  g.fillStyle=ex.positive?'#29ffbb':'#ff5166';g.beginPath();g.arc(ex.x*map.width,ex.y*map.height,7,0,Math.PI*2);g.fill();g.strokeStyle='white';g.stroke()
 }
 g.lineWidth=3;g.strokeStyle='#ffec66';g.fillStyle='#ffec66';g.beginPath();
 for(let [x,y] of corners){g.lineTo(x*map.width,y*map.height);g.fillRect(x*map.width-4,y*map.height-4,8,8)}
 if(corners.length===4)g.closePath();g.stroke();measure()
}
function measure(){
 let f=frames[idx], out=$('result');out.textContent='';if(!f)return;
 if(corners.length!==4){out.textContent=fmt(corners.length)+' از ۴ گوشه';return}
 const W=+$('w').value,H=+$('h').value;
 if(!(W>0&&H>0&&Number.isFinite(W*H))){out.textContent='ابعاد مثبت واقعی را به متر وارد کنید.';return}
 for(let i=0;i<4;i++){let [a,b]=corners[i],[c,d]=corners[(i+1)%4],[e,g]=corners[(i+2)%4];
 if((c-a)*(g-d)-(d-b)*(e-c)<.001){out.textContent='گوشه‌ها را در جهت ساعت و با فاصلهٔ کافی انتخاب کنید.';return}}
 const [[x,y],[a,b],[c,d],[e,g]]=corners, u=a-c,r=e-c,j=x-a+c-e,k=b-d,s=g-d,l=y-b+d-g,den=u*s-r*k,G=(j*s-r*l)/den,J=(u*l-j*k)/den;
 let hits=0,unk=0,code=+$('which').value;
 for(let i=0;i<100;i++)for(let m=0;m<100;m++){
  let X=(i+.5)/100,Y=(m+.5)/100,L=1+G*X+J*Y,
  col=Math.floor(f.w*(x+(a-x+G*a)*X+(e-x+J*e)*Y)/L),row=Math.floor(f.h*(y+(b-y+G*b)*X+(g-y+J*g)*Y)/L);
  const pos=row*f.w+col,t=f.labels[pos];hits+=custom?f.match[pos]:t===code;unk+=custom?!f.match[pos]:t===6
 }
 if(unk===10000){out.textContent='شاهد کافی برای برآورد سطح وجود ندارد.';return}
 out.textContent=(custom||names[code])+'، '+fmt(hits*W*H/10000,2)+' از '+fmt(W*H,2)+' مترمربع • '+(custom?'سایر و نامشخص ':'نامشخص ' )+fmt(unk/100)+'٪';
 return {frame_time:f.t,unit:'m',width:W,height:H,corners,label:custom||head.classes[code],estimated_m2:hits*W*H/10000,unknown_m2:unk*W*H/10000}
}
map.onclick=e=>{
 let r=map.getBoundingClientRect(),x=(e.clientX-r.left)/r.width,y=(e.clientY-r.top)/r.height;
 if(pick){
  if(!frames[idx].valid){$('guide').textContent='کیفیت این نما کافی نیست.';return}
  if(seeds.length>=32){$('guide').textContent='حداکثر ۳۲ نمونه مجاز است.';pick=0;return}
  seeds.push({idx,x,y,positive:pick===1});pick=0;custom='';$('which').disabled=false;
  $('guide').textContent='هدف '+fmt(seeds.filter(a=>a.positive).length)+' • مخالف '+fmt(seeds.filter(a=>!a.positive).length)+' • برای اعمال، جست‌وجو را بزنید.';show(idx);return
 }
 if(corners.length>=4)return;corners.push([x,y]);draw()
};
$('reset').onclick=()=>{corners=[];draw()};$('prev').onclick=()=>show(idx-1);$('next').onclick=()=>show(idx+1);
for(let id of ['opacity','mask','which','w','h'])$(id).oninput=draw;
$('save').onclick=()=>{
 const data={file:source.name,size:source.size,dimensions:[v.videoWidth,v.videoHeight],duration:v.duration,state:phase,model:'DINOv2-small / R8 linear 6',project_progress:null,scope:'Single-view screening only. No BIM alignment. No validation on other sites.',classes:[...head.classes,'unknown'],search:custom?{name:custom,seeds,matched_cells:frames.map(f=>[...f.match])}:null,selected_surface:measure()||null,frames:frames.map(({t,w,h,labels,counts,flags,brightness,detail,diff})=>({t,w,h,labels:[...labels],counts,flags,brightness,detail,diff}))};
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:'application/json'}));a.download='MyCON_'+source.name+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000)
}

let pick=0,seeds=[],custom='';
function resetSearch(){
 seeds=[];custom='';pick=0;$('which').disabled=false;$('label').value='';$('guide').textContent='';
 if(frames.length)show(idx)
}
$('erase').onclick=resetSearch;
function choose(k){
 if(!frames.length||phase==='running'){$('guide').textContent='ابتدا تحلیل فیلم را تکمیل کنید.';return}
 pick=k;$('guide').textContent=k===1?'روی مصالح هدف کلیک کنید.':'روی یک سطح متفاوت کلیک کنید.'
}
$('positive').onclick=()=>choose(1);$('negative').onclick=()=>choose(-1);
$('match').onclick=()=>{
 if(!seeds.some(s=>s.positive)||!seeds.some(s=>!s.positive)||!$('label').value.trim()){$('guide').textContent='نام، نمونهٔ هدف و مخالف لازم است.';return}
 custom=$('label').value.trim();pick=0;$('which').disabled=true;
 let refs=seeds.map(s=>{
  let f=frames[s.idx],i=Math.floor(f.w*s.x)+Math.floor(f.h*s.y)*f.w;
  return {positive:s.positive,z:f.z.subarray(i*384,(i+1)*384)}
 });
 for(let f of frames){
  let g=canvas(f.w,f.h).getContext('2d');f.overlay2=g.canvas;g.fillStyle='#19f9cc';
  f.match=new Uint8Array(f.labels.length);f.hits=0;
  if(f.valid)for(let i=0;i<f.labels.length;i++){
   let z=f.z.subarray(i*384,(i+1)*384),pos=-1,neg=-1;
   for(let ex of refs){let sim=dot(z,ex.z);if(ex.positive)pos=Math.max(pos,sim);else neg=Math.max(neg,sim)}
   if(pos>=.70&&pos-neg>=.08){f.match[i]=1;f.hits++;g.fillRect(i%f.w,Math.floor(i/f.w),1,1)}
  }
 }
 $('guide').textContent='جست‌وجو اعمال شد. برای بازگشت به شش رده، حذف نمونه‌ها را بزنید.';show(idx)
}
