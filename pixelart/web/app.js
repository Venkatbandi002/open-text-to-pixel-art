const $=id=>document.getElementById(id)
const paths={
 help:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M9 9a3 3 0 1 1 4 3l-1 1v1m0 3h.01',
 sliders:'M3 6h4m4 0h10M3 12h10m4 0h4M3 18h4m4 0h10M7 4h4v4H7zM13 10h4v4h-4zM7 16h4v4H7z',
 down:'m6 9 6 6 6-6', shuffle:'M3 5h3c5 0 7 14 12 14h3m-3-3 3 3-3 3M3 19h3q2 0 4-4m4-6q2-4 4-4h3m-3-3 3 3-3 3',
 dice:'M5 3h14q2 0 2 2v14q0 2-2 2H5q-2 0-2-2V5q0-2 2-2 M8 8h.1m8 0h.1M12 12h.1M8 16h.1m8 0h.1',
 spark:'M10 3l2.4 7L19 12l-6.6 2L10 21l-2-7-6-2 6-2zM19 2v5m-2.5-2.5h5M20 17v4m-2-2h4',
 image:'M3 4h18v16H3zM3 17l6-6 4 4 3-3 5 5M16 8h.1',expand:'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',
 history:'M3 4v6h6M3 10a9 9 0 1 1 1 7M12 7v6l3 2',download:'M12 3v12m-5-5 5 5 5-5M4 15v6h16v-6'
}
document.querySelectorAll('[data-icon]').forEach(i=>{
 i.innerHTML='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+paths[i.dataset.icon]+'"/></svg>'
})
const prompts={
 inventory:['a blue sword','a red mushroom','a green potion','a purple crystal','a blue book','a green shield','a purple ring','a red treasure chest'],
 solid:['a yellow star','an orange crown','a blue moon','a purple robot','a green camera','a red heart','a yellow bell','a blue fire']
}
let records=[], current, count=1, zoom=4, examples=true, limit=16, busy=false
function pressed(element,value){element.setAttribute('aria-pressed',String(value))}
function setCount(n){
 count=n
 for(const b of $('counts').children)pressed(b,Number(b.textContent)===n)
}
for(const n of [1,4,9,16]){
 const btn=document.createElement('button')
 btn.textContent=n;btn.type='button';btn.onclick=()=>setCount(n)
 $('counts').append(btn)
}
setCount(1)
function randomize(){
 const choices=prompts[$('model').value==='inventory'?'inventory':'solid'].filter(p=>p!==$('prompt').value)
 $('prompt').value=choices[Math.floor(Math.random()*choices.length)]
}
$('shuffle').onclick=randomize
$('dice').onclick=()=>{$('seed').value=crypto.getRandomValues(new Uint32Array(1))[0]}
$('model').onchange=()=>{
 const solid=$('model').value!=='inventory'
 $('cleanRow').hidden=!solid
 if(!current||$('prompt').value===current.prompt||Object.values(prompts).flat().includes($('prompt').value))
   $('prompt').value=solid?'a yellow star':'a purple potion'
}
$('guidance').oninput=()=>{$('scale').value=Number($('guidance').value).toFixed(1)}
$('help').onclick=()=>$('guide').showModal()
$('close').onclick=()=>$('guide').close()
function changeZoom(n){
 const size=current?.size||64
 zoom=Math.min(12,Math.max(1,n))
 $('zoom').value=zoom+'×';$('sprite').width=size*zoom;$('sprite').height=size*zoom
 $('minus').disabled=zoom===1;$('plus').disabled=zoom===12
 const v=$('viewport')
 v.scrollLeft=(v.scrollWidth-v.clientWidth)/2;v.scrollTop=(v.scrollHeight-v.clientHeight)/2
}
$('minus').onclick=()=>changeZoom(zoom-1)
$('plus').onclick=()=>changeZoom(zoom+1)
function expand(){
 const large=$('preview').classList.toggle('large')
 $('expand').title=large?'Exit expanded view':'Expand preview'
 $('expand').setAttribute('aria-label',$('expand').title)
 const size=current?.size||64
 changeZoom(large?Math.floor(Math.min($('viewport').clientHeight,$('viewport').clientWidth)/size):256/size)
}
$('expand').onclick=expand
document.addEventListener('keydown',e=>{
 if(e.key==='Escape'&&$('preview').classList.contains('large'))expand()
})
function url(r,i){return '/images/'+r.id+'/'+i+'.png'}
function choose(i){
 const r=current
 $('double').hidden=(r.size||64)!==64
 $('sprite').src=url(r,i);$('sprite').hidden=false;$('empty').hidden=true
 $('sprite').alt=r.prompt;$('download').hidden=false;$('download').href=url(r,i)
 $('download').download=(r.prompt.toLowerCase().replace(/[^a-z0-9]+/g,'-').slice(0,50)||'sprite')+'-'+r.seed+'-'+(i+1)+'.png'
 $('double').href=url(r,i).replace('/images/','/double/')
 $('double').download=$('download').download.replace('.png','-2x.png')
 $('name').textContent=r.prompt+(r.count>1?' · '+(i+1)+'/'+r.count:'')
 $('stats').textContent=(r.size||64)+' × '+(r.size||64)+'  ·  '+r.seconds.toFixed(2)+' s  ·  '+(r.memory?r.memory+' MiB':'CPU')
 Array.from($('variants').children).forEach((b,n)=>pressed(b,i===n))
 changeZoom(zoom)
}
function thumbnail(r,i,fn,label){
 const btn=document.createElement('button'),img=new Image()
 btn.title=label;btn.setAttribute('aria-label',label);img.src=url(r,i);img.alt='';btn.append(img)
 btn.onclick=fn;return btn
}
function openRecord(r){
 if((current?.size||64)!==(r.size||64))zoom=256/(r.size||64)
 current=r
 $('model').value=r.model;$('prompt').value=r.prompt;$('seed').value=r.seed
 $('cleanRow').hidden=r.model==='inventory'
 $('clean').checked=r.model==='inventory'||r.clean
 $('guidance').value=r.guidance;$('guidance').oninput();setCount(r.count)
 $('variants').replaceChildren();$('variants').hidden=r.count===1
 if(r.count>1)for(let i=0;i<r.count;i++)
   $('variants').append(thumbnail(r,i,()=>choose(i),'Variation '+(i+1)))
 choose(0);gallery()
}
function gallery(){
 pressed($('examples'),examples);pressed($('recent'),!examples)
 const list=records.filter(r=>r.example===examples)
 $('gallery').replaceChildren()
 for(const r of list.slice(0,limit)){
   const b=thumbnail(r,0,()=>{
     openRecord(r);$('preview').scrollIntoView({block:'nearest',behavior:'smooth'})
   },r.prompt+' · Seed '+r.seed)
   b.className='thumb';pressed(b,r.id===current?.id);b.disabled=busy;$('gallery').append(b)
 }
 if(!list.length){
   const p=document.createElement('p')
   p.textContent=examples?'Generate a sprite to get started.':'Your generated sprites will appear here.'
   $('gallery').append(p)
 }
 $('more').hidden=list.length<=limit
}
$('examples').onclick=()=>{examples=true;limit=16;gallery()}
$('recent').onclick=()=>{examples=false;limit=16;gallery()}
$('more').onclick=()=>{limit+=16;gallery()}
function loading(step){
 busy=step!=null;$('fields').disabled=busy
 const b=$('generate')
 b.lastElementChild.textContent=busy?(step?'Sampling '+step+' / 50':'Loading model…'):'Generate'
 b.style.background=busy?'linear-gradient(90deg,#82efce '+step*2+'%,#a4b3c9 '+step*2+'%)':''
 document.querySelectorAll('.thumb').forEach(t=>t.disabled=busy)
}
function fail(e){loading(null);$('notice').hidden=false;$('notice').textContent=e.message}
async function poll(){
 try{
  const status=await (await fetch('/api/status')).json()
  if(status.busy){loading(status.step);setTimeout(poll,130);return}
  loading(null)
  if(status.error)throw Error(status.error)
  const r=status.result
  records=[r,...records.filter(item=>item.id!==r.id)]
  examples=false;limit=16;openRecord(r)
  $('preview').scrollIntoView({block:'nearest',behavior:'smooth'})
 }catch(e){fail(e)}
}
$('settings').onsubmit=async e=>{
 e.preventDefault()
 if(busy)return
 const model=$('model').value
 const body={model,prompt:$('prompt').value.trim(),count,seed:Number($('seed').value),
 guidance:Number($('guidance').value),clean:model!=='inventory'&&$('clean').checked}
 $('notice').hidden=true;loading(0)
 try{
  const res=await fetch('/api/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})
  if(!res.ok)throw Error((await res.json()).error)
  poll()
 }catch(e){fail(e)}
}
async function init(){
 const state=await (await fetch('/api/state')).json()
 $('device').textContent=state.device==='CPU'?'Local CPU':'Local GPU · '+(state.device.match(/RTX \d+\w*/)?.[0]||'CUDA')
 $('device').title=state.device
 records=state.history
 if(records.length){examples=records[0].example;openRecord(records[0])}else gallery()
 if(state.status.busy){loading(0);poll()}
}
init().catch(fail)
