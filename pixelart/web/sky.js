// Pixel lettering and dusk landscape. No remote fonts or images.
{
 const title=document.getElementById('title')
 const letters={
 T:[31,31,4,4,4,4,4], e:[0,0,14,17,31,16,15], x:[0,0,17,10,4,10,17],
 t:[0,8,30,8,8,9,6], o:[0,0,14,17,17,17,14], P:[30,17,17,30,16,16,16],
 i:[2,0,6,2,2,2,7],l:[6,2,2,2,2,2,7], A:[14,17,17,31,17,17,17],r:[0,0,22,25,16,16,16]
 }
 const ctx=title.getContext('2d')
 ctx.fillStyle='#faf7ff'
 let pos=0
 for (const letter of 'Text to Pixel Art'){
   if(letter===' '){pos+=3;continue}
   const width='il'.includes(letter)?3:5
   letters[letter].forEach((bits,y)=>{
     for(let x=0;x<width;x++)if(bits&(1<<(width-1-x)))ctx.fillRect(pos+x,y+1,1,1)
   })
   pos+=width+1
 }
 const c=document.getElementById('sky').getContext('2d')
 let seed=42
 function rand(){seed=(seed*16807)%2147483647; return seed/2147483647}
 function rect(x,y,w,h,color){c.fillStyle=color;c.fillRect(Math.round(x),Math.round(y),w,h)}
 const g=c.createRadialGradient(443,48,4,443,48,222)
 ;['#ffa378','#c163af','#7048b9','#46358a','#2b2356'].forEach((v,i)=>g.addColorStop(i/4,v))
 rect(0,0,600,72,g)
 for(let i=0;i<135;i++){
  const x=rand()*600,y=rand()*44
  rect(x,y,1,1,'#ffeadcbc')
  if(i%19===0){rect(x-2,y,5,1,'#fff3e7');rect(x,y-2,1,5,'#fff3e7')}
 }
 for(let i=0;i<28;i++){
   const x=245+rand()*355,y=14+rand()*27
   for(let k=0;k<6;k++) rect(x+rand()*25,y+rand()*3,Math.floor(rand()*30),1,'#ffacc740')
 }
 for(let y=-17;y<=17;y++){
   const radius=Math.round(Math.sqrt(17.4**2-y*y))
   if(y<=4||y%4!==0)rect(443-radius,31+y,2*radius+1,1,y<0?'#fff3bb':'#ffd69d')
 }
 function ridge(points,color,shade){
   for(let i=1;i<points.length;i++){
    const [a,b]=points[i-1], [u,v]=points[i]
    for(let x=a;x<u;x++){
     const y=Math.floor(b+(v-b)*(x-a)/(u-a)+rand()*2)
     rect(x,y,1,72-y,color)
     if((v<b)===(x<443))rect(x,y,1,Math.floor(1+rand()*3+(u-x)*0.19),shade)
    }
   }
 }
 ridge([[0,45],[258,35],[310,50],[356,22],[368,29],[382,19],[411,40],[425,35],[451,49],[491,23],[505,33],[539,15],[600,48]],'#7652ac','#af68bf')
 ridge([[0,67],[242,32],[282,50],[322,28],[350,42],[373,35],[411,52],[443,60],[487,38],[502,44],[535,24],[565,44],[600,21]],'#483885','#604598')
 for(let y=52;y<72;y++) {
   rect(376,y,140,1,'#aa69af')
   for(let i=0;i<14;i++)rect(378+rand()*137,y,Math.ceil(rand()*15),1,'#70469d')
   rect(430+rand()*17,y,Math.ceil(rand()*14),1,'#ffbc91')
 }
 for(let x=0;x<600;x+=2){
   const y=Math.round(73-Math.abs(x-442)*0.17+3*Math.sin(x/18))
   rect(x,y,2,80,'#302964')
   if(rand()<.49&&Math.abs(x-442)>55)pine(x,y,Math.floor(4+rand()*12),'#302964')
 }
 function pine(x,y,h,color){
   rect(x,y-h,1,h,color)
   for(let j=2;j<h*.9;j++){
     const w=Math.floor((j*.2+1)*(.55+(j%5)*.12))
     rect(x-w,y-h+j,w*2+1,1,color)
   }
 }
 for(let x=0;x<600;x+=2){
   const y=Math.round(83-Math.abs(x-422)*.19+3*Math.sin(x/13))
   rect(x,y,2,60,'#1d1c44')
   if(rand()<.27&&y<72)pine(x,y,Math.floor(rand()*29+5),'#1d1c44')
 }
 pine(563,62,53,'#181935');pine(586,61,42,'#181935');pine(288,69,40,'#181935')
}
