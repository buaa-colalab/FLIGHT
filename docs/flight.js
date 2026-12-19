const $ = s => document.querySelector(s)
const canvas=$('canvas'), c=canvas.getContext('2d')
const city=document.createElement('canvas'), g=city.getContext('2d')
city.width=city.height=1440
g.scale(2,2)
let seed=29
function random(){seed=seed*16807%2147483647;return seed/2147483647}
function line(ctx,points,color,width=1,fill){
  ctx.beginPath()
  points.forEach(p=>ctx.lineTo(...p))
  if(fill){ctx.fillStyle=fill;ctx.fill()}
  ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke()
}
function ring(ctx,x,y,r,h,color,fill){
  ctx.beginPath();ctx.ellipse(x,y,r,h,0,0,Math.PI*2)
  if(fill){ctx.fillStyle=fill;ctx.fill()}
  ctx.strokeStyle=color;ctx.lineWidth=1.3;ctx.stroke()
}
const project=(x,y,z=0)=>[360+(x-y)*51,405+(x+y)*25-z]
for(let k=-13;k<=13;k+=.25){
  const ink=k%1?'#408fd21a':'#62c4ff45'
  line(g,[project(k,-15),project(k,15)],ink)
  line(g,[project(-15,k),project(15,k)],ink)
}
for(let row=-10;row<12;row++)for(let x=-9;x<=9;x++){
  const y=row-x,[a,b]=project(x,y)
  if(a<0||a>720||random()<.22)continue
  const w=13+random()*9,h=10+random()**3*(row<0?155:78)
  g.globalAlpha=Math.min(1,(row+11)/7)
  for(let side of [-1,1]){
    const d=side*w
    line(g,[[a,b],[a+d,b-w/2],[a+d,b-w/2-h],[a,b-h],[a,b]],'#4583ad',.6,side===1?'#0b2037':'#143854')
    for(let j=5;j<h-2;j+=6)for(let m=2;m<w-2;m+=5){
      line(g,[[a+m*side,b-j-m/2],[a+(m+3)*side,b-j-m/2-1.5]],random()<.07?'#8adeff':'#265073',1.6)
    }
  }
  line(g,[[a,b-h],[a+w,b-h-w/2],[a,b-h-w],[a-w,b-h-w/2],[a,b-h]],'#619ac8',.9,'#205074')
}
g.globalAlpha=1
const fade=g.createLinearGradient(0,0,0,720)
;[[0,0],[.23,.28],[.45,1],[.66,1],[.91,0],[1,0]].forEach(([t,a])=>fade.addColorStop(t,'rgba(0,0,0,'+a+')'))
g.globalCompositeOperation='destination-in';g.fillStyle=fade;g.fillRect(0,0,720,720)
const track=[[110,491],[191,363],[345,398],[481,308],[350,235],[536,151]]
function position(t){
  let k=Math.min(4,Math.floor(t)),u=t-k
  const [a,b,d,e]=[-1,0,1,2].map(i=>track[Math.max(0,Math.min(5,k+i))])
  return b.map((v,i)=>v+.5*u*((d[i]-a[i])+u*((2*a[i]-5*v+4*d[i]-e[i])+u*(3*v-a[i]-3*d[i]+e[i]))))
}
const route=Array.from({length:501},(_,i)=>position(i/100))
function draw(t){
  const size=Math.min(canvas.width,canvas.height)/720
  c.setTransform(1,0,0,1,0,0);c.clearRect(0,0,canvas.width,canvas.height)
  c.setTransform(size,0,0,size,(canvas.width-size*720)/2,(canvas.height-size*720)/2)
  c.drawImage(city,0,0,720,720)
  c.setLineDash([5,6]);line(c,route,'#b8fff5',2);c.setLineDash([])
  c.shadowColor='#26ffd8';c.shadowBlur=16
  line(c,route.slice(0,1+Math.floor(t*100)),'#57ffdf',4)
  track.forEach(([x,y],i)=>{
    ring(c,x,y,11,6,'#65fce2','#092840')
    ring(c,x,y,4,2,'#65fce2','#65fce2')
    c.fillStyle='#fff';c.font='bold 13px monospace';c.fillText('0'+(i+1),x-7,y+25)
  })
  const [x,y]=position(t)
  c.shadowBlur=0;c.save();c.translate(x,y)
  line(c,[[0,-5],[0,-54]],'#77ffe6',1)
  c.translate(0,-60);c.rotate(-.14)
  for(let i of [-1,1])for(let j of [-1,1]){
    const a=i*33,b=j*16
    line(c,[[0,0],[a,b]],'#06162a',9);line(c,[[0,-2],[a,b-2]],'#add3eb',5)
    ring(c,a,b-6,21,7,'#cdfaff','#a3eafd55')
    ring(c,a,b-6,4,3,'#fff','#fff')
  }
  ring(c,0,0,20,11,'#defaff','#f3fbff')
  ring(c,9,5,10,7,'#6392a7','#071e33')
  ring(c,12,5,3,3,'#64ffda','#64ffda')
  c.restore()
}
let paused=matchMedia('(prefers-reduced-motion: reduce)').matches,elapsed=5900,last=0
function update(){
  document.body.classList.toggle('paused',paused)
  $('#motion').textContent=paused?'Play ▶':'Pause Ⅱ'
  draw(elapsed/2800)
}
function animate(now){
  if(!paused && now-last>32){
    elapsed=(elapsed+Math.min(60,now-last))%14000;last=now;draw(elapsed/2800)
  }
  if(!paused)requestAnimationFrame(animate)
}
$('#motion').onclick=()=>{paused=!paused;update();if(!paused)requestAnimationFrame(animate)}
new ResizeObserver(()=>{
  canvas.width=canvas.clientWidth*2;canvas.height=canvas.clientHeight*2;update()
}).observe(canvas)
requestAnimationFrame(animate)

const slider=$('input'),play=$('#play'),tabs=document.querySelectorAll('.tabs button')
let task=0,timer
const flights=[
  {
    id:'vln', count:12, title:'From the canal to the storefront',
    instruction:'Rise from the canal walkway, turn right into the courtyard and cross the plaza toward the arched window with green shutters. Descend toward the dark green storefront.',
    stages:[
      [1,'Leave the canal','Gain height beside the red wall. Keep the end of the walkway in view as the courtyard opens up.'],
      [4,'Turn into the courtyard','Rotate right while moving forward. Bring the open square into view and clear the building corner.'],
      [7,'Cross the plaza','Use the arched window to guide the approach. Adjust heading as the brick façade fills the camera view.'],
      [11,'Descend to the storefront','Shift attention from the upper window to the dark storefront. Reduce altitude while keeping the entrance in view.']
    ]
  },
  {
    id:'flow', count:6, title:'Weave past four landmarks',
    instruction:'Pass the first tree on the left, then the first utility pole on the right. Pass the second and third trees on the right.',
    stages:[
      [1,'Pass the first tree','Move to the left of the trunk. Keep the utility pole ahead in view for the next maneuver.'],
      [2,'Switch sides at the pole','Shift right across the sidewalk, then straighten the heading as the pole moves to the left edge of the view.'],
      [4,'Clear the second tree','Track which tree has already been passed. Stay to the right of the next trunk as the road opens up.'],
      [5,'Pass the third tree','Maintain lateral clearance on the right and continue forward until the final trunk is behind the UAV.']
    ]
  }
]
function frame(){
  const n=Number(slider.value), flight=flights[task]
  const stage=flight.stages.filter(([start])=>n>=start).length
  const [,route,control]=flight.stages[stage-1]
  const image=$('.frame')
  image.src='assets/flights/'+flight.id+'-'+n+'.jpg'
  image.alt=flight.title+' — '+route+', frame '+n
  $('#original').href=image.src
  $('output').textContent=n+' / '+flight.count
  $('#phase').textContent='STAGE 0'+stage+' / 04   ·   CONTROL CUE'
  $('#route').textContent=route
  $('#control').textContent=control
}
function stop(){clearInterval(timer);timer=null;play.textContent='Play ▶'}
function select(i){
  const flight=flights[i]
  stop();task=i;slider.max=flight.count;slider.value=1
  tabs.forEach((tab,j)=>tab.setAttribute('aria-pressed',i===j))
  $('#goal').textContent=flight.title
  $('#instruction').textContent=flight.instruction
  frame()
  for(let n=2;n<=flight.count;n++)new Image().src='assets/flights/'+flight.id+'-'+n+'.jpg'
}
tabs.forEach((tab,i)=>tab.onclick=()=>select(i))
slider.oninput=()=>{stop();frame()}
play.onclick=()=>{
  if(timer)return stop()
  if(slider.value===slider.max)slider.value=1
  frame();play.textContent='Pause Ⅱ'
  timer=setInterval(()=>{slider.stepUp();frame();if(slider.value===slider.max)stop()},1800)
}
select(0)
$('#copy').onclick=async()=>{
  try{await navigator.clipboard.writeText($('code').textContent);$('#copy').textContent='Copied ✓'}
  catch{getSelection().selectAllChildren($('code'));$('#copy').textContent='Text selected'}
}
