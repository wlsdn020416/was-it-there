"use strict";
const $=id=>document.getElementById(id);
const panels=[];
let box=null,history=[],drag=null,heat=false,serial=0;
let alignment=null;
const size=[1162,700];
for(let i=0;i<2;i++){
  const el=document.createElement("article");
  el.innerHTML='<div class="row"><b></b><label class="pick">사진 선택<input type="file" accept="image/jpeg,image/png"></label></div><canvas width="1162" height="700"></canvas>';
  $("pictures").append(el);
  const canvas=el.querySelector("canvas"),input=el.querySelector("input");
  panels.push({canvas,input,title:el.querySelector("b"),points:[],photo:null});
  input.onchange=()=>load(i,input);
  canvas.onpointerdown=e=>start(i,e);
  canvas.onpointermove=e=>move(i,e);
  canvas.onpointerup=e=>finish(i,e);
  canvas.onpointercancel=()=>{drag=null;draw()};
}
function photo(canvas,original){
  const {width:w,height:h}=canvas;
  const scale=Math.min(size[0]/w,size[1]/h);
  return {canvas,w,h,original,data:canvas.getContext("2d").getImageData(0,0,w,h).data,
    dx:(size[0]-w*scale)/2,dy:(size[1]-h*scale)/2,sw:w*scale,sh:h*scale};
}
function clearSelection(){
  box=null;drag=null;heat=false;$("verdict").value="";$("visibility").value="unchecked";
}
function resetPoints(){
  alignment=null;
  history=[];clearSelection();
  for(const p of panels)p.points=[];
}
async function load(i,input){
  const file=input.files[0];input.value="";
  if(!file)return;
  const id=++panels[i].request, session=serial;
  try{
    const digest=await crypto.subtle.digest("SHA-256",await file.arrayBuffer());
    const bitmap=await createImageBitmap(file,{imageOrientation:"from-image"});
    if(session!==serial||id!==panels[i].request){bitmap.close();return}
    const c=document.createElement("canvas"),s=Math.min(1,3200/Math.max(bitmap.width,bitmap.height));
    c.width=Math.round(bitmap.width*s);c.height=Math.round(bitmap.height*s);
    c.getContext("2d").drawImage(bitmap,0,0,c.width,c.height);
    const image=photo(c,[bitmap.width,bitmap.height]);bitmap.close();
    image.sha256=Array.from(new Uint8Array(digest),n=>n.toString(16).padStart(2,"0")).join("");
    if($("sample").value!=="real")panels.forEach(p=>p.photo=null);
    $("sample").value="real";panels[i].photo=image;
    $("confirm").checked=false;resetPoints();render();
  }catch{
    if(session===serial&&id===panels[i].request)alert("사진을 읽지 못했습니다. JPEG 또는 PNG로 다시 선택하세요.");
  }
}
function coords(p,e){
  const r=p.canvas.getBoundingClientRect(),f=p.photo;
  return [((e.clientX-r.left)*size[0]/r.width-f.dx)/f.sw,((e.clientY-r.top)*size[1]/r.height-f.dy)/f.sh];
}
function ready(){return $("confirm").checked&&panels.every(p=>p.photo)}
function matrix(){
  if(!ready())return null;
  return alignment?.ok?alignment.H:fit(panels[1].points,panels[0].points);
}
function autoAlign(){
  if(!ready())return;
  const previous=box;
  resetPoints();
  alignment=AutoAlign.photos(panels[0].photo,panels[1].photo);
  if(alignment.ok)box=previous;
  render();
}
function describeAlignment(){
  if(!ready())return "";
  if(!alignment)return "수동 정렬 · 두 사진에서 같은 순서로 네 점을 지정합니다.";
  if(alignment.ok){
    return "자동 정렬 · 일치점 "+alignment.inliers+"/"+alignment.matches+
      "개 · 축소본 기준 평균 제곱근 오차 "+alignment.rmse.toFixed(2)+
      "px. 주변 윤곽이 다르면 수동으로 지정하세요.";
  }
  const reasons={few:"공통 특징이 부족합니다",ratio:"사진 가로세로 비율이 다릅니다",
    cluster:"특징점이 한 곳에 몰렸습니다",inconsistent:"특징점의 이동 방향이 일치하지 않습니다"};
  return "자동 정렬 보류 · "+reasons[alignment.reason]+". 네 점을 직접 지정하세요.";
}
function start(i,e){
  if(!ready()||e.button!==0)return;
  const p=panels[i],xy=coords(p,e);
  if(!inside(xy))return;
  if(!alignment?.ok&&p.points.length<4){
    alignment=null;
    p.points.push(xy);history.push(i);render();
  }else if(i===1&&matrix()){
    clearSelection();drag=xy;p.canvas.setPointerCapture(e.pointerId);render();
  }
}
function move(i,e){
  if(drag&&i===1){
    box=rect(drag,coords(panels[1],e).map(v=>Math.min(1,Math.max(0,v))));
    draw();
  }
}
function finish(i,e){
  if(!drag||i!==1)return;
  move(i,e);
  const f=panels[1].photo;
  if((box[2][0]-box[0][0])*f.sw<6||(box[2][1]-box[0][1])*f.sh<6){
    box=rect([drag[0]-42/f.sw,drag[1]-28/f.sh],[drag[0]+42/f.sw,drag[1]+28/f.sh]);
  }
  drag=null;render();
}
function draw(){
  const h=matrix();
  panels.forEach((p,i)=>{
    const ctx=p.canvas.getContext("2d"),f=p.photo;
    ctx.clearRect(0,0,...size);
    p.title.textContent=(i?"반납 후":"대여 전")+"  ·  "+(f?(alignment?.ok?"자동":p.points.length+"/4"):"사진을 선택하세요");
    if(!f)return;
    const pos=([x,y])=>[f.dx+x*f.sw,f.dy+y*f.sh];
    ctx.drawImage(f.canvas,f.dx,f.dy,f.sw,f.sh);
    ctx.save();ctx.beginPath();ctx.rect(f.dx,f.dy,f.sw,f.sh);ctx.clip();
    function outline(points,color){
      ctx.beginPath();
      points.forEach((pt,j)=>ctx[j?"lineTo":"moveTo"](...pos(pt)));
      if(points.length===4)ctx.closePath();
      ctx.strokeStyle="#102a2ba0";ctx.lineWidth=7;ctx.stroke();
      ctx.strokeStyle=color;ctx.lineWidth=4;ctx.stroke();
    }
    outline(p.points,"#81f6d6");
    if(box&&h)outline(i?box:box.map(pt=>project(h,pt)),"#ffbf42");
    ctx.restore();
    p.points.forEach((pt,j)=>{
      const [x,y]=pos(pt);
      ctx.fillStyle="#103d38";ctx.beginPath();ctx.arc(x,y,19,0,2*Math.PI);ctx.fill();
      ctx.fillStyle="white";ctx.font="bold 23px system-ui";ctx.textAlign="center";ctx.fillText(j+1,x,y+8);
    });
  });
}
function samplePixel(f,x,y){
  if(x<0||x>1||y<0||y>1)return null;
  const u=x*(f.w-1),v=y*(f.h-1),a=Math.floor(u),b=Math.floor(v);
  const offset=(b*f.w+a)*4, dx=a+1<f.w?4:0,dy=b+1<f.h?4*f.w:0;
  const tx=u-a,ty=v-b,d=f.data;
  return [0,1,2].map(k=>{
    const n=offset+k;
    return (1-ty)*((1-tx)*d[n]+tx*d[n+dx])+ty*((1-tx)*d[n+dy]+tx*d[n+dy+dx]);
  });
}
function details(h){
  const [a,b]=panels.map(p=>p.photo),[x,y]=box[0],[u,v]=box[2];
  const w=640,t=280,s=1.75*Math.max((u-x)*b.w/w,(v-y)*b.h/t);
  const imgs=["left","right"].map(id=>$(id).getContext("2d").createImageData(w,t));
  for(let j=0;j<t;j++)for(let i=0;i<w;i++){
    const pt=[(x+u)/2+(i-w/2)*s/b.w,(y+v)/2+(j-t/2)*s/b.h];
    const first=samplePixel(a,...project(h,pt)),last=samplePixel(b,...pt);
    const stripe=(i+j)%20<10?60:90;
    if(first&&last&&heat){
      const alpha=Math.min(1,first.reduce((acc,c,k)=>acc+Math.abs(c-last[k]),0)/270);
      for(let k=0;k<3;k++)last[k]=last[k]*(1-alpha)+[255,77,12][k]*alpha;
    }
    for(const [n,pixel] of [[0,first],[1,last]]){
      imgs[n].data.set([...(pixel||[stripe,stripe,stripe]),255],4*(j*w+i));
    }
  }
  ["left","right"].forEach((id,i)=>{
    const ctx=$(id).getContext("2d");ctx.putImageData(imgs[i],0,0);
    const rw=(u-x)*b.w/s,rh=(v-y)*b.h/s;
    ctx.strokeStyle="#ffc043";ctx.lineWidth=2;ctx.strokeRect((w-rw)/2,(t-rh)/2,rw,rh);
  });
}
function render(){
  draw();
  const h=matrix(),complete=alignment?.ok||panels.every(p=>p.points.length===4);
  $("quality").textContent=describeAlignment();
  $("auto").disabled=$("redo").disabled=!ready();
  $("auto").setAttribute("aria-pressed",String(!!alignment?.ok));
  const valid=!!(h&&box&&box.every(inside)&&box.every(pt=>inside(project(h,pt))));
  const outside=!!(h&&box&&!valid);
  $("help").textContent=!panels.every(p=>p.photo)?"대여 전과 반납 후 사진을 각각 선택하세요.":
    !ready()?"같은 문인지 확인한 뒤 아래 확인란을 체크하세요.":
    !complete?"두 사진에 같은 네 점을 왼쪽 위부터 시계 방향으로 짚으세요.":
    !h?"점의 순서와 간격을 확인하고 기준점을 다시 지정하세요.":
    "반납 후 사진에서 자국을 클릭하거나 드래그하세요. 노란 테두리가 질문 영역입니다.";
  $("help").className=complete&&!h?"error":"";
  $("status").textContent=valid?"같은 위치 확대":outside?"비교 보류 · 사진 범위 밖":"선택을 기다리는 중";
  $("hint").textContent=valid?"빗금은 사진 밖입니다. 주황색 강조는 RGB 차이이며 반사와 그림자도 포함합니다.":
    outside?"선택 범위 전체가 두 사진에 있어야 합니다. 다른 사진을 선택하거나 영역을 다시 지정하세요.":"기준점 네 곳과 자국을 지정하면 두 사진을 같은 배율로 보여줍니다.";
  $("details").hidden=!valid;
  $("heat").disabled=$("verdict").disabled=$("visibility").disabled=!valid;
  $("save").disabled=!valid&&!outside;
  $("heat").setAttribute("aria-pressed",String(heat));
  $("undo").disabled=!history.length;
  $("swap").disabled=!panels.every(p=>p.photo);
  if(valid)details(h);
}
$("auto").onclick=autoAlign;
$("confirm").onchange=()=>{resetPoints();if(ready())autoAlign();else render()};
$("undo").onclick=()=>{panels[history.pop()].points.pop();clearSelection();render()};
$("redo").onclick=()=>{resetPoints();render()};
$("swap").onclick=()=>{
  serial++;
  [panels[0].photo,panels[1].photo]=[panels[1].photo,panels[0].photo];
  resetPoints();$("confirm").checked=false;render();
};
$("heat").onclick=()=>{heat=!heat;render()};
$("save").onclick=()=>{
  const record={version:"0.5",visibility:$("visibility").value,
    alignment:alignment?.ok?{mode:"auto",...alignment}:{mode:"manual"},
    example:$("sample").value,coordinates:"normalized xy, top left",
    photos:panels.map(p=>({dimensions:p.photo.original,sha256:p.photo.sha256||null,points:p.points})),
    after:box,before:box.map(pt=>project(matrix(),pt)),transform:matrix(),
    state:$("details").hidden?"outside":"ready",observation:$("verdict").value};
  const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(record,null,2)],{type:"application/json"}));
  a.download="wit-"+Date.now()+".json";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
panels.forEach(p=>p.request=0);
