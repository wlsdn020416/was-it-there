// Built-in schematic. No photos or remote services.
function door(offset,mark,markOffset=0){
  const c=document.createElement("canvas");c.width=1162;c.height=700;
  const g=c.getContext("2d");
  const gradient=g.createLinearGradient(0,0,0,700);
  ["#476477","#b3ccd0","#829faa","#516e80","#2d495b","#102632","#536f7d"].forEach((color,i)=>gradient.addColorStop(i/6,color));
  g.fillStyle=gradient;g.fillRect(0,0,1162,700);
  g.translate(offset,0);
  function line(path,col,width){
    g.strokeStyle=col;g.lineWidth=width;g.stroke(new Path2D(path));
  }
  g.fillStyle="#192a34";g.fillRect(-600,0,2200,103);
  g.fillStyle="#304655";g.fillRect(101,0,922,87);
  g.fillStyle="#aac5cb";g.fillRect(-600,100,2200,8);
  line("M-600 269 Q540 236 1600 227","#d2e1e655",6);
  line("M-600 277 Q540 244 1600 235","#34445144",6);
  line("M96 0L96 515 Q96 606 144 610 L972 610 Q1010 606 1010 565 L1040 0","#0f2430",10);
  line("M105 115L105 515 Q105 598 149 601 L970 601 Q1003 599 1003 560","#cce6ed66",4);
  line("M-600 635 L1600 635","#0f242c",14);
  g.fillStyle="#3f5b68";g.beginPath();g.ellipse(827,197,88,35,0,0,7);g.fill();
  const chrome=g.createLinearGradient(0,178,0,212);
  chrome.addColorStop(0,"#f2fcff");chrome.addColorStop(.46,"#95a8ae");chrome.addColorStop(.5,"#486574");chrome.addColorStop(1,"#1c384b");
  g.fillStyle=chrome;g.beginPath();g.roundRect(721,178,212,34,17);g.fill();
  if(mark){
    g.translate(markOffset,0);
    line("M488 411L565 388L585 391L674 357","#e5eff5",4);
    line("M521 420L599 397","#e4e8ea99",2);
  }
  return photo(c,[c.width,c.height]);
}
function example(){
  serial++;resetPoints();
  const mode=$("sample").value;
  const offset=mode==="outside"?-290:-38;
  panels[0].photo=door(offset,mode==="same");
  panels[1].photo=door(0,mode!=="blank",mode==="outside"?-365:0);
  panels.forEach((p,i)=>{
    p.points=[[330,140],[984,135],[960,567],[330,567]].map(([x,y])=>[(x+(i?0:offset))/1162,y/700]);
    history.push(i,i,i,i);
  });
  box=mode==="outside"?rect([.09,.47],[.28,.65]):rect([.39,.47],[.61,.65]);
  $("confirm").checked=true;render();
}
$("sample").onchange=example;
$("reset").onclick=()=>{
  serial++;resetPoints();panels.forEach(p=>p.photo=null);
  $("sample").value="real";$("confirm").checked=false;render();
};
example();
