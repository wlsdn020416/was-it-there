const test=require("node:test");
const assert=require("node:assert/strict");
const {align,solve}=require("../web/legacy/auto.js");
const {project}=require("../web/legacy/geometry.js");

function fixture(){
  let seed=73;
  const rand=()=>((seed=seed*16807%2147483647)/2147483647);
  const w=320,h=240;
  const original=Uint8Array.from({length:w*h},()=>Math.floor(rand()*180)+12);
  const moved=new Uint8Array(w*h);
  for(let y=0;y<h-8;y++)for(let x=12;x<w;x++){
    moved[(y+8)*w+x-12]=original[y*w+x]+14;
  }
  for(let x=100;x<160;x++)moved[122*w+x]=255;
  return {original,moved,w,h};
}
test("translation, brightness shift and a new line recover after -> before",()=>{
  const {original,moved,w,h}=fixture();
  const result=align(original,moved,w,h);
  assert.ok(result.ok);
  const [x,y]=project(result.H,[.5,.5]);
  assert.ok(Math.abs(x*w-172)<1&&Math.abs(y*h-112)<1);
  assert.deepEqual(align(original,moved,w,h),result);
});
test("flat and periodic patterns give no reliable alignment",()=>{
  for(const image of [new Uint8Array(30000),Uint8Array.from({length:30000},(_,i)=>((i%20<10)!==(i%4000<2000))?50:180)]){
    assert.equal(align(image,image,200,150).ok,false);
  }
});
test("rotation and scale survive outliers",()=>{
  const pts=[];
  for(const x of [30,120,200])for(const y of [30,110,190])
    pts.push({x,y,u:1.05*x-.08*y+5,v:.08*x+1.05*y-9});
  pts.push({x:26,y:90,u:210,v:110},{x:116,y:22,u:150,v:120});
  const result=solve(pts,300,240);
  assert.equal(result.inliers,9);
  const [x,y]=project(result.H,[.5,.5]);
  assert.ok(Math.abs(x*300-152.9)<1e-6&&Math.abs(y*240-129)<1e-6);
});
test("collinear features and inconsistent motion are rejected",()=>{
  const pts=Array.from({length:10},(_,i)=>({x:i*25,y:i*20,u:i*25,v:i*20}));
  assert.equal(solve(pts,300,240).reason,"cluster");
  assert.equal(solve(pts.map((p,i)=>({...p,v:200-i*20})),300,240).ok,false);
});
