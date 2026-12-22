const {test}=require("node:test");
const assert=require("node:assert/strict");
const {fit,project,rect,inside}=require("../web/legacy/geometry.js");
const points=rect([.2,.2],[.8,.8]);
test("known perspective recovers interior location",()=>{
  const h=[.8,.01,.05,-.04,.92,.03,.12,-.03];
  const recovered=fit(points,points.map(p=>project(h,p)));
  for(const p of [[.23,.65],[.5,.5],[.73,.44]]){
    const q=project(recovered,p);
    assert.ok(project(h,p).every((v,i)=>Math.abs(v-q[i])<1e-9));
  }
});
test("partially cropped query is not valid",()=>{
  const h=fit(points,points.map(([x,y])=>[x-.15,y]));
  assert.equal(rect([.1,.4],[.3,.6]).map(p=>project(h,p)).every(inside),false);
});
test("flat, crossing and reverse order are rejected",()=>{
  for(const bad of [points.map(([x])=>[x,.4]),[points[1],points[0],...points.slice(2)],points.slice().reverse()])
    assert.equal(fit(points,bad),null);
});
