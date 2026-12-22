// Match small, approximately front-facing changes in viewpoint.
// Both inputs use the same downsampled pixel grid. Output maps after -> before.
const AutoAlign = (() => {
  function features(gray,w,h) {
    const candidates=[];
    // Smaller eigenvalue of a local 2x2 gradient matrix rejects straight edges.
    for(let y=10;y<h-10;y++) for(let x=10;x<w-10;x++){
      let a=0,b=0,c=0;
      for(let j=-2;j<=2;j++) for(let i=-2;i<=2;i++){
        const k=(y+j)*w+x+i;
        const dx=gray[k+1]-gray[k-1],dy=gray[k+w]-gray[k-w];
        a+=dx*dx;b+=dx*dy;c+=dy*dy;
      }
      const score=(a+c-Math.sqrt((a-c)**2+4*b*b))/2;
      if(score>1800)candidates.push({x,y,score});
    }
    candidates.sort((a,b)=>b.score-a.score);
    const selected=[];
    for(const p of candidates){
      if(selected.some(q=>(p.x-q.x)**2+(p.y-q.y)**2<100))continue;
      const d=new Float32Array(121);
      let k=0,sum=0;
      for(let j=-10;j<=10;j+=2)for(let i=-10;i<=10;i+=2){
        sum+=d[k++]=gray[(p.y+j)*w+p.x+i];
      }
      let norm=0;
      for(let i=0;i<d.length;i++){d[i]-=sum/d.length;norm+=d[i]*d[i]}
      if(norm<1)continue;
      norm=Math.sqrt(norm);
      for(let i=0;i<d.length;i++)d[i]/=norm;
      selected.push({...p,d});
      if(selected.length===220)break;
    }
    return selected;
  }

  function matches(src,dst){
    const init=()=>({best:-1,next:-1,index:-1});
    const forward=src.map(init),back=dst.map(init);
    function update(r,score,index){
      if(score>r.best){r.next=r.best;r.best=score;r.index=index}
      else if(score>r.next)r.next=score;
    }
    src.forEach((p,i)=>dst.forEach((q,j)=>{
      let score=0;
      for(let k=0;k<p.d.length;k++)score+=p.d[k]*q.d[k];
      update(forward[i],score,j);update(back[j],score,i);
    }));
    const unique=r=>r.best>.78&&r.best-r.next>.045;
    const pairs=[];
    forward.forEach((r,i)=>{
      const s=back[r.index];
      if(unique(r)&&s.index===i&&unique(s)){
        const p=src[i],q=dst[r.index];
        pairs.push({x:p.x,y:p.y,u:q.x,v:q.y});
      }
    });
    return pairs;
  }

  // Least squares: u = a*x - b*y + tx, v = b*x + a*y + ty.
  function estimate(points){
    const mean=key=>points.reduce((sum,p)=>sum+p[key],0)/points.length;
    const x=mean("x"),y=mean("y"),u=mean("u"),v=mean("v");
    let dot=0,cross=0,norm=0;
    for(const p of points){
      dot+=(p.x-x)*(p.u-u)+(p.y-y)*(p.v-v);
      cross+=(p.x-x)*(p.v-v)-(p.y-y)*(p.u-u);
      norm+=(p.x-x)**2+(p.y-y)**2;
    }
    if(!norm)return null;
    const a=dot/norm,b=cross/norm,scale=Math.hypot(a,b);
    if(scale<.78||scale>1.28||a<=0||Math.abs(b/a)>.32)return null;
    return {a,b,tx:u-a*x+b*y,ty:v-b*x-a*y};
  }
  function residual(m,p){
    return (m.a*p.x-m.b*p.y+m.tx-p.u)**2+(m.b*p.x+m.a*p.y+m.ty-p.v)**2;
  }
  function solve(pairs,w,h){
    const fail=reason=>({ok:false,reason,matches:pairs.length});
    if(pairs.length<6)return fail("few");
    let best=[],loss=Infinity;
    // Deterministic consensus over pairs of separated matches.
    for(let i=0;i<pairs.length;i++)for(let j=0;j<i;j++){
      const p=pairs[i],q=pairs[j];
      if(Math.hypot(p.x-q.x,p.y-q.y)<Math.min(w,h)*.16)continue;
      const m=estimate([p,q]);
      if(!m)continue;
      const set=pairs.filter(r=>residual(m,r)<=9);
      if(set.length<best.length)continue;
      const sum=set.reduce((s,r)=>s+residual(m,r),0);
      if(set.length>best.length||sum<loss){best=set;loss=sum}
    }
    if(best.length<6||best.length<pairs.length*.55)return fail("inconsistent");
    const m=estimate(best);
    if(!m)return fail("inconsistent");
    const good=best.filter(p=>residual(m,p)<=9);
    if(good.length<6||good.length<pairs.length*.55)return fail("inconsistent");
    const xs=good.map(p=>p.x/w),ys=good.map(p=>p.y/h);
    const span=v=>Math.max(...v)-Math.min(...v);
    // Points on one trim line are insufficient even with a perfect fit.
    let area=0;
    const origin=good[0];
    for(const p of good)for(const q of good){
      area=Math.max(area,Math.abs((p.x-origin.x)*(q.y-origin.y)-(q.x-origin.x)*(p.y-origin.y))/(w*h));
    }
    if(span(xs)<.25||span(ys)<.2||area<.05)return fail("cluster");
    const {a,b,tx,ty}=m;
    const H=[a,-b*h/w,tx/w,b*w/h,a,ty/h,0,0];
    const rmse=Math.sqrt(good.reduce((s,p)=>s+residual(m,p),0)/good.length);
    return {ok:true,H,inliers:good.length,matches:pairs.length,rmse,grid:[w,h]};
  }
  function align(before,after,w,h){
    return solve(matches(features(after,w,h),features(before,w,h)),w,h);
  }
  function photos(before,after){
    const ratio=after.w/after.h;
    if(Math.abs(Math.log(before.w/before.h/ratio))>.12)return {ok:false,reason:"ratio"};
    const w=Math.round(480*Math.min(1,ratio)),h=Math.round(480*Math.min(1,1/ratio));
    if(Math.min(w,h,before.w,before.h,after.w,after.h)<100)return {ok:false,reason:"few"};
    function gray(f){
      const c=document.createElement("canvas");c.width=w;c.height=h;
      const ctx=c.getContext("2d");
      ctx.imageSmoothingQuality="high";ctx.drawImage(f.canvas,0,0,w,h);
      const rgba=ctx.getImageData(0,0,w,h).data;
      const data=new Uint8Array(w*h);
      for(let i=0;i<data.length;i++)data[i]=(rgba[4*i]*77+rgba[4*i+1]*150+rgba[4*i+2]*29)>>8;
      return data;
    }
    return align(gray(before),gray(after),w,h);
  }
  return {photos,align,solve};
})();
if(typeof module!=="undefined")module.exports=AutoAlign;
