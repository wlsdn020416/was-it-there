// Homography in normalized image coordinates, after -> before.
function convex(q) {
  return q.length===4 && q.every(([x,y],i)=>{
    const [u,v]=q[(i+1)%4], [a,b]=q[(i+2)%4];
    return (u-x)*(b-y)-(v-y)*(a-x)>0.002;
  });
}
function fit(src,dst) {
  if(!convex(src)||!convex(dst)) return null;
  const rows=[];
  src.forEach(([x,y],i)=>{
    const [u,v]=dst[i];
    rows.push([x,y,1,0,0,0,-u*x,-u*y,u],[0,0,0,x,y,1,-v*x,-v*y,v]);
  });
  for(let k=0;k<8;k++){
    let pivot=k;
    for(let i=k+1;i<8;i++) if(Math.abs(rows[i][k])>Math.abs(rows[pivot][k])) pivot=i;
    [rows[k],rows[pivot]]=[rows[pivot],rows[k]];
    const d=rows[k][k];
    if(Math.abs(d)<1e-10) return null;
    rows[k]=rows[k].map(x=>x/d);
    for(let i=0;i<8;i++) if(i!==k){
      const f=rows[i][k];
      rows[i]=rows[i].map((x,j)=>x-f*rows[k][j]);
    }
  }
  const h=rows.map(r=>r[8]);
  return [1,1+h[6],1+h[7],1+h[6]+h[7]].every(d=>d>1e-6)?h:null;
}
function project(h,[x,y]){
  const z=h[6]*x+h[7]*y+1;
  return [(h[0]*x+h[1]*y+h[2])/z,(h[3]*x+h[4]*y+h[5])/z];
}
function inside([x,y]){return x>=0&&x<=1&&y>=0&&y<=1}
function rect([a,b],[c,d]){
  const x=Math.min(a,c),y=Math.min(b,d),u=Math.max(a,c),v=Math.max(b,d);
  return [[x,y],[u,y],[u,v],[x,v]];
}
if(typeof module!=="undefined") module.exports={fit,project,rect,inside};
