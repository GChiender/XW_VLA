function drawWorld(c,row,index,angle,el){
 const W=c.canvas.width,H=c.canvas.height,n=row.n,count=n*n,start=index*row.pointsPerFrame*3,xyz=row.xyz;
 const sx=Math.sin(angle),cx=Math.cos(angle),sy=Math.sin(el),cy=Math.cos(el),scale=W/(row.span??785);
 function project(x,y,z){
  const across=x*cx+(y-(row.centre??121))*sx, axial=-x*sx+(y-(row.centre??121))*cx;
  const distance=cy*axial-sy*z, zoom=scale*1340/(1340+distance);
  return [W*.5+across*zoom,H*.54-(axial*sy+z*cy)*zoom,distance,zoom];
 }
 const pt=(i,dz=0)=>project(xyz[start+3*i]/10,xyz[start+3*i+1]/10,xyz[start+3*i+2]/10+dz);
 function polygon(points,fill,edge=null,line=1){
  c.beginPath();points.forEach((p,i)=>i?c.lineTo(p[0],p[1]):c.moveTo(p[0],p[1]));c.closePath();
  if(fill){c.fillStyle=fill;c.fill()}if(edge){c.lineWidth=line;c.strokeStyle=edge;c.stroke()}
 }
 function line(a,b,color,width=1){
  c.strokeStyle=color;c.lineWidth=width;c.beginPath();c.moveTo(a[0],a[1]);c.lineTo(b[0],b[1]);c.stroke();
 }
 function disk(p,r,fill,edge=null,w=2){
  c.beginPath();c.arc(p[0],p[1],r,0,Math.PI*2);c.fillStyle=fill;c.fill();if(edge){c.strokeStyle=edge;c.lineWidth=w;c.stroke()}
 }
 c.lineJoin='round';c.lineCap='round';
 const wash=c.createLinearGradient(0,0,W,H);wash.addColorStop(0,'#e0e9e7');wash.addColorStop(.5,'#f5f7f2');wash.addColorStop(1,'#d0deda');
 c.fillStyle=wash;c.fillRect(0,0,W,H);
 for(let i=-16;i<=16;i++){
   const col=i%4===0?'#b3c7bf99':'#c6d5d069';
   line(project(i*50,-450,0),project(i*50,900,0),col,1.5);
   line(project(-1000,i*50,0),project(1000,i*50,0),col,1.5);
 }
 const p=Array.from({length:row.pointsPerFrame},(_,i)=>pt(i));
 const tiles=[];
 for(let j=0;j<n-1;j++)for(let k=0;k<n-1;k++){
  const m=j*n+k;
  for(const tri of [[m,m+1,m+n],[m+1,m+n+1,m+n]]){
   const a=p[tri[0]],b=p[tri[1]],d=p[tri[2]];
   const normal=(b[0]-a[0])*(d[1]-a[1])-(b[1]-a[1])*(d[0]-a[0]);
   const z=tri.map(i=>xyz[start+i*3+2]/10);
   tiles.push([tri,(a[2]+b[2]+d[2])/3,j,k,normal,(z[0]+z[1]+z[2])/3]);
  }
 }
 c.save();c.filter='blur(11px)';
 for(let j=0;j<n-1;j++){
   const shadow=[];
   for(const [r,dir] of [[j,1],[j+1,-1]])for(let k=0;k<n;k++){
     const i=r*n+(dir===1?k:n-1-k),h=xyz[start+3*i+2]/10;
     shadow.push(project(xyz[start+3*i]/10+.18*h+3,xyz[start+3*i+1]/10-.17*h-4,.0));
   }
   polygon(shadow,'#30443a42');
 }
 c.restore();
 tiles.sort((a,b)=>b[1]-a[1]);
 for(const [tri,depth,j,k,normal,z] of tiles){
   const tilt=Math.min(1,Math.abs(normal)/((W/(row.span??785))**2*500));
   const lum=normal<0?53+8*tilt+Math.min(z,85)*.07:44+10*tilt;
   const color='hsl('+(normal<0?51:45)+' 91% '+lum+'%)';
   polygon(tri.map(i=>p[i]),color,color,1.4);
   if(tri[1]===tri[0]+1){
    const m=j*n+k;
    line(p[m],p[m+1],'#94742053',1.1);line(p[m],p[m+n],'#94742053',1.1);
    if(j===n-2)line(p[m+n],p[m+n+1],'#855b2470',1.2);
    if(k===n-2)line(p[m+1],p[m+n+1],'#855b2470',1.2);
   }
 }
 for(const j of [n-1,0])for(let k=0;k<n-1;k++){
  line(p[j*n+k],p[j*n+k+1],j===0?'#41669b':'#b86b14',4.0);
 }
 const hands=[0,1].sort((h,l)=>p[count+l*12+7][2]-p[count+h*12+7][2]);
 function tube(a,b,width,fill,highlight){
  line(a,b,'#132522',width+3.4);line(a,b,fill,width);
  line([a[0]-width*.12,a[1]-width*.13],[b[0]-width*.12,b[1]-width*.13],highlight,width*.45);
 }
 for(const h of hands){
   const j=count+h*12,grip=row.held[index][h];
   for(let k=3;k<=5;k++){
    tube(p[j+k],p[j+k+1],k===3?36:29,'#52686b','#8fa6a6');
    disk(p[j+k],22,'#304247','#cbd6d2',3);disk(p[j+k],11,'#82959a','#142823',2);
   }
   const base=[(p[j+10][0]+p[j+11][0])/2,(p[j+10][1]+p[j+11][1])/2];
   tube(p[j+6],base,27,'#2d4040','#5a7276');
   tube(p[j+10],p[j+11],24,'#1e3538','#456064');
   disk(p[j+6],22,'#1e3538','#a8bcb7',4);disk(p[j+6],10,grip?'#3ae4ad':'#81988e');
   for(let side=0;side<2;side++)tube(p[j+10+side],p[j+8+side],8,'#193134','#758c87');
   disk(p[j+7],10,grip?'#008b60':'#f7faf9','#16433e',3);
   if(grip)disk(p[j+7],4,'#aaffce');
 }
}
