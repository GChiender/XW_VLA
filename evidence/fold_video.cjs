"use strict";
// Offline rendering only. Uses FOLD_LOOP.html's real poses, timestamps and views.
const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const {join}=require('node:path');
const {mkdirSync,writeFileSync}=require('node:fs');
const assert=require('node:assert/strict');
(async()=>{
  const dst=process.argv[2];
  if(!dst)throw new Error('pass a new frame directory');
  mkdirSync(dst);
  const browser=await chromium.launch({headless:true,executablePath:process.env.PLAYWRIGHT_EXE});
  try{
    const errors=[];
    const page=await browser.newPage({offline:true,viewport:{width:1280,height:900}});
    page.on('pageerror',e=>errors.push(String(e)));
    page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push(r.url())});
    await page.goto(pathToFileURL(join(__dirname,'..','FOLD_LOOP.html')).href);
    const count=await page.evaluate(async()=>{
      await document.fonts.ready;
      const keys=['live','direct','stale','clock'];
      const titles=['π₀.₅ + 双腕视觉辅助','π₀.₅ 直接控制','π₀.₅ + 冻结布角定位','几何定时对照'];
      const camera={};
      for(const key of keys){
        const row=data[key];
        camera[key]=await Promise.all(row.images.map(pair=>Promise.all(pair.map(async value=>{
          const img=new Image();
          img.src='data:image/webp;base64,'+value;
          await img.decode();
          return img;
        }))));
      }
      const surface=document.createElement('canvas'),tile=document.createElement('canvas');
      surface.width=1600;surface.height=1000;tile.width=1192;tile.height=728;
      const g=surface.getContext("2d",{alpha:false}),sub=tile.getContext('2d',{alpha:false});
      const ink='#1a3731',brand='#006655',dim='#486460';
      const box=(x,y,w,h,col)=>{g.fillStyle=col;g.fillRect(x,y,w,h)};
      function label(text,x,y,size,color=ink,weight=400,align='left'){
        g.fillStyle=color;
        g.font=weight+' '+size+'px "Noto Sans CJK SC",sans-serif';
        g.textAlign=align;
        g.fillText(text,x,y);
      }
      window.film=(i)=>{
        box(0,0,1600,1000,'#edf3f0');
        label('双臂折布  /  同一场景下的视觉反馈对照',26,45,30,ink,650);
        label('A · 01     34 × 22 cm      第 25 帧横移 +30 mm',26,76,18,dim);
        label((i/30).toFixed(2)+' s    /    22.67 s',1573,45,26,brand,600,'right');
        label('第 '+i+' 帧      最近腕视图  '+Math.min(Math.floor(i/25)*25,625)+' 帧',1573,75,17,dim,400,'right');
        box(25,87,1550,4,'#cad9d3');box(25,87,1550*i/duration,4,brand);
        for(const [m,key] of keys.entries()){
          const r=data[key],x=24+m%2*783,y=102+Math.floor(m/2)*430;
          box(x,y,768,419,'#ffffff');
          label(titles[m],x+11,y+31,21,ink,600);
          const pins=r.held[i].filter(Boolean).length;
          const state=(i>=25&&i<48)?'横移 +30 mm':pins===2?'双侧夹持':pins===1?'单侧夹持':
              r.summary.release_at!==null&&i>=r.summary.release_at?'已释放':i<25?'接近中':'未夹住';
          label(state,x+431,y+31,18,pins===2?brand:dim,550,'right');
          label('间距 '+r.gap[i].toFixed(1)+' mm',x+754,y+31,18,ink,550,'right');
          drawWorld(sub,r,i,-.32,.79);
          g.drawImage(tile,x+10,y+45,596,364);
          const pair=camera[key][Math.min(camera[key].length-1,Math.floor(i/r.stride))];
          pair.forEach((img,j)=>{
            const top=y+45+j*163;
            g.drawImage(img,x+615,top,144,108);
            label(j?'右腕':'左腕',x+616,top+134,16,dim);
            label(r.held[i][j]?'已夹住':r.closed[i][j]?'闭合':'张开',x+754,top+134,16,r.held[i][j]?brand:dim,500,'right');
          });
          box(x+615,y+370,144,39,'#eef5f2');
          label('高度 '+r.height[i].toFixed(1)+' mm',x+687,y+395,16,brand,500,'center');
        }
        label('OpenArm 运动学仿真    ·    13 × 13 网格    ·    理想点夹持    ·    腕视图每 25 帧更新    ·    间距取对应顶点的平均平面距离',25,984,17,dim);
        label('XW VLA     /     30 Hz',1570,984,17,brand,600,'right');
        return surface.toDataURL('image/jpeg',.96).split(',')[1];
      };
      return duration+1;
    });
    assert.equal(count,681);
    for(let i=0;i<count;i++){
      const jpg=await page.evaluate(n=>window.film(n),i);
      writeFileSync(join(dst,String(i).padStart(4,'0')+'.jpg'),Buffer.from(jpg,'base64'),{flag:'wx'});
      if(i%100===0)console.log('rendered',i);
    }
    assert.deepEqual(errors,[]);
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
