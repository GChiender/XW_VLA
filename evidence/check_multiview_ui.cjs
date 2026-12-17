/* Offline acceptance of the generated page. Uses Playwright, never starts a server. */
"use strict";
const {chromium}=require("playwright");
const {pathToFileURL}=require("node:url");
const path=require("node:path");
const assert=require("node:assert/strict");
const file=path.join(__dirname,"..","MULTIVIEW_DEMO.html");

async function interactions(p){
  const text = id=>p.locator("#"+id).innerText();
  const pixels = ()=>p.locator("canvas").evaluateAll(xs=>xs.map(x=>x.toDataURL()));
  assert.equal(await text("estimate"),"1 件");
  const before=await pixels();
  await p.click("#toggleTruth");
  assert.deepEqual(await pixels(),before);
  assert.equal(await text("actual"),"2 件");
  assert.match(await text("verdict"),/误扣/);
  await p.click("#twice");assert.equal(await text("estimate"),"0 件");
  await p.click("#twice");assert.equal(await text("estimate"),"1 件");
  await p.click("#timing");assert.equal(await text("estimate"),"1 件");
  await p.click("#timing");assert.equal(await text("estimate"),"2 件");
  assert.equal(await text("sideVote"),"超时");
  await p.selectOption("#scenario","wrong_colour");
  await p.selectOption("#rule","side");
  assert.equal(await text("sideVote"),"红件出箱");
  assert.match(await text("verdict"),/暂停/);
  await p.click("#reset");
  await p.focus("#scrub");await p.keyboard.press("ArrowLeft");
  assert.equal(await p.inputValue("#scrub"),"2");
  await p.focus("#play");await p.keyboard.press("Enter");
  await p.waitForFunction(()=>document.querySelector("#scrub").value==="3");
  await p.click('[data-panel="loops"]');
  assert.equal(await p.textContent("#play"),"播放");
  assert.equal(await p.locator("#loopsTable tr").count(),6);
  for(const name of ["ordinary/false_side","slip/hidden","ordinary/clear","miss_return/clear","slip/front_hidden"]){
    await p.selectOption("#gateCase",name);
    const rows=await p.locator("#gateTable tr").allTextContents();
    assert.equal(rows.length,2);
    assert.match(await text("gateStory"),/2,048/);
    if(name==="ordinary/false_side"){
      assert.match(rows[0],/2,047$/);
      assert.match(rows[1],/2,048$/);
    }
    if(name==="slip/front_hidden")assert.match(rows[0],/2,047/);
  }
  await p.click('[data-panel="views"]');
  const checked=await p.evaluate(()=>{
    const node=id=>document.getElementById(id);
    const raw=JSON.parse(node("payload").textContent);
    const select=(id,k)=>{node(id).value=k;node(id).dispatchEvent(new Event("change"))};
    let cases=0;
    for(const [name,story] of Object.entries(raw.cases)){
      select("scenario",name);
      for(const [method,rule] of Object.entries(story.rules)){
        select("rule",method);
        for(let i=0;i<6;i++){
          node("steps").children[i].click();
          const actual=story.fall && i>=3 ? 1 : 2;
          if(node("scrub").value!==String(i) ||
             node("estimate").textContent!==rule.count[i]+" 件" ||
             node("actual").textContent!==actual+" 件" ||
             node("verdict").textContent.includes("暂停")!==rule.pause[i] ||
             node("steps").children[i].getAttribute("aria-pressed")!=="true")throw Error([name,method,i].join("/"));
          cases++;
        }
      }
    }
    return cases;
  });
  assert.equal(checked,672);
  await p.click("#reset");
  await p.click('[data-panel="recordings"]');
  for(const task of ["handover","block"])for(const scope of ["full","late"]){
    await p.selectOption("#dataset",task);await p.selectOption("#scope",scope);
    assert.equal(await p.locator("#bars .bar").count(),scope==="full"?10:12);
    assert.match(await text("cameraNames"),task==="block"?/腰部、右腕、胸部/:/机身、左腕、右腕/);
    const n=await p.evaluate(([d,s])=>JSON.parse(document.getElementById("payload").textContent).datasets[d][s].large.all,[task,scope]);
    assert.equal(await p.locator("#bars .feature b").first().innerText(),(100*n).toFixed(2)+"%");
  }
  await p.selectOption("#scope","full");
  await p.click('[data-panel="diagnosis"]');
  const modes=await p.evaluate(()=>{
    const data=JSON.parse(document.getElementById("payload").textContent).diagnostics;
    const change=(e,x)=>{e.value=x;e.dispatchEvent(new Event("change"))};
    const mode=document.querySelector("#analysis"),range=document.querySelector("#subset");
    let combinations=0;
    for(const option of mode.options){
      change(mode,option.value);
      for(const x of range.options){
        change(range,x.value);
        const card=document.getElementById("diagnosis");
        const bars=Array.from(card.querySelectorAll(".bar"));
        if(bars.length<7 || /undefined|NaN|Infinity/.test(card.innerText))throw Error("bad report");
        const first=bars[0].querySelector("b").textContent;
        if(option.value==="inputs"&&x.value==="mean"&&first!==(100*data.views.mean.normal).toFixed(2)+"%")throw Error(first);
        if(option.value==="cacheError"&&x.value==="t3"&&first!==(100*data.cache.by_time["3"].fresh.error).toFixed(2)+"%")throw Error(first);
        if(document.documentElement.scrollWidth>innerWidth)throw Error("overflow "+mode.value+"/"+x.value);
        if(bars.some(b=>b.querySelector(".fill").getBoundingClientRect().width>b.querySelector(".track").getBoundingClientRect().width+0.5))throw Error("bar cropped");
        combinations++;
      }
    }
    change(mode,"inputs");
    return combinations;
  });
  assert.equal(modes,123);
  console.log("checked",checked,"frames, 5 voting views, 4 retrieval views,",modes,"model views");
  await p.click('[data-panel="views"]');
}

(async()=>{
  const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH || undefined,
    args:["--disable-gpu","--disable-background-networking"]});
  try{
    console.log("Chromium",browser.version());
    for(const [w,h] of [[1440,900],[1024,768],[820,1180],[768,1024],[390,844],[320,720]]){
      const p=await browser.newPage({viewport:{width:w,height:h},deviceScaleFactor:1,reducedMotion:"reduce",offline:true});
      const errors=[];
      p.on("pageerror",e=>errors.push(e.message));
      p.on("request",r=>{if(!r.url().startsWith("file:"))errors.push(r.url())});
      await p.goto(pathToFileURL(file).href);
      await p.waitForSelector("canvas",{timeout:8000});
      if([1440,320].includes(w))await interactions(p);
      for(const panel of ["views","loops","recordings","diagnosis"]){
        const button=p.locator('[data-panel="'+panel+'"]');
        await button.click();
        assert.equal(await button.getAttribute("aria-pressed"),"true");
        const m=await p.evaluate(()=>[document.documentElement.scrollWidth,innerWidth,document.querySelectorAll("main section:not([hidden])").length,
          [...document.querySelectorAll("button,select,a:not(.skip)")].filter(e=>e.getBoundingClientRect().height>0&&e.getBoundingClientRect().height<43).length]);
        assert(m[0]<=m[1]);assert.equal(m[2],1);assert.equal(m[3],0);
        if(process.env.SCREENSHOTS)await p.screenshot({path:path.join(process.env.SCREENSHOTS,"checked-"+panel+"-"+w+".png"),fullPage:true});
      }
      assert.deepEqual(errors,[]);
      console.log(w,"px, 4 pages, no overflow or external requests");
      await p.close();
    }
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
