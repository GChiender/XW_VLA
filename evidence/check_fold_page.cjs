"use strict";
const { chromium } = require("playwright");
const {pathToFileURL}=require("node:url");
const {join}=require("node:path");
const assert=require("node:assert/strict");
const {existsSync}=require("node:fs");
(async()=>{
  const url=pathToFileURL(join(__dirname,"..","FOLD_LOOP.html")).href;
  const browser=await chromium.launch({headless:true,executablePath:process.env.PLAYWRIGHT_EXE});
  const out=process.env.FOLD_CHECK_DIR;
  try {
    assert.ok(!out||existsSync(out));
    for(const width of [1280,768,390,320]){
      const page=await browser.newPage({viewport:{width,height:900},offline:true});
      const errors=[];
      page.on('pageerror',e=>errors.push(String(e)));
      page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push(r.url())});
      await page.goto(url);
      await page.waitForFunction(()=>document.querySelectorAll('button[data-key]').length===5);
      await page.evaluate(()=>Promise.all(Array.from(document.images,img=>img.decode())));
      if(out)await page.screenshot({path:join(out,'fold-'+width+'.png'),fullPage:true});
      const checkSize=()=>page.evaluate(()=>[document.documentElement.scrollWidth,document.documentElement.clientWidth]);
      let sizes=await checkSize();
      assert.equal(sizes[0],sizes[1]);
      const frame=async()=>Number(await page.inputValue('#scrub'));
      const digest=()=>page.evaluate(()=>document.querySelector('#view').toDataURL().slice(-4096));
      const peak=await frame(),before=await digest();
      assert.ok(peak>25&&peak<650);
      await page.click('#angle');
      assert.notEqual(await digest(),before);
      await page.click('#angle');
      assert.equal(await digest(),before);
      for(const key of ['direct','stale','frozen','clock','live']){
        await page.click('[data-key="'+key+'"]');
        assert.equal(await frame(),peak);
        assert.equal(await page.getAttribute('[aria-pressed=true]','data-key'),key);
        assert.equal(await page.getAttribute('.result.current','data-row'),key);
        const result=await page.locator(".result.current b").innerText();
        assert.equal(result,['direct','stale'].includes(key)?'0 / 32':'32 / 32');
        sizes=await checkSize();
        assert.equal(sizes[0],sizes[1]);
        const n=await page.evaluate(async()=>{
          const scene=data[active];
          if(scene.xyz.length!==scene.frames*scene.pointsPerFrame*3)throw Error("wrong trajectory length");
          for(const im of scene.images.flat()){
            const img=new Image();
            img.src='data:image/webp;base64,'+im;
            await img.decode();
            if(img.naturalWidth!==320||img.naturalHeight!==240)throw Error("wrong sensor resolution");
          }
          return scene.images.flat().length;
        });
        assert.equal(n,52);
      }
      await page.locator("#events button").nth(1).click();
      assert.equal(await frame(),25);
      assert.match(await page.textContent('#phase'),/30 mm/);
      assert.match(await page.textContent('#query'),/25 帧/);
      await page.click('#prev');
      assert.equal(await frame(),24);
      assert.match(await page.textContent('#query'),/ 0 帧/);
      await page.click('#next');
      assert.equal(await frame(),25);
      await page.click('#speed');
      await page.click('#play');
      await page.waitForFunction(()=>Number(document.getElementById('scrub').value)>30);
      await page.click('#play');
      await page.locator("#events button").nth(2).click();
      assert.equal(await page.locator('.state.on').count(),2);
      await page.locator("#events button").last().click();
      assert.equal(await frame(),680);
      assert.equal(await page.locator('.state.on').count(),0);
      assert.match(await page.textContent('#phase'),/释放/);
      assert.match(await page.textContent('#query'),/625 帧/);
      if(out&&width===1280)await page.screenshot({path:join(out,'fold-end.png')});
      await page.click('[data-key=direct]');
      assert.ok(await page.locator("#events button").nth(2).isDisabled());
      await page.locator('#scrub').press('Home');
      assert.equal(await frame(),0);
      assert.deepEqual(errors,[]);
      console.log(width,'px · 5 modes · 260 wrist frames · seek / play / camera / metrics passed');
      await page.close();
    }
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
