"use strict";
const { chromium } = require("playwright");
const { pathToFileURL } = require("node:url");
const path = require("node:path");
const assert = require("node:assert/strict");
(async () => {
  const url = pathToFileURL(path.join(__dirname, "..", "VLA4090.html")).href;
  const browser = await chromium.launch({headless:true,executablePath:process.env.PLAYWRIGHT_EXE});
  try {
    for (const width of [1280, 768, 390, 320]) {
      const page=await browser.newPage({viewport:{width,height:900},offline:true});
      const errors=[];
      page.on('pageerror',e=>errors.push(String(e)));
      page.on('request',r=>{ if(/^https?:/.test(r.url()))errors.push(r.url()); });
      await page.goto(url);
      await page.waitForFunction(()=>document.querySelector('canvas').getContext('2d').getImageData(50,50,1,1).data[3]===255);
      assert.equal(await page.locator('#errors .row').count(),7);
      assert.equal(await page.locator('#gaps .row').count(),5);
      const pix=()=>page.locator("canvas").evaluateAll(els=>els.map(el=>el.toDataURL()));
      let before=await pix();
      assert.equal(new Set(before).size,3);
      if(process.env.SCREENSHOTS)await page.screenshot({path:path.join(process.env.SCREENSHOTS,'sim'+width+'.png'),fullPage:true});
      for(const key of ['open','left_only','demo','vision']){
        await page.locator('[data-mode='+key+']').click();
        await page.waitForTimeout(80);
        assert.equal(await page.locator('#gaps .sel').getAttribute('data-key'),key);
        assert.equal(await page.locator("#frame").inputValue(),"32");
        assert.notDeepEqual(await pix(),before);
        before=await pix();
        assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
      }
      await page.click('#prev');assert.equal(await page.locator('#frame').inputValue(),'31');
      await page.click('#next');assert.equal(await page.locator('#frame').inputValue(),'32');
      await page.click('#play');
      await page.waitForFunction(()=>document.querySelector('#frame').value==='79',{}, {timeout:6000});
      assert.deepEqual(errors,[]);
      console.log(width,'OK · 4 scenarios, 3 cameras, stepping, play, no overflow, offline');
      await page.close();
    }
  } finally {await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1});
