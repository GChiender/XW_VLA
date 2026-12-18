"use strict";
const {chromium}=require("playwright");
const {pathToFileURL}=require("node:url");
const {join,resolve}=require("node:path");
const assert=require("node:assert/strict");
(async()=>{
  const url=pathToFileURL(process.argv[2]?resolve(process.argv[2]):join(__dirname,"..","FOLD_RECOVERY.html")).href;
  const browser=await chromium.launch({headless:true,executablePath:process.env.PLAYWRIGHT_EXE});
  try{
    const dir=process.env.FOLD_CHECK_DIR;
    for(const width of [1280,768,390,320]){
      const page=await browser.newPage({viewport:{width,height:900},offline:true});
      const errors=[];
      page.on("pageerror",e=>errors.push(String(e)));
      page.on("request",r=>{if(/^https?:/.test(r.url()))errors.push(r.url())});
      await page.goto(url);
      await page.waitForFunction(()=>document.querySelectorAll("#scores tr").length===4);
      const decode=()=>page.evaluate(()=>Promise.all(Array.from(document.images,img=>img.decode())));
      await decode();
      if(dir)await page.screenshot({path:join(dir,'recovery-'+width+'.png'),fullPage:true});
      const checkSize=async()=>{
        const sizes=await page.evaluate(()=>[document.documentElement.scrollWidth,document.documentElement.clientWidth]);
        assert.equal(sizes[0],sizes[1]);
      };
      const step=async()=>Number(await page.inputValue('#seek'));
      const jump=async n=>page.locator('#marks button').nth(n).click();
      const label=id=>page.locator('#'+id).innerText();
      assert.equal(await step(),394);
      const view=()=>page.evaluate(()=>document.querySelector('#one').toDataURL().slice(-4096));
      const old=await view();
      await page.click('#view');
      assert.notEqual(await view(),old);
      await page.click('#view');
      assert.equal(await view(),old);
      for(const [f,mask,pixels] of [['left',[true,false],[51,158]],['right',[false,true],[154,64]],['none',[false,false],[160,165]]]){
        await page.click('[data-f="'+f+'"]');
        await decode();
        assert.equal(await page.getAttribute('nav button[aria-pressed=true]','data-f'),f);
        await checkSize();
        for(let j=0;j<2;j++){
          assert.equal(await label('d'+j),mask[j]?'重新夹取':'保持闭合');
          assert.equal(Number(await label('n'+j)),pixels[j]);
        }
        await jump(2);
        assert.equal(await step(),325);
        assert.match(await label('lpins'),f==='left'?/仅右手/:f==='right'?/仅左手/:/双侧/);
        await page.click('#next');
        assert.equal(await step(),326);
        await page.click('#back');
        assert.equal(await step(),325);
        await jump(3);
        assert.equal(await step(),350);
        assert.match(await label('lpins'),/双侧/);
        await jump(4);
        assert.equal(await step(),394);
        for(const method of ['skip','always','observe']){
          await page.selectOption('#mode',method);
          await checkSize();
          assert.equal(await step(),394);
          assert.equal(await page.locator('#scores tr.focus').count(),2);
          assert.equal(await page.locator('#scores tr').first().locator('td').nth(1).innerText(),'32 / 32');
          const ok=await page.evaluate(()=>pair().every(r=>r.xyz.length===r.frames*r.pointsPerFrame*3));
          assert.ok(ok);
        }
        await jump(5);
        assert.equal(await step(),680);
        assert.match(await label('lpins'),/未夹持/);
        if(f==='left'&&dir&&width===1280)await page.screenshot({path:join(dir,'recovery-end.png')});
      }
      await page.click('#speed');
      await page.click('#play');
      await page.waitForFunction(()=>{let x=Number(document.getElementById('seek').value);return x>0&&x<680});
      await page.click('#play');
      await page.locator('#seek').press('Home');
      assert.equal(await step(),0);
      assert.deepEqual(errors,[]);
      console.log(width,'px · all 12 conditions · wrists / decision / acquisition / playback passed');
      await page.close();
    }
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
