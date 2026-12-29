// Offline integration check for the published local data viewer.
'use strict'
const { chromium } = require('playwright')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const { resolve } = require('node:path')
const { pathToFileURL } = require('node:url')
const { createHash } = require('node:crypto')

async function run() {
  const html = resolve(process.argv[2])
  const proof = resolve(process.argv[3])
  const preview = process.argv[4] === '--preview'
  const browser = await chromium.launch({
    headless: true, executablePath: process.env.PLAYWRIGHT_EXE, args: ['--disable-gpu']
  })
  try {
    const ctx = await browser.newContext({offline:true,viewport:{width:1180,height:980}})
    const page = await ctx.newPage()
    const errors = [], requests = []
    page.on('pageerror',x=>errors.push(x.message))
    page.on('console',x=>{if (x.type()==='error') errors.push(x.text())})
    page.on('request',r=>{if (!r.url().startsWith('file:')) requests.push(r.url().slice(0,60))})
    await page.goto(pathToFileURL(html).href)
    const ready = async id => {
      await page.waitForFunction(id=>!document.getElementById(id).hidden||!document.getElementById('warning').hidden,id,{timeout:8000})
      assert.equal(await page.locator('#warning').isVisible(),false,errors.join(' | '))
    }
    const click = id => page.locator('#'+id).click()
    const select = async (id,v,section) => {
      await page.locator('#'+id).selectOption(v)
      await ready(section)
    }
    const size = async (width,section) => {
      await page.setViewportSize({width,height:980})
      await page.emulateMedia({colorScheme:width<600?'dark':'light'})
      await page.waitForFunction(id=>{
        const c=document.getElementById(id)
        return c.width===c.clientWidth
      },section==='simulation'?'dotA':'curves')
      const extent=await page.evaluate(()=>[document.documentElement.clientWidth,document.documentElement.scrollWidth])
      assert.equal(extent[0],extent[1],'unexpected horizontal overflow')
      return extent[1]
    }
    const action = () => page.locator('#time').innerText()
    await ready('simulation')
    assert.match(await page.locator('#verdictB').innerText(),/严格通过/)
    assert.match(await page.locator('#verdictA').innerText(),/未双抓/)
    const first=await action()
    await click('next')
    assert.notEqual(await action(),first)
    await click('prev')
    assert.equal(await action(),first)
    const top=await page.locator('#dotA').evaluate(c=>c.toDataURL())
    await click('side')
    assert.notEqual(await page.locator('#dotA').evaluate(c=>c.toDataURL()),top)
    await click('top')
    await click('play')
    await page.waitForFunction(v=>document.getElementById('time').textContent!==v,first,{timeout:5000})
    await click('play')
    assert.equal(await page.locator('#play').innerText(),'播放')
    await page.locator('#jumps button').last().click()
    assert.match(await action(),/^680 /)
    assert.ok(await page.locator('#next').isDisabled())
    const widths=[320,390,740,1024,1440]
    for(const w of widths) await size(w,'simulation')
    const groups=preview?['M','N']:['M','N','O','P','HO','HP']
    const scenes={}
    let trajectories=0
    for(const group of groups) {
      await select('group',group,'simulation')
      for(const layout of ['vary','large']) {
        await select('layout',layout,'simulation')
        const expected=group.length===2?10:'MN'.includes(group)?15:9
        const key=group+'-'+layout
        await select('row','15','simulation')
        await select('row','0','simulation')
        const count=await page.evaluate(()=>{
          if (sim.layout!==val('layout')||!val('group').endsWith(sim.group)||sim.trials.length!==16) throw Error('scene source')
          let n=0
          for (const trial of sim.trials) {
            const f=trial.steps
            if(f[0]!==0||f.at(-1)!==680||!f.includes(25)||f.some((v,j)=>j>0&&v<=f[j-1]))throw Error('bad timeline')
            for(const k of sim.cases) {
              const item=trial.v[k]
              if(item.data.length!==f.length||item.data.some(a=>a.length!==85))throw Error('frame payload')
              if(item.at!=null&&!f.includes(item.at))throw Error('handover missing')
              for(const v of [item.both_at,item.release_at,item.left_open,item.right_close])if(v!=null&&!f.includes(v))throw Error('missing event')
              const pair=item.data.findIndex(a=>a[1]===3)
              if((pair===-1?null:f[pair])!==item.both_at)throw Error('wrong pair')
              n++
            }
          }
          return n
        })
        assert.equal(count,expected*16)
        assert.equal(await page.locator('#simTable tbody tr').count(),expected)
        if(group.length===2) {
          await select('a','release.live','simulation')
          await select('b','release.hold','simulation')
          await page.locator('#jumps button').filter({hasText:/交接.*275/}).first().click()
          assert.equal(await page.locator('#labelA .tag').innerText(),'交接帧')
          await click('next')
          assert.equal(await page.locator('#labelB .tag').innerText(),'保持')
          assert.equal(await page.locator('#labelA .tag').innerText(),'模型接管')
        } else {
          await select('a',expected===15?'full.live.30':'full.480.frozen','simulation')
          await select('b',expected===15?'full.frozen.30':'full.240.live','simulation')
          assert.ok((await page.locator('#titleA').innerText()).length>3)
        }
        scenes[key]=count
        trajectories+=count
      }
    }
    assert.equal(trajectories,preview?960:2176)
    await click('toData')
    await ready('offline')
    for(const w of widths)await size(w,'offline')
    const sets=await page.locator('#cohort option').evaluateAll(xs=>xs.map(x=>x.value))
    assert.equal(sets.length,6)
    const offline={}
    let n=0
    for(const set of sets){
      await select('cohort',set,'offline')
      await select('draw','3','offline')
      const count=await page.evaluate(()=>{
        let chunks=0
        const totals=off.modes.map(()=>off.flags.map(()=>0))
        for(const v of Object.values(off.selected)) {
          if(v.length!==off.flags.length) throw Error('missing episode')
          v.forEach((e,j)=>{
            if(e.target[0]!== (j===1?0:13)||e.target.length!==26)throw Error('target alignment')
            e.lines.forEach((lines,i)=>{
              if(lines.length!==4)throw Error('wrong number of draws')
              for(const a of lines){
                if(a.length!==51)throw Error('wrong horizon')
                totals[i][j]+=Number(j===1?a[0]>0&&a[0]<=25:a[0]>=8&&a[0]<=18)
                chunks++
              }
            })
          })
        }
        if(JSON.stringify(totals)!==JSON.stringify(off.counts)||chunks!==off.n)throw Error('unmatched counts')
        return chunks
      })
      offline[set]=count
      n+=count
      const last=await page.locator('#episode option').last().getAttribute('value')
      await select('episode',last,'offline')
      await select('event','early_open','offline')
      if(!set.startsWith('regions'))await select('event','right_close','offline')
      assert.equal(await page.locator('#marks strong').count(),2)
    }
    await select('cohort','contact-fresh','offline')
    await select('event','left_close','offline')
    await select('oa','recorded640','offline')
    await select('ob','replace_target','offline')
    assert.equal(await page.locator('#offTable tr[data-pick="A"] td').nth(3).innerText(),'116')
    assert.equal(await page.locator('#offTable tr[data-pick="B"] td').nth(3).innerText(),'1')
    assert.equal(n,32512)
    await click('toSim')
    await ready('simulation')
    await size(320,'simulation')
    assert.deepEqual(errors,[])
    assert.deepEqual(requests,[])
    const result={sha256:createHash('sha256').update(fs.readFileSync(html)).digest('hex'),
      chrome:browser.version(),offline:true,preview,errors,requests,widths,scenes,trajectories,sets:offline,chunks:n}
    fs.writeFileSync(proof+'.partial',JSON.stringify(result,null,2)+'\n')
    fs.renameSync(proof+'.partial',proof)
    console.log(result)
  }finally{await browser.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1})
