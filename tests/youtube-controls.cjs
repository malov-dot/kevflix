// CPU-only regression. Run from project root with playwright-core and Chrome.
// Load the actual TV bundle and intercept every request, including media.
const assert = require('node:assert/strict');
const path = require('node:path');
const { chromium } = require('playwright-core');
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe',
    headless: true, args: ['--disable-gpu', '--disable-background-networking']
  });
  try {
    const p = await browser.newPage({viewport:{width:1920,height:1080}});
    const errors = [], changes = [];
    let status, live = false, resumeAt=0, removed=0, thumbCalls=0;
    p.on('pageerror', e => errors.push(e.message));
    await p.addInitScript(() => {
      localStorage.setItem('sem-tv-token', 'test');
      window.requestAnimationFrame = () => 1; // Remote events still arrive in this TV state.
    });
    await p.route('**/*', async r => {
      const url = new URL(r.request().url());
      if (url.hostname !== 'test.invalid') return r.abort();
      if (url.pathname.startsWith('/app/')) return r.fulfill({path:path.resolve('tv'+url.pathname)});
      const key = url.pathname.slice('/tv-api/'.length);
      const send = json => r.fulfill({json});
      if (key === 'version') return send({version:'0.4.86',player_release:'bundled'});
      if (key === 'settings') return send({plex_configured:false});
      if (key === 'youtube/status') return send({enabled:true});
      if (key === 'youtube/recent') return send([{video_id:'abcDEF12345',position:74.9,duration:130,title:'Тест'}]);
      if (key === 'youtube/history') return send(Array.from({length:100},(_,i)=>({
        video_id:i<26?'abcDEF1234'+String.fromCharCode(65+i):'abcDEF123'+i,position:i?0:74.9,
        duration:130,title:'История '+i,ended:!!i
      })));
      if (key === 'youtube/forget') { removed++;return send({removed:true}); }
      if (key === 'youtube/thumbnail') {
        if(++thumbCalls===1)return r.fulfill({status:503});
        assert.equal(r.request().headers().authorization, 'Bearer test');
        return r.fulfill({status:404});
      }
      if (key === 'youtube/info') return send({captions:[]});
      if (key === 'open') {
        status = {id:live?'live1':'vod1', live, generation:1, title:'Test', duration:130,
          youtube:{id:'abcDEF12345',language:'en',live,dub_default:!live,on_demand:!live},
          ready:false,startable:false,position:0,quality:2160,hdr_mode:'auto',upscale:false,
          surround:'auto',audio_tracks:[],subtitle_tracks:[],subtitles:'off',dub:false};
        return send(status);
      }
      if (key === 'control') {
        const body = r.request().postDataJSON();
        changes.push(body.action);
        if (body.action === 'subtitles') status.subtitles = body.subtitles;
        if (body.action === 'dub') {
          resumeAt=body.position; status.dub = body.enabled; status.generation++;
          status.dub_blocked = body.enabled ? {code:'lease_keystone_unreachable'} : null;
        }
        if (body.action === 'retry_dub') return send({retried:true});
        return send(status);
      }
      if (key === 'heartbeat') return send(status);
      return send([]);
    });
    await p.goto('http://test.invalid/app/index.html');
    const open = () => p.evaluate(()=>window.KevFlixPlayer.openYoutube('abcDEF12345'));
    const key = code => p.evaluate(code=>window.dispatchEvent(new KeyboardEvent('keydown',
      {keyCode:code,which:code,bubbles:true,cancelable:true})),code);
    const snap = () => p.evaluate(()=>window.KevFlixControls.snapshot());
    const visible = () => p.evaluate(()=>{
      const bar = document.querySelector('#skin .sk-bottom'), s = getComputedStyle(bar);
      const button = document.querySelector('#skin [aria-pressed]'), box=button.getBoundingClientRect();
      return s.opacity==='1' && s.visibility==='visible' && box.width>0 && box.bottom<=innerHeight &&
        document.elementFromPoint(box.left+15,box.top+15)===button;
    });
    const recent=p.locator('#youtube-recent-row button');
    await recent.waitFor({state:'visible',timeout:3000});
    assert.match(await recent.textContent(),/Тест.*1:14/);
    await p.locator('#youtube-tile').waitFor({state:'visible',timeout:3000});
    await p.evaluate(()=>document.getElementById('youtube-tile').focus());
    await key(37); await key(13);
    const history=p.locator('#history-grid button');
    await history.first().waitFor({state:'visible',timeout:3000});
    assert.equal(await history.count(),100);
    assert.ok(await history.first().evaluate(card=>
      card.querySelector('span').getBoundingClientRect().bottom<=card.getBoundingClientRect().bottom));
    assert.match(await history.first().textContent(),/История 0.*1:14/);
    assert.match(await history.nth(1).textContent(),/Watch again/);
    await key(38);await key(37);await key(13);await key(13);
    assert.equal(removed,0);
    assert.match(await p.locator('#history-status').textContent(), /Press OK again/);
    await key(10009);
    assert.equal(await p.locator('#youtube-history').isVisible(),true);
    await p.evaluate(()=>{
      window.savedOpen=window.KevFlixPlayer.openYoutube;
      window.KevFlixPlayer.openYoutube=async (id,position)=>{window.selected=[id,position];};
    });
    await key(39);await key(13);
    assert.deepEqual(await p.evaluate(()=>window.selected),['abcDEF1234B',0]);
    await key(13);await history.first().waitFor({state:'visible',timeout:3000});
    await key(13);
    assert.deepEqual(await p.evaluate(()=>window.selected),['abcDEF1234A',74.9]);
    await p.evaluate(()=>{window.KevFlixPlayer.openYoutube=window.savedOpen;});
    await key(13);await history.first().waitFor({state:'visible',timeout:3000});
    await key(39); await key(40); await key(40);
    assert.equal(await history.nth(9).evaluate(b=>document.activeElement===b),true);
    for(let i=0;i<24;i++)await key(40);
    assert.ok(await history.nth(97).evaluate(b=>document.activeElement===b&&b.getBoundingClientRect().bottom<=innerHeight));
    assert.ok(await p.locator('#history-grid img').count()<=20);
    await key(10009);
    assert.equal(await p.locator('#youtube-history').isVisible(),false);
    assert.equal(await p.evaluate(()=>document.activeElement.id),'youtube-history-button');
    await key(39); await key(40);
    assert.equal(await p.evaluate(()=>document.activeElement.parentElement.id),'youtube-recent-row');
    await key(13);
    await p.waitForFunction(()=>!!window.KevFlixPlayerUI.session(),null,{polling:30,timeout:3000});
    assert.equal(resumeAt,74.9);
    assert.deepEqual(changes,['dub']);
    assert.equal(await p.locator('#buffering').isVisible(),false);
    assert.equal(await p.locator('.sk-hold-title').isVisible(),true);
    assert.equal(await visible(),true);
    await p.evaluate(()=>document.getElementById('video').dispatchEvent(new Event('playing')));
    await key(39);
    assert.equal((await snap()).focus,'dub');
    await key(13);
    await p.waitForFunction(()=>window.KevFlixPlayerUI.session().dub===false,null,{polling:30,timeout:3000});
    assert.deepEqual(changes,['dub','dub']);
    assert.equal(await p.locator('.sk-hold-title').isVisible(),false);
    assert.equal(await p.locator('#buffering').isVisible(),true);
    await key(13);
    await p.waitForFunction(()=>window.KevFlixPlayerUI.session().dub===true,null,{polling:30,timeout:3000});
    assert.match(await p.locator('.sk-hint').textContent(), /cannot reach Keystone/);
    await key(39);
    assert.equal((await snap()).focus,'retry');
    await key(13);
    await p.waitForFunction(()=>window.KevFlixControls.snapshot().notice.includes('Retrying'),null,{polling:30,timeout:3000});
    assert.equal(changes.at(-1),'retry_dub');
    // A dubbed movie can lack YouTube text tracks. Navigate with the remote.
    for (let n=0;n<10 && (await snap()).focus!=='captions';n++) await key(39);
    assert.equal((await snap()).focus,'captions');
    await key(13);
    assert.deepEqual((await snap()).menu.rows.map(r=>r.id),['captions:off','captions:dub_gaps','captions:dub']);
    await key(40); await key(13);
    await p.waitForFunction(()=>window.KevFlixPlayerUI.session().subtitles==='dub_gaps',null,{timeout:3000,polling:30});
    await key(13); await key(38); await key(13);
    await p.waitForFunction(()=>window.KevFlixPlayerUI.session().subtitles==='off',null,{timeout:3000,polling:30});
    await key(40); await key(39);
    assert.equal((await snap()).zone,'bar');
    await key(10009);
    assert.equal((await snap()).mode,null);
    await p.setViewportSize({width:1280,height:720});
    // Once playback has started the overlay hides. Even with no rendering
    // callbacks, OK must bring it back without pausing the video.
    await p.evaluate(()=>{
      const v=document.getElementById('video');
      const s={id:'playing',duration:120,position:0,ready:true,startable:true,dub:true,
        youtube:{language:'ru',on_demand:true}};
      window.pauses=0;
      window.KevFlixControls.attach({video:v,session:()=>s,item:()=>null,position:()=>0,
        isPlaying:()=>true,playPause:()=>window.pauses++,onStatus:cb=>window.pushStatus=cb,onMessage:()=>{}});
      const track=document.createElement('track');
      track.kind='subtitles';
      v.appendChild(track);
      const selected={...s,generation:3,subtitles:'dub_gaps',caption_url:'http://test.invalid/movie.vtt?generation=3'};
      window.pushStatus({...selected,ready_through:30});
      window.pushStatus({...selected,ready_through:60});
      window.captionRefresh=track.src;
      v.dispatchEvent(new Event('playing'));
    });
    assert.match(await p.evaluate(()=>window.captionRefresh), /&through=60$/);
    await p.evaluate(()=>document.getElementById('player').hidden=false);
    await p.waitForFunction(()=>!window.KevFlixControls.snapshot().visible,null,{polling:80,timeout:7000});
    assert.equal(await visible(),false);
    await key(13);
    assert.equal(await visible(),true);
    assert.equal(await p.evaluate(()=>window.pauses),0);
    await key(13);
    assert.equal(await p.evaluate(()=>window.pauses),1);
    await p.reload();
    live=true;
    await open();
    assert.equal(await visible(),true);
    assert.equal((await snap()).buttons.find(b=>b.id==='dub').enabled,false);
    await key(39);
    assert.equal((await snap()).focus,'exit');
    await key(13);
    assert.equal((await snap()).mode,null);
    assert.equal(changes.filter(x=>x==='dub').length,3);
    assert.deepEqual(errors,[]);
    console.log('Passed automatic dub, on/off, overlay hit tests, timeline, one-key Back, live exception and exit.');
  } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exitCode=1;});
