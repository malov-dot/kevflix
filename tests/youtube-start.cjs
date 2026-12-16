// Exercise the TV's actual startup callbacks with no browser, network or media.
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const source = fs.readFileSync(require.resolve('../tv/app/player.js'), 'utf8');
const callbacks = source.slice(source.indexOf('var youtubeOpening=null;'), source.indexOf('// The OK that picked the video'));

async function scenario(early) {
  const requests = [];
  let reply;
  const ctx = {
    token: 'fixture', operation: 1, bufferView() {},
    $: () => ({classList: {add() {}, remove() {}}}),
    fetch: async (path, options) => requests.push([path, JSON.parse(options.body)]),
    api: (action, data) => {
      if (action === 'open') return new Promise(resolve => { reply = resolve; });
      requests.push([action, JSON.parse(JSON.stringify(data))]);
      return Promise.resolve();
    }
  };
  vm.runInNewContext(callbacks, ctx);
  const mine = ctx.youtubeOpening = {cancelled: false, videoId: 'abcDEF12345'};
  const opening = ctx.openYoutubeValue({id: mine.videoId}, 1, mine);
  if (early) ctx.cancelYoutubeOpening();
  reply({id: 'sessionA'});
  if (early) {
    await assert.rejects(opening, /Cancelled/);
    assert.deepEqual(requests, [
      ['/tv-api/youtube/cancel', {video_id: mine.videoId}],
      ['control', {id: 'sessionA', action: 'stop'}]
    ]);
  } else {
    await opening;
    ctx.cancelYoutubeOpening();
    ctx.cancelYoutubeOpening();
    assert.deepEqual(requests, [['/tv-api/control', {id: 'sessionA', action: 'stop'}]]);
  }
}
async function frameCheck() {
  const context = {};
  vm.runInNewContext(source.slice(source.indexOf('var SemTvProbe='), source.indexOf('}());', source.indexOf('var SemTvProbe='))+5),context);
  const probe = context.SemTvProbe;
  class Source {
    static isTypeSupported() { return true; }
    addSourceBuffer() { return {}; }
  }
  for (const [frames,decoded,expected] of [[0,0,false],[20,0,false],[120,0,true],[0,119,true]]) {
    let callback, cancelled = false;
    const video = {
      videoWidth:1920,videoHeight:1080,currentTime:0,webkitDecodedFrameCount:decoded,
      getVideoPlaybackQuality:()=>({totalVideoFrames:0,droppedVideoFrames:0}),
      requestVideoFrameCallback: fn => {callback=fn;return 1;},
      cancelVideoFrameCallback: () => {cancelled=true;}
    };
    const runner = probe.create({
      MediaSource:Source,createVideo:()=>video,createUrl:()=>'',waitOpen(){},fetchClip(){},
      append(){},play(){},dispose(){},now:()=>1000*video.currentTime,
      sleep(){if(frames){callback(0,{presentedFrames:1});callback(2000,{presentedFrames:frames});}video.currentTime=2;}
    });
    const r = await runner.playClip({name:'av1_1080p60',fps:60});
    assert.equal(r.played,expected);
    assert.equal(cancelled,true);
    assert.equal(probe.summarize([r]).env_frames,'presented-v1');
  }
}
Promise.all([scenario(true),scenario(false),frameCheck()]).then(() => console.log('TV Back and frame checks passed.'));
