// Run the TV's actual gate and end handlers with no browser, network or media.
const assert = require('node:assert/strict');
const vm = require('node:vm');
const src = require('node:fs').readFileSync('tv/app/player.js','utf8');
const listeners = [], calls = [];
const s = {youtube:{}, generation:2, duration:5000, position:2130.1, ready_through:2130};
const ctx = {
  session:s, loadedGeneration:2, wantedPlay:true, loading:false,
  video:{ended:true, addEventListener:(_, fn, capture) => listeners.push({fn, capture})},
  position:()=>s.position, poll:()=>calls.push('poll'), leave:()=>calls.push('leave'),
  bufferView:()=>calls.push('buffer')
};
vm.runInNewContext(src.slice(src.indexOf('var SemBufferGate='),src.indexOf('var bufferGate=')) +
  src.slice(src.indexOf('function atYoutubeEdge()'),src.indexOf('function showControls()')) +
  src.slice(src.indexOf("video.addEventListener('ended'"),src.indexOf("if(window.KevFlixControls&&window.KevFlixControls.attach)")) +
  src.slice(src.indexOf("video.addEventListener('ended',function(){if(session&&session.youtube)"),src.indexOf("video.addEventListener('error',function(){if(session&&!loading)")), ctx);
assert.ok(src.indexOf("video.addEventListener('ended'")<src.indexOf("window.KevFlixControls.attach(window.KevFlixPlayerUI)"));
const gate = ctx.SemBufferGate;
assert.equal(listeners.length,2);
assert.equal(listeners[0].capture,true);
function end() {
  let stopped = false;
  calls.length = 0;
  for (const {fn} of listeners) {
    fn({stopImmediatePropagation:()=>{stopped=true;}});
    if (stopped) break;
  }
  return calls;
}
function heartbeat() {
  return gate.heartbeatState({ended:true, partial:ctx.atYoutubeEdge(), wantedPlay:ctx.wantedPlay, paused:true});
}
assert.equal(heartbeat(),'buffering');
assert.deepEqual(end(),['buffer','poll']);
assert.equal(ctx.wantedPlay,true);
ctx.wantedPlay=false;
assert.equal(heartbeat(),'paused');
assert.deepEqual(end(),['poll']);
ctx.wantedPlay=true;
s.position=4999.95;
s.ready_through=5000;
assert.equal(heartbeat(),'ended');
assert.deepEqual(end(),['leave']);
assert.equal(gate.partialEnd({live:true,youtube:{},duration:5000},2130),false);
assert.equal(gate.partialEnd({duration:5000},2130),false);
assert.equal(gate.partialEnd({youtube:{},duration:5000,ready_through:5000,segment_seconds:5},4998),false);
assert.equal(gate.partialEnd({youtube:{},duration:5000,ready_through:4995,segment_seconds:5},4995),true);

// A growing playlist needs no reload while waiting, or after a brief gap.
// Only a sustained stall with playable lead gets the existing decoder retry.
let now = 0;
const reloads = [];
Object.assign(ctx, {Date:{now:()=>now}, bufferGate:gate.create(), pictureReported:true,
  playerMessage() {}, reportFailure() {}, loadStream:()=>reloads.push(ctx.desiredPosition)});
Object.assign(s, {position:2130.1, ready_through:2130, ready:true, startable:false,
  segment_seconds:5, buffer_required_seconds:20});
Object.assign(ctx.video,{currentTime:90.1, paused:true});
vm.runInNewContext(src.slice(src.indexOf('var SemProofDecoder='),src.indexOf('var SemJoinWatch=')) +
  src.slice(src.indexOf('var STALL_MS='),src.indexOf('async function loadStream(')), ctx);
ctx.proofDecoder = ctx.SemProofDecoder.create(ctx.video,null);
ctx.checkStall();
now=30000; ctx.checkStall();
s.ready_through=2160; s.startable=true;
ctx.wantedPlay=false;
now=60000; ctx.checkStall();
ctx.wantedPlay=true;
now=90000; ctx.checkStall();
now=104999; ctx.checkStall();
assert.deepEqual(reloads,[]);
now=105001; ctx.checkStall();
assert.deepEqual(reloads,[2130.1]);

// A non-ended decoder can also freeze inside a continuous buffered range.
// Try a tiny seek first. Keep the actual playhead when rebuilding HLS.
const seeks=[];
Object.assign(s,{id:'movie',base:1100,position:1162.86,ready_through:1192.86,paused_intent:false});
Object.assign(ctx,{loadedGeneration:s.generation,desiredPosition:s.base,switchedEngine:false,
  change:(action,p)=>seeks.push([action,p.position]),progressMark:null});
Object.assign(ctx.video,{currentTime:62.86,ended:false,paused:false,seeking:false,
  buffered:{length:1,start:()=>40,end:()=>92}});
ctx.proofDecoder.engine=()=> 'hls.js';
now=110000;ctx.checkStall();
now+=2000;ctx.checkStall();
assert.ok(Math.abs(ctx.video.currentTime-63)<.001);
assert.equal(reloads.length,1);
s.position=1163;
now+=2000;ctx.checkStall();
now+=4000;ctx.checkStall();
assert.equal(reloads.length,2);
assert.equal(reloads[1],1163);
assert.equal(ctx.loadedGeneration,0);
assert.equal(ctx.restartYoutube(1163),true);
assert.equal(ctx.restartYoutube(1163),false);
assert.deepEqual(seeks,[['seek',1163]]);
ctx.wantedPlay=false;
assert.equal(ctx.restartYoutube(1300),false);
s.paused_intent=true;
ctx.wantedPlay=true;
assert.equal(ctx.restartYoutube(1300),false);
vm.runInContext(src.slice(src.indexOf('async function playPause()'),src.indexOf('function tell(path,body)')),ctx);
const intents=[];
Object.assign(ctx,{operation:4,reportedError:'decode',loading:false,api:async(_,body)=>intents.push(body.action)});
(async()=>{
  await ctx.playPause();
  assert.deepEqual(intents,['play']);
  assert.deepEqual(seeks[1],['seek',1163]);
})().catch(e=>{console.error(e);process.exitCode=1;});
