// Actual TV menu script, simulated timers and transport. No browser or network.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const elements = {}, played = [];
const get = id => elements[id] ||= {removeAttribute() {}, classList:{toggle() {}}};
let visit, pick, opens = 0, poll, ticket = 'old', seq = 7, play;
const tick = () => new Promise(resolve => setImmediate(resolve));
const window = {KevFlixHistory:{visible:()=>false,open:fn=>{opens++;pick=fn;}},addEventListener() {}, KevFlixPlayer:{openYoutube: id => played.push(id)}};
vm.runInNewContext(fs.readFileSync('tv/app/youtube.js', 'utf8'), {
  window, document: {getElementById:get},
  setTimeout() {}, clearTimeout() {}, clearInterval() {},
  setInterval(fn, ms) { if (ms === 1000) poll = fn; },
  fetch: async path => ({ok:true, json:async () => path.endsWith('/open')
    ? {screen_ticket:ticket, play_seq:seq} : {state:'running', play, history_visit:visit}})
});
const menu = window.KevFlixYoutube;
async function open() {
  menu.open();
  await tick();
  get('youtube-screen').onload();
  assert.equal(menu.state(), 'live');
}
(async () => {
  await open();
  menu.exit();
  seq = 0;
  await open();
  visit={seq:1};
  poll(); await tick();
  poll(); await tick();
  assert.equal(opens,1); // Leaving the same native History view must not reopen the panel.
  assert.equal(typeof pick,'function');
  menu.exit();
  visit=null;
  await open();
  play = {seq:1, age:0, video_id:'abcDEF12345'};
  poll(); await tick();
  assert.deepEqual(played, []); // Same ticket, stale selection.
  menu.exit();
  ticket = 'new';
  await open();
  poll(); await tick();
  assert.deepEqual(played, ['abcDEF12345']);
  assert.equal(menu.handingOff(), true);
})().catch(error => {console.error(error); process.exitCode = 1;});
