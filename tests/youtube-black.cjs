const assert = require('node:assert/strict');
const fs = require('node:fs'), vm = require('node:vm');
const next = () => new Promise(resolve => setImmediate(resolve));
const elements = {}, get = id => elements[id] ||= {
  removeAttribute() {}, classList:{toggle() {}}, getContext() { return {drawImage() {}}; }
};
let poll, retry, socket, blank = true, opens = 0, keys = 0;
const ack = [];
const listeners={};
const window = {location:{protocol:'http:', host:'example.test'}, addEventListener(name,fn) {listeners[name]=fn;}};
const document = {
  getElementById: get, createElement: () => ({getContext: () => ({
    drawImage() {}, getImageData: () => ({data: [blank ? 0 : 200, 0, 0, 255]})
  })})
};
class WebSocket {
  constructor() { socket = this; }
  send(data) { const m = JSON.parse(data); if (m.t === 'shown') ack.push(m.n); if (m.t === 'key') keys++; }
  close() {}
}
vm.runInNewContext(fs.readFileSync('tv/app/youtube.js', 'utf8'), {
  window, document, WebSocket, Blob, createImageBitmap: async () => ({width:64, height:36, close() {}}),
  setTimeout(fn, ms) { if (ms === 1000 || ms === 2000) retry = fn; }, clearTimeout() {}, clearInterval() {},
  setInterval(fn, ms) { if (ms === 1000 && !poll) poll = fn; },
  fetch: async path => ({ok:true, json:async () => path.endsWith('/open')
    ? {screen_ticket:String(++opens), video:true, menu_socket:true}
    : {state:'stopped'}})
});
const menu = window.KevFlixYoutube;
async function frame(n) {
  const bytes = new Uint8Array(9); bytes[0] = 2; bytes[7] = n;
  socket.onmessage({data:bytes.buffer}); await next();
}
(async () => {
  menu.open(); await next();
  const watch = poll;
  socket.onopen();
  await frame(1);
  assert.deepEqual(ack,[1]);
  assert.equal(menu.state(), 'connecting');
  assert.equal(get('youtube-status').hidden, false);
  blank = false;
  await frame(2);
  assert.equal(menu.state(), 'live');
  assert.deepEqual(ack,[1,2]);
  let shown=false,route=null,selected=null;
  const key=keyCode=>listeners.keydown({keyCode,preventDefault(){},stopImmediatePropagation(){}});
  window.KevFlixHistory={visible:()=>shown,open(fn){shown=true;route=fn;},key(code){selected=code;shown=false;}};
  key(10252);assert.ok(shown&&typeof route==='function');
  key(10009);assert.equal(selected,10009);assert.equal(menu.state(),'live');
  assert.equal(keys,0);
  watch(); await next();
  assert.equal(menu.state(), 'connecting');
  retry(); await next();
  assert.equal(opens, 2);
  socket.onopen(); await frame(3);
  assert.equal(menu.state(), 'live');
  watch(); await next();
  const late = retry;
  menu.exit(); late(); await next();
  assert.equal(opens, 2);
  assert.equal(menu.state(), 'idle');
  assert.equal(keys, 0);
})().catch(error => { console.error(error); process.exitCode = 1; });
