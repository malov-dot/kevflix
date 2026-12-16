// From the project root run node tests/library.cjs with playwright-core and Chrome available.
// All requests are intercepted. No worker, account or media is accessed.
const { chromium } = require('playwright-core'),
  assert = require('node:assert/strict'),
  path = require('path');
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
(async () => {
  const b = await chromium.launch({
    executablePath: process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe',
    headless: true,
    args: ['--disable-gpu'],
  });
  try {
    let p = await b.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 0.65 });
    let errors = [],
      keys = [],
      pages = [];
    p.on('pageerror', (e) => {
      errors.push(e.message);
      console.error(e.message);
    });
    const films = [
      'A Little Further',
      'A Quiet Shore',
      'Alpine',
      'After the Storm',
      'Above and Beyond',
      'Another Life',
      'Autumn Days',
      'Airship',
      'Arctic',
      'August Moon',
      'Antarctica',
      'Astro',
      'Aurora',
      'A Long Way Home',
    ];
    const item = (i) => ({
      id: String(i + 1),
      title: films[i % films.length] + (i > 13 ? ' ' + i : ''),
      poster: true,
      plex: true,
      playable: true,
      resume: i % 6 === 0 ? 3100 : 0,
      watched: i % 5 === 1,
      duration: 5500,
      type: 'movie',
      year: 2024,
    });
    await p.addInitScript(() => {
      localStorage.setItem('sem-tv-token', 'fake');
    });
    await p.route('**/*', async (route) => {
      const u = new URL(route.request().url()),
        key = u.pathname.replace('/tv-api/', '');
      const send = (v) => route.fulfill({ json: v });
      if (u.pathname.startsWith('/app/')) return route.fulfill({ path: path.resolve('tv' + u.pathname) });
      if (key === 'version') return send({ version: '0.4.75', player_release: 'staged01' });
      if (key === 'settings') return send({ plex_configured: true });
      if (key === 'youtube/status') return send({ enabled: true });
      if (key === 'plex/sections')
        return send([
          { id: '1', title: 'Movies' },
          { id: '2', title: 'TV Shows' },
          { id: '3', title: 'Documentaries' },
        ]);
      if (key === 'plex/continue') return send([0, 6, 12, 18, 24].map(item));
      if (key === 'plex/alphabet')
        return send([...'ABCDEFGHIJKLMNOPQRSTUVWXYZ'].map((label, i) => ({ label, offset: i * 10 })));
      if (key === 'plex/metadata') return send(item(+u.searchParams.get('key') - 1));
      if (key === 'plex/library') {
        let start = +u.searchParams.get('offset');
        pages.push(start);
        if (start) await sleep(180);
        const end = Math.min(300, start + 100);
        return send({
          items: Array.from({ length: end - start }, (_, i) => item(start + i)),
          offset: start,
          next_offset: end,
          total: 300,
          more: end < 300,
          filters: ['genre', 'year', 'collection'],
        });
      }
      if (key === 'plex/poster') {
        const k = +u.searchParams.get('key');
        keys.push(k);
        await sleep(40);
        return route.fulfill({
          contentType: 'image/svg+xml',
          body:
            '<svg xmlns="http://www.w3.org/2000/svg" width="300" height="450"><defs><linearGradient id="a" x2="0.3" y2="1"><stop stop-color="hsl(' +
            k * 53 +
            ',40%,43%)"/><stop offset="100%" stop-color="#101322"/></linearGradient></defs><rect width="300" height="450" fill="url(#a)"/><circle cx="170" cy="130" r="' +
            ((k % 4) * 10 + 48) +
            '" fill="#fbdfb5" opacity=".7"/><path d="M0 250L130 130L240 250L300 180V450H0Z" fill="#151622" opacity=".65"/><text x="150" y="335" font-family="Arial" text-anchor="middle" fill="white" font-size="17">' +
            films[(k - 1) % 14].toUpperCase() +
            '</text></svg>',
        });
      }
      return send({});
    });
    await p.goto('http://kevflix.test/app/index.html');
    p.setDefaultTimeout(4500);
    await p.waitForSelector('#library img[src]');
    await sleep(750);
    const inspect = () =>
      p.evaluate(() => {
        const rect = (s) => document.querySelector(s).getBoundingClientRect(),
          r = rect('#library .poster');
        return {
          w: r.width,
          h: r.height,
          columns: getComputedStyle(document.querySelector('#library')).gridTemplateColumns.split(' ').length,
          active: document.activeElement.dataset.index,
          top: rect('#library').top,
          scroll: document.querySelector('#main').scrollTop,
          loaded: document.querySelectorAll('#library img[src]').length,
          count: document.querySelectorAll('#library .movie').length,
          overflow: document.querySelector('#main').scrollWidth - document.querySelector('#main').clientWidth,
        };
      });
    console.log('start', await inspect(), keys.length);
    if (process.env.KEVFLIX_PREVIEW)
      await p.screenshot({ path: path.join(process.env.KEVFLIX_PREVIEW, 'home.png') });
    assert.equal((await inspect()).active, '0');
    assert.equal(keys.length, 28);
    await p.evaluate(() => {
      window.testFirst = document.querySelector('#library .movie');
    });
    for (let i = 0; i < 12; i++) {
      await p.keyboard.press('ArrowDown');
      await sleep(30);
    }
    await sleep(420);
    assert.equal(new Set(keys.slice(0, 28)).size, 28);
    console.log('append', await inspect(), pages, keys.length);
    assert.equal(
      await p.evaluate(() => window.testFirst === document.querySelector('#library .movie')),
      true,
    );
    assert.equal((await inspect()).active, '84');
    assert.equal((await inspect()).count, 200);
    await p.keyboard.press('Enter');
    await p.waitForSelector('#details:not([hidden])');
    await p.keyboard.press('Escape');
    await sleep(200);
    assert.equal((await inspect()).active, '84');
    for (let i = 0; i < 19; i++) await p.keyboard.press('ArrowDown');
    await sleep(650);
    console.log('fast', await inspect(), pages, keys.length);
    assert.ok(Number((await inspect()).active) >= 200);
    assert.equal((await inspect()).count, 300);
    assert.deepEqual(pages, [0, 100, 200]);
    assert.ok((await inspect()).loaded < 72);
    await p.keyboard.press('ArrowUp');
    await p.waitForTimeout(300);
    await p.evaluate(() => document.querySelector('#alphabet').children[12].click());
    await p.waitForFunction(() => document.querySelector('#library .movie')?.dataset.itemId === '121');
    assert.equal((await inspect()).active, '0');
    for (let width of [1280, 1920, 3840]) {
      await p.setViewportSize({ width, height: (width * 9) / 16 });
      await p.click('#nav-home');
      await sleep(650);
      let g = await inspect();
      console.log(width, g);
      assert.ok(Math.abs(g.h / g.w - 1.5) < 0.01);
      assert.equal(g.overflow, 0);
      assert.equal(g.columns, width === 1280 ? 6 : 7);
    }
    await p.evaluate(() => (document.querySelector('#main').scrollTop = 100000));
    await p.waitForFunction(() => document.querySelectorAll('#library .movie').length === 200);
    await p.keyboard.press('ArrowRight');
    await p.evaluate(() => document.querySelector('#library .movie').focus());
    await p.keyboard.press('ArrowRight');
    await p.waitForFunction(() => document.querySelectorAll('#library img[src]').length >= 20);
    assert.equal((await inspect()).active, '1');
    assert.deepEqual(errors, []);
  } finally {
    await b.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
