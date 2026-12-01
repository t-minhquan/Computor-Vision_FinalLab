// Connect to an existing local Chrome debugger; never launch or elevate a browser.
const assert = require('node:assert/strict');
const { pathToFileURL } = require('node:url');
const path = require('node:path');

(async () => {
  const port = process.env.FER_CDP_PORT || '9335';
  const pages = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  const ws = new WebSocket(pages.find(page => page.type === 'page').webSocketDebuggerUrl);
  await new Promise(resolve => { ws.onopen = resolve; });
  let id = 0;
  const pending = new Map(), errors = [], requests = [];
  const call = (method, params = {}) => new Promise((resolve, reject) => {
    pending.set(++id, { resolve, reject });
    ws.send(JSON.stringify({ id, method, params }));
  });
  ws.onmessage = ({ data }) => {
    const message = JSON.parse(data);
    if (message.id) {
      const item = pending.get(message.id); pending.delete(message.id);
      message.error ? item.reject(message.error) : item.resolve(message.result);
    }
    if (message.method === 'Runtime.exceptionThrown') errors.push(message.params.exceptionDetails.text);
    if (message.method === 'Network.requestWillBeSent') requests.push(message.params.request.url);
  };
  const evaluate = async expression => {
    const result = await call('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (result.exceptionDetails) throw Error(JSON.stringify(result.exceptionDetails));
    return result.result.value;
  };
  const wait = async expression => assert(await evaluate(`(async()=>{for(let n=0;n<100;n++){if(${expression})return true;await new Promise(r=>setTimeout(r,75));}return false})()`), expression);
  const key = async name => {
    await call('Input.dispatchKeyEvent', { type: 'keyDown', key: name, code: name });
    await call('Input.dispatchKeyEvent', { type: 'keyUp', key: name, code: name });
  };
  try {
    await call('Runtime.enable'); await call('Network.enable');
    await call('Network.setBlockedURLs', { urls: ['http://*', 'https://*'] });
    await call('Page.navigate', { url: pathToFileURL(path.resolve(__dirname, '../docs/fer_lab_slides.html')).href });
    await wait(`document.readyState==='complete' && window.presentation`);
    assert.equal(await evaluate('presentation.slides.length'), 29);
    assert.equal(await evaluate(`document.querySelectorAll('.speaker-notes').length`), 29);
    assert.equal(await evaluate(`document.querySelectorAll('.confusion td').length`), 98);
    assert(await evaluate(`Array.from(document.images).every(image=>image.complete&&image.naturalWidth>0)`));
    for (const [width, height] of [[1920,1080], [1366,768], [390,844], [844,390]]) {
      await call('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: width < 600 });
      for (let index = 0; index < 29; index++) {
        await evaluate(`presentation.go(${index})`);
        const overflow = await evaluate(`(()=>{const s=document.querySelector('.slide.active'),c=s.querySelector('.slide-content'),b=c.querySelector('.body');return {slide:s.dataset.key,content:c.scrollHeight-c.clientHeight,body:b.scrollHeight-b.clientHeight,stage:s.scrollHeight-s.clientHeight,document:document.documentElement.scrollWidth-innerWidth}})()`);
        if (overflow.body > 2) overflow.children = await evaluate(`Array.from(document.querySelector('.slide.active .body').children).map(e=>({tag:e.className,h:e.clientHeight,scroll:e.scrollHeight,bottom:e.getBoundingClientRect().bottom}))`);
        assert(overflow.content <= 2 && overflow.body <= 2 && overflow.stage <= 2 && overflow.document <= 2, JSON.stringify({ width, height, ...overflow }));
      }
    }
    await call('Emulation.setDeviceMetricsOverride', { width: 1366, height: 768, deviceScaleFactor: 1, mobile: false });
    await evaluate('presentation.go(0)');
    await key('ArrowRight');
    assert.equal(await evaluate('presentation.index'), 1);
    assert(await evaluate(`document.activeElement===document.querySelector('.slide.active h2')`));
    await evaluate('presentation.go(NaN)');
    assert.equal(await evaluate('presentation.index'), 1);
    await key('End');
    assert.equal(await evaluate('presentation.index'), 28);
    assert(await evaluate(`document.getElementById('next').disabled`));
    await key('o');
    assert(await evaluate('presentation.dialog.open'));
    assert.equal(await evaluate(`document.querySelectorAll('.overview-grid button').length`), 29);
    await key('ArrowRight');
    assert.equal(await evaluate('presentation.index'), 28);
    await evaluate(`document.querySelectorAll('.overview-grid button')[15].click()`);
    assert.equal(await evaluate('presentation.index'), 15);
    assert.equal(await evaluate('presentation.dialog.open'), false);
    await wait(`document.activeElement===document.querySelector('.slide.active h2')`);
    await evaluate(`document.querySelector('[data-matrix-mode="rate"]').click()`);
    assert.equal(await evaluate(`document.querySelector('[data-count]').textContent`), '54,34%');
    await evaluate(`document.querySelector('.confusion td').focus()`);
    assert(await evaluate(`!document.getElementById('chart-tooltip').hidden&&document.getElementById('chart-tooltip').textContent.includes('670 ảnh')`));
    await evaluate(`document.querySelector('[data-matrix-mode="count"]').click()`);
    assert.equal(await evaluate(`document.querySelector('[data-count]').textContent`), '670');
    await evaluate(`presentation.go(14);document.querySelector('.slide.active svg [data-tip]').focus()`);
    assert(await evaluate(`!document.getElementById('chart-tooltip').hidden`));
    await evaluate(`document.querySelector('.slide.active [data-zoom]').focus()`);
    await key('Enter');
    assert(await evaluate('presentation.dialog.open'));
    const before = await evaluate('presentation.index');
    await key('ArrowRight');
    assert.equal(await evaluate('presentation.index'), before);
    await key('Escape');
    await wait('!presentation.dialog.open');
    await key('n');
    assert.equal(await evaluate('presentation.notes.hidden'), false);
    assert(await evaluate(`document.getElementById('notes-content').textContent.includes('F1')`));
    for (const [width, height] of [[1366,768],[390,844]]) {
      await call('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: width < 600 });
      await evaluate('presentation.resize()');
      assert(await evaluate(`(()=>{const d=document.querySelector('.deck').getBoundingClientRect(),n=presentation.notes.getBoundingClientRect(),c=document.querySelector('.controls').getBoundingClientRect();return d.left>=0&&d.top>=0&&d.bottom<=c.top+1&&(innerWidth>=900?d.right<=n.left+2:d.bottom<=n.top+2)})()`), 'notes overlap slide');
    }
    await key('Escape');
    assert(await evaluate('presentation.notes.hidden'));
    await call('Emulation.setDeviceMetricsOverride', { width: 1366, height: 768, deviceScaleFactor: 1, mobile: false });
    await key('f');
    await wait(`!!document.fullscreenElement || document.getElementById('announcement').textContent.includes('F11')`);
    if (await evaluate('!!document.fullscreenElement')) {
      assert.equal(await evaluate(`document.getElementById('fullscreen').getAttribute('aria-pressed')`), 'true');
      await key('f');
      await wait('!document.fullscreenElement');
    } else {
      assert.equal(await evaluate(`document.getElementById('fullscreen').getAttribute('aria-pressed')`), 'false');
      console.log('Native fullscreen unavailable in this headless browser; F11 recovery message verified.');
    }
    await evaluate(`location.hash='#mask'`); await wait('presentation.index===20');
    await evaluate(`location.hash='#999'`); await wait('presentation.index===0');
    await call('Emulation.setDeviceMetricsOverride', { width: 1920, height: 1142, deviceScaleFactor: 1, mobile: false });
    await evaluate('presentation.go(1)');
    await call('Input.dispatchMouseEvent', { type: 'mouseWheel', x: 900, y: 500, deltaX: 0, deltaY: 150 });
    await wait('presentation.index===2');
    await evaluate('presentation.go(1)');
    await call('Emulation.setTouchEmulationEnabled', { enabled: true });
    await call('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{x:900,y:500}] });
    await call('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: [{x:700,y:500}] });
    await call('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
    assert.equal(await evaluate('presentation.index'), 2);
    await call('Emulation.setEmulatedMedia', { features: [{name:'prefers-reduced-motion',value:'reduce'}] });
    assert.equal(await evaluate(`getComputedStyle(document.querySelector('.slide')).transitionDuration`), '0s');
    await call('Emulation.setEmulatedMedia', { media: 'print' });
    const pdf = await call('Page.printToPDF', { printBackground: true, preferCSSPageSize: true });
    assert.equal((Buffer.from(pdf.data,'base64').toString('latin1').match(/\/Type\s*\/Page\b/g)||[]).length, 29);
    assert(await evaluate(`getComputedStyle(document.querySelector('.speaker-notes')).display==='none'`));
    await call('Emulation.setEmulatedMedia', { media: 'screen', features: [] });
    await evaluate('presentation.go(0)');
    assert.deepEqual(errors, []);
    assert.equal(requests.filter(url => /^https?:/.test(url)).length, 0);
    console.log('PASS: 29 slides; 4 viewports; notes, overview, focus, zoom, matrix, tooltips, keys, touch, wheel, hashes, reduced motion; 29 PDF pages; no JS errors or external requests.');
  } finally { ws.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
