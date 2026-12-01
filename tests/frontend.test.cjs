const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const vm = require("node:vm");

const script = readFileSync(join(__dirname, "../src/api/static/app.js"), "utf8");

test("all seven results use their own SVG and clear it with the previous result", async () => {
  const expected = { neutral: "Bình thường", happiness: "Vui vẻ", sadness: "Buồn bã", surprise: "Ngạc nhiên", anger: "Giận dữ", disgust: "Ghê tởm", fear: "Sợ hãi" };
  const ui = await setup();
  for (const [key, label] of Object.entries(expected)) {
    await ui.select();
    ui.reply.body = { emotion: key };
    await ui.get("upload-form").fire("submit");
    assert.equal(ui.get("emotion").textContent, label);
    assert.equal(ui.get("emotion-icon").src, `/static/assets/${key}.svg`);
    assert.equal(ui.get("emotion-icon").hidden, false);
    assert.equal(ui.get("latency-row").hidden, true);
    assert.equal(ui.get("box-row").hidden, true);
    ui.get("cropped-faces").fire("change");
    assert.equal(ui.get("emotion-icon").hidden, true);
    assert.equal(ui.get("emotion-icon").src, undefined);
  }
  ui.reply.body = { emotion: "../unknown" };
  await ui.get("upload-form").fire("submit");
  assert.equal(ui.get("emotion").textContent, "../unknown");
  assert.equal(ui.get("emotion-icon").hidden, true);
  assert.equal(ui.get("emotion-icon").src, undefined);
});

async function setup({ ready = true, offline = false, withTabs = false } = {}) {
  const elements = new Map();
  const calls = [];
  const images = { width: 640, height: 480, closed: 0, draws: [], blobSize: 500, fail: false };
  const camera = { stops: 0, calls: 0 };
  const lifecycle = {};
  const clock = { now: 0, nextId: 0, timers: new Map() };
  let nodeId = 0;
  const reply = { status: 200, body: { emotion: "happiness", latency_ms: 12,
    face_box: { x: 1, y: 2, width: 100, height: 120 } } };
  function get(id) {
    if (!elements.has(id)) elements.set(id, {
      id, hidden: ["preview", "result", "error", "camera-panel", "camera-page", "data-page", "evaluation-page"].includes(id), disabled: false,
      textContent: "", dataset: {}, files: [], listeners: {}, children: [],
      addEventListener(name, callback) { this.listeners[name] = callback; },
      setAttribute(name, value) { this[name] = value; },
      getAttribute(name) { return this[name]; },
      appendChild(child) { child.parentElement = this; this.children.push(child); },
      replaceChildren(...children) { this.children = children; children.forEach(child => { child.parentElement = this; }); },
      querySelector() { return get(`${id}-retry`); },
      click() { return this.listeners.click?.({ preventDefault() {} }); },
      removeAttribute(name) { delete this[name]; },
      focus() {},
      videoWidth: 1280, videoHeight: 720, readyState: 4, play: async () => {},
      fire(name, event = {}) { return this.listeners[name]({ preventDefault() {}, ...event }); },
    });
    return elements.get(id);
  }
  const context = {
    document: { getElementById: get, addEventListener(name, fn) { lifecycle[name] = fn; },
      createElement(tag) {
        if (tag !== "canvas") return get(`generated-${tag}-${++nodeId}`);
        const canvas = { getContext: () => ({ fillRect() {}, drawImage() { images.draws.push([canvas.width, canvas.height]); } }),
          toBlob(fn) { fn(images.encodeFail ? null : new Blob([new Uint8Array(images.blobSize)], { type: "image/jpeg" })); } };
        return canvas;
      } },
    window: { addEventListener(name, fn) { lifecycle[name] = fn; } },
    navigator: { mediaDevices: { async getUserMedia(options) {
      camera.calls += 1;
      camera.options = options;
      if (camera.error) throw camera.error;
      if (camera.wait) return camera.wait;
      return { getTracks: () => [{ stop() { camera.stops += 1; } }] };
    } } },
    createImageBitmap: async () => {
      if (images.fail) throw new Error("decode");
      if (images.wait) return images.wait;
      return { width: images.width, height: images.height, close() { images.closed += 1; } };
    },
    File, Blob, FormData, AbortSignal, AbortController,
    performance: { now: () => clock.now },
    setTimeout(fn, delay) { const id = ++clock.nextId; clock.timers.set(id, { fn, at: clock.now + delay }); return id; },
    clearTimeout(id) { clock.timers.delete(id); },
    URL: { createObjectURL: () => "blob:test", revokeObjectURL() {} },
    fetch: async (url, options) => {
      calls.push({ url, options });
      if (offline || reply.networkError) throw new Error("offline");
      if (url === "/health") return { ok: true, json: async () => ({ model_ready: ready }) };
      if (reply.error) throw reply.error;
      if (reply.wait) await reply.wait;
      return { ok: reply.status === 200, status: reply.status, text: async () => reply.text ?? JSON.stringify(reply.body) };
    },
  };
  vm.runInNewContext(script, context);
  if (withTabs) {
    const tabs = ["predict", "camera", "data", "evaluation"].map(name => {
      const tab = get(`${name}-tab`);
      tab.setAttribute("aria-controls", `${name}-page`);
      return tab;
    });
    context.document.querySelectorAll = () => tabs;
    vm.runInNewContext(readFileSync(join(__dirname, "../src/api/static/evidence.js"), "utf8"), context);
  }
  await new Promise(setImmediate);
  function select(type = "image/png", bytes = "image data") {
    get("image-file").files = [new File([bytes], "face.png", { type })];
    return get("image-file").fire("change");
  }
  async function nextTimer() {
    const [id, timer] = [...clock.timers].sort((a, b) => a[1].at - b[1].at)[0];
    clock.timers.delete(id);
    clock.now = Math.max(clock.now, timer.at);
    return timer.fn();
  }
  return { get, calls, reply, select, images, camera, lifecycle, context, clock, nextTimer };
}

test("missing model allows preview but disables prediction", async () => {
  const ui = await setup({ ready: false });
  await ui.select();
  assert.equal(ui.get("model-status").dataset.state, "missing");
  assert.equal(ui.get("preview").hidden, false);
  assert.equal(ui.get("predict").disabled, true);
  await ui.get("upload-form").fire("submit");
  assert.equal(ui.calls.length, 1);
});

function analysisReply({ baseline = true, emotion = "sadness", skipped = false } = {}) {
  return {
    face_box: { x: 1, y: 2, width: 100, height: 120 }, input_mode: "cropped_faces",
    feature_type: skipped ? "lbp_raw" : "lbp", preparation_ms: 3, total_ms: 90,
    main_result: { feature_type: "lbp", emotion: "happiness", latency_ms: 12 },
    baseline_result: { feature_type: "hog", available: baseline, emotion, latency_ms: 10, error: "Baseline unavailable" },
    stages: ["gray", "gamma", "dog", "contrast", "lbp"].map(id => ({
      id, title: id, description: `Step ${id}`, applied: !skipped || ["gray", "lbp"].includes(id),
      image: "data:image/png;base64,aGVsbG8=",
    })),
  };
}

test("analysis shows the actual stages and compares both models without claiming a winner", async () => {
  const ui = await setup();
  await ui.select();
  ui.get("cropped-faces").checked = true;
  ui.reply.body = analysisReply();
  const pending = ui.get("analyze").fire("click");
  assert.equal(ui.get("analyze").disabled, true);
  assert.equal(ui.get("analyze").textContent, "Đang phân tích…");
  await pending;
  assert.equal(ui.calls.at(-1).url, "/api/v1/analyze?cropped_faces=true");
  assert.equal(ui.calls.at(-1).options.body.get("file").name, "face.png");
  assert.equal(ui.get("analysis-panel").hidden, false);
  assert.equal(ui.get("analysis-stages").children.length, 5);
  assert.equal(ui.get("analysis-main-emotion").textContent, "Vui vẻ");
  assert.equal(ui.get("analysis-hog-emotion").textContent, "Buồn bã");
  assert.match(ui.get("analysis-comparison-note").textContent, /khác nhau/);
  assert.equal(ui.get("analysis-main-time").textContent, "12 ms");
  assert.equal(ui.get("latency").textContent, "15 ms");
  assert.equal(ui.get("analyze").disabled, false);
});

test("analysis handles unavailable HOG, agreeing models and bypassed preprocessing", async () => {
  for (const options of [{ baseline: false }, { emotion: "happiness" }, { skipped: true }]) {
    const ui = await setup();
    await ui.select();
    ui.reply.body = analysisReply(options);
    await ui.get("analyze").fire("click");
    assert.equal(ui.get("analysis-panel").hidden, false);
    if (options.baseline === false) assert.equal(ui.get("analysis-hog-emotion").textContent, "Không khả dụng");
    if (options.emotion) assert.match(ui.get("analysis-comparison-note").textContent, /không xác nhận/);
    if (options.skipped) {
      assert.match(ui.get("analysis-main-name").textContent, /Ảnh xám thô/);
      assert.equal(ui.get("analysis-stages").children[1].children[1].textContent, "Bước không áp dụng");
    }
  }
});

test("changing image or camera tab cancels analysis and rejects stale responses", async () => {
  for (const action of ["image", "mode", "clear", "camera"]) {
    const ui = await setup({ withTabs: true });
    await ui.select();
    let release;
    ui.reply.wait = new Promise(resolve => { release = resolve; });
    const pending = ui.get("analyze").fire("click");
    const signal = ui.calls.at(-1).options.signal;
    if (action === "image") await ui.select();
    if (action === "mode") ui.get("cropped-faces").fire("change");
    if (action === "clear") ui.get("clear").fire("click");
    if (action === "camera") ui.get("camera-tab").fire("click");
    assert.equal(signal.aborted, true);
    ui.reply.body = analysisReply();
    release();
    await pending;
    assert.equal(ui.get("analysis-panel").hidden, true);
    assert.equal(ui.get("analysis-stages").children.length, 0);
  }
});

test("analysis rejects invalid response images and allows retry after server errors", async () => {
  for (const failure of ["stage", 422, 503]) {
    const ui = await setup();
    await ui.select();
    ui.reply.body = analysisReply();
    if (failure === "stage") ui.reply.body.stages[0].image = "javascript:alert(1)";
    else { ui.reply.status = failure; ui.reply.body = { detail: "Expected exactly one face; found 0." }; }
    await ui.get("analyze").fire("click");
    assert.equal(ui.get("analysis-panel").hidden, true);
    assert.equal(ui.get("error").hidden, false);
    assert.equal(ui.get("analyze").disabled, failure === 503);
  }
});

test("upload uses FormData and displays the backend result", async () => {
  const ui = await setup();
  await ui.select();
  assert.equal(ui.get("predict").disabled, false);
  const pending = ui.get("upload-form").fire("submit");
  assert.equal(ui.get("image-file").disabled, false);
  assert.equal(ui.get("predict").disabled, true);
  await pending;
  const request = ui.calls.at(-1);
  assert.equal(request.url, "/api/v1/predict");
  assert.equal(request.options.method, "POST");
  assert.equal(request.options.body.get("file").name, "face.png");
  assert.equal(ui.get("result").hidden, false);
  assert.equal(ui.get("emotion-label").textContent, "happiness");
  assert.equal(ui.get("latency").textContent, "12 ms");
  assert.equal(ui.get("face-box").textContent, "1, 2, 100, 120");
  assert.equal(ui.get("predict").disabled, false);
  await ui.select();
  assert.equal(ui.get("result").hidden, true);
});

test("invalid type, oversize and unreadable preview prevent submission", async () => {
  const ui = await setup();
  await ui.select("text/plain");
  assert.equal(ui.get("error").hidden, false);
  assert.equal(ui.get("predict").disabled, true);
  await ui.select("image/png", new Uint8Array(30 * 1024 * 1024 + 1));
  assert.equal(ui.get("predict").disabled, true);
  await ui.select();
  ui.get("preview").fire("error");
  assert.equal(ui.get("predict").disabled, true);
});

test("server rejection resets busy state and missing model disables retries", async () => {
  for (const status of [413, 422, 503]) {
    const ui = await setup();
    await ui.select();
    ui.reply.status = status;
    ui.reply.body = { detail: "Expected exactly one face; found 0." };
    await ui.get("upload-form").fire("submit");
    assert.equal(ui.get("error").hidden, false);
    assert.equal(ui.get("result").hidden, true);
    assert.equal(ui.get("image-file").disabled, false);
    assert.equal(ui.get("predict").disabled, status === 503);
  }
});

test("network errors show an error and keep the interface usable", async () => {
  const offline = await setup({ offline: true });
  assert.equal(offline.get("model-status").dataset.state, "offline");
  const ui = await setup();
  await ui.select();
  ui.reply.networkError = true;
  await ui.get("upload-form").fire("submit");
  assert.equal(ui.get("error").hidden, false);
  assert.equal(ui.get("image-file").disabled, false);
  assert.equal(ui.get("predict").disabled, false);
});

test("cropped face mode is explicit and changing mode clears the previous result", async () => {
  const ui = await setup();
  await ui.select();
  await ui.get("upload-form").fire("submit");
  assert.equal(ui.calls.at(-1).url, "/api/v1/predict");
  ui.get("cropped-faces").checked = true;
  ui.get("cropped-faces").fire("change");
  assert.equal(ui.get("result").hidden, true);
  const pending = ui.get("upload-form").fire("submit");
  assert.equal(ui.get("cropped-faces").disabled, false);
  await pending;
  assert.equal(ui.calls.at(-1).url, "/api/v1/predict?cropped_faces=true");
  assert.equal(ui.get("cropped-faces").disabled, false);
  assert.equal(ui.get("result").hidden, false);
});

test("backend error details survive with Vietnamese recovery guidance", async () => {
  for (const detail of ["Expected exactly one face; found 0.", "Invalid image data.", [{ loc: ["body", "file"], msg: "Field required" }]]) {
    const ui = await setup();
    await ui.select();
    ui.reply.status = 422;
    ui.reply.body = { detail };
    await ui.get("upload-form").fire("submit");
    assert.ok(ui.get("error").textContent.includes(typeof detail === "string" ? detail : JSON.stringify(detail)));
    assert.equal(ui.get("error-hint").hidden, false);
    assert.equal(ui.get("predict").disabled, false);
  }
});

test("absent metrics stay hidden and non-JSON failures can be retried", async () => {
  const ui = await setup();
  await ui.select();
  ui.reply.body = { emotion: "neutral" };
  await ui.get("upload-form").fire("submit");
  assert.equal(ui.get("emotion").textContent, "Bình thường");
  assert.equal(ui.get("latency-row").hidden, true);
  assert.equal(ui.get("box-row").hidden, true);
  ui.reply.status = 502;
  ui.reply.text = "Bad Gateway";
  await ui.get("upload-form").fire("submit");
  assert.match(ui.get("error").textContent, /502.*Bad Gateway/);
  assert.equal(ui.get("predict").disabled, false);
});

test("changing image, mode or clearing cancels stale results, including failures", async () => {
  for (const change of ["image", "mode", "clear"]) {
    for (const status of [200, 422]) {
      const ui = await setup();
      await ui.select();
      let release;
      ui.reply.wait = new Promise(resolve => { release = resolve; });
      const old = ui.get("upload-form").fire("submit");
      const signal = ui.calls.at(-1).options.signal;
      if (change === "image") await ui.select();
      if (change === "mode") ui.get("cropped-faces").fire("change");
      if (change === "clear") ui.get("clear").fire("click");
      assert.equal(signal.aborted, true);
      assert.equal(ui.get("result-panel")["aria-busy"], "false");
      ui.reply.status = status;
      release();
      await old;
      assert.equal(ui.get("result").hidden, true);
      assert.equal(ui.get("error").hidden, true);
      assert.equal(ui.get("predict").disabled, change === "clear");
    }
  }
});

test("drop selects one file and rejects multiple; clear restores initial state", async () => {
  const ui = await setup();
  const file = new File(["image"], "dropped.png", { type: "image/png" });
  await ui.get("drop-zone").fire("drop", { dataTransfer: { files: [file] } });
  assert.equal(ui.get("preview").hidden, false);
  assert.equal(ui.get("file-name").textContent, "dropped.png");
  await ui.get("upload-form").fire("submit");
  assert.equal(ui.calls.at(-1).options.body.get("file").name, "dropped.png");
  ui.get("clear").fire("click");
  assert.equal(ui.get("preview").hidden, true);
  assert.equal(ui.get("placeholder").hidden, false);
  assert.equal(ui.get("predict").disabled, true);
  await ui.get("drop-zone").fire("drop", { dataTransfer: { files: [file, file] } });
  assert.equal(ui.get("predict").disabled, true);
  assert.equal(ui.get("error").hidden, false);
});

test("an old response cannot unlock or overwrite a newer prediction", async () => {
  const ui = await setup();
  await ui.select();
  let releaseOld, releaseNew;
  ui.reply.wait = new Promise(resolve => { releaseOld = resolve; });
  const old = ui.get("upload-form").fire("submit");
  await ui.select();
  ui.reply.wait = new Promise(resolve => { releaseNew = resolve; });
  const current = ui.get("upload-form").fire("submit");
  releaseOld();
  await old;
  assert.equal(ui.get("predict").disabled, true);
  assert.equal(ui.get("result").hidden, true);
  releaseNew();
  await current;
  assert.equal(ui.get("predict").disabled, false);
  assert.equal(ui.get("result").hidden, false);
});

test("large images resize with their aspect ratio and upload the prepared preview file", async () => {
  for (const [width, height, expected] of [[6000, 4000, [1920, 1280]], [3000, 6000, [960, 1920]]]) {
    const ui = await setup();
    Object.assign(ui.images, { width, height });
    await ui.select("image/png", new Uint8Array(6 * 1024 * 1024));
    assert.deepEqual(ui.images.draws, [expected]);
    assert.equal(ui.images.closed, 1);
    assert.match(ui.get("image-status").textContent, new RegExp(expected.join(" × ")));
    await ui.get("upload-form").fire("submit");
    const file = ui.calls.at(-1).options.body.get("file");
    assert.equal(file.type, "image/jpeg");
    assert.equal(file.name, "face.jpg");
    assert.ok(file.size <= 5 * 1024 * 1024);
  }
});

test("small PNG pixels are preserved and JPEG orientation is normalized without upscaling", async () => {
  const ui = await setup();
  await ui.select();
  assert.deepEqual(ui.images.draws, []);
  await ui.select("image/jpeg");
  assert.deepEqual(ui.images.draws, [[640, 480]]);
});

test("decode and encoding failures prevent uploading", async () => {
  for (const failure of ["fail", "encodeFail"]) {
    const ui = await setup();
    ui.images[failure] = true;
    await ui.select("image/jpeg");
    assert.equal(ui.get("predict").disabled, true);
    assert.equal(ui.get("error").hidden, false);
    await ui.get("upload-form").fire("submit");
    assert.equal(ui.calls.length, 1);
  }
});

test("an image still decoding cannot overwrite a new image or restore a cleared image", async () => {
  for (const action of ["clear", "replace", "camera"]) {
    const ui = await setup();
    let release;
    ui.images.wait = new Promise(resolve => { release = resolve; });
    const pending = ui.select();
    assert.equal(ui.get("predict").disabled, true);
    if (action === "clear") ui.get("clear").fire("click");
    if (action === "camera") await ui.get("open-camera").fire("click");
    if (action === "replace") {
      ui.images.wait = null;
      ui.images.width = 320;
      await ui.select();
    }
    release({ width: 6000, height: 4000, close() {} });
    await pending;
    assert.equal(ui.get("preview").hidden, action !== "replace");
    assert.equal(ui.get("predict").disabled, action !== "replace");
    if (action === "replace") assert.match(ui.get("image-status").textContent, /320 × 480/);
  }
});

test("camera capture stops the stream, selects normal face mode and waits for explicit prediction", async () => {
  const ui = await setup();
  ui.get("cropped-faces").checked = true;
  await ui.get("open-camera").fire("click");
  assert.equal(ui.camera.options.audio, false);
  assert.equal(ui.get("camera-panel").hidden, false);
  assert.equal(ui.get("predict").disabled, true);
  await ui.get("capture-camera").fire("click");
  assert.equal(ui.camera.stops, 1);
  assert.equal(ui.get("camera-video").srcObject, null);
  assert.equal(ui.get("camera-panel").hidden, true);
  assert.equal(ui.get("cropped-faces").checked, false);
  assert.equal(ui.get("preview").hidden, false);
  assert.equal(ui.calls.length, 1);
  await ui.get("upload-form").fire("submit");
  assert.equal(ui.calls.at(-1).url, "/api/v1/predict");
  assert.equal(ui.calls.at(-1).options.body.get("file").name, "camera.jpg");
});

test("denied, missing and unsupported cameras leave upload usable", async () => {
  for (const name of ["NotAllowedError", "NotFoundError", "NotReadableError", "unsupported"]) {
    const ui = await setup();
    if (name === "unsupported") ui.context.navigator.mediaDevices = undefined;
    else ui.camera.error = { name };
    await ui.get("open-camera").fire("click");
    assert.equal(ui.get("camera-panel").hidden, true);
    assert.equal(ui.get("error").hidden, false);
    await ui.select();
    assert.equal(ui.get("predict").disabled, false);
  }
});

test("closing camera before permission resolves stops the arriving stream", async () => {
  const ui = await setup();
  let release;
  ui.camera.wait = new Promise(resolve => { release = resolve; });
  const opening = ui.get("open-camera").fire("click");
  ui.get("close-camera").fire("click");
  release({ getTracks: () => [{ stop() { ui.camera.stops += 1; } }] });
  await opening;
  assert.equal(ui.camera.stops, 1);
  assert.equal(ui.get("camera-panel").hidden, true);
  assert.equal(ui.get("camera-video").srcObject, null);
});

test("page hiding or uploading another image stops the camera", async () => {
  for (const action of ["pagehide", "visibilitychange", "upload"]) {
    const ui = await setup();
    await ui.get("open-camera").fire("click");
    if (action === "upload") await ui.select();
    else {
      ui.context.document.hidden = true;
      ui.lifecycle[action]();
    }
    assert.equal(ui.camera.stops, 1);
    assert.equal(ui.get("camera-panel").hidden, true);
  }
});

test("realtime sends bounded frames, follows the next box and updates the common result", async () => {
  for (const [width, height, expected] of [[1280, 720, [640, 360]], [720, 1280, [360, 640]]]) {
    const ui = await setup();
    Object.assign(ui.get("camera-video"), { videoWidth: width, videoHeight: height });
    await ui.get("open-realtime").fire("click");
    assert.deepEqual(ui.images.draws, [expected]);
    assert.equal(ui.calls.at(-1).url, "/api/v1/predict");
    assert.equal(ui.calls.at(-1).options.body.get("file").name, "realtime.jpg");
    assert.equal(ui.get("camera-outline").hidden, false);
    assert.equal(ui.get("camera-emotion").textContent, "Vui vẻ");
    assert.equal(ui.get("emotion").textContent, "Vui vẻ");
    assert.equal(ui.get("latency").textContent, "12 ms");
    assert.equal(ui.get("cropped-faces").disabled, true);
    ui.reply.body = { emotion: "surprise", face_box: { x: 64, y: 36, width: 128, height: 144 } };
    await ui.nextTimer();
    assert.equal(ui.clock.now, 250);
    assert.equal(ui.get("camera-emotion").textContent, "Ngạc nhiên");
    assert.equal(ui.get("camera-outline").style, `left:${6400 / expected[0]}%;top:${3600 / expected[1]}%;width:${12800 / expected[0]}%;height:${14400 / expected[1]}%`);
    ui.get("close-camera").fire("click");
    assert.equal(ui.clock.timers.size, 0);
  }
});

test("realtime has no overlapping requests and expires results while the next frame waits", async () => {
  const ui = await setup();
  await ui.get("open-realtime").fire("click");
  let release;
  ui.reply.wait = new Promise(resolve => { release = resolve; });
  const pending = ui.nextTimer();
  await new Promise(setImmediate);
  assert.equal(ui.calls.filter(call => call.url === "/api/v1/predict").length, 2);
  assert.equal(ui.clock.timers.size, 1);
  await ui.nextTimer();
  assert.equal(ui.clock.now, 1000);
  assert.equal(ui.get("camera-outline").hidden, true);
  assert.equal(ui.get("result").hidden, true);
  assert.equal(ui.clock.timers.size, 0);
  ui.clock.now = 1500;
  release();
  await pending;
  assert.equal(ui.get("camera-outline").hidden, true);
  assert.equal(ui.calls.length, 3);
  assert.equal(ui.clock.timers.size, 1);
  ui.get("close-camera").fire("click");
});

test("missing or multiple faces clear realtime output and keep polling", async () => {
  for (const count of [0, 2]) {
    const ui = await setup();
    await ui.get("open-realtime").fire("click");
    ui.reply.status = 422;
    ui.reply.body = { detail: `Expected exactly one face; found ${count}.` };
    await ui.nextTimer();
    assert.equal(ui.get("camera-outline").hidden, true);
    assert.equal(ui.get("result").hidden, true);
    assert.equal(ui.get("error").hidden, true);
    assert.equal(ui.get("retry-realtime").hidden, true);
    assert.equal(ui.clock.timers.size, 1);
    ui.reply.status = 200;
    ui.reply.body = { emotion: "neutral", face_box: { x: 20, y: 20, width: 100, height: 100 } };
    await ui.nextTimer();
    assert.equal(ui.get("camera-emotion").textContent, "Bình thường");
    ui.get("close-camera").fire("click");
  }
});

test("realtime errors stop polling but leave capture and explicit retry available", async () => {
  for (const failure of ["network", "timeout", 422, 503, "invalid-box"]) {
    const ui = await setup();
    await ui.get("open-realtime").fire("click");
    if (failure === "network") ui.reply.networkError = true;
    else if (failure === "timeout") ui.reply.error = { name: "TimeoutError" };
    else if (failure === "invalid-box") ui.reply.body.face_box.width = 1000;
    else { ui.reply.status = failure; ui.reply.body = { detail: "Invalid image data." }; }
    await ui.nextTimer();
    assert.equal(ui.clock.timers.size, 0);
    assert.equal(ui.get("camera-outline").hidden, true);
    assert.equal(ui.get("retry-realtime").hidden, false);
    assert.equal(ui.get("capture-camera").disabled, false);
    assert.equal(ui.camera.stops, 0);
    assert.equal(ui.get("error").hidden, false);
    ui.reply.networkError = false;
    ui.reply.error = null;
    ui.reply.status = 200;
    ui.reply.body = { emotion: "neutral", face_box: { x: 20, y: 20, width: 100, height: 100 } };
    await ui.get("retry-realtime").fire("click");
    assert.equal(ui.get("camera-outline").hidden, false);
    assert.equal(ui.get("error").hidden, true);
    ui.get("close-camera").fire("click");
  }
});

test("stopping realtime aborts pending requests and rejects late results", async () => {
  for (const action of ["close", "upload", "pagehide", "visibilitychange", "capture"]) {
    const ui = await setup();
    await ui.get("open-realtime").fire("click");
    let release;
    ui.reply.wait = new Promise(resolve => { release = resolve; });
    const pending = ui.nextTimer();
    await new Promise(setImmediate);
    const signal = ui.calls.at(-1).options.signal;
    if (action === "close") ui.get("close-camera").fire("click");
    else if (action === "upload") await ui.select();
    else if (action === "capture") await ui.get("capture-camera").fire("click");
    else { ui.context.document.hidden = true; ui.lifecycle[action](); }
    assert.equal(signal.aborted, true);
    release();
    await pending;
    assert.equal(ui.get("result").hidden, true);
    assert.equal(ui.get("camera-outline").hidden, true);
    assert.equal(ui.clock.timers.size, 0);
    assert.equal(ui.camera.stops, 1);
    assert.equal(ui.get("cropped-faces").disabled, false);
  }
});

test("realtime waits for video readiness and stays unavailable without a model", async () => {
  const missing = await setup({ ready: false });
  assert.equal(missing.get("open-realtime").disabled, true);
  await missing.get("open-realtime").fire("click");
  assert.equal(missing.camera.calls, 0);
  const ui = await setup();
  ui.get("camera-video").readyState = 1;
  await ui.get("open-realtime").fire("click");
  assert.equal(ui.calls.length, 1);
  ui.get("camera-video").readyState = 4;
  await ui.nextTimer();
  assert.equal(ui.get("camera-outline").hidden, false);
  ui.get("close-camera").fire("click");
});

test("camera tab owns the shared result and status without opening the camera or loading evidence", async () => {
  const ui = await setup({ withTabs: true });
  ui.get("camera-tab").click();
  assert.equal(ui.get("camera-page").hidden, false);
  assert.equal(ui.get("predict-page").hidden, true);
  assert.equal(ui.get("result-panel").parentElement.id, "camera-workspace");
  assert.equal(ui.get("model-connection").parentElement.id, "camera-status-host");
  assert.equal(ui.camera.calls, 0);
  assert.equal(ui.calls.length, 1);
  ui.get("camera-tab").fire("keydown", { key: "ArrowRight" });
  assert.equal(ui.get("data-tab")["aria-selected"], "true");
  assert.ok(ui.calls.some(call => call.url === "/static/evidence/results.json"));
  ui.get("data-tab").fire("keydown", { key: "End" });
  assert.equal(ui.get("evaluation-tab")["aria-selected"], "true");
  ui.get("evaluation-tab").fire("keydown", { key: "ArrowRight" });
  assert.equal(ui.get("predict-tab")["aria-selected"], "true");
  assert.equal(ui.get("model-connection").parentElement.id, "predict-status-host");
  ui.get("predict-tab").fire("keydown", { key: "ArrowLeft" });
  assert.equal(ui.get("evaluation-tab")["aria-selected"], "true");
});

test("camera shortcut and capture return the prepared image to the recognition tab", async () => {
  const ui = await setup({ withTabs: true });
  await ui.get("camera-shortcut").fire("click");
  assert.equal(ui.get("camera-page").hidden, false);
  assert.equal(ui.get("camera-empty").hidden, true);
  await ui.get("capture-camera").fire("click");
  assert.equal(ui.get("predict-page").hidden, false);
  assert.equal(ui.get("camera-page").hidden, true);
  assert.equal(ui.get("camera-video").srcObject, null);
  assert.equal(ui.get("result-panel").parentElement.id, "predict-workspace");
  assert.equal(ui.get("predict").disabled, false);
  assert.equal(ui.calls.length, 1);
});

test("leaving camera cancels realtime and late results cannot overwrite the image tab", async () => {
  const ui = await setup({ withTabs: true });
  await ui.get("open-realtime").fire("click");
  let release;
  ui.reply.wait = new Promise(resolve => { release = resolve; });
  const pending = ui.nextTimer();
  await new Promise(setImmediate);
  const signal = ui.calls.at(-1).options.signal;
  ui.get("predict-tab").click();
  assert.equal(signal.aborted, true);
  assert.equal(ui.camera.stops, 1);
  release();
  await pending;
  assert.equal(ui.get("result").hidden, true);
  assert.equal(ui.clock.timers.size, 0);
  assert.equal(ui.get("result-panel").parentElement.id, "predict-workspace");
});

test("switching to camera cancels an image prediction before it can overwrite realtime", async () => {
  const ui = await setup({ withTabs: true });
  await ui.select();
  let release;
  ui.reply.wait = new Promise(resolve => { release = resolve; });
  const pending = ui.get("upload-form").fire("submit");
  const signal = ui.calls.at(-1).options.signal;
  ui.get("camera-tab").click();
  assert.equal(signal.aborted, true);
  release();
  await pending;
  assert.equal(ui.get("result").hidden, true);
  assert.equal(ui.get("error").hidden, true);
  assert.equal(ui.get("result-panel").parentElement.id, "camera-workspace");
});
