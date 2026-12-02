"use strict";

// Tab "Hệ thống": hardware the server runs on, live RAM/VRAM of the server process,
// per-request resources and an on-server benchmark. Loaded after app.js and evidence.js.

const sysState = { history: [], timer: null, loading: false, loaded: false };
const sysNumber = new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 2 });
const sysStageNames = { decode_ms: "Giải mã ảnh", face_ms: "Tìm & cắt khuôn mặt", features_ms: "Tiền xử lý + đặc trưng", classify_ms: "Phân lớp SVM" };

function sysFinite(value) {
  return typeof value === "number" && Number.isFinite(value);
}

function sysMb(value, unit = " MB") {
  return sysFinite(value) ? `${sysNumber.format(value)}${unit}` : "—";
}

function sysMs(value) {
  return sysFinite(value) ? `${sysNumber.format(value)} ms` : "—";
}

function sysSigned(value) {
  if (!sysFinite(value)) return "";
  return ` (${value > 0 ? "+" : ""}${sysNumber.format(value)} MB)`;
}

function sysCell(row, text, header = false) {
  const cell = document.createElement(header ? "th" : "td");
  if (header) cell.scope = "row";
  cell.textContent = text;
  row.appendChild(cell);
  return cell;
}

// Called by app.js after every successful prediction, analysis or realtime frame.
function renderResources(body, kind) {
  const res = body && body.resources;
  const block = get("resource-block");
  if (!res || typeof res.compute_device !== "string") {
    block.hidden = true;
    return;
  }
  get("res-device").textContent = res.compute_device;
  get("res-server").textContent = sysMs(res.server_ms);
  const timings = body.timings_ms;
  const hasStages = timings && ["decode_ms", "face_ms", "features_ms", "classify_ms"].every(key => sysFinite(timings[key]));
  get("res-stages-row").hidden = !hasStages;
  get("res-stages").textContent = hasStages
    ? [timings.decode_ms, timings.face_ms, timings.features_ms, timings.classify_ms].map(v => sysNumber.format(v)).join(" · ") + " ms"
    : "";
  get("res-ram").textContent = sysMb(res.ram_process_mb) + sysSigned(res.ram_delta_mb);
  get("res-vram").textContent = `${sysMb(res.vram_process_mb)} / ${sysMb(res.vram_shared_mb)}`;
  block.hidden = false;

  sysState.history.unshift({
    at: new Date(), kind, emotion: labels[body.emotion] || body.emotion,
    latency: body.latency_ms, server: res.server_ms, ram: res.ram_process_mb,
    delta: res.ram_delta_mb, vram: res.vram_process_mb,
  });
  sysState.history.length = Math.min(sysState.history.length, 20);
  sysRenderHistory();
}

function sysRenderHistory() {
  const body = get("history-body");
  if (!sysState.history.length) return;
  const time = new Intl.DateTimeFormat("vi-VN", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  body.replaceChildren(...sysState.history.map(item => {
    const row = document.createElement("tr");
    sysCell(row, time.format(item.at), true);
    sysCell(row, item.kind);
    sysCell(row, item.emotion);
    sysCell(row, sysMs(item.latency));
    sysCell(row, sysMs(item.server));
    sysCell(row, sysMb(item.ram) + sysSigned(item.delta));
    sysCell(row, sysMb(item.vram));
    return row;
  }));
}

function sysRenderReport(report) {
  const usage = report.usage || {};
  get("sys-device").textContent = report.compute_device;
  get("sys-note").textContent = report.compute_note || "";
  get("sys-cpu").textContent = report.cpu?.name || "—";
  const cores = [report.cpu?.physical_cores && `${report.cpu.physical_cores} nhân vật lý`, report.cpu?.logical_cores && `${report.cpu.logical_cores} luồng`].filter(Boolean);
  get("sys-cpu-cores").textContent = cores.join(" · ");

  const gpus = Array.isArray(report.gpus) ? report.gpus : [];
  get("sys-gpus").replaceChildren(...(gpus.length ? gpus : [null]).map(gpu => {
    const item = document.createElement("li");
    if (!gpu) {
      item.className = "help";
      item.textContent = "Không phát hiện GPU.";
      return item;
    }
    const name = document.createElement("strong");
    name.textContent = gpu.name;
    const state = document.createElement("span");
    state.className = "gpu-state";
    state.dataset.active = String(gpu.active === true);
    state.textContent = gpu.active === true ? "Đang hoạt động" : gpu.active === false ? "Không hoạt động" : "Không rõ";
    const detail = document.createElement("small");
    const parts = [];
    if (sysFinite(gpu.vram_total_mb)) parts.push(`VRAM ${sysNumber.format(gpu.vram_total_mb / 1024)} GB`);
    if (sysFinite(gpu.vram_used_mb)) parts.push(`đang dùng ${sysMb(gpu.vram_used_mb)}`);
    if (gpu.driver) parts.push(`driver ${gpu.driver}`);
    detail.textContent = parts.join(" · ");
    item.append(name, state, detail);
    return item;
  }));

  get("sys-ram-process").textContent = sysFinite(usage.ram_process_mb) ? sysNumber.format(usage.ram_process_mb) : "—";
  get("sys-ram-peak").textContent = `Đỉnh từ lúc khởi động: ${sysMb(usage.ram_peak_mb)} · Private: ${sysMb(usage.ram_private_mb)}`;
  const share = sysFinite(usage.ram_system_used_mb) && sysFinite(usage.ram_system_total_mb) && usage.ram_system_total_mb > 0
    ? usage.ram_system_used_mb / usage.ram_system_total_mb : null;
  get("sys-ram-bar").setAttribute("style", `--value:${share === null ? 0 : Math.round(share * 1000) / 10}%`);
  get("sys-ram-system").textContent = share === null ? "" : `Toàn máy: ${sysMb(usage.ram_system_used_mb)} / ${sysMb(usage.ram_system_total_mb)} (${Math.round(share * 100)}%)`;

  get("sys-vram-process").textContent = sysFinite(usage.vram_process_mb) ? sysNumber.format(usage.vram_process_mb) : "—";
  get("sys-vram-shared").textContent = `Bộ nhớ GPU chia sẻ (RAM hệ thống): ${sysMb(usage.vram_shared_mb)}`;
  get("sys-vram-note").textContent = usage.vram_supported
    ? "Đo bằng bộ đếm GPU Process Memory của Windows cho đúng tiến trình máy chủ."
    : "Hệ điều hành này chưa hỗ trợ đo VRAM theo tiến trình.";

  const env = get("sys-env");
  const rows = [["Hệ điều hành", report.os], ["PID máy chủ", report.pid]];
  const libraries = report.libraries || {};
  const names = { python: "Python", numpy: "NumPy", cv2: "OpenCV", sklearn: "scikit-learn", fastapi: "FastAPI", opencv_threads: "Luồng OpenCV" };
  for (const [key, label] of Object.entries(names)) if (libraries[key] != null) rows.push([label, libraries[key]]);
  env.replaceChildren(...rows.map(([label, value]) => {
    const wrap = document.createElement("div");
    const term = document.createElement("dt");
    term.textContent = label;
    const desc = document.createElement("dd");
    desc.textContent = String(value ?? "—");
    wrap.append(term, desc);
    return wrap;
  }));
}

async function sysLoad() {
  if (sysState.loading) return;
  sysState.loading = true;
  get("system-refresh").disabled = true;
  try {
    const response = await fetch("/api/v1/system", { cache: "no-store", signal: AbortSignal.timeout(20000) });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    sysRenderReport(await response.json());
    sysState.loaded = true;
    get("system-error").hidden = true;
  } catch (err) {
    get("system-error").textContent = `Không đọc được thông tin phần cứng: ${err.name === "TimeoutError" ? "máy chủ phản hồi chậm" : err.message}.`;
    get("system-error").hidden = false;
  } finally {
    sysState.loading = false;
    get("system-refresh").disabled = false;
  }
}

function sysSchedule() {
  clearTimeout(sysState.timer);
  sysState.timer = null;
  if (get("system-page").hidden || document.hidden || !get("system-auto").checked) return;
  sysState.timer = setTimeout(async () => {
    await sysLoad();
    sysSchedule();
  }, 2000);
}

async function sysOpen() {
  await sysLoad();
  sysSchedule();
}

function sysUpdateBenchButton() {
  get("bench-run").disabled = sysState.benchBusy || !get("bench-file").files.length;
}

async function sysBenchmark(event) {
  event.preventDefault();
  const file = get("bench-file").files[0];
  if (!file || sysState.benchBusy) return;
  const runs = Math.min(100, Math.max(1, Math.round(Number(get("bench-runs").value) || 20)));
  get("bench-runs").value = runs;
  if (file.size > 5 * 1024 * 1024) {
    get("bench-status").textContent = "Ảnh vượt 5 MiB. Hãy chọn ảnh nhỏ hơn.";
    return;
  }
  sysState.benchBusy = true;
  sysUpdateBenchButton();
  get("bench-run").textContent = "Đang chạy…";
  get("bench-status").textContent = `Đang chạy ${runs} lần trên máy chủ…`;
  const data = new FormData();
  data.append("file", file);
  try {
    const query = `runs=${runs}${get("bench-cropped").checked ? "&cropped_faces=true" : ""}`;
    const response = await fetch(`/api/v1/benchmark?${query}`, { method: "POST", body: data, signal: AbortSignal.timeout(120000) });
    const text = await response.text();
    let body;
    try { body = JSON.parse(text); } catch { body = { detail: text }; }
    if (!response.ok) throw new Error(`HTTP ${response.status}${typeof body.detail === "string" ? ` · ${body.detail}` : ""}`);
    sysRenderBenchmark(body);
    get("bench-status").textContent = `Xong · ${body.runs} lần · ${labels[body.emotion] || body.emotion} · ${body.resources.compute_device}`;
    sysLoad();
  } catch (err) {
    get("bench-status").textContent = err.name === "TimeoutError" ? "Máy chủ chưa phản hồi sau 120 giây." : err.message;
  } finally {
    sysState.benchBusy = false;
    get("bench-run").textContent = "Chạy benchmark";
    sysUpdateBenchButton();
  }
}

function sysRenderBenchmark(body) {
  const lat = body.latency;
  const res = body.resources;
  const stats = [
    ["Trung bình", sysMs(lat.mean_ms)], ["Trung vị", sysMs(lat.median_ms)], ["p95", sysMs(lat.p95_ms)],
    ["Nhanh nhất", sysMs(lat.min_ms)], ["Chậm nhất", sysMs(lat.max_ms)], ["Thông lượng", `${sysNumber.format(body.throughput_fps)} ảnh/giây`],
    ["RAM tiến trình", sysMb(res.ram_process_mb) + sysSigned(res.ram_delta_mb)], ["RAM đỉnh", sysMb(res.ram_peak_mb)],
    ["VRAM riêng / chia sẻ", `${sysMb(res.vram_process_mb)} / ${sysMb(res.vram_shared_mb)}`],
  ];
  get("bench-stats").replaceChildren(...stats.map(([label, value]) => {
    const card = document.createElement("div");
    const name = document.createElement("span");
    name.textContent = label;
    const number = document.createElement("strong");
    number.textContent = value;
    card.append(name, number);
    return card;
  }));
  const total = Object.values(body.stages_mean_ms).reduce((sum, value) => sum + value, 0) || 1;
  get("bench-stages").replaceChildren(...Object.entries(body.stages_mean_ms).map(([key, value]) => {
    const row = document.createElement("tr");
    sysCell(row, sysStageNames[key] || key, true);
    sysCell(row, sysMs(value));
    const share = sysCell(row, `${Math.round(value / total * 100)}%`);
    share.className = "share-cell";
    share.setAttribute("style", `--value:${Math.round(value / total * 1000) / 10}%`);
    return row;
  }));
  get("bench-result").hidden = false;
}

// evidence.js toggles page visibility for clicks and arrow keys; react to the page itself.
let sysWasHidden = get("system-page").hidden;
new MutationObserver(() => {
  const hidden = get("system-page").hidden;
  if (hidden === sysWasHidden) return;
  sysWasHidden = hidden;
  if (hidden) sysSchedule();
  else sysOpen();
}).observe(get("system-page"), { attributes: true, attributeFilter: ["hidden"] });
get("system-refresh").addEventListener("click", sysLoad);
get("system-auto").addEventListener("change", sysSchedule);
get("bench-file").addEventListener("change", sysUpdateBenchButton);
get("bench-form").addEventListener("submit", sysBenchmark);
document.addEventListener("visibilitychange", sysSchedule);
// Deep link: /?tab=system opens this tab directly.
if (new URLSearchParams(location.search).get("tab") === "system") get("system-tab").click();
