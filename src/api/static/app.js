"use strict";

const get = (id) => document.getElementById(id);
const form = get("upload-form");
const fileInput = get("image-file");
const croppedInput = get("cropped-faces");
const preview = get("preview");
const predictButton = get("predict");
const statusLabel = get("model-status");
const labels = { neutral: "Bình thường", happiness: "Vui vẻ", sadness: "Buồn bã", surprise: "Ngạc nhiên", anger: "Giận dữ", disgust: "Ghê tởm", fear: "Sợ hãi" };
let selectedFile = null;
let faceBox = null;
let previewUrl = null;
let modelReady = false;
let checking = false;
let busy = false;
let requestKind = "predict";
let revision = 0;
let controller = null;
let preparing = false;
let imageRevision = 0;
let cameraRevision = 0;
let cameraStream = null;
let realtimeActive = false;
let realtimeTimer = null;
let staleFrameTimer = null;
let realtimeController = null;
const maxUploadBytes = 5 * 1024 * 1024;

function updateControls() {
  predictButton.disabled = busy || preparing || !get("camera-panel").hidden || checking || !selectedFile || !modelReady;
  get("analyze").disabled = predictButton.disabled;
  get("refresh").disabled = checking || busy || realtimeActive;
  get("open-realtime").disabled = checking || !modelReady;
  croppedInput.disabled = realtimeActive;
  get("normal-faces").disabled = realtimeActive;
  get("clear").hidden = !selectedFile;
  get("file-picker").textContent = selectedFile ? "Đổi ảnh" : "Chọn ảnh";
  predictButton.textContent = busy && requestKind === "predict" ? "Đang dự đoán…" : "Dự đoán biểu cảm";
  get("analyze").textContent = busy && requestKind === "analyze" ? "Đang phân tích…" : "Phân tích & so sánh";
  get("processing").hidden = !busy;
  get("processing").textContent = requestKind === "analyze" ? "Đang phân tích pipeline và so sánh hai model…" : "Đang xử lý ảnh và dự đoán biểu cảm…";
  get("result-panel").setAttribute("aria-busy", String(busy));
}

function resetResult() {
  revision += 1;
  controller?.abort();
  controller = null;
  busy = false;
  requestKind = "predict";
  get("analysis-panel").hidden = true;
  get("analysis-stages").replaceChildren();
  faceBox = null;
  get("face-outline").hidden = true;
  get("result").hidden = true;
  get("resource-block").hidden = true;
  get("emotion-icon").hidden = true;
  get("emotion-icon").removeAttribute("src");
  get("result-empty").hidden = false;
  get("error").hidden = true;
  get("error-hint").hidden = true;
  updateControls();
}

function showError(message, hint = "Chọn ảnh khác hoặc nhấn Dự đoán biểu cảm để thử lại.") {
  get("result-empty").hidden = true;
  get("error").textContent = message;
  get("error").hidden = false;
  get("error-hint").textContent = hint;
  get("error-hint").hidden = false;
}

async function checkHealth() {
  if (checking) return;
  checking = true;
  modelReady = false;
  statusLabel.textContent = "Đang kiểm tra kết nối…";
  statusLabel.dataset.state = "checking";
  updateControls();
  try {
    const response = await fetch("/health", { cache: "no-store", signal: AbortSignal.timeout(10000) });
    if (!response.ok) throw new Error("health");
    const health = await response.json();
    modelReady = health.model_ready === true;
    statusLabel.textContent = modelReady ? "Mô hình sẵn sàng" : "Máy chủ hoạt động · Chưa có mô hình";
    statusLabel.dataset.state = modelReady ? "ready" : "missing";
    get("model-hint").textContent = modelReady ? "Chọn ảnh để bắt đầu dự đoán." : "Cần nạp mô hình và khởi động lại máy chủ, rồi nhấn Kiểm tra lại.";
  } catch {
    statusLabel.textContent = "Không kết nối được máy chủ";
    statusLabel.dataset.state = "offline";
    get("model-hint").textContent = "Khởi động backend rồi nhấn Kiểm tra lại. Bạn vẫn có thể chọn và xem ảnh.";
  } finally {
    checking = false;
    updateControls();
  }
}

function imageCanvas(source, width, height, maxEdge = 1920) {
  const scale = Math.min(1, maxEdge / Math.max(width, height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  const context = canvas.getContext("2d");
  if (!context) throw new Error("Không thể xử lý ảnh trong trình duyệt này.");
  context.fillStyle = "white";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(source, 0, 0, canvas.width, canvas.height);
  return canvas;
}

async function canvasFile(canvas, name) {
  let blob = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", 0.92));
  if (blob?.size > maxUploadBytes) {
    blob = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", 0.75));
  }
  if (!blob || !blob.size || blob.size > maxUploadBytes) {
    throw new Error("Không thể tạo ảnh dưới 5 MiB. Hãy chọn ảnh khác.");
  }
  return new File([blob], name.replace(/\.[^.]*$/, "") + ".jpg", { type: "image/jpeg" });
}

async function prepareImage(file) {
  let image;
  try {
    image = await createImageBitmap(file, { imageOrientation: "from-image" });
  } catch {
    throw new Error("Không đọc được ảnh. Hãy chọn một ảnh JPEG hoặc PNG khác.");
  }
  try {
    const { width, height } = image;
    const scale = Math.min(1, 1920 / Math.max(width, height));
    const resize = scale < 1;
    // Normalize JPEG orientation before the backend decodes without EXIF rotation.
    const output = resize || file.size > maxUploadBytes || file.type === "image/jpeg"
      ? await canvasFile(imageCanvas(image, width, height), file.name) : file;
    return { file: output, width: Math.max(1, Math.round(width * scale)),
      height: Math.max(1, Math.round(height * scale)), originalWidth: width, originalHeight: height };
  } finally {
    image.close();
  }
}

async function selectFile(file, count = 1) {
  stopCamera();
  const current = ++imageRevision;
  preparing = false;
  resetResult();
  selectedFile = null;
  preview.hidden = true;
  get("preview-frame").hidden = true;
  get("preview-frame").removeAttribute("style");
  get("placeholder").hidden = false;
  preview.removeAttribute("src");
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  get("file-name").hidden = true;
  get("image-status").hidden = true;
  if (count > 1) {
    showError("Hãy chọn một ảnh mỗi lần.");
  } else if (file) {
    if (!["image/jpeg", "image/png"].includes(file.type)) {
      showError("Hãy chọn ảnh JPEG hoặc PNG.");
    } else if (file.size === 0 || file.size > 30 * 1024 * 1024) {
      showError("Ảnh phải có dữ liệu và không vượt quá 30 MiB trước khi thu nhỏ.");
    } else {
      preparing = true;
      get("image-status").textContent = "Đang chuẩn bị ảnh…";
      get("image-status").hidden = false;
      updateControls();
      try {
        const prepared = await prepareImage(file);
        if (current !== imageRevision) return;
        selectedFile = prepared.file;
        const changed = selectedFile !== file;
        get("image-status").textContent = `${prepared.originalWidth} × ${prepared.originalHeight} px${changed ? ` → ${prepared.width} × ${prepared.height} px` : ""} · ${(selectedFile.size / 1024 / 1024).toFixed(2)} MiB${changed ? " · Đã chuẩn bị ảnh để gửi" : ""}`;
        previewUrl = URL.createObjectURL(selectedFile);
        preview.src = previewUrl;
        preview.hidden = false;
        get("preview-frame").hidden = false;
        get("placeholder").hidden = true;
        get("file-name").textContent = file.name;
        get("file-name").hidden = false;
      } catch (err) {
        if (current !== imageRevision) return;
        get("image-status").hidden = true;
        showError(err.message);
      } finally {
        if (current === imageRevision) preparing = false;
      }
    }
  }
  updateControls();
}

function stopCamera() {
  stopRealtime();
  cameraRevision += 1;
  cameraStream?.getTracks().forEach(track => track.stop());
  cameraStream = null;
  get("camera-video").srcObject = null;
  get("camera-panel").hidden = true;
  get("camera-empty").hidden = false;
  get("capture-camera").disabled = true;
  get("open-camera").setAttribute("aria-expanded", "false");
  get("open-realtime").setAttribute("aria-expanded", "false");
  updateControls();
}

async function openCamera(realtime = false) {
  if (realtime && !modelReady) return;
  get("camera-tab").click();
  stopCamera();
  imageRevision += 1;
  preparing = false;
  get("image-status").hidden = true;
  resetResult();
  const current = cameraRevision;
  get("camera-panel").hidden = false;
  get("camera-empty").hidden = true;
  get(realtime ? "open-realtime" : "open-camera").setAttribute("aria-expanded", "true");
  get("camera-heading").textContent = realtime ? "Nhận diện realtime" : "Chụp khuôn mặt";
  get("camera-status").textContent = "Đang mở camera…";
  updateControls();
  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Camera cần trình duyệt hỗ trợ và địa chỉ localhost/127.0.0.1 hoặc HTTPS.");
    }
    const stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } } });
    if (current !== cameraRevision) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    cameraStream = stream;
    get("camera-video").srcObject = stream;
    await get("camera-video").play();
    if (current !== cameraRevision) return;
    const video = get("camera-video");
    if (video.videoWidth && video.videoHeight) {
      get("camera-frame").setAttribute("style", `--camera-ratio:${video.videoWidth / video.videoHeight}`);
    }
    get("camera-status").textContent = "Đặt một khuôn mặt rõ trong khung rồi chụp. Chỉ ảnh đã chụp được gửi khi bạn nhấn Dự đoán.";
    get("capture-camera").disabled = false;
    get("capture-camera").focus();
    if (realtime) await startRealtime();
  } catch (err) {
    if (current !== cameraRevision) return;
    stopCamera();
    const messages = {
      NotAllowedError: "Bạn chưa cho phép dùng camera. Hãy cấp quyền camera trong trình duyệt rồi thử lại.",
      NotFoundError: "Không tìm thấy camera. Bạn có thể tải ảnh từ máy.",
      NotReadableError: "Không mở được camera. Hãy đóng ứng dụng khác đang dùng camera rồi thử lại.",
    };
    showError(messages[err.name] || err.message);
  }
}
get("open-camera").addEventListener("click", () => openCamera());
get("camera-shortcut").addEventListener("click", () => openCamera());
get("open-realtime").addEventListener("click", () => openCamera(true));

function hideRealtimeResult() {
  get("camera-outline").hidden = true;
  get("camera-emotion").textContent = "";
  get("result").hidden = true;
  get("result-empty").hidden = false;
}

function stopRealtime() {
  clearTimeout(realtimeTimer);
  clearTimeout(staleFrameTimer);
  realtimeController?.abort();
  realtimeController = null;
  realtimeTimer = null;
  staleFrameTimer = null;
  if (realtimeActive) hideRealtimeResult();
  realtimeActive = false;
  get("result").setAttribute("aria-live", "polite");
  get("retry-realtime").hidden = true;
  get("camera-outline").hidden = true;
  get("result-panel").setAttribute("aria-busy", "false");
  updateControls();
}

function startRealtime() {
  if (!cameraStream || realtimeActive) return;
  realtimeActive = true;
  get("result").setAttribute("aria-live", "off");
  croppedInput.checked = false;
  get("normal-faces").checked = true;
  get("retry-realtime").hidden = true;
  get("camera-status").textContent = "Realtime đang bật · Khung hình được gửi liên tục để nhận diện, tối đa 4 lần/giây. Không thu âm.";
  updateControls();
  return predictCameraFrame(cameraRevision);
}

async function predictCameraFrame(current) {
  if (!realtimeActive || current !== cameraRevision) return;
  const started = performance.now();
  const video = get("camera-video");
  try {
    if (!video.videoWidth || !video.videoHeight || video.readyState < 2) {
      get("camera-status").textContent = "Đang chờ hình ảnh từ camera…";
      return;
    }
    get("camera-frame").setAttribute("style", `--camera-ratio:${video.videoWidth / video.videoHeight}`);
    const canvas = imageCanvas(video, video.videoWidth, video.videoHeight, 640);
    const file = await canvasFile(canvas, "realtime.jpg");
    if (!realtimeActive || current !== cameraRevision) return;
    const data = new FormData();
    data.append("file", file);
    realtimeController = new AbortController();
    get("result-panel").setAttribute("aria-busy", "true");
    const response = await fetch("/api/v1/predict", {
      method: "POST", body: data,
      signal: AbortSignal.any([realtimeController.signal, AbortSignal.timeout(10000)]),
    });
    const text = await response.text();
    if (!realtimeActive || current !== cameraRevision) return;
    let body;
    try { body = JSON.parse(text); } catch { body = { detail: text }; }
    if (!response.ok) {
      const detail = backendDetail(body);
      if (response.status === 422 && /^Expected exactly one face; found \d+\.$/.test(detail)) {
        clearTimeout(staleFrameTimer);
        hideRealtimeResult();
        get("camera-status").textContent = detail.endsWith("found 0.")
          ? "Đưa khuôn mặt vào khung hình, nhìn gần trực diện và đủ sáng. Realtime vẫn đang tìm mặt."
          : "Chỉ để một người trong khung hình. Realtime vẫn đang tìm mặt.";
        return;
      }
      if (response.status === 503) {
        modelReady = false;
        statusLabel.dataset.state = "missing";
        statusLabel.textContent = "Máy chủ chưa sẵn sàng";
      }
      throw new Error(`HTTP ${response.status}${detail ? ` · ${detail}` : ""}`);
    }
    const box = body.face_box;
    if (!Object.hasOwn(labels, body.emotion) || !box ||
        ![box.x, box.y, box.width, box.height].every(Number.isFinite) ||
        box.x < 0 || box.y < 0 || box.width <= 0 || box.height <= 0 ||
        box.x + box.width > canvas.width || box.y + box.height > canvas.height) {
      throw new Error("Phản hồi realtime thiếu nhãn hoặc khung mặt hợp lệ.");
    }
    clearTimeout(staleFrameTimer);
    const elapsed = performance.now() - started;
    if (elapsed >= 1000) {
      hideRealtimeResult();
      get("camera-status").textContent = "Xử lý chậm hơn 1 giây. Đang thử khung hình mới; khung cũ được ẩn để tránh lệch mặt.";
      return;
    }
    renderPrediction(body, false, true);
    const outline = get("camera-outline");
    outline.setAttribute("style", `left:${100 * box.x / canvas.width}%;top:${100 * box.y / canvas.height}%;width:${100 * box.width / canvas.width}%;height:${100 * box.height / canvas.height}%`);
    get("camera-emotion").textContent = labels[body.emotion];
    outline.hidden = false;
    const statusText = "Realtime đang bật · Khung và biểu cảm tự cập nhật, tối đa 4 lần/giây.";
    if (get("camera-status").textContent !== statusText) get("camera-status").textContent = statusText;
    staleFrameTimer = setTimeout(() => {
      if (!realtimeActive || current !== cameraRevision) return;
      hideRealtimeResult();
      get("camera-status").textContent = "Đang chờ kết quả mới; đã ẩn khung mặt cũ.";
    }, 1000 - elapsed);
  } catch (err) {
    if (!realtimeActive || current !== cameraRevision) return;
    stopRealtime();
    get("camera-status").textContent = "Realtime đã dừng. Camera vẫn mở để chụp ảnh hoặc thử lại.";
    get("retry-realtime").hidden = false;
    showError(err.name === "TimeoutError" ? "Máy chủ chưa phản hồi sau 10 giây."
      : err.message === "Failed to fetch" ? "Không kết nối được máy chủ." : err.message,
    "Kiểm tra máy chủ rồi nhấn Thử lại realtime, hoặc chụp ảnh để dự đoán sau.");
  } finally {
    if (current === cameraRevision) {
      realtimeController = null;
      get("result-panel").setAttribute("aria-busy", "false");
      if (realtimeActive) realtimeTimer = setTimeout(() => predictCameraFrame(current), Math.max(0, 250 - (performance.now() - started)));
    }
  }
}

get("retry-realtime").addEventListener("click", async () => {
  const current = cameraRevision;
  get("retry-realtime").disabled = true;
  resetResult();
  await checkHealth();
  get("retry-realtime").disabled = false;
  if (current !== cameraRevision || !cameraStream) return;
  if (modelReady) return startRealtime();
  get("camera-status").textContent = "Máy chủ hoặc mô hình chưa sẵn sàng. Kiểm tra lại rồi thử realtime.";
});

get("close-camera").addEventListener("click", () => {
  stopCamera();
  get("open-camera").focus();
});
get("capture-camera").addEventListener("click", async () => {
  const video = get("camera-video");
  if (!cameraStream || !video.videoWidth || !video.videoHeight) return;
  const current = cameraRevision;
  stopRealtime();
  get("capture-camera").disabled = true;
  try {
    const file = await canvasFile(imageCanvas(video, video.videoWidth, video.videoHeight), "camera.jpg");
    if (current !== cameraRevision) return;
    croppedInput.checked = false;
    get("normal-faces").checked = true;
    fileInput.value = "";
    await selectFile(file);
    get("predict-tab").click();
    predictButton.focus();
  } catch (err) {
    if (current !== cameraRevision) return;
    stopCamera();
    showError(err.message);
  }
});
document.addEventListener("visibilitychange", () => { if (document.hidden) stopCamera(); });
window.addEventListener("pagehide", stopCamera);

fileInput.addEventListener("change", () => selectFile(fileInput.files[0], fileInput.files.length));
get("clear").addEventListener("click", () => {
  fileInput.value = "";
  selectFile(null);
  fileInput.focus();
});
function showFaceOutline() {
  const { naturalWidth: width, naturalHeight: height } = preview;
  if (!width || !height) return;
  get("preview-frame").setAttribute("style", `--image-ratio:${width / height}`);
  if (!faceBox) return;
  const { x, y, width: w, height: h } = faceBox;
  const outline = get("face-outline");
  outline.setAttribute("style", `left:${100 * x / width}%;top:${100 * y / height}%;width:${100 * w / width}%;height:${100 * h / height}%`);
  outline.hidden = false;
}

preview.addEventListener("load", showFaceOutline);
preview.addEventListener("error", () => {
  selectFile(null);
  fileInput.value = "";
  showError("Không đọc được ảnh. Hãy chọn một ảnh JPEG hoặc PNG khác.");
});
croppedInput.addEventListener("change", resetResult);
get("normal-faces").addEventListener("change", resetResult);

const dropZone = get("drop-zone");
dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.dataset.dragging = "true";
});
dropZone.addEventListener("dragleave", () => { delete dropZone.dataset.dragging; });
dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  delete dropZone.dataset.dragging;
  fileInput.value = "";
  const files = event.dataTransfer.files;
  return selectFile(files[0], files.length);
});

function backendDetail(body) {
  if (typeof body.detail === "string") return body.detail;
  if (body.detail != null) return JSON.stringify(body.detail);
  return "";
}

function renderPrediction(body, cropped, realtime = false) {
  if (typeof body.emotion !== "string" || !body.emotion) throw new Error("invalid-response");
  get("emotion").textContent = labels[body.emotion] || body.emotion;
  get("emotion-label").textContent = body.emotion;
  const emotionIcon = get("emotion-icon");
  emotionIcon.hidden = !Object.hasOwn(labels, body.emotion);
  if (!emotionIcon.hidden) emotionIcon.src = `/static/assets/${body.emotion}.svg`;
  get("result-mode").textContent = realtime ? "Camera realtime · Biểu cảm cập nhật từ từng khung hình." : cropped ? "Ảnh đã cắt mặt · Vùng xử lý là toàn ảnh." : "Ảnh thông thường · Khuôn mặt do máy chủ phát hiện.";
  const hasLatency = typeof body.latency_ms === "number" && Number.isFinite(body.latency_ms) && body.latency_ms >= 0;
  get("latency-row").hidden = !hasLatency;
  get("latency").textContent = hasLatency ? `${body.latency_ms} ms` : "";
  const box = body.face_box;
  const hasBox = box && [box.x, box.y, box.width, box.height].every(Number.isFinite) && box.x >= 0 && box.y >= 0 && box.width > 0 && box.height > 0;
  get("box-row").hidden = !hasBox;
  get("face-box").textContent = hasBox ? `${box.x}, ${box.y}, ${box.width}, ${box.height}` : "";
  faceBox = !realtime && hasBox ? box : null;
  if (!realtime) showFaceOutline();
  // Defined by system.js: shows hardware, RAM/VRAM and per-stage timings for this request.
  if (typeof renderResources === "function") renderResources(body, realtime ? "Realtime" : requestKind === "analyze" ? "Phân tích" : "Dự đoán");
  get("result-empty").hidden = true;
  get("result").hidden = false;
}

function renderAnalysis(body) {
  const main = body.main_result;
  const hog = body.baseline_result;
  const presets = { lbp: "LBP–SVM · Gamma 0,2", lbp_gamma05: "LBP–SVM · Gamma 0,5", lbp_raw: "LBP–SVM · Ảnh xám thô", hog: "HOG–SVM (model chính)" };
  const finiteTime = value => typeof value === "number" && Number.isFinite(value) && value >= 0;
  if (!main || !hog || !Object.hasOwn(presets, body.feature_type) || !Object.hasOwn(labels, main.emotion) ||
      !finiteTime(main.latency_ms) || !finiteTime(body.preparation_ms) || !finiteTime(body.total_ms) ||
      typeof hog.available !== "boolean" || (hog.available && (!Object.hasOwn(labels, hog.emotion) || !finiteTime(hog.latency_ms))) ||
      !Array.isArray(body.stages) || body.stages.map(stage => stage.id).join(",") !== "gray,gamma,dog,contrast,lbp") {
    throw new Error("invalid-response");
  }
  const cards = [];
  for (const stage of body.stages) {
    if (typeof stage.title !== "string" || typeof stage.description !== "string" || typeof stage.applied !== "boolean" ||
        (stage.applied && (typeof stage.image !== "string" || !/^data:image\/png;base64,[A-Za-z0-9+/]+={0,2}$/.test(stage.image)))) {
      throw new Error("invalid-response");
    }
    const card = document.createElement("article");
    card.className = "analysis-step";
    const title = document.createElement("h3");
    title.textContent = stage.title;
    card.appendChild(title);
    if (stage.applied) {
      const image = document.createElement("img");
      image.src = stage.image;
      image.alt = stage.title;
      image.width = 128;
      image.height = 128;
      card.appendChild(image);
    } else {
      const skipped = document.createElement("div");
      skipped.className = "analysis-skipped";
      skipped.textContent = "Bước không áp dụng";
      card.appendChild(skipped);
    }
    const description = document.createElement("p");
    description.textContent = stage.description;
    card.appendChild(description);
    cards.push(card);
  }
  renderPrediction({ ...main, face_box: body.face_box, resources: body.resources, latency_ms: Math.round((body.preparation_ms + main.latency_ms) * 1000) / 1000 }, croppedInput.checked);
  get("result-mode").textContent += " · Phân tích pipeline; thời gian trên không gồm baseline và tạo ảnh minh họa.";
  get("analysis-stages").replaceChildren(...cards);
  get("analysis-main-name").textContent = presets[body.feature_type];
  get("analysis-main-emotion").textContent = labels[main.emotion];
  get("analysis-main-time").textContent = `${main.latency_ms} ms`;
  get("analysis-hog-emotion").textContent = hog.available ? labels[hog.emotion] : "Không khả dụng";
  get("analysis-hog-time").textContent = hog.available ? `${hog.latency_ms} ms` : "—";
  get("analysis-comparison-note").textContent = hog.available
    ? (main.emotion === hog.emotion ? "Hai model dự đoán cùng nhãn; điều này không xác nhận dự đoán đúng." : "Hai model dự đoán khác nhau; cần nhãn tham chiếu để biết kết quả đúng.")
    : (typeof hog.error === "string" ? hog.error : "Baseline HOG chưa khả dụng.");
  get("analysis-summary").textContent = `${presets[body.feature_type]} · Chuẩn bị mặt: ${body.preparation_ms} ms · Tổng phân tích: ${body.total_ms} ms (gồm nạp baseline lần đầu nếu có).`;
  get("analysis-panel").hidden = false;
}

async function submitImage(event, analyze = false) {
  event.preventDefault();
  if (busy || preparing || !get("camera-panel").hidden || checking || !selectedFile || !modelReady) return;
  resetResult();
  const current = revision;
  const cropped = croppedInput.checked;
  requestKind = analyze ? "analyze" : "predict";
  controller = new AbortController();
  busy = true;
  get("result-empty").hidden = true;
  updateControls();
  const data = new FormData();
  data.append("file", selectedFile);
  try {
    const endpoint = `/api/v1/${requestKind}${cropped ? "?cropped_faces=true" : ""}`;
    const response = await fetch(endpoint, {
      method: "POST", body: data,
      signal: AbortSignal.any([controller.signal, AbortSignal.timeout(30000)]),
    });
    // Reverse proxies may return plain text; keep it as useful error detail too.
    const text = await response.text();
    if (current !== revision) return;
    let body;
    try { body = JSON.parse(text); } catch { body = { detail: text }; }
    if (!response.ok) {
      const detail = backendDetail(body);
      let hint = "Giữ nguyên ảnh và nhấn Dự đoán biểu cảm để thử lại, hoặc chọn ảnh khác.";
      if (response.status === 422) {
        hint = /found 0/.test(detail)
          ? "Không tìm thấy khuôn mặt. Chọn ảnh có một mặt rõ, gần trực diện. Nếu ảnh đã cắt sát mặt như FER2013, chọn chế độ Ảnh đã cắt khuôn mặt."
          : /found \d+/.test(detail)
            ? "Chọn ảnh chỉ có một khuôn mặt. Không dùng chế độ ảnh đã cắt cho ảnh nhiều người."
            : "Kiểm tra ảnh JPEG/PNG hợp lệ, tối đa 12 megapixel và chọn đúng loại ảnh.";
      } else if (response.status === 413) {
        hint = "Chọn ảnh nhỏ hơn 5 MiB.";
      } else if (response.status === 503) {
        modelReady = false;
        statusLabel.dataset.state = "missing";
        statusLabel.textContent = "Máy chủ chưa sẵn sàng";
        get("model-hint").textContent = "Kiểm tra mô hình và máy chủ, rồi nhấn Kiểm tra lại.";
        hint = "Kiểm tra mô hình đã được nạp, rồi nhấn Kiểm tra lại.";
      }
      showError(`HTTP ${response.status}${detail ? ` · ${detail}` : " · Máy chủ không xử lý được yêu cầu."}`, hint);
      return;
    }
    if (analyze) renderAnalysis(body);
    else renderPrediction(body, cropped);
  } catch (err) {
    if (current !== revision) return;
    const message = err.message === "invalid-response"
      ? "Phản hồi máy chủ thiếu kết quả hoặc dữ liệu phân tích hợp lệ."
      : err.name === "TimeoutError" ? "Máy chủ chưa phản hồi sau 30 giây."
        : "Không nhận được phản hồi từ máy chủ.";
    showError(message, "Kiểm tra backend và kết nối, rồi nhấn Dự đoán biểu cảm để thử lại.");
  } finally {
    if (current === revision) {
      busy = false;
      controller = null;
      updateControls();
    }
  }
}
form.addEventListener("submit", event => submitImage(event));
get("analyze").addEventListener("click", event => submitImage(event, true));

get("refresh").addEventListener("click", checkHealth);
checkHealth();
