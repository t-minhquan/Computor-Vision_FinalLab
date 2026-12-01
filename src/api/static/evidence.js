"use strict";

const tabs = [...document.querySelectorAll('[role="tab"]')];
let evidenceLoaded = false;

function activateTab(tab) {
  const cameraTab = get("camera-tab");
  const cameraChanged = (tab === cameraTab) !== !get("camera-page").hidden;
  if (tab !== cameraTab) stopCamera();
  if (cameraChanged) {
    imageRevision += 1;
    preparing = false;
    resetResult();
  }
  get(tab === cameraTab ? "camera-workspace" : "predict-workspace").appendChild(get("result-panel"));
  get(tab === cameraTab ? "camera-status-host" : "predict-status-host").appendChild(get("model-connection"));
  for (const item of tabs) {
    const active = item === tab;
    item.tabIndex = active ? 0 : -1;
    item.setAttribute("aria-selected", String(active));
    get(item.getAttribute("aria-controls")).hidden = !active;
  }
  if (["data-tab", "evaluation-tab"].includes(tab.id) && !evidenceLoaded) loadEvidence();
}

tabs.forEach((tab, index) => {
  tab.addEventListener("click", () => activateTab(tab));
  tab.addEventListener("keydown", (event) => {
    const positions = { ArrowLeft: (index + tabs.length - 1) % tabs.length, ArrowRight: (index + 1) % tabs.length, Home: 0, End: tabs.length - 1 };
    if (!Object.hasOwn(positions, event.key)) return;
    event.preventDefault();
    const next = tabs[positions[event.key]];
    activateTab(next);
    next.focus();
  });
});

const number = new Intl.NumberFormat("vi-VN");
const percent = new Intl.NumberFormat("vi-VN", { style: "percent", minimumFractionDigits: 2, maximumFractionDigits: 2 });
const models = ["HOG–SVM", "LBP–SVM"];
const modelStyles = ["var(--hog)", "var(--lbp)"];
const metrics = ["Accuracy", "Macro F1"];
const root = "/static/evidence/";

const edaState = { emotion: null, model: null };
const attribute = value => String(value).replaceAll('&', '&amp;').replaceAll('"', '&quot;').replaceAll('<', '&lt;');
const emotionButton = (key, text) => `<button type="button" class="emotion-choice" data-emotion="${key}" aria-pressed="false">${text}</button>`;
const modelAttribute = name => models.includes(name) ? `data-model="${models.indexOf(name)}"` : '';
const legend = (names, colors) => `<div class="legend">${names.map((name, i) => `<span ${modelAttribute(name)} style="--series:${colors[i]}">${name}</span>`).join('')}</div>`;

function bars(title, names, colors, rows, format, max, axes = {}) {
  if (axes.x === 'Số ảnh') max = Math.ceil(max / 1000) * 1000;
  return `<div class="chart"><h3>${title}</h3>
    ${legend(names, colors)}<p class="axis-label">Y: ${axes.y || 'Cấu hình'} · X: ${axes.x || 'Điểm số (%)'}</p>
    <div class="bar-scale"><span></span><div>${[0, .25, .5, .75, 1].map(t => `<span>${format(t * max)}</span>`).join('')}</div></div>
    ${rows.map(([label, ...values], index) => `<div class="bar-row" ${axes.classes ? `data-emotion="${axes.classes[index]}"` : ''}><strong>${axes.classes ? emotionButton(axes.classes[index], label) : label}</strong><div>
      ${values.map((value, i) => `<div class="bar-line" ${modelAttribute(names[i])} tabindex="0" aria-label="${attribute(`${label} · ${names[i]}: ${format(value)}`)}" data-detail="${attribute(`${label} · ${names[i]}: ${format(value)}`)}">
        <span class="track" aria-hidden="true"><span class="fill" style="--series:${colors[i]};--width:${100 * value / max}%"></span></span>
        <span class="bar-value"><span class="visually-hidden">${names[i]} </span>${format(value)}</span>
      </div>`).join("")}</div></div>`).join("")}
    </div>`;
}

function linkedControls(evaluation = false) {
  return `<div class="eda-controls"><span data-selected-emotion role="status">Tất cả cảm xúc</span><button type="button" class="secondary" data-clear-emotion>Bỏ chọn</button>
    ${evaluation ? `<label>Mô hình nhấn mạnh <select data-model-focus><option value="">Cả hai mô hình</option>${models.map((name, i) => `<option value="${i}">${name}</option>`).join('')}</select></label>` : ''}</div>
    <p class="scope">Chọn một cảm xúc để làm nổi bật dữ liệu tương ứng ở cả hai tab. Các tổng số không thay đổi. Chạm, rê chuột hoặc dùng Tab để xem giá trị.</p><p class="eda-detail" role="status" data-eda-detail hidden></p>`;
}

function shares(distribution) {
  const totals = [0, 1].map(i => distribution.reduce((sum, row) => sum + row[i], 0));
  return distribution.map(row => row.map((n, i) => totals[i] ? n / totals[i] : 0));
}

// SVGs keep numeric axes and keyboard-accessible data points without a chart dependency.
function plot(title, xLabel, yLabel, xMax, series, options = {}) {
  const left = options.categories ? 122 : 62;
  const x = value => left + (540 - left) * value / xMax;
  const y = value => 270 - 240 * value;
  const yTicks = options.categories ? options.categories.map((key, i) => ({ value: 1 - (i + .5) / 7, text: labels[key] })) : [0, .25, .5, .75, 1].map(value => ({ value, text: percent.format(value) }));
  return `<div class="chart"><h3>${title}</h3>${legend(series.map(s => s.name), series.map(s => s.color))}
    <div class="plot-scroll"><svg class="eda-plot" viewBox="0 0 580 340" role="group" aria-label="${attribute(title)}">
      ${yTicks.map(t => `<line x1="${left}" x2="540" y1="${y(t.value)}" y2="${y(t.value)}" class="plot-grid"/><text x="${left - 9}" y="${y(t.value) + 4}" text-anchor="end">${t.text}</text>`).join('')}
      ${[0, .25, .5, .75, 1].map(t => `<text x="${x(t * xMax)}" y="290" text-anchor="middle">${options.xPercent ? percent.format(t * xMax) : number.format(t * xMax)}</text>`).join('')}
      <text x="${left}" y="16">Y: ${yLabel}</text><text x="${(left + 540) / 2}" y="325" text-anchor="middle">X: ${xLabel}</text>
      ${series.map(s => `<g style="--series:${s.color}" ${modelAttribute(s.name)}>
        ${options.lines ? `<polyline class="plot-line" points="${s.points.map(p => `${x(p.x)},${y(p.y)}`).join(' ')}"/>` : ''}
        ${s.points.map(p => `<circle class="plot-point" cx="${x(p.x)}" cy="${y(p.y)}" r="6" tabindex="0" role="${p.key ? 'button' : 'img'}" ${p.key ? `data-emotion="${p.key}" aria-pressed="false"` : ''} aria-label="${attribute(p.detail)}" data-detail="${attribute(p.detail)}"><title>${p.detail}</title></circle>`).join('')}</g>`).join('')}
    </svg></div></div>`;
}

function sharePlot(classes, distribution) {
  const values = shares(distribution);
  return plot('Tỷ trọng lớp trong Train và Test', 'Tỷ trọng trong từng tập (%)', 'Cảm xúc', .3,
    ['Train', 'Test'].map((name, i) => ({ name, color: ['var(--accent)', 'var(--series-secondary)'][i], points: classes.map((key, j) => ({ key, x: values[j][i], y: 1 - (j + .5) / 7 + (i ? -.013 : .013), detail: `${labels[key]} · ${name}: ${percent.format(values[j][i])} (${number.format(distribution[j][i])} ảnh)` })) })), { categories: classes, xPercent: true });
}

function scatterPlot(classes, distribution, full) {
  return plot('Quy mô lớp và khả năng phân loại', 'Số ảnh test', 'F1 (%)', Math.ceil(Math.max(...distribution.map(row => row[1])) / 500) * 500,
    models.map((name, i) => ({ name, color: modelStyles[i], points: classes.map((key, j) => ({ key, x: distribution[j][1], y: full[i].f1[j], detail: `${labels[key]} · ${name}: ${number.format(distribution[j][1])} ảnh test · F1 ${percent.format(full[i].f1[j])}` })) })));
}

function degradationPlot(title, rows, dim = false) {
  const numeric = rows.filter(row => row[0] !== 'Ảnh gốc').map(row => [Number(row[0].replace('Cap ', '').replace('%', '')), ...row.slice(1)]).sort((a, b) => a[0] - b[0]);
  return plot(title, dim ? 'Trần mức xám trung bình (0–20)' : 'Chiều rộng bị che (%)', 'Macro F1 (%)', dim ? 20 : 100,
    models.map((name, i) => ({ name, color: modelStyles[i], points: numeric.map(row => ({ x: row[0], y: row[i + 1], detail: `${name} · ${dim ? 'Trần mức xám' : 'Che đen'} ${row[0]}${dim ? '' : '%'}: Macro F1 ${percent.format(row[i + 1])}` })) })), { lines: true }) +
    (dim ? `<p class="scope">Tham chiếu ảnh gốc (không thuộc trục mức xám): ${models.map((name, i) => `${name} ${percent.format(rows.find(row => row[0] === 'Ảnh gốc')[i + 1])}`).join(' · ')}</p>` : '');
}

const sources = (ids, file) => `<p class="source">Nguồn trong repo · ${ids.map(id => `<span>experiments/results/${id}/${file}</span>`).join(" · ")}</p>`;
const study = (title, scope, content) => `<section class="study"><h2>${title}</h2><p class="scope">${scope}</p>${content}</section>`;

function renderEvidence(data) {
  const { classes, full, distribution, e1, e2, e3, e4, ids } = data;
  const train = distribution.reduce((sum, row) => sum + row[0], 0);
  const test = distribution.reduce((sum, row) => sum + row[1], 0);
  const development = `${number.format(e2.train)} ảnh huấn luyện · ${number.format(e2.validation)} ảnh validation từ FER2013 train`;
  const wholeTest = `Toàn bộ ${number.format(test)} ảnh FER2013 test gốc · 7 lớp`;

  get("data-content").innerHTML =
    linkedControls() + study("Phân bố nhãn", `FER2013 · Train ${number.format(train)} ảnh · Test ${number.format(test)} ảnh`,
      bars("Số ảnh theo lớp", ["Train", "Test"], ["var(--accent)", "var(--series-secondary)"], classes.map((key, i) => [labels[key], ...distribution[i]]), n => number.format(n), Math.max(...distribution.flat()), { x: 'Số ảnh', y: 'Cảm xúc', classes }) + sharePlot(classes, distribution) +
      `<p>Vui vẻ có nhiều mẫu nhất ở cả hai tập, còn Ghê tởm có ít mẫu nhất. Kích thước 48 × 48 hạn chế chi tiết nhìn thấy. Phân tích mô tả này chỉ phản ánh đặc điểm của dữ liệu.</p>
       <p class="source">Nguồn trong repo · Số ảnh đếm từ data/raw/train và data/raw/test. Số ảnh test từng lớp đã đối chiếu với hai báo cáo đánh giá.</p>`) +
    study("Ảnh mẫu theo lớp", "Bảy ảnh cố định từ tập test, chọn theo tên tệp trong từng lớp.",
      `<div class="samples">${classes.map(key => `<figure data-emotion="${key}"><button type="button" class="sample-choice" data-emotion="${key}" aria-pressed="false" aria-label="Chọn ${labels[key]}"><img class="sample-photo" src="${root}${key}.jpg" width="48" height="48" alt="Ảnh FER2013 có nhãn ${labels[key]}"></button><figcaption><img class="sample-emotion" src="/static/assets/${key}.svg" width="28" height="28" alt="">${labels[key]}</figcaption></figure>`).join("")}</div>`);

  const comparison = `<table class="metrics"><thead><tr><th scope="col">Mô hình</th><th scope="col">Accuracy</th><th scope="col">Macro F1</th></tr></thead>
    <tbody>${full.map((model, i) => `<tr><th scope="row">${models[i]}</th><td>${percent.format(model.accuracy)}</td><td>${percent.format(model.macro_f1)}</td></tr>`).join("")}</tbody></table>`;
  const variants = Object.fromEntries([
    ["reference", "Tham chiếu"], ["gamma_0.1", "Gamma 0,1"], ["gamma_0.5", "Gamma 0,5"], ["gamma_1", "Gamma 1"],
    ["sigma1_1.5", "DoG σ₁ 1,5"], ["sigma1_2", "DoG σ₁ 2"], ["sigma2_2", "DoG σ₂ 2"], ["sigma2_8", "DoG σ₂ 8"], ["lbp16_r2", "LBP P16/R2"],
    ["full", "Đầy đủ"], ["no_dog", "Bỏ DoG"], ["no_illumination", "Bỏ chuẩn hóa"], ["global_lbp", "LBP toàn ảnh"]
  ]);
  const variantBars = (rows) => bars("Chỉ số trên validation (%)", metrics, ["var(--lbp)", "var(--lbp-f1)"],
    rows.map(([name, ...values]) => [variants[name], ...values]), value => percent.format(value), 1);

  get("evaluation-content").innerHTML =
    linkedControls(true) + study("Kết quả trên toàn bộ tập test", wholeTest, comparison +
      `<p>HOG–SVM đạt Accuracy và Macro F1 cao hơn LBP–SVM trên ảnh gốc.</p>` +
      bars("F1 từng lớp (%)", models, modelStyles, classes.map((key, i) => [labels[key], ...full.map(model => model.f1[i])]), value => percent.format(value), 1, { y: 'Cảm xúc', x: 'F1 (%)', classes }) +
      scatterPlot(classes, distribution, full) + `<p>Quan sát mô tả giữa quy mô lớp và F1; không chứng minh quan hệ nhân quả.</p>` +
      `<div class="chart"><div class="matrix-controls"><label for="matrix-model">Mô hình cho ma trận nhầm lẫn</label>
        <select id="matrix-model">${models.map((model, i) => `<option value="${i}">${model}</option>`).join("")}</select></div><div id="matrix-content"></div></div>` +
      sources(ids.slice(0, 2), "REPORT.md")) +
    study("E1 · Phân tầng theo chỉ báo ánh sáng", wholeTest,
      `<p>Kết quả hai mô hình thay đổi ra sao giữa các nhóm theo độ lệch chuẩn mức xám và tỷ lệ pixel tối?</p>` +
      bars("Macro F1 theo tầng (%)", models, modelStyles, e1.map(([tier, count, ...scores]) => [`${tier} · ${number.format(count)} ảnh`, ...scores]), value => percent.format(value), 1, { y: 'Tầng ánh sáng', x: 'Macro F1 (%)' }) +
      `<p>HOG có Macro F1 cao hơn ở cả ba tầng. C1 chỉ có 60 ảnh. Các ngưỡng còn nhạy với tóc, nền và góc mặt.</p>
      <details><summary>Cách xác định các tầng</summary><p>C1 có độ lệch chuẩn ≤ 25 và tối đa 5% pixel dưới mức xám 40. C3 có độ lệch chuẩn &gt; 50 hoặc hơn 25% pixel dưới mức xám 40. C2 gồm các ảnh còn lại.</p></details>` +
      sources([ids[2]], "tier_metrics.csv")) +
    study("E2 · Khảo sát tham số", development,
      `<p>Đổi từng tham số Gamma, DoG hoặc LBP ảnh hưởng thế nào đến kết quả?</p>` + variantBars(e2.rows) +
      `<p>Gamma 0,5 có kết quả cao nhất trong chín cấu hình trên split này (Accuracy 45,00%, Macro F1 37,74%). Khảo sát dùng một split và thiếu mã định danh người.</p>` +
      sources([ids[3]], "metrics.csv")) +
    study("E3 · Đóng góp từng thành phần", development,
      `<p>Kết quả thay đổi ra sao khi bỏ DoG, bỏ toàn bộ chuẩn hóa ánh sáng hoặc dùng histogram LBP toàn ảnh?</p>` + variantBars(e3) +
      `<p>So với pipeline đầy đủ, bỏ DoG giảm 7,14 điểm phần trăm Macro F1, còn LBP toàn ảnh giảm 14,47 điểm. Bỏ toàn bộ chuẩn hóa tăng 0,20 điểm. Thay đổi biểu diễn cũng ảnh hưởng đến gamma tự tính của SVM. Kết quả trên một split chưa có kiểm định thống kê.</p>` +
      sources([ids[4]], "metrics.csv")) +
    study("E4 · Giảm sáng và che đen", `${number.format(e4.count)} ảnh FER2013 test · Cùng ảnh ở mọi mức · Hai mô hình cố định`,
      `<p>Hai mô hình giữ được bao nhiêu thông tin phân loại khi giảm sáng đồng đều hoặc che đen cứng từ bên trái?</p>
      <div class="study-grid"><div>${degradationPlot("Giảm sáng", e4.dim, true)}</div><div>${degradationPlot("Che đen từ trái", e4.mask)}</div></div>
      <p>LBP có Macro F1 cao hơn ở cả năm mức giảm sáng dương. Khi che trái 25%, Macro F1 của LBP còn 4,24% và cả 350 ảnh đều được dự đoán Buồn bã. Khi ảnh đen hoàn toàn, cả hai mô hình luôn dự đoán Giận dữ.</p>
      <p>Phép che đen xóa nội dung và tạo biên cứng. Các biến đổi tổng hợp trên tập con này chưa kiểm chứng bóng đổ hoặc nhiễu cảm biến trong ảnh chụp thực tế.</p>
      <figure class="evidence"><a href="${root}failure-examples.png" aria-label="Mở ảnh ca dự đoán sai ở kích thước gốc"><img loading="lazy" src="${root}failure-examples.png" alt="Ba cặp ảnh gốc và ảnh biến đổi khiến dự đoán từ đúng thành sai trong E4"></a>
      <figcaption>Ba ca từ đúng thành sai · HOG giảm sáng: Giận dữ → Sợ hãi. HOG che 50%: Ghê tởm → Buồn bã. LBP che 25%: Sợ hãi → Buồn bã.</figcaption></figure>` +
      sources([ids[5]], "metrics.csv"));

  const select = get("matrix-model");
  const short = ["BT", "VV", "BB", "NN", "GD", "GT", "SH"];
  function renderMatrix() {
    const i = Number(select.value);
    const headers = short.map((code, j) => `<th scope="col" aria-label="${labels[classes[j]]}">${code}</th>`).join("");
    get("matrix-content").innerHTML = `<table class="matrix" style="--series:${modelStyles[i]}">
      <caption>${models[i]} · X: Nhãn dự đoán · Y: Nhãn thực tế · Đơn vị: ảnh. Màu đậm hơn biểu thị tỷ lệ lớn hơn trong cùng hàng.</caption>
      <thead><tr><th scope="col">Nhãn</th>${headers}</tr></thead>
      <tbody>${full[i].matrix.map((row, j) => {
        const total = row.reduce((sum, n) => sum + n, 0);
        return `<tr><th scope="row" aria-label="${labels[classes[j]]}">${short[j]}</th>${row.map((n, k) =>
          `<td data-matrix-row="${classes[j]}" data-matrix-col="${classes[k]}" style="--shade:${total ? 36 * n / total : 0}%" ${j === k ? "data-diagonal" : ""}><button type="button" class="matrix-cell" data-detail="${attribute(`${models[i]} · Thực tế ${labels[classes[j]]} → Dự đoán ${labels[classes[k]]}: ${number.format(n)} ảnh (${percent.format(total ? n / total : 0)} trong hàng)`)}" aria-label="${attribute(`${labels[classes[j]]} → ${labels[classes[k]]}: ${number.format(n)} ảnh`)}">${number.format(n)}</button></td>`).join("")}</tr>`;
      }).join("")}</tbody></table>
      <p class="scope">${short.map((code, j) => `${code} = ${labels[classes[j]]}`).join(" · ")}</p>`;
  }
  function updateSelection() {
    document.querySelectorAll('[data-emotion]').forEach(el => {
      const selected = el.dataset.emotion === edaState.emotion;
      el.classList.toggle('eda-selected', selected);
      if (el.matches('button, [role="button"]')) el.setAttribute('aria-pressed', String(selected));
    });
    document.querySelectorAll('[data-selected-emotion]').forEach(el => { el.textContent = edaState.emotion ? `Đang chọn: ${labels[edaState.emotion]}` : 'Tất cả cảm xúc'; });
    document.querySelectorAll('[data-clear-emotion]').forEach(el => { el.disabled = !edaState.emotion; });
    document.querySelectorAll('[data-model]').forEach(el => { el.classList.toggle('eda-muted', edaState.model !== null && Number(el.dataset.model) !== edaState.model); });
    document.querySelectorAll('[data-model-focus]').forEach(el => { el.value = edaState.model ?? ''; });
    document.querySelectorAll('[data-matrix-row]').forEach(el => { el.classList.toggle('matrix-related', !!edaState.emotion && [el.dataset.matrixRow, el.dataset.matrixCol].includes(edaState.emotion)); });
  }
  function detail(target) {
    const item = target.closest('[data-detail]');
    document.querySelectorAll('[data-eda-detail]').forEach(el => {
      el.hidden = !item;
      if (item) el.textContent = item.dataset.detail;
    });
  }
  for (const panel of [get('data-content'), get('evaluation-content')]) {
    panel.addEventListener('click', event => {
      const choice = event.target.closest('[data-emotion]');
      if (choice) edaState.emotion = edaState.emotion === choice.dataset.emotion ? null : choice.dataset.emotion;
      if (event.target.closest('[data-clear-emotion]')) edaState.emotion = null;
      detail(event.target);
      updateSelection();
    });
    panel.addEventListener('keydown', event => {
      if (event.key === 'Escape') document.querySelectorAll('[data-eda-detail]').forEach(el => { el.hidden = true; });
      if (event.target.matches('circle[role="button"]') && ['Enter', ' '].includes(event.key)) {
        event.preventDefault();
        event.target.dispatchEvent(new MouseEvent('click', { bubbles: true }));
      }
    });
    panel.addEventListener('mouseover', event => detail(event.target));
    panel.addEventListener('focusin', event => detail(event.target));
    panel.addEventListener('mouseleave', () => document.querySelectorAll('[data-eda-detail]').forEach(el => { el.hidden = true; }));
    panel.addEventListener('focusout', () => document.querySelectorAll('[data-eda-detail]').forEach(el => { el.hidden = true; }));
  }
  get('evaluation-content').addEventListener('change', event => {
    if (event.target.matches('[data-model-focus]')) {
      edaState.model = event.target.value === '' ? null : Number(event.target.value);
      if (edaState.model !== null) { select.value = String(edaState.model); renderMatrix(); }
      updateSelection();
    }
  });
  select.addEventListener("change", () => { edaState.model = Number(select.value); renderMatrix(); updateSelection(); });
  renderMatrix();
  updateSelection();
}

async function loadEvidence() {
  evidenceLoaded = true;
  const panels = [get("data-content"), get("evaluation-content")];
  panels.forEach(panel => { panel.textContent = "Đang tải số liệu…"; });
  try {
    const response = await fetch(root + "results.json");
    if (!response.ok) throw new Error("results");
    renderEvidence(await response.json());
  } catch {
    evidenceLoaded = false;
    panels.forEach(panel => {
      panel.innerHTML = '<p role="alert">Không tải được số liệu.</p><button class="secondary" type="button">Tải lại số liệu</button>';
      panel.querySelector("button").addEventListener("click", loadEvidence);
    });
  }
}
