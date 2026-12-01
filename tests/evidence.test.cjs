const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const vm = require('node:vm');
const source = readFileSync(join(__dirname, '../src/api/static/evidence.js'), 'utf8');
const data = JSON.parse(readFileSync(join(__dirname, '../src/api/static/evidence/results.json'), 'utf8'));

function setup() {
  const elements = new Map();
  const selected = { dataset: { emotion: 'fear' }, classList: { toggle() {} }, matches: () => true, setAttribute(name, value) { this[name] = value; } };
  const status = {};
  const model = { dataset: { model: '0' }, classList: { toggle(name, value) { this[name] = value; } } };
  const matrix = { dataset: { matrixRow: 'fear', matrixCol: 'anger' }, classList: { toggle(name, value) { this[name] = value; } } };
  const context = {
    Intl, labels: Object.fromEntries(data.classes.map(key => [key, key])),
    get(id) {
      if (!elements.has(id)) elements.set(id, { value: '0', listeners: {}, addEventListener(name, callback) { this.listeners[name] = callback; } });
      return elements.get(id);
    },
    document: { querySelectorAll(selector) {
      return ({ '[data-emotion]': [selected], '[data-selected-emotion]': [status], '[data-model]': [model], '[data-matrix-row]': [matrix] })[selector] || [];
    } },
  };
  vm.createContext(context);
  // No navigation elements are needed for these focused evidence tests.
  vm.runInContext(source, context);
  return { context, elements, selected, status, model, matrix, run: code => vm.runInContext(code, context) };
}

test('shares normalize each split independently and handle empty splits', () => {
  const ui = setup();
  const values = ui.run(`shares(${JSON.stringify(data.distribution)})`);
  for (const i of [0, 1]) assert.ok(Math.abs(values.reduce((sum, row) => sum + row[i], 0) - 1) < 1e-12);
  assert.equal(values[5][1], 111 / 7178);
  assert.equal(ui.run('shares([[0, 0]])[0][0]'), 0);
});

test('rendering preserves source data and exposes axes, classes and exact matrix counts', () => {
  const ui = setup();
  ui.context.data = structuredClone(data);
  ui.run('renderEvidence(data)');
  assert.deepEqual(ui.context.data, data);
  const content = ui.elements.get('data-content').innerHTML;
  const evaluation = ui.elements.get('evaluation-content').innerHTML;
  const matrix = ui.elements.get('matrix-content').innerHTML;
  assert.ok(content.includes('Tỷ trọng lớp trong Train và Test'));
  assert.ok(evaluation.includes('Quy mô lớp và khả năng phân loại'));
  assert.ok(matrix.includes('X: Nhãn dự đoán · Y: Nhãn thực tế'));
  assert.ok(matrix.includes('670 ảnh'));
  assert.equal((matrix.match(/class="matrix-cell"/g) || []).length, 49);
  for (const key of data.classes) assert.ok(content.includes(`data-emotion="${key}"`));
  assert.ok(![content, evaluation, matrix].some(html => /NaN|undefined/.test(html)));
});

test('emotion selection, clearing and model changes update linked views', () => {
  const ui = setup();
  ui.context.data = data;
  ui.run('renderEvidence(data)');
  const target = { closest(selector) { return selector === '[data-emotion]' ? ui.selected : null; } };
  ui.elements.get('data-content').listeners.click({ target });
  assert.equal(ui.selected['aria-pressed'], 'true');
  assert.equal(ui.status.textContent, 'Đang chọn: fear');
  assert.equal(ui.matrix.classList['matrix-related'], true);
  ui.elements.get('matrix-model').value = '1';
  ui.elements.get('matrix-model').listeners.change();
  assert.equal(ui.model.classList['eda-muted'], true);
  assert.ok(ui.elements.get('matrix-content').innerHTML.includes('664 ảnh'));
  ui.elements.get('evaluation-content').listeners.click({ target: { closest: selector => selector === '[data-clear-emotion]' ? {} : null } });
  assert.equal(ui.selected['aria-pressed'], 'false');
  assert.equal(ui.status.textContent, 'Tất cả cảm xúc');
  assert.equal(ui.matrix.classList['matrix-related'], false);
});

test('E4 uses numeric x positions, orders caps and keeps original outside the curve', () => {
  const ui = setup();
  ui.context.rows = data.e4.dim;
  const chart = ui.run('degradationPlot("Giảm sáng", rows, true)');
  assert.equal((chart.match(/<circle /g) || []).length, 12);
  assert.ok(chart.includes('Tham chiếu ảnh gốc'));
  assert.ok(chart.indexOf('Trần mức xám 0:') < chart.indexOf('Trần mức xám 2:'));
  assert.ok(chart.includes('cx="109.8"')); // 2/20 of a 478-unit numeric axis, not categorical spacing.
});
