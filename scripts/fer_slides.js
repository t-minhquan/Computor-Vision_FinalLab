/* FER Lab: offline presentation controller. No external services or libraries. */
class SlidePresentation {
  constructor() {
    this.slides = [...document.querySelectorAll('.slide')];
    this.deck = document.querySelector('.deck');
    this.index = 0;
    this.wheelAt = 0;
    this.picker = document.getElementById('slide-picker');
    this.dialog = document.getElementById('slide-dialog');
    this.notes = document.getElementById('notes-panel');
    this.tooltip = document.getElementById('chart-tooltip');
    this.slides.forEach((slide, index) => {
      const option = document.createElement('option');
      option.value = index;
      option.textContent = `${String(index + 1).padStart(2, '0')} · ${slide.dataset.title}`;
      this.picker.append(option);
    });
    document.getElementById('previous').onclick = () => this.go(this.index - 1);
    document.getElementById('next').onclick = () => this.go(this.index + 1);
    document.getElementById('print').onclick = () => window.print();
    document.getElementById('fullscreen').onclick = () => this.fullscreen();
    document.getElementById('overview').onclick = () => this.overview();
    document.getElementById('notes-toggle').onclick = () => this.toggleNotes();
    document.getElementById('dialog-close').onclick = () => this.dialog.close();
    this.picker.onchange = () => this.go(Number(this.picker.value));
    document.querySelectorAll('[data-go]').forEach(button => {
      button.onclick = () => this.go(this.slides.findIndex(slide => slide.dataset.key === button.dataset.go));
    });
    this.dialog.addEventListener('close', () => {
      document.getElementById('dialog-content').replaceChildren();
      this.returnFocus?.isConnected && !this.returnFocus.closest('[inert]')
        ? this.returnFocus.focus() : this.focusTitle();
    });
    this.dialog.addEventListener('click', event => { if (event.target === this.dialog) this.dialog.close(); });
    window.addEventListener('resize', () => this.resize());
    window.visualViewport?.addEventListener('resize', () => this.resize());
    new ResizeObserver(() => this.resize()).observe(document.querySelector('.controls'));
    window.addEventListener('hashchange', () => this.go(this.hashIndex(), false));
    document.addEventListener('fullscreenchange', () => {
      const button = document.getElementById('fullscreen');
      button.setAttribute('aria-pressed', String(!!document.fullscreenElement));
      button.textContent = document.fullscreenElement ? 'Thoát toàn màn hình' : 'Toàn màn hình';
      this.resize();
    });
    document.addEventListener('keydown', event => this.keydown(event));
    this.deck.addEventListener('wheel', event => {
      if (this.dialog.open || event.target.closest('[data-zoom], button, select')) return;
      event.preventDefault();
      if (Math.abs(event.deltaY) > 45 && Date.now() - this.wheelAt > 800) {
        this.wheelAt = Date.now();
        this.go(this.index + Math.sign(event.deltaY));
      }
    }, { passive: false });
    let start = null;
    this.deck.addEventListener('touchstart', event => {
      start = event.touches.length === 1 && !event.target.closest('button, select, [data-zoom]')
        ? { x: event.touches[0].clientX, y: event.touches[0].clientY } : null;
    }, { passive: true });
    this.deck.addEventListener('touchcancel', () => { start = null; });
    this.deck.addEventListener('touchend', event => {
      if (!start || this.dialog.open) return;
      const dx = event.changedTouches[0].clientX - start.x;
      const dy = event.changedTouches[0].clientY - start.y;
      if (Math.abs(dx) > 50 && Math.abs(dx) > Math.abs(dy)) this.go(this.index + (dx < 0 ? 1 : -1));
      start = null;
    }, { passive: true });
    document.addEventListener('click', event => {
      const zoom = event.target.closest('[data-zoom]');
      if (zoom && !this.dialog.open && !event.target.closest('button')) this.zoom(zoom);
    });
    document.querySelectorAll('[data-zoom]').forEach(element => {
      element.tabIndex = 0;
      element.setAttribute('aria-haspopup', 'dialog');
      element.addEventListener('keydown', event => {
        if (!['Enter', ' '].includes(event.key) || event.target !== element) return;
        event.preventDefault(); event.stopPropagation(); this.zoom(element);
      });
    });
    document.querySelectorAll('svg.chart title').forEach(title => {
      const mark = title.parentElement;
      mark.dataset.tip = title.textContent;
      mark.tabIndex = 0;
      mark.setAttribute('role', 'img');
      mark.setAttribute('aria-label', title.textContent);
    });
    document.addEventListener('pointerover', event => this.detail(event.target));
    document.addEventListener('focusin', event => this.detail(event.target));
    document.addEventListener('pointerout', event => {
      if (event.target.closest('[data-tip]') !== event.relatedTarget?.closest?.('[data-tip]')) this.tooltip.hidden = true;
    });
    document.addEventListener('focusout', () => { this.tooltip.hidden = true; });
    document.querySelectorAll('[data-matrix-mode]').forEach(button => {
      button.onclick = () => this.matrixMode(button.dataset.matrixMode);
    });
    this.matrixMode('count');
    this.go(this.hashIndex(), false, false);
    this.resize();
  }

  hashIndex() {
    const raw = location.hash.slice(1);
    const byKey = this.slides.findIndex(slide => slide.dataset.key === raw);
    if (byKey >= 0) return byKey;
    const number = Number(raw);
    return Number.isInteger(number) && number >= 1 && number <= this.slides.length ? number - 1 : 0;
  }

  resize() {
    const controlsHeight = document.querySelector('.controls').getBoundingClientRect().height + 20;
    const noteWidth = !this.notes.hidden && innerWidth >= 900 ? Math.min(390, innerWidth * .3) : 0;
    const noteHeight = !this.notes.hidden && innerWidth < 900 ? Math.min(420, innerHeight * .46) : 0;
    const width = Math.max(1, innerWidth - noteWidth - 16);
    const height = Math.max(1, innerHeight - controlsHeight - noteHeight - 16);
    document.documentElement.style.setProperty('--scale', Math.min(width / 1920, height / 1080));
    document.documentElement.style.setProperty('--controls-height', `${controlsHeight}px`);
    this.deck.style.left = `${(innerWidth - noteWidth) / 2}px`;
    this.deck.style.top = `${(innerHeight - controlsHeight - noteHeight) / 2}px`;
  }

  focusTitle() { this.slides[this.index].querySelector('h1,h2').focus({ preventScroll: true }); }

  go(index, hash = true, focus = true) {
    if (!Number.isInteger(index)) return;
    this.index = Math.max(0, Math.min(this.slides.length - 1, index));
    this.tooltip.hidden = true;
    this.slides.forEach((slide, position) => {
      slide.classList.toggle('active', position === this.index);
      slide.setAttribute('aria-hidden', String(position !== this.index));
      slide.inert = position !== this.index;
    });
    const active = this.slides[this.index];
    this.picker.value = this.index;
    document.getElementById('previous').disabled = this.index === 0;
    document.getElementById('next').disabled = this.index === this.slides.length - 1;
    document.getElementById('position').textContent = `${this.index + 1} / ${this.slides.length}`;
    document.getElementById('progress').style.width = `${100 * (this.index + 1) / this.slides.length}%`;
    document.getElementById('announcement').textContent = `Trang ${this.index + 1}: ${active.dataset.title}`;
    document.getElementById('notes-title').textContent = `${this.index + 1}. ${active.dataset.title}`;
    document.getElementById('notes-content').innerHTML = active.querySelector('.speaker-notes').innerHTML;
    if (hash) history.replaceState(null, '', '#' + (this.index + 1));
    if (focus && !this.dialog.open) this.focusTitle();
  }

  keydown(event) {
    if (event.key === 'Escape') {
      this.tooltip.hidden = true;
      if (this.dialog.open) { event.preventDefault(); this.dialog.close(); return; }
      if (!this.notes.hidden) this.toggleNotes();
    }
    if (this.dialog.open || event.altKey || event.ctrlKey || event.metaKey || event.target.closest('select,input,textarea,[contenteditable="true"]')) return;
    if (event.target.closest('button,[data-zoom]') && [' ', 'Enter'].includes(event.key)) return;
    const moves = { ArrowRight: 1, ArrowDown: 1, PageDown: 1, ' ': 1, ArrowLeft: -1, ArrowUp: -1, PageUp: -1 };
    if (Object.hasOwn(moves, event.key)) { event.preventDefault(); this.go(this.index + moves[event.key]); }
    if (event.key === 'Home' || event.key === 'End') { event.preventDefault(); this.go(event.key === 'Home' ? 0 : this.slides.length - 1); }
    if (event.repeat) return;
    if (event.key.toLowerCase() === 'f') this.fullscreen();
    if (event.key.toLowerCase() === 'o') this.overview();
    if (event.key.toLowerCase() === 'n') this.toggleNotes();
  }

  openDialog(title) {
    this.returnFocus = document.activeElement;
    this.tooltip.hidden = true;
    document.getElementById('dialog-title').textContent = title;
    document.getElementById('dialog-content').replaceChildren();
    this.dialog.showModal();
  }

  overview() {
    this.openDialog('Mục lục · 25 trang chính + 4 phụ lục');
    const grid = document.createElement('div'); grid.className = 'overview-grid';
    this.slides.forEach((slide, index) => {
      const button = document.createElement('button');
      button.textContent = `${String(index + 1).padStart(2, '0')} · ${slide.dataset.title}`;
      button.setAttribute('aria-current', String(index === this.index));
      button.onclick = () => { this.go(index); this.returnFocus = null; this.dialog.close(); };
      grid.append(button);
    });
    document.getElementById('dialog-content').append(grid);
  }

  zoom(element) {
    this.openDialog(element.dataset.zoom || 'Hình minh họa');
    const clone = element.cloneNode(true);
    clone.removeAttribute('tabindex'); clone.removeAttribute('data-zoom'); clone.classList.add('zoomed');
    clone.querySelectorAll('[tabindex]').forEach(child => child.removeAttribute('tabindex'));
    document.getElementById('dialog-content').append(clone);
  }

  toggleNotes() {
    this.notes.hidden = !this.notes.hidden;
    document.getElementById('notes-toggle').setAttribute('aria-expanded', String(!this.notes.hidden));
    this.resize();
  }

  detail(target) {
    const mark = target.closest('[data-tip]');
    this.tooltip.hidden = !mark;
    if (mark) this.tooltip.textContent = mark.dataset.tip;
  }

  matrixMode(mode) {
    document.querySelectorAll('[data-matrix-mode]').forEach(button => button.setAttribute('aria-pressed', String(button.dataset.matrixMode === mode)));
    document.querySelectorAll('[data-count]').forEach(cell => { cell.textContent = mode === 'count' ? cell.dataset.count : cell.dataset.rate; });
  }

  async fullscreen() {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await document.documentElement.requestFullscreen();
    } catch { document.getElementById('announcement').textContent = 'Trình duyệt chưa cho phép toàn màn hình. Có thể dùng F11.'; }
  }
}
window.presentation = new SlidePresentation();
