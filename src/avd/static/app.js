// AI Video Director browser UI. No build step: plain ES modules, served by the local app.

const $ = (sel, el = document) => el.querySelector(sel);
const view = $('#view');
const GAP = 6, HEAD = 46;

function h(tag, props = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'style') el.style.cssText = v;
    else if (k === 'dataset') Object.assign(el.dataset, v);
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k in el && k !== 'list') el[k] = v;
    else el.setAttribute(k, v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) el.append(kid);
  return el;
}

async function api(url, body) {
  const opts = body === undefined ? {} : { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) };
  const r = await fetch(url, opts);
  if (!r.ok) {
    let detail = r.statusText;
    try { detail = (await r.json()).detail || detail; } catch { /* not JSON */ }
    throw new Error(detail);
  }
  return r.json();
}

let toastTimer;
function toast(message) {
  const el = $('#toast');
  el.textContent = message;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 4500);
}

// The reason a clip or photo cannot be loaded (a locked or unplugged drive, a moved file), from the server.
async function whyNoFile(src) {
  try {
    const r = await fetch(src.split('#')[0], { headers: { Range: 'bytes=0-0' } });
    if (!r.ok) return (await r.json()).detail || 'This file could not be opened.';
  } catch { return 'This file could not be opened.'; }
  return 'Your browser cannot play this file.';
}

// When a player or picture fails to load, say why in its place rather than leaving it blank.
function explainFailure(el) {
  el.addEventListener('error', async () => {
    const src = el.currentSrc || el.src;
    if (!src || el.dataset.failed) return;
    el.dataset.failed = '1';
    const why = await whyNoFile(src);
    el.style.display = 'none';
    el.after(h('div', { class: 'loadfail' }, h('div', { class: 'big' }, '⚠'), why));
  });
  return el;
}

const num = n => Number(n || 0).toLocaleString();
const pad = n => String(n).padStart(2, '0');
function fmtDur(s) {
  s = Math.round(s || 0);
  const m = Math.floor(s / 60);
  return m >= 60 ? `${Math.floor(m / 60)}:${pad(m % 60)}:${pad(s % 60)}` : `${m}:${pad(s % 60)}`;
}
const dayFmt = new Intl.DateTimeFormat(undefined, { weekday: 'short', day: 'numeric', month: 'short', year: 'numeric' });
const monthFmt = new Intl.DateTimeFormat(undefined, { month: 'long', year: 'numeric' });
const timeFmt = new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' });
const fmtDay = d => dayFmt.format(new Date(`${d}T12:00:00`));
const fmtMonth = m => monthFmt.format(new Date(`${m}-15T12:00:00`));
const STATE_LABEL = { pin: 'Must use', exclude: "Don't use" };

const S = {
  project: null, projects: [], progress: null,
  items: [], byId: new Map(), folders: [],
  people: [], personById: new Map(),
  view: 'library',
  groupBy: 'date', kind: 'all', choice: 'all', person: null, query: '', queryIds: null, tile: 170,
  rows: [], flat: [], groups: [], cols: 1, mounted: new Map(), focus: -1, frames: new Map(),
  scroller: null, spacer: null, observer: null,
  showHidden: false, calN: 12,
};

// ------------------------------------------------------------------ data

function applyState(st) {
  S.project = st.project;
  S.projects = st.projects;
  $('#projectName').textContent = S.project ? S.project.name : '';
  if (S.project) S.progress = { ...(S.progress || {}), running: S.project.running, summary: S.project.summary };
  drawLook();
  updatePill();
  updateTabs();
}

// The Photos tab is there only when photo highlights are turned on, near the bottom of the Project tab.
const photosOn = () => !!(S.project && S.project.settings.photo_highlights);
function updateTabs() {
  $('#tabs button[data-view="photos"]').hidden = !photosOn();
}

async function loadLibrary() {
  const lib = await api('/api/library');
  S.items = lib.items;
  S.folders = lib.folders;
  S.byId = new Map(S.items.map(it => [it.id, it]));
  S.frames.clear();
}

async function loadPeople() {
  setPeople((await api('/api/people')).people);
}

// How much a person matters to the film. The icon is shown wherever the person is.
const TIERS = [
  { key: 'star', icon: '★', label: 'Star', hint: 'The film is about them' },
  { key: 'costar', icon: '✦', label: 'Co-star', hint: 'In most of the story' },
  { key: 'character', icon: '●', label: 'Plot character', hint: 'Matters in some scenes or events' },
  { key: 'extra', icon: '○', label: 'Extra', hint: 'Recognised, but not someone to seek out' },
];
const tierOf = key => TIERS.find(t => t.key === key);
const tierRank = key => { const i = TIERS.findIndex(t => t.key === key); return i < 0 ? TIERS.length : i; };
const personLabel = p => `${tierOf(p.tier) ? `${tierOf(p.tier).icon} ` : ''}${p.name || `Person ${p.id}`}`;

function setPeople(people) {
  S.people = people;
  S.personById = new Map();  // every face group of a person leads to that person
  for (const p of people) for (const id of p.ids) S.personById.set(id, p);
}

function updatePill() {
  const pill = $('#pill');
  const p = S.progress;
  if (!S.project || !p) { pill.hidden = true; return; }
  pill.hidden = false;
  const s = p.summary;
  const total = s.visual_done + s.visual_pending;
  const scanning = !!p.scanning;
  pill.classList.toggle('busy', scanning);
  if (scanning) pill.textContent = `Scanning… ${Math.round(100 * ((p.scan && p.scan.fraction) || 0))}%`;
  else if (!total) pill.textContent = S.project.sources.length ? 'Not scanned yet' : 'No files yet';
  else if (s.visual_pending || s.speech_pending) pill.textContent = `${num(s.visual_pending + s.speech_pending)} scanning steps to go`;
  else pill.textContent = 'Scanned';
}

// Quit: save first if you like, decide about anything still running, then close the app.
async function quitApp() {
  let st = null;
  try { st = await api('/api/state'); } catch { /* the app may already be gone */ }
  if (st && st.project && st.project.unsaved) {
    const answer = await ask(`“${st.project.name}” has changes that are not saved.`, ['Save and quit', 'Quit without saving', 'Cancel']);
    if (!answer || answer === 'Cancel') return;
    if (answer === 'Save and quit') {
      try {
        toast('Saving…');
        const r = await api('/api/project/save', {});
        toast(`Saved ${r.path}`);
      } catch (err) {
        if ((await ask(`It could not be saved: ${err.message}`, ['Quit anyway', 'Cancel'])) !== 'Quit anyway') return;
      }
    }
  }
  let stop = false;
  let working = [];
  try { working = (await api('/api/busy')).busy; } catch { /* nothing to ask about */ }
  if (working.length) {
    const what = working.join(' and ');
    const answer = await ask(`${what[0].toUpperCase()}${what.slice(1)} ${working.length > 1 ? 'are' : 'is'} still running.`,
      ['Let it finish, and quit', 'Stop it and quit', 'Cancel']);
    if (!answer || answer === 'Cancel') return;
    stop = answer === 'Stop it and quit';
  } else if (!st || !st.project || !st.project.unsaved) {
    if ((await ask('Close AI Video Director?', ['Quit', 'Cancel'])) !== 'Quit') return;
  }
  let left = [];
  try { left = (await api('/api/quit', { stop })).left_running; } catch { /* already closed */ }
  S.project = null;  // no more polling
  document.body.replaceChildren(h('div', { class: 'closed' },
    h('h2', {}, 'AI Video Director has closed'),
    h('p', {}, left.length ? `${left.join(' and ')} carries on in the background; open the app again to see how it went.` : 'Everything is stopped.'),
    h('p', { class: 'dim' }, 'You can close this tab. To start again, run run.bat (or ./run.sh).')));
  window.close();  // works only where the browser allows it
}

async function poll() {
  if (!S.project) return;
  let p;
  try { p = await api('/api/progress'); } catch { return; }
  const wasScanning = S.progress && S.progress.scanning;
  S.progress = p;
  updatePill();
  if (S.view === 'scan') drawScan();
  if (wasScanning && !p.scanning) {
    await Promise.all([loadLibrary(), loadPeople()]);
    if (!['setup', 'scan'].includes(S.view)) show(S.view);
    toast(p.scan && p.scan.done ? 'The scan has finished.' : 'The scan has stopped.');
  }
}

// ------------------------------------------------------------------ navigation

function show(name) {
  S.view = name;
  for (const b of document.querySelectorAll('#tabs button')) b.classList.toggle('on', b.dataset.view === name);
  if (S.observer) { S.observer.disconnect(); S.observer = null; }
  S.scroller = null;
  S.mounted.clear();
  tlpPause();  // leaving the timeline stops its playback, music included
  view.replaceChildren();
  clearTimeout(F.timer);
  clearTimeout(F.smartTimer);
  ({ library: renderLibrary, people: renderPeople, film: renderFilm, timeline: renderTimeline, photos: renderPhotos, setup: renderSetup, scan: renderScan })[name]();
}

function emptyState(title, text, action) {
  return h('div', { class: 'empty' }, h('h2', {}, title), h('p', {}, text), action);
}

// ------------------------------------------------------------------ library

function filtered() {
  return S.items.filter(it =>
    (S.kind === 'all' || it.k === S.kind) &&
    (S.choice === 'all' || (S.choice === 'none' ? !it.c : it.c === S.choice)) &&
    (!S.person || it.pe.some(id => S.person.ids.has(id))) &&
    (!S.queryIds || S.queryIds.has(it.id)));
}

function personOptions() {
  const named = S.people.filter(p => p.name && !p.hidden)
    .sort((a, b) => (tierRank(a.tier) - tierRank(b.tier)) || a.name.localeCompare(b.name));
  const opts = [h('option', { value: '' }, 'Anyone')];
  for (const p of named) opts.push(h('option', { value: p.name, selected: S.person && S.person.label === p.name }, personLabel(p)));
  if (S.person && !named.some(p => p.name === S.person.label)) opts.push(h('option', { value: S.person.label, selected: true }, S.person.label));
  return opts;
}

function personFilter(label) {
  if (!label) return null;
  const person = S.people.find(p => p.name === label);
  return person ? { label, ids: new Set(person.ids) } : S.person;
}

function renderLibrary() {
  if (!S.project) return show('setup');
  if (!S.items.length) {
    view.append(emptyState('Nothing in the library yet', S.project.sources.length
      ? 'Scan the footage on the Scan tab: what it finds appears here as it goes.' : 'Add your folders on the Project tab, then scan them on the Scan tab.'));
    return;
  }
  let searchTimer;
  const seg = h('div', { class: 'seg' },
    ...[['date', 'By date'], ['folder', 'By folder']].map(([key, label]) =>
      h('button', { class: S.groupBy === key ? 'on' : '', onclick: () => { S.groupBy = key; show('library'); } }, label)));
  const controls = h('div', { class: 'controls' },
    seg,
    h('input', { type: 'search', placeholder: 'Search names and spoken words', value: S.query, oninput: e => {
      clearTimeout(searchTimer);
      const q = e.target.value.trim();
      searchTimer = setTimeout(async () => {
        S.query = q;
        try { S.queryIds = q ? new Set((await api(`/api/search?q=${encodeURIComponent(q)}`)).ids) : null; } catch (err) { toast(err.message); }
        layout();
      }, 250);
    } }),
    h('label', {}, 'Show', h('select', { onchange: e => { S.kind = e.target.value; layout(); } },
      ...[['all', 'Photos and videos'], ['v', 'Videos only'], ['p', 'Photos only']].map(([v, t]) => h('option', { value: v, selected: S.kind === v }, t)))),
    h('label', {}, 'Your choices', h('select', { onchange: e => { S.choice = e.target.value; layout(); } },
      ...[['all', 'Everything'], ['pin', 'Must use'], ['exclude', "Don't use"], ['none', 'Undecided']].map(([v, t]) => h('option', { value: v, selected: S.choice === v }, t)))),
    h('label', {}, 'With', h('select', { onchange: e => { S.person = personFilter(e.target.value); layout(); } }, ...personOptions())),
    h('label', {}, 'Thumbnail size', h('input', { type: 'range', min: 90, max: 360, value: S.tile, oninput: e => { S.tile = +e.target.value; layout(); } })));
  const nav = h('div', { class: 'nav', id: 'nav' });
  const foot = h('div', { class: 'foot', id: 'foot' });
  S.spacer = h('div', { class: 'spacer' });
  S.scroller = h('section', { class: 'scroller', tabIndex: 0 }, S.spacer);
  view.append(h('div', { class: 'library' }, h('aside', { class: 'side' }, controls, nav, foot), S.scroller));

  S.scroller.addEventListener('scroll', mountRows, { passive: true });
  S.scroller.addEventListener('click', onGridClick);
  S.scroller.addEventListener('mousemove', onGridMove);
  S.scroller.addEventListener('mouseout', onGridOut);
  S.scroller.addEventListener('keydown', onGridKey);
  S.observer = new ResizeObserver(() => layout());
  S.observer.observe(S.scroller);
  layout();
}

function layout() {
  if (!S.scroller) return;
  const items = filtered();
  const map = new Map();
  for (const it of items) {
    const key = S.groupBy === 'date' ? it.t.slice(0, 10) : S.folders[it.f];
    if (!map.has(key)) map.set(key, []);
    map.get(key).push(it);
  }
  let keys = [...map.keys()];
  if (S.groupBy === 'folder') keys.sort((a, b) => a.localeCompare(b));
  S.groups = keys.map((key, index) => ({ key, index, title: S.groupBy === 'date' ? fmtDay(key) : key, items: map.get(key) }));

  const width = Math.max(120, S.scroller.clientWidth - 24);
  const cols = Math.max(1, Math.floor((width + GAP) / (S.tile + GAP)));
  const tileH = ((width - GAP * (cols - 1)) / cols) * 0.75;
  S.cols = cols;
  S.rows = [];
  S.flat = [];
  let y = 4;
  for (const g of S.groups) {
    g.y = y;
    S.rows.push({ type: 'head', y, h: HEAD, g });
    y += HEAD;
    for (let i = 0; i < g.items.length; i += cols) {
      S.rows.push({ type: 'tiles', y, h: tileH + GAP, start: S.flat.length + i, n: Math.min(cols, g.items.length - i) });
      y += tileH + GAP;
    }
    for (const it of g.items) S.flat.push(it);
    y += 8;
  }
  S.spacer.style.height = `${y + 40}px`;
  for (const el of S.mounted.values()) el.remove();
  S.mounted.clear();
  if (S.focus >= S.flat.length) S.focus = -1;
  mountRows();
  renderNav();
  renderFoot(items.length);
}

function mountRows() {
  if (!S.scroller) return;
  const top = S.scroller.scrollTop - 600, bottom = S.scroller.scrollTop + S.scroller.clientHeight + 600;
  let lo = 0, hi = S.rows.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (S.rows[mid].y + S.rows[mid].h < top) lo = mid + 1; else hi = mid;
  }
  const want = new Set();
  for (let i = lo; i < S.rows.length && S.rows[i].y <= bottom; i++) want.add(i);
  for (const [i, el] of S.mounted) if (!want.has(i)) { el.remove(); S.mounted.delete(i); }
  for (const i of want) {
    if (S.mounted.has(i)) continue;
    const el = rowEl(S.rows[i]);
    S.mounted.set(i, el);
    S.spacer.append(el);
  }
}

function rowEl(row) {
  if (row.type === 'head') {
    return h('div', { class: 'ghead', style: `top:${row.y}px;height:${row.h}px`, dataset: { g: row.g.index } },
      h('h3', { title: row.g.title }, row.g.title),
      h('span', { class: 'dim small' }, `${num(row.g.items.length)} ${row.g.items.length === 1 ? 'item' : 'items'}`),
      h('div', { class: 'acts' },
        h('button', { dataset: { bulk: 'pin' } }, 'Must use all'),
        h('button', { dataset: { bulk: 'exclude' } }, "Don't use any"),
        h('button', { dataset: { bulk: 'none' } }, 'Clear')));
  }
  const el = h('div', { class: 'row', style: `top:${row.y}px;grid-template-columns:repeat(${S.cols},1fr)` });
  for (let i = 0; i < row.n; i++) el.append(tileEl(S.flat[row.start + i], row.start + i));
  return el;
}

const thumbUrl = it => (it.th ? `/${it.th}` : `/api/quickthumb/${it.id}`);
// Flat Log footage is shown with the same look the film gives it: one curve and a little more colour.
const unlog = on => (on ? 'unlog' : '');
function drawLook() {
  const look = S.project && S.project.options && S.project.options.look;
  if (!look || $('#unlog')) return;
  const bend = ['R', 'G', 'B'].map(c => `<feFunc${c} type="table" tableValues="${look.curve.map(Number).join(' ')}"/>`).join('');
  document.body.insertAdjacentHTML('beforeend', `<svg width="0" height="0" style="position:absolute" aria-hidden="true"><filter id="unlog" x="0" y="0" width="1" height="1" color-interpolation-filters="sRGB"><feComponentTransfer>${bend}</feComponentTransfer><feColorMatrix type="saturate" values="${Number(look.saturation)}"/></filter></svg>`);
}
const tileClass = (it, idx) => `tile ${it.c || ''} ${idx === S.focus ? 'focus' : ''}`;

function tileEl(it, idx) {
  return h('div', { class: tileClass(it, idx), dataset: { idx, id: it.id } },
    h('img', { src: thumbUrl(it), class: unlog(it.lg), alt: '', draggable: false }),
    it.c ? h('span', { class: 'state' }, STATE_LABEL[it.c]) : null,
    it.k === 'v' ? h('span', { class: 'dur' }, fmtDur(it.d)) : null,
    it.sp > 1 ? h('span', { class: 'mark', title: `${Math.round(it.sp)} seconds of speech` }, 'speech') : null,
    h('div', { class: 'acts' },
      h('button', { dataset: { act: 'pin' }, title: 'Must use (M)' }, '✓'),
      h('button', { dataset: { act: 'exclude' }, title: "Don't use (X)" }, '✕')),
    it.k === 'v' ? h('i', { class: 'scrub' }) : null);
}

function refreshTile(it) {
  if (!S.spacer) return;
  const tile = S.spacer.querySelector(`.tile[data-id="${it.id}"]`);
  if (!tile) return;
  tile.className = tileClass(it, +tile.dataset.idx);
  const old = tile.querySelector('.state');
  if (old) old.remove();
  if (it.c) tile.querySelector('img').after(h('span', { class: 'state' }, STATE_LABEL[it.c]));
}

async function setChoice(ids, choice) {
  if (!ids.length) return;
  try { await api('/api/choice', { ids, choice }); } catch (err) { toast(err.message); return; }
  for (const id of ids) {
    const it = S.byId.get(id);
    if (it) { it.c = choice; refreshTile(it); }
  }
  if (S.view === 'library') {
    if (S.choice !== 'all') layout(); else renderFoot();
  }
  syncLightboxButtons();
}
const toggleChoice = (it, choice) => setChoice([it.id], it.c === choice ? null : choice);

function onGridClick(e) {
  const bulk = e.target.closest('[data-bulk]');
  if (bulk) {
    const g = S.groups[+bulk.closest('.ghead').dataset.g];
    setChoice(g.items.map(it => it.id), bulk.dataset.bulk === 'none' ? null : bulk.dataset.bulk);
    return;
  }
  const tile = e.target.closest('.tile');
  if (!tile) return;
  const it = S.byId.get(+tile.dataset.id);
  const act = e.target.closest('[data-act]');
  if (act) return toggleChoice(it, act.dataset.act);
  setFocus(+tile.dataset.idx);
  openLightbox(S.flat, +tile.dataset.idx);
}

function framesOf(id) {
  if (!S.frames.has(id)) S.frames.set(id, api(`/api/media/${id}`).then(d => d.thumbs.map(t => t.path)).catch(() => []));
  return S.frames.get(id);
}

// Moving the pointer across a video tile scrubs through its preview frames.
function onGridMove(e) {
  const tile = e.target.closest('.tile');
  if (!tile) return;
  const it = S.byId.get(+tile.dataset.id);
  if (!it || it.k !== 'v' || it.n < 2) return;
  const frac = Math.min(0.999, Math.max(0, (e.clientX - tile.getBoundingClientRect().left) / tile.clientWidth));
  framesOf(it.id).then(list => {
    if (!list.length || !tile.matches(':hover')) return;
    const src = `/${list[Math.floor(frac * list.length)]}`;
    const img = tile.querySelector('img');
    if (!img.src.endsWith(src)) img.src = src;
    tile.querySelector('.scrub').style.width = `${frac * 100}%`;
  });
}

function onGridOut(e) {
  const tile = e.target.closest('.tile');
  if (!tile || tile.contains(e.relatedTarget)) return;
  const it = S.byId.get(+tile.dataset.id);
  if (!it || it.k !== 'v') return;
  tile.querySelector('img').src = thumbUrl(it);
  tile.querySelector('.scrub').style.width = '0';
}

function setFocus(idx) {
  if (!S.flat.length) return;
  idx = Math.max(0, Math.min(S.flat.length - 1, idx));
  const prev = S.spacer.querySelector('.tile.focus');
  if (prev) prev.classList.remove('focus');
  S.focus = idx;
  const row = S.rows.find(r => r.type === 'tiles' && idx >= r.start && idx < r.start + r.n);
  if (row) {
    const top = S.scroller.scrollTop, height = S.scroller.clientHeight;
    if (row.y < top) S.scroller.scrollTop = row.y - HEAD;
    else if (row.y + row.h > top + height) S.scroller.scrollTop = row.y + row.h - height + 8;
    mountRows();
  }
  const tile = S.spacer.querySelector(`.tile[data-idx="${idx}"]`);
  if (tile) tile.classList.add('focus');
}

function onGridKey(e) {
  if (!S.flat.length || e.ctrlKey || e.metaKey || e.altKey) return;
  const cur = S.focus < 0 ? 0 : S.focus;
  const key = e.key.toLowerCase();
  const moves = { arrowright: 1, arrowleft: -1, arrowdown: S.cols, arrowup: -S.cols };
  if (key in moves) setFocus(S.focus < 0 ? 0 : cur + moves[key]);
  else if (key === 'enter') openLightbox(S.flat, cur);
  else if (key === 'm') toggleChoice(S.flat[cur], 'pin');
  else if (key === 'x') toggleChoice(S.flat[cur], 'exclude');
  else return;
  e.preventDefault();
}

function renderNav() {
  const nav = $('#nav');
  if (!nav) return;
  nav.replaceChildren();
  let entries;
  if (S.groupBy === 'date') {
    const months = new Map();
    for (const g of S.groups) {
      const m = g.key.slice(0, 7);
      if (!months.has(m)) months.set(m, { label: fmtMonth(m), title: fmtMonth(m), key: g.key, count: 0 });
      months.get(m).count += g.items.length;
    }
    entries = [...months.values()];
  } else {
    // Long paths are shortened from the front, since the last folders say the most.
    const short = path => { const parts = path.split('/'); return parts.length > 2 ? `… / ${parts.slice(-2).join(' / ')}` : parts.join(' / '); };
    entries = S.groups.map(g => ({ label: short(g.key), title: g.key, key: g.key, count: g.items.length }));
  }
  for (const entry of entries) {
    nav.append(h('button', { title: entry.title, onclick: () => {
      const group = S.groups.find(g => g.key === entry.key);  // looked up now: positions change when the window does
      if (group) { S.scroller.scrollTop = group.y; mountRows(); }
    } }, h('span', {}, entry.label), h('span', {}, num(entry.count))));
  }
}

function renderFoot(shown) {
  const foot = $('#foot');
  if (!foot) return;
  if (shown === undefined) shown = S.flat.length;
  const pins = S.items.filter(it => it.c === 'pin').length, drops = S.items.filter(it => it.c === 'exclude').length;
  foot.replaceChildren(
    `${num(shown)} of ${num(S.items.length)} shown · ${num(pins)} must use · ${num(drops)} don't use `,
    h('button', { class: 'small', style: 'padding:1px 8px;margin-left:4px', title: 'Reload from the library', onclick: async () => {
      await Promise.all([loadLibrary(), loadPeople()]);
      show('library');
    } }, 'Refresh'));
}

// ------------------------------------------------------------------ lightbox

const LB = { list: [], idx: 0, detail: null, token: 0 };

function openLightbox(list, idx) {
  LB.list = list;
  LB.idx = idx;
  $('#lightbox').hidden = false;
  renderLightbox();
}

function closeLightbox() {
  const box = $('#lightbox');
  const video = $('video', box);
  if (video) video.pause();
  box.hidden = true;
  box.replaceChildren();
  LB.detail = null;
  if (S.scroller && LB.list === S.flat) { S.scroller.focus(); setFocus(LB.idx); }
}

function stepLightbox(delta) {
  const next = LB.idx + delta;
  if (next < 0 || next >= LB.list.length) return;
  LB.idx = next;
  renderLightbox();
}

const fmtBytes = b => (b > 1e9 ? `${(b / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(b / 1e6))} MB`);
const DATE_NOTE = { filename: 'date taken from the file name', mtime: 'date guessed from when the file was saved' };

async function renderLightbox() {
  const it = LB.list[LB.idx];
  const token = ++LB.token;
  let d;
  try { d = await api(`/api/media/${it.id}`); } catch (err) { toast(err.message); return; }
  if (token !== LB.token) return;
  LB.detail = d;
  const box = $('#lightbox');
  const media = explainFailure(d.kind === 'video'
    ? h('video', { src: `/file/${d.id}`, class: unlog(d.log), controls: true, autoplay: true })
    : h('img', { src: `/file/${d.id}`, alt: '' }));
  const facts = [`${d.width}×${d.height}`];
  if (d.kind === 'video') facts.push(fmtDur(d.duration));
  facts.push(fmtBytes(d.size));
  if (d.origin === 'whatsapp') facts.push('from WhatsApp');
  const who = d.people.map(id => S.personById.get(id)).filter(p => p && !p.hidden);
  const cast = [...new Set(who)].sort((a, b) => tierRank(a.tier) - tierRank(b.tier));

  const info = h('aside', { class: 'lb-info' },
    h('div', {},
      h('div', { class: 'name' }, d.name),
      h('div', { class: 'dim small' }, timeFmt.format(new Date(d.captured_at)), DATE_NOTE[d.date_source] ? ` (${DATE_NOTE[d.date_source]})` : ''),
      h('div', { class: 'dim small' }, facts.join(' · ')),
      h('div', { class: 'dim small', style: 'word-break:break-all' }, d.path)),
    d.described && d.described.length ? h('div', {}, h('h3', {}, 'What is happening'),
      h('div', { class: 'small', style: 'margin-top:4px' }, d.described.map(x => x.summary).join(' ')),
      h('div', { class: 'dim small' }, [...new Set(d.described.flatMap(x => [x.occasion !== 'none' ? x.occasion : null, x.setting, x.mood]).filter(Boolean))].join(' · '),
        ` · interest ${Math.max(...d.described.map(x => x.interest || 0))}/5`)) : null,
    h('div', { class: 'btns', id: 'lbChoice' },
      h('button', { class: 'good', dataset: { choice: 'pin' }, title: 'Shortcut: M', onclick: () => toggleChoice(it, 'pin') }, 'Must use'),
      h('button', { class: 'bad', dataset: { choice: 'exclude' }, title: 'Shortcut: X', onclick: () => toggleChoice(it, 'exclude') }, "Don't use"),
      h('button', { title: 'Adds it to the current film straight away, locked in', onclick: async e => {
        try {
          const r = await api('/api/edit/add', { media_id: it.id });
          it.c = 'pin';
          refreshTile(it);
          syncLightboxButtons();
          e.target.textContent = r.added ? 'In the film' : 'Could not add';
          e.target.disabled = true;
        } catch (err) { toast(err.message); }
      } }, 'Put in the film now')),
    d.kind === 'video' ? h('div', {},
      h('h3', {}, 'Part to use'),
      h('div', { class: 'dim small', id: 'trimLabel' }),
      h('div', { class: 'btns', style: 'margin-top:6px' },
        h('button', { title: 'Shortcut: I', onclick: () => setTrim('in') }, 'Start here'),
        h('button', { title: 'Shortcut: O', onclick: () => setTrim('out') }, 'End here'),
        h('button', { onclick: () => setTrim('clear') }, 'Whole clip'))) : null,
    cast.length ? h('div', {}, h('h3', {}, 'People'),
      h('div', { class: 'chips', style: 'margin-top:6px' }, ...cast.map(q => h('span', { class: `chip ${q.tier || ''}`, title: tierOf(q.tier) ? tierOf(q.tier).label : '' }, personLabel(q))))) : null,
    d.kind === 'video' ? h('label', { class: 'field small', style: 'margin:0', title: 'Leave empty when it was the usual person (the voice marked Behind the camera in People)' },
      'Filmed by', h('input', { type: 'text', value: d.filmed_by || '', placeholder: 'the usual person', 'aria-label': 'Filmed by',
        onchange: async e => {
          try { await api('/api/filmed_by', { media_ids: [d.id], name: e.target.value }); toast('Saved. This clip will be watched again at the next scan.'); } catch (err) { toast(err.message); }
        } })) : null,
    d.kind === 'video' ? h('label', { class: 'check small', title: 'For footage filmed flat and grey (Log), to be graded later. Drone clips like this are found by the scan; tick it for any other.' },
      h('input', { type: 'checkbox', checked: d.log, onchange: async e => {
        try {
          const r = await api('/api/look', { id: d.id, look: e.target.checked ? 'log' : 'plain' });
          it.lg = r.log;
          const v = $('video', box);
          if (v) v.classList.toggle('unlog', r.log);
          const tile = S.spacer && S.spacer.querySelector(`.tile[data-id="${it.id}"] img`);
          if (tile) tile.classList.toggle('unlog', r.log);
        } catch (err) { toast(err.message); e.target.checked = !e.target.checked; }
      } }), ' Correct flat (Log) colour') : null,
    d.speech.length ? h('div', {}, h('h3', {}, 'What was said'),
      h('div', { class: 'transcript', style: 'margin-top:6px' }, ...d.speech.map(s =>
        h('button', { onclick: () => { const v = $('video', box); if (v) { v.currentTime = s.t0; v.play(); } } },
          h('time', {}, fmtDur(s.t0)), h('span', {}, s.speaker ? h('b', {}, `${s.speaker}: `) : null, s.text))))) : null,
    h('div', { class: 'dim small' },
      `${LB.idx + 1} of ${num(LB.list.length)}`,
      d.sharpness != null ? ` · sharpness ${Math.round(d.sharpness)}` : '',
      d.shake != null ? ` · shake ${d.shake.toFixed(3)}` : ''));

  box.replaceChildren(
    h('div', { class: 'lb-stage' }, media,
      LB.idx > 0 ? h('button', { class: 'lb-nav prev', title: 'Previous (←)', onclick: () => stepLightbox(-1) }, '‹') : null,
      LB.idx < LB.list.length - 1 ? h('button', { class: 'lb-nav next', title: 'Next (→)', onclick: () => stepLightbox(1) }, '›') : null),
    h('button', { class: 'lb-close', title: 'Close (Esc)', onclick: closeLightbox }, '✕'),
    info);
  syncLightboxButtons();
  updateTrimLabel();
}

function syncLightboxButtons() {
  const wrap = $('#lbChoice');
  if (!wrap || !LB.detail) return;
  const it = S.byId.get(LB.detail.id);
  for (const b of wrap.querySelectorAll('button')) b.classList.toggle('on', !!it && it.c === b.dataset.choice);
}

function updateTrimLabel() {
  const label = $('#trimLabel');
  if (!label || !LB.detail) return;
  const { trim_in: a, trim_out: b, duration } = LB.detail;
  label.textContent = a == null && b == null
    ? 'The whole clip is available to the edit.'
    : `Use ${fmtDur(a || 0)} to ${fmtDur(b == null ? duration : b)} of this clip.`;
}

async function setTrim(which) {
  const video = $('#lightbox video');
  const d = LB.detail;
  if (!video || !d) return;
  let a = d.trim_in, b = d.trim_out;
  const now = Math.round(video.currentTime * 100) / 100;
  if (which === 'in') { a = now; if (b != null && b <= a) b = null; }
  else if (which === 'out') { b = now; if (a != null && b <= a) a = null; }
  else { a = null; b = null; }
  try { await api('/api/trim', { id: d.id, trim_in: a, trim_out: b }); } catch (err) { toast(err.message); return; }
  d.trim_in = a;
  d.trim_out = b;
  updateTrimLabel();
  // Marking a part you want is a way of saying you want the clip.
  const it = S.byId.get(d.id);
  if (which !== 'clear' && it && it.c !== 'pin') setChoice([d.id], 'pin');
}

document.addEventListener('keydown', e => {
  if ($('#lightbox').hidden || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.target instanceof Element && e.target.matches('input, select, textarea')) return;
  const key = e.key.toLowerCase();
  const it = LB.list[LB.idx];
  if (key === 'escape') closeLightbox();
  else if (key === 'arrowleft') stepLightbox(-1);
  else if (key === 'arrowright') stepLightbox(1);
  else if (key === 'm') toggleChoice(it, 'pin');
  else if (key === 'x') toggleChoice(it, 'exclude');
  else if (key === 'i') setTrim('in');
  else if (key === 'o') setTrim('out');
  else return;
  e.preventDefault();
});

// ------------------------------------------------------------------ people

async function editPerson(id, change) {
  try { setPeople((await api(`/api/people/${id}`, change)).people); } catch (err) { toast(err.message); return; }
  redrawPeople();
}

function redrawPeople() {
  const page = $('.page');
  const scroll = page ? page.scrollTop : 0;
  show('people');
  $('.page').scrollTop = scroll;
}

function renderPeople() {
  if (!S.project) return show('setup');
  const page = h('div', { class: 'page' });
  view.append(page);
  if (!S.people.length) {
    page.append(emptyState('No people found yet', 'People appear here once the scan (on the Scan tab) has looked through your photos and videos.'));
    return;
  }
  S.picked = S.picked || new Set();
  for (const id of [...S.picked]) if (!S.people.some(p => p.id === id)) S.picked.delete(id);
  const names = [...new Set(S.people.map(p => p.name).filter(Boolean))].sort();
  const checking = S.checking && S.people.find(p => p.id === S.checking);
  if (checking) {
    page.append(h('datalist', { id: 'names' }, ...names.map(n => h('option', { value: n }))));
    renderFaceCheck(page, checking, names);
    return;
  }
  S.checking = null;
  const hiddenCount = S.people.filter(p => p.hidden).length;
  // Someone seen in only a handful of files is usually a passer-by: kept out of the way until asked for.
  const minor = p => !p.name && !p.tier && p.n_media < 5;
  const minorCount = S.people.filter(p => minor(p) && !p.hidden).length;
  const mergeBtn = h('button', { class: 'primary', disabled: S.picked.size < 2, onclick: async () => {
    try { setPeople((await api('/api/people/merge', { ids: [...S.picked] })).people); } catch (err) { toast(err.message); return; }
    S.picked.clear();
    redrawPeople();
  } }, S.picked.size < 2 ? 'Merge: tick two or more' : `Merge the ${S.picked.size} ticked into one person`);
  page.append(
    h('h2', {}, 'People'),
    h('p', { class: 'hint' }, 'Name the people who matter and give each a rank; the film favours moments with the highest-ranked people in them. ',
      'The same person usually turns up several times: tick those cards and merge them, or simply give them the same name. ',
      'If one card holds two people (caps and sunglasses make faces look alike), use "check faces" on it to split them. ',
      'Hide anyone you never want considered.'),
    h('div', { class: 'legend' }, ...TIERS.map(t => h('span', { title: t.hint }, h('b', { class: `tier ${t.key}` }, t.icon), ` ${t.label}`))),
    h('div', { class: 'toolbar' }, mergeBtn,
      h('span', { class: 'dim' }, `${num(S.people.length)} people · ${num(names.length)} named`),
      minorCount ? h('button', { class: S.showMinor ? 'on' : '', onclick: () => { S.showMinor = !S.showMinor; redrawPeople(); } },
        S.showMinor ? 'Hide passers-by' : `Show ${num(minorCount)} seen in under 5 files`) : null,
      hiddenCount ? h('button', { class: S.showHidden ? 'on' : '', onclick: () => { S.showHidden = !S.showHidden; redrawPeople(); } },
        S.showHidden ? 'Stop showing hidden' : `Show ${num(hiddenCount)} hidden`) : null),
    h('datalist', { id: 'names' }, ...names.map(n => h('option', { value: n }))));
  const grid = h('div', { class: 'pgrid' });
  for (const p of S.people) {
    if ((p.hidden && !S.showHidden) || (minor(p) && !S.showMinor)) continue;
    const tier = tierOf(p.tier);
    grid.append(h('div', { class: `pcard ${p.tier || ''} ${p.hidden ? 'hidden-person' : ''} ${S.picked.has(p.id) ? 'picked' : ''}` },
      h('label', { class: 'pick', title: 'Tick to merge with others' },
        h('input', { type: 'checkbox', checked: S.picked.has(p.id), 'aria-label': 'Select to merge', onchange: e => {
          if (e.target.checked) S.picked.add(p.id); else S.picked.delete(p.id);
          redrawPeople();
        } })),
      h('div', { class: 'face' },
        p.exemplar ? h('img', { src: `/${p.exemplar}?n=${p.n_faces}`, alt: '', loading: 'lazy' }) : h('div', { class: 'noface' }),
        tier ? h('span', { class: `badge tier ${tier.key}`, title: tier.label }, tier.icon) : null,
        ...p.looks.slice(0, 2).map((look, i) => h('img', { class: `look look${i}`, src: `/${look}?n=${p.n_faces}`, alt: '', loading: 'lazy' }))),
      h('input', { type: 'text', value: p.name || '', placeholder: 'Who is this?', list: 'names', 'aria-label': 'Name',
        onchange: e => editPerson(p.id, { name: e.target.value }) }),
      h('div', { class: 'tiers', role: 'group', 'aria-label': 'Rank' }, ...TIERS.map(t =>
        h('button', { class: `tier ${t.key} ${p.tier === t.key ? 'on' : ''}`, title: `${t.label}: ${t.hint}`, 'aria-label': t.label,
          onclick: () => editPerson(p.id, { tier: p.tier === t.key ? null : t.key }) }, t.icon))),
      h('div', { class: 'dim small' }, tier ? tier.label : 'Not ranked', p.ids.length > 1 ? ` · ${p.ids.length} looks merged` : ''),
      h('div', { class: 'btns' },
        h('a', { onclick: () => { S.person = { label: p.name || `Person ${p.id}`, ids: new Set(p.ids) }; show('library'); } },
          `in ${num(p.n_media)} ${p.n_media === 1 ? 'file' : 'files'}`),
        h('a', { onclick: () => editPerson(p.id, { hidden: !p.hidden }) }, p.hidden ? 'unhide' : 'hide'),
        h('a', { title: 'See this person\'s faces and split off any that are someone else', onclick: () => { S.checking = p.id; redrawPeople(); } }, 'check faces'))));
  }
  page.append(grid);
  renderVoices(page, names);
}

// One person's faces, to split off any that are someone else. People in caps and sunglasses
// look alike to the face model, so a group can hold two people; saying so once is remembered.
async function renderFaceCheck(page, p, names) {
  const back = () => { S.checking = null; redrawPeople(); };
  page.append(h('div', { class: 'toolbar' }, h('button', { onclick: back }, '← All people'), h('h2', { style: 'margin:0' }, `Faces of ${personLabel(p)}`)));
  const body = h('div', {}, h('p', { class: 'dim' }, 'Loading faces…'));
  page.append(body);
  let data;
  try { data = await api(`/api/people/${p.id}/faces`); } catch (err) { body.replaceChildren(h('p', {}, err.message)); return; }
  if (S.view !== 'people' || S.checking !== p.id) return;
  const ticked = new Set();
  const nameIn = h('input', { type: 'text', list: 'names', placeholder: 'Who are they? (leave empty if unsure)', style: 'width:280px', 'aria-label': 'Who the ticked faces are' });
  const go = h('button', { class: 'primary', disabled: true, onclick: async () => {
    go.disabled = true;
    go.textContent = 'Regrouping faces…';
    const keep = data.faces.map(f => f.id).filter(id => !ticked.has(id));
    try {
      setPeople((await api('/api/people/split', { person_id: p.id, move: [...ticked], keep, name: nameIn.value.trim() || null })).people);
    } catch (err) { toast(err.message); go.disabled = false; go.textContent = 'Split them off'; return; }
    toast('Split. Every face like the ones you ticked has moved with them, and the two will be kept apart from now on.');
    back();
  } }, 'Split them off');
  const count = h('span', { class: 'dim' }, 'Tick the faces that are someone else.');
  const grid = h('div', { class: 'facegrid' });
  const lookNo = new Map(data.looks.map((l, k) => [l.id, k + 1]));
  for (const f of data.faces) {
    grid.append(h('label', { title: `At ${fmtClock(f.t)} in its file` },
      h('input', { type: 'checkbox', 'aria-label': 'This face is someone else', onchange: e => {
        if (e.target.checked) ticked.add(f.id); else ticked.delete(f.id);
        go.disabled = !ticked.size;
        count.textContent = ticked.size ? `${ticked.size} ticked as someone else` : 'Tick the faces that are someone else.';
      } }),
      h('img', { src: `/api/face/${f.id}`, alt: '', loading: 'lazy' }),
      data.looks.length > 1 ? h('div', { class: 'look' }, `look ${lookNo.get(f.look)}`) : null));
  }
  body.replaceChildren(
    h('p', { class: 'hint' }, `${num(data.faces.length)} of ${personLabel(p)}'s faces, one from each recording first. `,
      'Tick any that are someone else, say who they are if you know, and split them off. ',
      'Their other faces follow them, and the two are never grouped together again.'),
    h('div', { class: 'toolbar' }, go, nameIn, count),
    grid);
}

// Voices: groups of speech that sound like one person. Naming one labels everything it says.
async function renderVoices(page, names) {
  let voices;
  try { voices = (await api('/api/voices')).voices; } catch { return; }
  if (S.view !== 'people' || !voices.length) return;
  const player = new Audio();
  const section = h('div', { style: 'margin-top:34px' },
    h('h2', {}, 'Voices'),
    h('p', { class: 'hint' }, 'Speech that sounds like the same person is grouped, so transcripts can say who is talking. ',
      'A name in italics is a guess from who was on screen: retype it to confirm, or correct it. ',
      'Whoever holds the camera is heard but never seen, so the guess for that voice is usually someone else: tick ',
      h('b', {}, 'Behind the camera'), ' on it (and name it if you like), and its words are never taken for someone in the picture. ',
      'If someone else filmed a clip, say so in the clip itself (Library, open the clip, Filmed by). Short phrases and children are often grouped wrongly.'));
  const grid = h('div', { class: 'pgrid' });
  for (const v of voices.slice(0, 40)) {
    grid.append(h('div', { class: 'pcard' },
      h('button', { title: 'Play an example', onclick: () => {
        player.src = `/file/${v.media_id}#t=${Math.max(0, v.t0 - 0.2)},${v.t1 + 0.2}`;
        player.play().catch(async () => toast(await whyNoFile(player.src)));
      } }, '▶ Play an example'),
      h('input', { type: 'text', value: v.name || '', placeholder: 'Whose voice?', list: 'names', 'aria-label': 'Whose voice',
        style: v.suggested ? 'font-style:italic' : '',
        onchange: async e => {
          try { await api(`/api/voices/${v.id}`, { name: e.target.value }); e.target.style.fontStyle = 'normal'; } catch (err) { toast(err.message); }
        } }),
      h('label', { class: 'check small', title: 'This is the person filming: heard, never in the picture' },
        h('input', { type: 'checkbox', checked: !!v.camera, onchange: async e => {
          try {
            const fresh = (await api(`/api/voices/${v.id}`, { camera: e.target.checked })).voices.find(x => x.id === v.id);
            const box = e.target.closest('.pcard').querySelector('input[type=text]');
            if (fresh && box && box.value !== (fresh.name || '')) { box.value = fresh.name || ''; box.style.fontStyle = 'normal'; }
            toast(e.target.checked ? 'Marked as the person filming. Clips with this voice will be watched again at the next scan.' : 'No longer the person filming.');
          } catch (err) { toast(err.message); }
        } }), ' Behind the camera'),
      h('span', { class: 'dim small' }, `heard ${num(v.n_segments)} times${v.suggested ? ' · name is a guess' : ''}`)));
  }
  section.append(grid);
  page.append(section);
}

// ------------------------------------------------------------------ photo highlights

async function renderPhotos() {
  if (!S.project) return show('setup');
  const page = h('div', { class: 'page' });
  view.append(page);
  let data;
  try { data = await api('/api/highlights'); } catch (err) { toast(err.message); return; }
  if (S.view !== 'photos') return;
  const reload = async params => {
    try { await api(`/api/highlights?${new URLSearchParams(params)}`); } catch (err) { toast(err.message); }
    show('photos');
  };
  const total = h('span', { class: 'dim' });
  page.append(
    h('h2', {}, 'Photo highlights'),
    h('p', { class: 'hint' }, 'The best few photos from each day, week, month or year: five a month makes a calendar. ',
      'The best moments of each are here in the order they were taken, each shown by its best photo; the gold ones are the app\'s picks. ',
      'Moments are ranked on how good the photo is and how warm, funny or interesting the vision model found it, and kept varied, so one party does not fill the list. ',
      'Photos taken a few seconds apart count as one moment: open “+ similar” to see the rest of it. ',
      'Click any photo to turn it on or off: what is on is copied, however many that is. Screenshots, documents and forwarded pictures are left out. ',
      'A month you want nothing from can be left out: that is for the photos only, and its videos still go in the film.'),
    h('div', { class: 'toolbar' },
      h('label', { class: 'dim' }, 'Pick the best ',
        h('input', { type: 'number', min: 1, max: 50, value: data.count, style: 'width:64px', 'aria-label': 'How many photos to pick',
          onchange: e => reload({ count: Math.max(1, +e.target.value || 1) }) }),
        ' photos of each ',
        h('select', { 'aria-label': 'Period', onchange: e => reload({ period: e.target.value }) },
          ...['day', 'week', 'month', 'year'].map(v => h('option', { value: v, selected: data.period === v }, v))),
        ' from its best ',
        h('input', { type: 'number', min: 1, max: 999, value: data.moments, style: 'width:64px', 'aria-label': 'How many moments to show',
          onchange: e => reload({ moments: Math.max(1, +e.target.value || 20) }) }),
        ' moments'),
      h('button', { class: 'primary', onclick: async () => {
        try {
          const [folder] = (await api('/api/pick', { kind: 'highlights' })).paths;
          if (!folder) return;  // the chooser was closed: nothing is copied
          toast('Copying the highlights…');
          const r = await api('/api/highlights/export', { folder });
          toast(`Copied ${r.copied} new of ${r.chosen} photos into ${r.folder}, one folder for each ${data.period}`);
        } catch (err) { toast(err.message); }
      } }, 'Copy the highlights to a folder…'),
      total));
  if (!data.periods.length) {
    page.append(emptyState('No photos to choose from yet', 'Highlights appear here once the scan (on the Scan tab) has looked at your photos.'));
    return;
  }
  const count = () => {
    const n = page.querySelectorAll('.cgrid .tile.on').length;
    total.textContent = `${num(n)} ${n === 1 ? 'photo' : 'photos'} will be copied`;
  };
  let unwatched = 0;
  for (const period of data.periods) {
    unwatched += period.photos - (period.watched || 0);
    const list = period.items.map(i => S.byId.get(i.id)).filter(Boolean);
    const grid = h('div', { class: 'cgrid' });
    // What a photo says it is: on as the app picked it, on because you chose it, or a pick you turned off.
    const label = (pick, on) => on ? (pick ? 'Pick' : 'Chosen') : (pick ? 'Off' : '');
    for (const item of period.items) {
      // The best photo of each moment is always shown, and so is anything picked or on; the rest of a moment opens on request.
      const always = item.lead || item.pick || item.on;
      const more = item.lead && item.similar
        ? h('button', { class: 'similar', title: 'Show the other photos taken at this moment', onclick: e => {
          e.stopPropagation();
          const open = !grid.classList.contains(`open-${item.moment}`);
          grid.classList.toggle(`open-${item.moment}`, open);
          for (const t of grid.querySelectorAll(`.tile[data-moment="${item.moment}"]:not(.always)`)) t.hidden = !open;
          e.target.textContent = open ? 'Hide similar' : `+ ${item.similar} similar`;
        } }, `+ ${item.similar} similar`) : null;
      const tile = h('div', { class: `tile ${item.on ? 'on' : ''} ${item.pick ? 'pick' : 'runner'} ${always ? 'always' : 'alike'}`,
        title: 'Click to turn it on or off', hidden: !always, dataset: { moment: item.moment } },
        h('img', { src: item.thumb ? `/${item.thumb}` : `/api/quickthumb/${item.id}`, alt: '', loading: 'lazy' }),
        h('span', { class: 'state' }, label(item.pick, item.on)),
        more,
        h('div', { class: 'acts' }, h('button', { onclick: e => {
          e.stopPropagation();
          openLightbox(list, Math.max(0, list.findIndex(it => it.id === item.id)));
        } }, 'View')));
      tile.addEventListener('click', async () => {
        const on = !tile.classList.contains('on');
        try { await api('/api/highlights', { ids: [item.id], on, pick: item.pick }); } catch (err) { toast(err.message); return; }
        tile.classList.toggle('on', on);
        tile.querySelector('.state').textContent = label(item.pick, on);
        count();
      });
      grid.append(tile);
    }
    const leave = h('button', { class: 'small', onclick: async () => {
      try { await api('/api/highlights/skip', { key: period.key, skip: !period.skipped }); } catch (err) { toast(err.message); return; }
      show('photos');
    } }, period.skipped ? 'Put it back' : `Leave this ${data.period} out`);
    if (period.skipped) {
      page.append(h('section', { class: 'month skipped' },
        h('div', { class: 'mhead' }, h('h2', {}, period.label), h('span', { class: 'dim small' }, `left out of the photo highlights · ${num(period.photos)} photos`), leave)));
      continue;
    }
    const sum = period.shown < period.moments
      ? `the best ${num(period.shown)} of ${num(period.moments)} moments · ${num(period.photos)} photos in all`
      : `${num(period.photos)} photos at ${num(period.moments)} moments`;
    page.append(h('section', { class: 'month' },
      h('div', { class: 'mhead' }, h('h2', {}, period.label), h('span', { class: 'dim small' }, sum), leave),
      grid));
  }
  if (unwatched > 50) {  // without the vision model's opinion, photos are ranked on sharpness, exposure and faces alone
    page.querySelector('.hint').after(h('p', { class: 'dim small' },
      `${num(unwatched)} photos have not been watched by the vision model yet, so they are ranked on sharpness, exposure and faces alone. `,
      'A Standard scan, on the Scan tab, watches every photo and ranks them better.'));
  }
  count();
}

// ------------------------------------------------------------------ setup

async function act(fn) {
  try { applyState(await fn()); } catch (err) { toast(err.message); return; }
  show('setup');
}

function pathList(paths, onRemove) {
  if (!paths.length) return h('p', { class: 'dim' }, 'None yet.');
  return h('ul', { class: 'plist' }, ...paths.map(p => h('li', {}, h('span', { title: p }, p), h('button', { onclick: () => onRemove(p) }, 'Remove'))));
}

function addRow(placeholder, pickLabel, kind, endpoint) {
  const input = h('input', { type: 'text', placeholder });
  const add = path => act(() => api(endpoint, { add: path }));
  return h('div', { class: 'addrow' },
    h('button', { onclick: async () => {
      let picked;
      try { picked = (await api('/api/pick', { kind })).paths; } catch (err) { toast(err.message); return; }
      for (const p of picked) { try { applyState(await api(endpoint, { add: p })); } catch (err) { toast(err.message); } }
      if (picked.length) show('setup');
    } }, pickLabel),
    input,
    h('button', { onclick: () => input.value.trim() && add(input.value) }, 'Add'));
}

function renderSetup() {
  const page = h('div', { class: 'page' }, h('img', { class: 'hero', src: 'img/logo-wide.png', alt: 'AVD - AI Video Director' }));
  view.append(page);
  const nameInput = h('input', { type: 'text', placeholder: 'e.g. A Week in Wales' });
  const create = () => nameInput.value.trim() && act(async () => {
    const st = await api('/api/projects', { name: nameInput.value });
    S.items = []; S.people = [];
    return st;
  });
  const others = S.projects.filter(p => !S.project || p.slug !== S.project.slug);
  const switcher = others.length ? h('div', { class: 'addrow', style: 'margin-top:8px' },
    h('select', { id: 'switchSel' }, ...others.map(p => h('option', { value: p.slug }, p.name))),
    h('button', { onclick: async () => {
      try { applyState(await api('/api/open', { slug: $('#switchSel').value })); } catch (err) { toast(err.message); return; }
      await Promise.all([loadLibrary(), loadPeople()]);
      show(S.items.length ? 'library' : 'setup');
    } }, 'Open')) : null;

  if (!S.project) {
    page.append(h('div', { class: 'card' }, h('h2', {}, 'Start a project'),
      h('p', { class: 'dim' }, 'A project is one film: its folders of photos and videos, its music, and everything the app learns about them. Nothing leaves this computer.'),
      h('div', { class: 'addrow' }, nameInput, h('button', { class: 'primary', onclick: create }, 'Create')),
      switcher));
    return;
  }
  const set = S.project.settings;
  const save = async change => {
    try { const r = await api('/api/settings', change); Object.assign(set, r); if (r.name) { S.project.name = r.name; $('#projectName').textContent = r.name; } markUnsaved(); }
    catch (err) { toast(err.message); }
  };
  const moods = ['Warm and nostalgic', 'Fun and energetic', 'Funny', 'Gentle and calm', 'A bit of everything'];
  const moodInput = h('input', { type: 'text', value: set.mood || '', placeholder: 'In your own words, or pick one', 'aria-label': 'Mood',
    onchange: e => save({ mood: e.target.value }).then(drawMoods) });
  const moodChips = h('div', { class: 'chips', style: 'margin-top:8px' });
  const drawMoods = () => moodChips.replaceChildren(...moods.map(m => h('button', { class: `chipbtn ${set.mood === m ? 'on' : ''}`,
    onclick: () => { moodInput.value = m; save({ mood: m }).then(drawMoods); } }, m)));
  drawMoods();
  const opts = S.project.options;
  const field = (label, control) => h('label', { class: 'field' }, label, control);
  const pick = (key, values, labels = {}) => h('select', { 'aria-label': key, onchange: e => save({ [key]: e.target.value }).then(drawSize) },
    ...values.map(v => h('option', { value: v, selected: set[key] === v }, labels[v] || v)));
  const sizeLine = h('div', { class: 'dim small', style: 'margin-top:10px' });
  const drawSize = () => {
    const [w, hgt] = set.size || opts.size;
    sizeLine.textContent = `The film will be ${w} × ${hgt} pixels at ${set.frame_rate} frames a second, in standard dynamic range.`;
  };
  drawSize();
  const shapes = { '16:9': '16:9 landscape (TVs, most screens)', '9:16': '9:16 portrait (phones)', '4:3': '4:3 (older screens, tablets)',
    '16:10': '16:10 (many laptops)', '1:1': '1:1 square', '21:9': '21:9 extra wide' };
  const qualities = { low: 'Low: small file', medium: 'Medium', high: 'High: recommended', lossless: 'Lossless: very large' };
  const dateInput = key => h('input', { type: 'date', value: set[key] || '', 'aria-label': key === 'date_from' ? 'First date' : 'Last date',
    onchange: async e => { await save({ [key]: e.target.value }); try { applyState(await api('/api/state')); await loadLibrary(); } catch (err) { toast(err.message); } show('setup'); } });
  // The title cards' font: a list of the fonts on this computer, each name written in its own font, and a
  // picture of the card drawn the way the film will draw it. Pointing at a font tries it; clicking keeps it.
  let previewWhich = 'start', previewFont = null, hoverTimer = 0;
  const cardPreview = h('img', { class: 'cardpreview', alt: 'How the title card will look' });
  const drawPreview = () => {
    const q = new URLSearchParams({ which: previewWhich });
    if (previewFont !== null) q.set('font', previewFont);
    q.set('n', Date.now());
    cardPreview.src = `/api/card-preview?${q}`;
  };
  const whichButtons = h('div', { class: 'toolbar', style: 'margin:0' });
  const drawWhich = () => whichButtons.replaceChildren(...[['start', 'Opening card'], ['end', 'Closing card']].map(([w, t]) =>
    h('button', { class: previewWhich === w ? 'on' : '', onclick: () => { previewWhich = w; drawWhich(); drawPreview(); } }, t)));
  drawWhich();
  const fontLook = f => {
    const s = (f.style || '').toLowerCase();
    const weight = /black|heavy/.test(s) ? 900 : /extrabold|ultrabold/.test(s) ? 800 : /semibold|demibold/.test(s) ? 600 : /bold/.test(s) ? 700
      : /extralight|ultralight|thin/.test(s) ? 200 : /light/.test(s) ? 300 : /medium/.test(s) ? 500 : 400;
    return `font-family:"${f.family.replace(/"/g, '')}";font-weight:${weight};font-style:${/italic|oblique/.test(s) ? 'italic' : 'normal'}`;
  };
  const fontSearch = h('input', { type: 'search', placeholder: 'Find a font', 'aria-label': 'Find a font', oninput: () => drawFonts() });
  const fontList = h('div', { class: 'fontlist', role: 'listbox', 'aria-label': 'Title card font' }, h('div', { class: 'dim small', style: 'padding:8px' }, 'Looking for fonts…'));
  const fontChosen = h('div', { class: 'dim small' });
  const try_ = path => { clearTimeout(hoverTimer); hoverTimer = setTimeout(() => { previewFont = path; drawPreview(); }, 120); };
  const drawFonts = () => {
    const fonts = S.fonts || [];
    const chosen = set.card_font || '';
    const mine = fonts.find(f => f.path === chosen);
    fontChosen.textContent = `Chosen: ${mine ? mine.label : 'the default handwriting font'}`;
    const words = fontSearch.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
    const shown = fonts.filter(f => words.every(w => f.label.toLowerCase().includes(w)));
    const row = (path, label, look) => h('button', { class: `fontrow ${path === chosen ? 'on' : ''}`, role: 'option', 'aria-selected': path === chosen,
      style: look, title: label, onmouseenter: () => try_(path), onfocus: () => try_(path),
      onclick: async () => { clearTimeout(hoverTimer); await save({ card_font: path }); previewFont = null; drawFonts(); drawPreview(); } }, label);
    fontList.replaceChildren(
      ...(words.length ? [] : [row('', 'Default: a handwriting font', '')]),
      ...shown.map(f => row(f.path, f.label, fontLook(f))),
      ...(shown.length || !words.length ? [] : [h('div', { class: 'dim small', style: 'padding:8px' }, 'No font by that name.')]));
  };
  fontList.addEventListener('mouseleave', () => { clearTimeout(hoverTimer); if (previewFont !== null) { previewFont = null; drawPreview(); } });
  (S.fonts ? Promise.resolve() : fetch('/api/fonts').then(r => r.json()).then(r => { S.fonts = r.fonts; }))
    .then(drawFonts, () => { fontList.replaceChildren(h('div', { class: 'dim small', style: 'padding:8px' }, 'Could not list the fonts on this computer.')); });
  drawPreview();
  const card = which => {
    const on = h('input', { type: 'checkbox', checked: !!set[`${which}_card`], onchange: e => save({ [`${which}_card`]: e.target.checked }) });
    const fallback = which === 'start' ? `Welcome to ${S.project.name}` : `Thanks for watching ${S.project.name}`;
    return h('div', { class: 'cardrow' },
      h('label', { class: 'check' }, on, which === 'start' ? ' Open with a title card' : ' Close with a title card'),
      h('textarea', { rows: 2, value: set[`${which}_text`] || '', placeholder: fallback, 'aria-label': `${which === 'start' ? 'Opening' : 'Closing'} message`,
        onchange: e => { previewWhich = which; drawWhich(); save({ [`${which}_text`]: e.target.value }).then(drawPreview); } }));
  };
  const fileInfo = h('div', { class: 'dim small', style: 'margin-top:8px', id: 'fileInfo' });
  const describeFile = () => {
    const where = S.project.file ? `Saved as ${S.project.file}.` : 'Not saved to a file yet.';
    fileInfo.textContent = `${S.project.unsaved ? 'There are unsaved changes. ' : ''}${where} A project file holds the settings, everything the app has learned, and the preview frames.`;
  };
  describeFile();
  const markUnsaved = () => { S.project.unsaved = true; describeFile(); };
  const level = (key, label, lo, hi, hint) => {
    const shown = h('span', { class: 'dim small' }, `${set[key]} dB`);
    return h('label', { class: 'field level', title: hint }, label,
      h('span', {}, h('input', { type: 'range', min: lo, max: hi, step: 1, value: set[key], 'aria-label': label,
        oninput: e => { shown.textContent = `${e.target.value} dB`; }, onchange: e => save({ [key]: +e.target.value }) }), ' ', shown));
  };
  // How the film sounds, as a pie you drag: people talking (the music dips under them), video whose own
  // sound is mixed with the music, and video played muted under the music. Each handle on the rim moves
  // the edge between two slices; arrow keys move a focused handle by one per cent.
  const mixPie = () => {
    const story = set.telling === 'story';
    const talkKey = story ? 'story_share' : 'speech_share';
    const [tLo, tHi] = story ? [0.2, 0.9] : [0, 0.6];
    const num = (v, d) => (Number.isFinite(+v) && v !== null && v !== '' ? +v : d);
    let talk = Math.min(tHi, Math.max(tLo, num(set[talkKey], story ? 0.6 : 0.22)));
    let mixed = Math.min(1 - talk, Math.max(0, num(set.mixed_share, 0.25)));
    const R = 90, NS = 'http://www.w3.org/2000/svg';
    const el = (tag, attrs = {}) => { const e = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); return e; };
    const at = f => [R * Math.cos(f * 2 * Math.PI - Math.PI / 2), R * Math.sin(f * 2 * Math.PI - Math.PI / 2)];
    const arc = (f0, f1) => {
      if (f1 - f0 <= 0.0005) return '';
      if (f1 - f0 >= 0.9995) return `M 0 ${-R} A ${R} ${R} 0 1 1 0 ${R} A ${R} ${R} 0 1 1 0 ${-R} Z`;
      const [x0, y0] = at(f0), [x1, y1] = at(f1);
      return `M 0 0 L ${x0} ${y0} A ${R} ${R} 0 ${f1 - f0 > 0.5 ? 1 : 0} 1 ${x1} ${y1} Z`;
    };
    const svg = el('svg', { viewBox: '-110 -110 220 220', class: 'mixpie', role: 'group', 'aria-label': 'How the film sounds' });
    const slices = ['talk', 'mixed', 'muted'].map(k => svg.appendChild(el('path', { class: `slice ${k}` })));
    const handle = (label) => {
      const g = svg.appendChild(el('circle', { r: 9, class: 'pie-handle', tabindex: 0, role: 'slider', 'aria-label': label }));
      return g;
    };
    const hA = handle('Edge between talking and video mixed with music');
    const hB = handle('Edge between video mixed with music and muted video');
    const legend = h('div', { class: 'pie-legend' });
    const pct = f => `${Math.round(f * 100)} %`;
    const draw = () => {
      const b = talk + mixed;
      slices[0].setAttribute('d', arc(0, talk)); slices[1].setAttribute('d', arc(talk, b)); slices[2].setAttribute('d', arc(b, 1));
      for (const [hd, f] of [[hA, talk], [hB, b]]) { const [x, y] = at(f); hd.setAttribute('cx', x); hd.setAttribute('cy', y); hd.setAttribute('aria-valuenow', Math.round(f * 100)); }
      const row = (k, name, f, about) => h('div', { class: 'pie-row' }, h('i', { class: `sw ${k}` }), h('b', {}, pct(f)), h('span', {}, name, h('span', { class: 'dim small' }, ` · ${about}`)));
      legend.replaceChildren(
        row('talk', 'People talking', talk, 'the music dips underneath'),
        row('mixed', "Video's own sound mixed with music", mixed, 'laughter, cheering and singing are picked first'),
        row('muted', 'Muted video with music', 1 - b, 'the rest of the video, and the photos'));
    };
    const commit = () => save({ [talkKey]: Math.round(talk * 100) / 100, mixed_share: Math.round(mixed * 100) / 100 });
    // Move one edge to f (0..1 round the circle), keeping the other where it is.
    const moveA = f => { const b = talk + mixed; talk = Math.min(tHi, Math.max(tLo, Math.min(b, f))); mixed = b - talk; };
    const moveB = f => { mixed = Math.max(0, Math.min(1, f) - talk); };
    let active = null, last = 0;
    const fracOf = e => {
      const r = svg.getBoundingClientRect();
      const x = (e.clientX - r.left) / r.width * 220 - 110, y = (e.clientY - r.top) / r.height * 220 - 110;
      let f = (Math.atan2(y, x) + Math.PI / 2) / (2 * Math.PI);
      f = ((f % 1) + 1) % 1;
      if (last > 0.75 && f < 0.25) f = 1; else if (last < 0.25 && f > 0.75) f = 0;  // no jumping across the top
      return Math.round(f * 100) / 100;
    };
    const down = which => e => {
      e.preventDefault();
      active = Math.abs(mixed) < 0.015 ? 'either' : which;  // edges on top of each other: the drag's direction decides
      last = which === 'A' ? talk : talk + mixed;
      svg.setPointerCapture(e.pointerId);
    };
    hA.addEventListener('pointerdown', down('A'));
    hB.addEventListener('pointerdown', down('B'));
    svg.addEventListener('pointermove', e => {
      if (!active) return;
      const f = fracOf(e);
      if (active === 'either') { if (Math.abs(f - last) < 0.01) return; active = f < last ? 'A' : 'B'; }
      (active === 'A' ? moveA : moveB)(f);
      last = f;
      draw();
    });
    const up = () => { if (active) { active = null; commit(); } };
    svg.addEventListener('pointerup', up);
    svg.addEventListener('pointercancel', up);
    let keyTimer = 0;
    const key = which => e => {
      const step = { ArrowRight: 0.01, ArrowUp: 0.01, ArrowLeft: -0.01, ArrowDown: -0.01 }[e.key];
      if (!step) return;
      e.preventDefault();
      if (which === 'A') moveA(talk + step); else moveB(talk + mixed + step);
      draw();
      clearTimeout(keyTimer); keyTimer = setTimeout(commit, 500);
    };
    hA.addEventListener('keydown', key('A'));
    hB.addEventListener('keydown', key('B'));
    draw();
    return h('div', { class: 'field' }, h('span', {}, 'How the film sounds'),
      h('div', { class: 'pie-wrap' }, svg, h('div', {}, legend,
        h('p', { class: 'dim small', style: 'margin:8px 0 0' }, 'Drag the white handles round the edge. ',
          'The talking share applies the next time the film is built; which video is heard changes straight away. ',
          'To choose for one clip (muted, with music, or its own sound only), click it in the Film or Timeline tab.'))));
  };
  // A share of the film, as a slider that says what it means while you drag it.
  const share = (key, label, lo, hi, fallback, says) => {
    const pct = Math.round(((set[key] ?? fallback) || 0) * 100);
    const shown = h('span', { class: 'dim small' }, says(pct));
    return h('label', { class: 'field level' }, label,
      h('span', {}, h('input', { type: 'range', min: lo, max: hi, step: 1, value: pct, 'aria-label': label,
        oninput: e => { shown.textContent = says(+e.target.value); }, onchange: e => save({ [key]: +e.target.value / 100 }) }), ' ', shown));
  };
  const saveProject = async ask => {
    let path;
    if (ask) {
      try { path = (await api('/api/pick', { kind: 'save' })).paths[0]; } catch (err) { toast(err.message); return false; }
      if (!path) return false;
    }
    fileInfo.textContent = 'Saving…';
    try {
      const r = await api('/api/project/save', path ? { path } : {});
      S.project.file = r.path;
      S.project.unsaved = false;
      describeFile();
      toast(`Saved ${r.path} (${num(Math.round(r.megabytes))} MB)`);
      return true;
    } catch (err) { describeFile(); toast(err.message); return false; }
  };
  // Leaving the project: never lose changes without being asked.
  const settle = async () => {
    try { S.project.unsaved = (await api('/api/state')).project.unsaved; } catch { /* keep what we know */ }
    if (!S.project.unsaved) return true;
    const answer = await ask(`“${S.project.name}” has changes that are not saved.`, ['Save first', 'Discard changes', 'Cancel']);
    if (answer === 'Save first') return saveProject(false);
    return answer === 'Discard changes';
  };
  const openProject = async () => {
    if (!(await settle())) return;
    let picked;
    try { picked = (await api('/api/pick', { kind: 'project' })).paths; } catch (err) { toast(err.message); return; }
    if (!picked.length) return;
    let st;
    try { st = await api('/api/project/open', { path: picked[0] }); } catch (err) {
      if (!/unsaved changes/.test(err.message)) { toast(err.message); return; }
      if ((await ask(err.message, ['Open the file anyway', 'Cancel'])) !== 'Open the file anyway') return;
      try { st = await api('/api/project/open', { path: picked[0], replace: true }); } catch (err2) { toast(err2.message); return; }
    }
    applyState(st);
    await Promise.all([loadLibrary(), loadPeople()]);
    show('setup');
  };
  const newProject = async () => {
    if (!(await settle())) return;
    const name = await ask('Name the new project', ['Create', 'Cancel'], 'e.g. A Week in Wales');
    if (!name) return;
    try { applyState(await api('/api/projects', { name })); } catch (err) { toast(err.message); return; }
    S.items = []; S.people = [];
    show('setup');
  };
  page.append(
    h('div', { class: 'card' }, h('h2', {}, 'Project'),
      field('Name', h('input', { type: 'text', value: S.project.name, 'aria-label': 'Project name', onchange: e => save({ name: e.target.value }).then(markUnsaved) })),
      h('div', { class: 'toolbar', style: 'margin:12px 0 0' },
        h('button', { class: 'primary', onclick: () => saveProject(false) }, 'Save'),
        h('button', { onclick: () => saveProject(true) }, 'Save As…'),
        h('button', { onclick: openProject }, 'Open…'),
        h('button', { onclick: newProject }, 'New…')),
      fileInfo),
    h('div', { class: 'card drop', id: 'dropFolders' }, h('h2', {}, 'Folders to search'),
      h('p', { class: 'dim small', style: 'margin-top:0' }, 'Every photo and video inside these folders is considered, including subfolders. Drag folders here, or add them below.'),
      pathList(S.project.sources, p => act(() => api('/api/sources', { remove: p }))),
      addRow('…or paste a folder path', 'Add folder…', 'folder', '/api/sources'),
      h('div', { class: 'field' }, h('span', { style: 'color:var(--dim);font-size:12px' }, 'Only use what was taken between these dates (leave empty for no limit)'),
        h('span', {}, dateInput('date_from'), ' and ', dateInput('date_to'))),
      S.project.summary.outside ? h('div', { class: 'dim small', style: 'margin-top:6px' }, `${num(S.project.summary.outside)} files fall outside these dates and are ignored.`) : null),
    h('div', { class: 'card' }, h('h2', {}, 'The film'),
      h('label', { class: 'field' }, 'Desired length',
        h('span', {}, h('input', { type: 'number', min: 0.5, max: 120, step: 0.5, value: set.target_minutes, style: 'width:80px', 'aria-label': 'Desired length in minutes',
          onchange: e => save({ target_minutes: +e.target.value }) }), ' minutes')),
      h('label', { class: 'field' }, 'How the film is told',
        h('select', { 'aria-label': 'How the film is told', style: 'max-width:420px',
          onchange: e => save({ telling: e.target.value }).then(() => show('setup')) },
          h('option', { value: 'highlights', selected: set.telling !== 'story' }, 'Highlights: the best moments, set to music'),
          h('option', { value: 'story', selected: set.telling === 'story' }, 'A story told through what is said (documentary, tour, vlog, short film)'))),
      ...(set.telling === 'story'
        ? [mixPie()]
        : [share('photo_share', 'Photos and video', 0, 60, 0.1, v => `${v} % photos · ${100 - v} % video`), mixPie()]),
      set.telling === 'story' ? h('p', { class: 'dim small', style: 'margin-top:-4px' },
        'The planning model reads every line that was said, with its exact time, picks whole passages (an explanation from its start to its end), and writes them into a script. ',
        'Long passages cut away to the pictures being talked about while the words carry on.') : null,
      h('div', { class: 'field' }, h('span', {}, 'Mood'), moodInput),
      moodChips,
      h('label', { class: 'field', style: 'margin-top:14px' }, 'What this film is about, and what matters in it',
        h('textarea', { rows: 4, value: set.brief || '', 'aria-label': 'What this film is about and what matters in it',
          placeholder: 'For example: A made-up story about a pirate who loses his map. Tell it in order, and leave out anything said by the person filming. Or: Our week in Wales, for the grandparents. The beach days and the funny things the girls say matter most.',
          onchange: e => save({ brief: e.target.value }) })),
      h('p', { class: 'dim small' }, 'The mood and your notes are read by the planning model each time it directs the film. Rank the people who matter in the People tab.'),
      plannerPicker(set, save)),
    h('div', { class: 'card' }, h('h2', {}, 'The finished file'),
      h('div', { class: 'grid2' },
        field('Resolution', pick('resolution', opts.resolutions, { '4k': '4K (2160p)' })),
        field('Shape', pick('aspect', opts.aspects, shapes)),
        field('Frames a second', h('select', { 'aria-label': 'frame_rate', onchange: e => save({ frame_rate: +e.target.value }).then(drawSize) },
          ...[[24, '24: the cinema look'], [25, '25: European television'], [30, '30: what most phones record'], [50, '50: smooth, European'], [60, '60: very smooth, larger file']]
            .map(([v, t]) => h('option', { value: v, selected: set.frame_rate === v }, t)))),
        field('Quality', pick('quality', opts.qualities, qualities)),
        field('Format', pick('codec', Object.keys(opts.codecs), opts.codecs))),
      sizeLine,
      h('label', { class: 'check', title: 'Some drones record flat and grey (Log) for grading later. Any clip can be switched on or off in the Library.' },
        h('input', { type: 'checkbox', checked: !!set.fix_log, onchange: e => save({ fix_log: e.target.checked }).then(loadLibrary) }),
        ' Give flat (Log) drone footage normal colour and contrast'),
      h('p', { class: 'dim small', style: 'margin-bottom:0' }, 'Clips and photos of a different shape are shown whole on black, never cropped. ',
        'High dynamic range is not offered: phone footage is nearly always standard range, and converting it would add nothing.')),
    h('div', { class: 'card' }, h('h2', {}, 'Transitions'),
      h('label', { class: 'check' }, h('input', { type: 'checkbox', checked: !!set.event_fades, onchange: e => save({ event_fades: e.target.checked }) }),
        ' Fade down and up around events (days that run together, such as a week away, stay as one chapter)'),
      h('label', { class: 'field' }, 'Cross-fade between shots within an event',
        h('select', { 'aria-label': 'crossfades', style: 'max-width:260px', onchange: e => save({ crossfades: e.target.value }) },
          ...[['never', 'Never: plain cuts'], ['sometimes', 'Sometimes'], ['often', 'Often']].map(([v, t]) => h('option', { value: v, selected: set.crossfades === v }, t)))),
      h('p', { class: 'dim small', style: 'margin-bottom:0' }, 'Speech is always cut cleanly. Transitions appear in the rendered film; the export for DaVinci Resolve uses plain cuts for you to dress there.')),
    h('div', { class: 'card' }, h('h2', {}, 'Title cards'),
      h('p', { class: 'dim small', style: 'margin-top:0' }, 'Both are off unless you tick them. Leave a message empty to use the one shown in grey.'),
      card('start'), card('end'),
      h('label', { class: 'check', style: 'margin-top:8px' }, h('input', { type: 'checkbox', checked: !!set.end_card_photo,
        onchange: e => { previewWhich = 'end'; drawWhich(); save({ end_card_photo: e.target.checked }).then(drawPreview); } }),
        ' Show a photo on the closing card (the first line goes above it, the rest below)'),
      h('h3', { class: 'fonthead' }, 'Font'),
      h('div', { class: 'fontpick' },
        h('div', { class: 'fontside' }, fontSearch, fontList, fontChosen),
        h('div', { class: 'fontshow' }, cardPreview, whichButtons,
          h('p', { class: 'dim small', style: 'margin:0' }, 'Point at a font to try it on the card; click to choose it. Fonts installed since the app started appear after a restart.')))),
    h('div', { class: 'card drop', id: 'dropMusic' }, h('h2', {}, 'Music'),
      h('p', { class: 'dim small', style: 'margin-top:0' }, 'Tracks play in this order under the film. Drag audio files here, or add them below.'),
      pathList(S.project.music, p => act(() => api('/api/music', { remove: p }))),
      addRow('…or paste a path to a track', 'Add tracks…', 'audio', '/api/music'),
      h('label', { class: 'check', title: 'Sound files in your source folders are matched to the clips by ear when you scan. Each shot keeps the camera\'s sound unless the recording is clearly better.' },
        h('input', { type: 'checkbox', checked: !!set.better_sound, onchange: e => save({ better_sound: e.target.checked }) }),
        ' Use separate sound recordings where they are clearer than the camera'),
      level('speech_db', 'Speech', -30, -10, 'Quiet speech is brought up to this level.'),
      level('music_db', 'Music', -40, -10, 'Where the music sits when nobody is talking.'),
      level('duck_db', 'Music under speech', -30, 0, 'How much further the music drops while someone speaks.'),
      level('broll_gain_db', 'Video mixed with music', -40, 0, 'How loud a clip\'s own sound plays where it is mixed with the music, compared with speech. 0 dB is as loud as speech; -40 dB is all but silent. How much of the film this is: the pie in The film.')),
    h('div', { class: 'card' }, h('h2', {}, 'Photo highlights'),
      h('label', { class: 'check' }, h('input', { type: 'checkbox', checked: !!set.photo_highlights, onchange: e => save({ photo_highlights: e.target.checked }).then(updateTabs) }),
        ' Pick out the best photos too'),
      h('p', { class: 'dim small', style: 'margin-bottom:0' }, 'Adds a Photos tab with the best few photos of each day, week, month or year, ready to copy to a folder: five a month makes a calendar. It does not change the film.')));
  // Dropping folders and audio files. A web page is told a dropped item's name and contents but not where
  // it lives, so music is copied into the project and a folder is looked for near the ones already added.
  const dropzone = (id, handle) => {
    const zone = $(`#${id}`);
    zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('over'); });
    zone.addEventListener('dragleave', () => zone.classList.remove('over'));
    zone.addEventListener('drop', async e => {
      e.preventDefault();
      zone.classList.remove('over');
      await handle([...e.dataTransfer.items].map(i => (i.webkitGetAsEntry ? i.webkitGetAsEntry() : null)).filter(Boolean), [...e.dataTransfer.files]);
      show('setup');
    });
  };
  dropzone('dropFolders', async entries => {
    for (const entry of entries.filter(en => en.isDirectory)) {
      const children = await new Promise(resolve => entry.createReader().readEntries(list => resolve(list.slice(0, 8).map(c => c.name)), () => resolve([])));
      try { applyState(await api('/api/sources/find', { name: entry.name, children })); } catch (err) { toast(err.message); }
    }
    if (!entries.some(en => en.isDirectory)) toast('Drop folders here. Single files are found through their folder.');
  });
  dropzone('dropMusic', async (entries, files) => {
    for (const file of files) {
      try {
        const r = await fetch(`/api/music/upload?name=${encodeURIComponent(file.name)}`, { method: 'POST', headers: { 'content-type': 'application/octet-stream' }, body: file });
        if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
        applyState(await r.json());
      } catch (err) { toast(err.message); }
    }
  });
}

// A small question box: resolves to the button pressed, or to the text typed when a prompt is given.
function ask(message, buttons, prompt) {
  return new Promise(resolve => {
    const input = prompt ? h('input', { type: 'text', placeholder: prompt, style: 'width:100%;margin-top:10px' }) : null;
    const close = value => { box.remove(); resolve(value); };
    const box = h('div', { class: 'modal' }, h('div', { class: 'modal-box', role: 'dialog', 'aria-modal': 'true' },
      typeof message === 'string' ? h('p', { style: 'margin:0' }, message) : message, input,
      h('div', { class: 'toolbar', style: 'margin:16px 0 0;justify-content:flex-end' }, ...buttons.map((label, i) =>
        h('button', { class: i === 0 ? 'primary' : '', onclick: () => close(/cancel/i.test(label) ? null : (input ? input.value.trim() || null : label)) }, label)))));
    document.body.append(box);
    (input || box.querySelector('button')).focus();
    box.addEventListener('keydown', e => { if (e.key === 'Escape') close(null); if (e.key === 'Enter' && input) close(input.value.trim() || null); });
  });
}

// ------------------------------------------------------------------ scan

// How thoroughly the footage is gone through on this computer before the film is directed.
const LEVELS = [
  { key: 'quick', name: 'Quick', about: 'A rough cut. Videos are sampled every two seconds at their keyframes, all the speech is transcribed and faces are found. '
      + 'The vision model watches the most promising clip or photo of each event and looks closely at the strongest moment of the best 30 clips. Direct then reads the 60 most promising events.' },
  { key: 'standard', name: 'Standard', about: 'Sampled the same way, but the vision model watches every clip and photo, and the three most promising clips of each event (150 at most) '
      + 'get a close look at every moment worth it: the first rip of the paper, the laugh that follows. Direct reads every event. A good film from a big library overnight.' },
  { key: 'deep', name: 'Deep', about: 'Everything: every video analysed frame by frame, every clip and photo watched, and every video looked at closely. '
      + 'The film catches the most of what matters; on a big library it takes many hours.' },
];
const fmtLeft = s => (s < 1 ? 'done' : s < 90 ? 'about a minute' : s < 5400 ? `about ${Math.max(5, Math.round(s / 300) * 5)} minutes` : `about ${Math.round(s / 1800) / 2} hours`);
const feed = notes => h('ol', { class: 'feed', reversed: true }, ...[...(notes || [])].reverse().map(n => h('li', {}, n)));

// A long run as it goes: its steps, how far through, how long is left, and what it has found or decided.
function runView(r, heading, stop) {
  return [
    h('ul', { class: 'steps' }, ...(r.stages || []).map(st => h('li', { class: st.state }, st.state === 'done' ? '✓ ' : st.state === 'now' ? '● ' : '○ ', st.label))),
    h('div', { class: 'bar' }, h('i', { style: `width:${Math.round(100 * (r.fraction || 0))}%` })),
    h('div', {}, r.message || 'Working…', r.eta_seconds ? h('span', { class: 'dim' }, ` · ${fmtEta(r.eta_seconds)} left in this step`) : null,
      r.elapsed ? h('span', { class: 'dim' }, ` · ${fmtDur(r.elapsed)} so far`) : null),
    h('div', { class: 'toolbar', style: 'margin:10px 0 0' }, h('button', { onclick: stop }, 'Stop'),
      h('span', { class: 'dim small' }, 'It can be stopped at any time and carries on from where it left off.')),
    (r.notes || []).length ? h('div', {}, h('h3', { style: 'margin-top:14px' }, heading), feed(r.notes)) : '',
  ];
}

function renderScan() {
  if (!S.project) return show('setup');
  const page = h('div', { class: 'page' });
  view.append(page);
  if (!S.project.sources.length) {
    page.append(h('h2', {}, 'Scan'), emptyState('Nothing to scan yet', 'Add the folders with your photos and videos on the Project tab, and they can be scanned here.'));
    return;
  }
  page.append(h('h2', {}, 'Scan'),
    h('p', { class: 'hint' }, 'The scan goes through every photo and video, all on this computer: when each was taken and how good it looks, whose faces are in it, ',
      'what is said and by whom, what the vision model sees happening, and the moments worth a close look. Nothing leaves this computer. ',
      'Then Direct, on the Film tab, decides what the film is about from what the scan found.'),
    h('div', { class: 'card' }, h('div', { id: 'scanBox' }, h('p', { class: 'dim' }, 'Working out how long each level takes…'))),
    h('div', { class: 'card', id: 'scanFound' }));
  drawScan();
  poll();
}

function drawScan() {
  const box = $('#scanBox');
  const p = S.progress;
  if (!box || !p || !p.estimates) return;
  if (box.contains(document.activeElement) && document.activeElement.tagName === 'SELECT') return;  // not while a level is being chosen
  const wasOpen = box.querySelector('details') && box.querySelector('details').open;
  const r = p.scan || {};
  const est = p.estimates;
  const s = p.summary;
  const level = (p.scanning && r.level) || S.project.settings.scan_level || p.level;
  const lv = LEVELS.find(l => l.key === level) || LEVELS[0];
  const act = async action => {
    try { S.progress = await api('/api/run', { action }); } catch (err) { toast(err.message); }
    drawScan(); updatePill();
  };
  const choose = h('select', { 'aria-label': 'How thorough the scan is', style: 'max-width:420px', disabled: !!p.scanning, onchange: async e => {
    try { Object.assign(S.project.settings, await api('/api/settings', { scan_level: e.target.value })); markUnsaved(); } catch (err) { toast(err.message); }
    e.target.blur();
    drawScan();
  } }, ...LEVELS.map(l => h('option', { value: l.key, selected: l.key === level }, `${l.name}: ${fmtLeft(est[l.key])}`)));
  const left = est[level];
  const head = [
    h('label', { class: 'field', style: 'margin:0' }, 'How thorough', choose),
    h('p', { class: 'small', style: 'margin:6px 0 4px' }, lv.about),
    h('p', { class: 'dim small', style: 'margin:0 0 12px' }, !S.project.sources.length ? 'Add the folders to scan on the Project tab first.'
      : left < 1 ? `Everything a ${lv.name.toLowerCase()} scan does is done for the files found so far. Scan again after adding folders or new footage.`
      : `${fmtLeft(left)[0].toUpperCase()}${fmtLeft(left).slice(1)} left on a typical graphics card, for the files found so far. `
        + 'What is done is remembered: it can stop and carry on, and a more thorough level builds on a quicker one.'),
  ];
  if (p.scanning) {
    box.replaceChildren(...head, ...runView(r, 'What it has found so far', () => act('stop')));
  } else {
    box.replaceChildren(...head,
      h('div', { class: 'toolbar', style: 'margin:0 0 8px' },
        h('button', { class: 'primary big', disabled: !S.project.sources.length, onclick: () => act('start') },
          !s.visual_done ? 'Start the scan' : left < 1 ? 'Scan again' : 'Carry on scanning'),
        r.done ? h('span', { class: 'dim small' }, `The last scan (${r.level || 'quick'}) finished in ${fmtDur(r.elapsed || 0)}.`) : null),
      r.error ? h('div', { class: 'small', style: 'color:var(--bad)' }, `It stopped: ${r.message}`)
        : r.stopped ? h('div', { class: 'small dim' }, r.message) : '',
      (r.notes || []).length ? h('details', { style: 'margin-top:8px', open: !!(wasOpen || r.error || r.stopped) },
        h('summary', { class: 'dim' }, `What ${r.done ? 'the last scan' : 'it'} found (${r.notes.length} notes)`), feed(r.notes)) : '',
      s.visual_done && !p.running ? h('p', { class: 'dim small', style: 'margin:12px 0 0' }, 'Next: direct the film, on the Film tab.') : '');
  }
  drawFound();
}

// What is in the library, and how far each kind of scanning has got.
function drawFound() {
  const card = $('#scanFound');
  if (!card || !S.progress) return;
  const s = S.progress.summary;
  const bar = (done, total) => h('div', { class: 'bar' }, h('i', { style: `width:${total ? Math.min(100, (100 * done) / total) : 0}%` }));
  const stat = (value, label) => h('div', { class: 'stat' }, h('b', {}, value), h('span', { class: 'dim small' }, label));
  const failed = Object.values(s.failed || {}).reduce((a, b) => a + b, 0);
  const files = s.videos + s.photos;
  card.replaceChildren(
    h('h2', {}, 'What is in the library'),
    h('div', { class: 'small dim' }, `Pictures measured and faces found: ${num(s.visual_done)} of ${num(s.visual_done + s.visual_pending)}`), bar(s.visual_done, s.visual_done + s.visual_pending),
    h('div', { class: 'small dim' }, `Speech transcribed: ${num(s.speech_done)} of ${num(s.speech_done + s.speech_pending)} recordings`), bar(s.speech_done, s.speech_done + s.speech_pending),
    h('div', { class: 'small dim' }, `Watched by the vision model: ${num(s.described)} of ${num(files)} clips and photos`), bar(s.described, files),
    h('div', { class: 'small dim' }, `Looked at closely: ${num(s.looked)} of ${num(s.videos)} videos`), bar(s.looked, s.videos),
    h('div', { class: 'stats' },
      stat(num(s.videos), 'videos'), stat(`${s.video_hours.toFixed(1)} h`, 'of video'), stat(num(s.photos), 'photos'),
      stat(num(s.people), 'people'), stat(num(s.events), 'events'), stat(`${Math.round(s.speech_minutes)} min`, 'of speech'),
      stat(num(s.duplicates), 'copies set aside'), stat(num(s.skipped), 'too small'), stat(num(s.unreadable + failed), 'unreadable')));
}

// ------------------------------------------------------------------ film

const F = { data: null, timer: null };
const fmtSecs = s => `${(Math.round(s * 10) / 10).toFixed(1)}s`;
const fmtClock = t => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, '0')}`;

async function renderFilm() {
  if (!S.project) return show('setup');
  const page = h('div', { class: 'page' });
  view.append(page);
  try { F.data = await api('/api/edit'); } catch (err) { toast(err.message); return; }
  if (S.view !== 'film') return;
  drawFilm(page);
  pollRender();
  pollSmart();
}


// Who plans the film: a model on this computer (the default, nothing leaves it), or Claude or an
// OpenAI model in the cloud, which read words only: transcripts, descriptions written here, dates and
// your notes. The model on this computer does all the watching (see eyes.py).
const CLOUDS = {
  claude: { name: 'Claude', company: 'Anthropic', keyHint: 'sign in with `ant auth login`' },
  openai: { name: 'OpenAI', company: 'OpenAI', keyHint: 'create one at platform.openai.com' },
};
const cloudWarning = c => `Planning with ${c.name} sends text to ${c.company}: every word transcribed from your videos, the descriptions this computer wrote of your clips and photos, file names, dates, the names you gave people, and your notes about the film. `
  + `No photo, video, frame or sound is ever sent: the model on this computer does all the watching. ${c.company} charges your account for each Direct; answers are remembered, so running it again costs nothing unless something changed.`;

function plannerPicker(set, save) {
  const provider = CLOUDS[set.planner_provider] ? set.planner_provider : 'local';
  const where = h('select', { 'aria-label': 'Where the film is planned', style: 'max-width:420px', onchange: async e => {
    const c = CLOUDS[e.target.value];
    if (c) {
      const ok = await ask(cloudWarning(c), [`Use ${c.name}`, 'Cancel']);
      if (!ok) { e.target.value = provider; return; }
    }
    save({ planner_provider: e.target.value }).then(() => show('setup'));
  } },
    h('option', { value: 'local', selected: provider === 'local' }, 'On this computer (private: nothing leaves it)'),
    h('option', { value: 'claude', selected: provider === 'claude' }, 'Claude, in the cloud (reads the words only, never the pictures)'),
    h('option', { value: 'openai', selected: provider === 'openai' }, 'OpenAI, in the cloud (reads the words only, never the pictures)'));
  const field = h('label', { class: 'field', style: 'margin-bottom:0' }, 'Who plans the film', where);
  const more = h('div', {});
  if (provider === 'local') {
    const select = h('select', { 'aria-label': 'Planning model', style: 'max-width:420px', onchange: e => save({ planner_model: e.target.value }) },
      h('option', { value: set.planner_model, selected: true }, set.planner_model));
    api('/api/models').then(({ models }) => {
      if (!models.length) return;
      const names = models.map(m => m.name);
      if (!names.includes(set.planner_model)) models.unshift({ name: set.planner_model, gb: null });
      select.replaceChildren(...models.map(m => h('option', { value: m.name, selected: m.name === set.planner_model },
        m.gb ? `${m.name} (${m.gb} GB)` : m.name)));
    }).catch(() => {});
    more.append(h('label', { class: 'field', style: 'margin:10px 0 0' }, 'Planning model', select,
      h('span', { class: 'dim small' }, 'Reads the descriptions and what was said, and directs the film. A larger model (qwen3:30b, for example) makes better choices if your computer has the memory.')));
    return h('div', {}, field, more);
  }
  const c = CLOUDS[provider];
  more.append(h('p', { class: 'small', style: 'margin:8px 0' }, h('b', {}, `Sent to ${c.company}: `), 'transcripts, descriptions, file names, dates, names and your notes. ',
    h('b', {}, 'Never sent: '), 'photos, video, frames or sound.'));
  const status = h('span', { class: 'dim small' }, '');
  const keyIn = h('input', { type: 'password', autocomplete: 'off', placeholder: `Paste an ${c.company} API key`, style: 'width:280px', 'aria-label': `${c.company} API key` });
  let env = '';
  const showKey = k => {
    status.textContent = k === 'saved' ? 'A key is saved in your user folder (not in the project).'
      : k === 'environment' ? `Using the ${env} set on this computer.`
      : `No key saved. Paste one, set ${env || 'the key'} on this computer, or ${c.keyHint}.`;
  };
  // Both services: a drop-down of the models offered and those the key can use. OpenAI renames its
  // models often, so its list ends with a choice to type any name.
  const setting = provider === 'claude' ? 'cloud_model' : 'openai_model';
  const OTHER = ' other';  // a value no model name can have
  let chosen = set[setting] || '';
  const pick = name => save({ [setting]: name }).then(() => { chosen = name; }).catch(err => toast(err.message));
  const typed = h('input', { type: 'text', value: chosen, style: 'width:240px', 'aria-label': `${c.company} model name`, spellcheck: 'false',
    placeholder: 'Model name', hidden: true, onchange: e => e.target.value.trim() && pick(e.target.value.trim()) });
  const modelField = h('select', { 'aria-label': `${c.name} model`, style: 'max-width:420px', onchange: e => {
    typed.hidden = e.target.value !== OTHER;
    if (e.target.value === OTHER) typed.focus(); else pick(e.target.value);
  } });
  const about = h('div', { class: 'dim small', style: 'margin-top:4px' }, '');
  const fill = cl => {
    if (cl.env) env = cl.env;
    chosen = cl.model || chosen;
    const extra = cl.models.filter(x => x.about.startsWith('listed by')).length;
    const models = cl.models.some(x => x.id === chosen) ? cl.models : [{ id: chosen, name: chosen, about: 'chosen earlier' }, ...cl.models];
    modelField.replaceChildren(...models.map(x => h('option', { value: x.id, selected: x.id === chosen },
      x.name === x.id ? `${x.id} (${x.about})` : `${x.name}: ${x.about}`)));
    if (provider === 'openai') modelField.append(h('option', { value: OTHER }, 'Another model: type its name…'));
    typed.hidden = true;
    about.textContent = extra
      ? `${extra} more listed by ${c.company} for your key.`
      : `Save a key, then Query models to list every model your key can use.`;
    showKey(cl.key);
  };
  const refresh = () => api('/api/models').then(m => fill(m.clouds[provider])).catch(() => {});
  refresh();
  // Ask the service again now (the list is otherwise kept for ten minutes), and say why if it cannot be asked.
  const queryBtn = h('button', { type: 'button', title: `Ask ${c.company} which models your key can use` }, 'Query models');
  const query = async (quiet = false) => {
    queryBtn.disabled = true;
    queryBtn.textContent = 'Asking…';
    try {
      const cl = await api('/api/cloud/models', { provider });
      fill(cl);
      if (!quiet) toast(cl.listed ? `${c.company} lists ${cl.listed} more model${cl.listed === 1 ? '' : 's'} for your key.` : `${c.company} lists no models beyond the usual ones.`);
    } catch (err) {
      about.textContent = err.message;
      if (!quiet) toast(err.message);
    } finally {
      queryBtn.disabled = false;
      queryBtn.textContent = 'Query models';
    }
  };
  queryBtn.onclick = () => query();
  const keyCall = async key => {
    try {
      await api('/api/cloud/key', { key, provider });
      keyIn.value = '';
      if (key) await query(true); else refresh();  // a new key: list what it can use straight away
    } catch (err) { toast(err.message); }
  };
  more.append(
    h('label', { class: 'field', style: 'margin:6px 0 0' }, `${c.name} model`,
      h('div', { class: 'toolbar', style: 'margin:0' }, modelField, typed, queryBtn)),
    about,
    h('div', { class: 'toolbar', style: 'margin:8px 0 0' }, keyIn,
      h('button', { onclick: () => keyCall(keyIn.value) }, 'Save key'),
      h('button', { onclick: () => keyCall(null) }, 'Forget key')),
    status,
    h('p', { class: 'dim small', style: 'margin:6px 0 0' }, `${c.name} reads all of what was said at once, so it can build the story across the whole trip. Watching the footage still happens on this computer.`));
  return h('div', {}, field, more);
}

// The script of a film told through what is said: its outline, chapters and passages in order.
function scriptCard(sc) {
  const chapterAt = new Map((sc.chapters || []).filter(c => c.item).map(c => [c.item, c.title]));
  const list = h('ol', { class: 'script' });
  for (const p of sc.passages) {
    const title = p.item && chapterAt.get(p.item);
    if (title) list.append(h('li', { class: 'chapter' }, title));
    const item = p.item && F.data.items.find(i => i.id === p.item);
    list.append(h('li', { class: item ? '' : 'gone' },
      h('div', {}, h('b', {}, p.topic || 'Passage'), h('span', { class: 'dim small' }, ` · ${fmtSecs(p.seconds)}${item ? '' : ' · no longer in the film'}`)),
      h('div', { class: 'small' }, p.summary),
      p.text ? h('details', {}, h('summary', { class: 'dim small' }, 'What is said'), h('div', { class: 'small quote' }, `“${p.text}”`)) : null,
      item ? h('button', { class: 'small', onclick: () => openTrim(item) }, 'Open') : null));
  }
  return h('div', { class: 'card' }, h('div', { class: 'toolbar', style: 'margin-top:0' }, h('h2', { style: 'margin:0;flex:1' }, 'The script'),
      h('button', { class: 'primary', onclick: openFullScript }, 'Open the full script')),
    sc.approach ? h('details', {}, h('summary', {}, 'How it went about it'), h('p', {}, sc.approach)) : null,
    sc.outline ? h('p', {}, sc.outline) : null,
    sc.problem ? h('p', { class: 'small', style: 'color:var(--bad)' }, sc.problem) : null,
    h('p', { class: 'dim small' }, `${sc.passages.length} ${sc.exact ? 'shots' : 'passages'}, ${fmtDur(sc.passages.reduce((s, p) => s + p.seconds, 0))}${sc.exact ? ', cut' : ' of speech, chosen'} by ${sc.model || 'the planning model'}. `,
      sc.exact ? 'Take a shot out on the Timeline and it is not used again when you rebuild.' : 'Take a passage out on the Timeline and it is not used again when you rebuild.'),
    list);
}

// The whole film as a script: every shot in order with what is said and seen, where it cuts
// away, and the planning model's reasons. Read from the edit as it is now, your changes included.
async function openFullScript() {
  let d;
  try { d = await api('/api/script/full'); } catch (err) { toast(err.message); return; }
  const sc = d.script;
  const close = () => { box.remove(); document.removeEventListener('keydown', onKey); };
  const onKey = e => { if (e.key === 'Escape') close(); };
  const goTo = shot => {
    close();
    TL.sel = shot.id;
    TLP.t = d.shots.slice(0, d.shots.indexOf(shot)).reduce((s, x) => s + x.seconds, 0);
    show('timeline');
  };
  const ROLE = { talk: 'Speech', broll: 'Pictures over music', photo: 'Photo' };
  const lines = [];  // the same script as plain text, to save
  lines.push(d.title, `${fmtDur(d.seconds)}, ${d.shots.length} shots`, '');
  const plan = [];
  if (sc) {
    if (sc.approach) { plan.push(h('h3', {}, 'How it went about it'), h('p', {}, sc.approach)); lines.push('HOW IT WENT ABOUT IT', sc.approach, ''); }
    if (sc.outline) { plan.push(h('h3', {}, 'The story'), h('p', {}, sc.outline)); lines.push('THE STORY', sc.outline, ''); }
    if (sc.problem) plan.push(h('p', { style: 'color:var(--bad)' }, sc.problem));
    if (sc.scenes && sc.scenes.length) plan.push(h('details', {}, h('summary', {}, `What it read: ${sc.parts} parts of the footage, in the order it was filmed`),
      h('ol', { class: 'small' }, ...sc.scenes.map(s => h('li', {}, s.replace(/^Part \d+: /, ''))))));
    if (sc.considered && sc.considered.length) {
      const used = sc.considered.filter(c => c.chosen).length;
      plan.push(h('details', {}, h('summary', {}, `${sc.exact ? 'Clips' : 'Passages'} it considered: ${sc.considered.length}, of which ${used} are in the film`),
        h('table', { class: 'considered small' }, h('tr', {}, h('th', {}, ''), h('th', {}, 'Rating'), h('th', {}, 'Length'), h('th', {}, 'What it is')),
          ...sc.considered.map(c => h('tr', { class: c.chosen ? 'chosen' : '' },
            h('td', {}, c.chosen ? '✓' : ''), h('td', {}, '★'.repeat(c.rating)), h('td', {}, fmtSecs(c.seconds)),
            h('td', {}, c.kind === 'moment' ? h('span', { class: 'dim' }, 'Moment: ') : null, h('b', {}, c.topic), c.kind === 'moment' ? '' : ` ${c.summary}`))))));
    }
    plan.push(h('p', { class: 'dim small' }, `Planned by ${sc.model || 'the planning model'}.`));
  } else if (S.project.settings.story) {
    plan.push(h('h3', {}, 'The story'), h('p', {}, S.project.settings.story));
  }
  const list = h('div', { class: 'fs-shots' });
  lines.push('THE SCRIPT', '');
  for (const s of d.shots) {
    if (s.chapter) { list.append(h('h3', { class: 'fs-chapter' }, s.chapter)); lines.push('', s.chapter.toUpperCase(), ''); }
    // A shot cut around a moment the vision model logged beat by beat, rather than around speech.
    const logged = s.moment && !s.moment.startsWith('around ');
    const label = logged ? (s.role === 'talk' ? 'Moment, with its own sound' : 'Moment') : (ROLE[s.role] || s.role);
    const head = [label, s.passage && s.passage.kind !== 'moment' ? s.passage.topic : null, fmtSecs(s.seconds)].filter(Boolean).join(' · ');
    const body = h('div', { class: 'fs-body' }, h('div', { class: 'fs-head' }, head,
      s.manual ? h('span', { class: 'dim' }, ' · placed by you') : null,
      s.quiet ? h('span', { class: 'dim' }, ' · music only, as its own sound would cut someone off') : null,
      s.heard === 'alone' ? h('span', { class: 'dim' }, ' · its own sound only, no music') : null,
      s.sound === 'mixed' && s.role !== 'talk' ? h('span', { class: 'dim' }, ' · its sound mixed with the music') : null,
      s.sound === 'muted' ? h('span', { class: 'dim' }, ' · muted') : null));
    lines.push(`${fmtClock(s.at)}  ${head.toUpperCase()}${s.quiet ? ' (music only)' : ''}${s.heard === 'alone' ? ' (own sound only, no music)' : ''}`);
    if (s.passage && s.passage.why) { body.append(h('div', { class: 'fs-why' }, `Why here: ${s.passage.why}`)); lines.push(`        Why here: ${s.passage.why}`); }
    if (logged) { body.append(h('div', { class: 'fs-moment' }, `What happens: ${s.moment}`)); lines.push(`        What happens: ${s.moment}`); }
    else if (s.moment) { body.append(h('div', { class: 'fs-shows' }, `Cut ${s.moment}`)); lines.push(`        Cut ${s.moment}`); }
    if (s.role === 'talk' && s.said) { body.append(h('div', { class: 'fs-said' }, `“${s.said}”`)); lines.push(`        "${s.said}"`); }
    if (s.shows) { body.append(h('div', { class: 'fs-shows' }, `Seen: ${s.shows}`)); lines.push(`        Seen: ${s.shows}`); }
    if (s.role !== 'talk' && s.said && (s.heard === 'mixed' || s.heard === 'alone')) { body.append(h('div', { class: 'fs-shows' }, `${s.heard === 'alone' ? 'Heard' : 'Heard under the music'}: “${s.said}”`)); }
    for (const cv of s.covers) {
      body.append(h('div', { class: 'fs-cover' }, `↳ at ${fmtClock(cv.at)}, cuts away for ${fmtSecs(cv.seconds)} while the words carry on`, cv.shows ? `: ${cv.shows}` : ''));
      lines.push(`        -> at ${fmtClock(cv.at)} cut away for ${fmtSecs(cv.seconds)}${cv.shows ? `: ${cv.shows}` : ''}`);
    }
    list.append(h('div', { class: `fs-shot ${s.role}` },
      h('button', { class: 'fs-time', title: 'Show this shot on the Timeline', onclick: () => goTo(s) }, fmtClock(s.at)), body));
  }
  const save = () => {
    const a = h('a', { href: URL.createObjectURL(new Blob([lines.join('\n')], { type: 'text/plain' })), download: `${d.title} - script.txt` });
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  const box = h('div', { class: 'modal', onclick: e => { if (e.target === box) close(); } },
    h('div', { class: 'modal-box wide', role: 'dialog', 'aria-modal': 'true', 'aria-label': 'The full script' },
      h('div', { class: 'toolbar', style: 'margin-top:0' }, h('h2', { style: 'margin:0;flex:1' }, `The full script · ${fmtDur(d.seconds)}`),
        h('button', { onclick: save }, 'Save as text'), h('button', { onclick: close, 'aria-label': 'Close' }, '✕')),
      ...plan, h('h3', {}, 'Shot by shot'),
      h('p', { class: 'dim small' }, 'Click a time to see that shot on the Timeline.'), list));
  document.body.append(box);
  document.addEventListener('keydown', onKey);
  box.querySelector('button').focus();
}

function drawFilm(page) {
  const { items, stats, settings, music } = F.data;
  page.replaceChildren();
  const pct = k => `${Math.round((100 * stats[k]) / (stats.seconds || 1))}%`;
  const cardSecs = (settings.start_card ? settings.start_card_seconds : 0) + (settings.end_card ? settings.end_card_seconds : 0);
  page.append(
    h('h2', {}, 'Film'),
    h('p', { class: 'hint' }, 'Press Direct and the planning model reads what the scan found (what each clip shows, what was said and by whom), decides which days mattered and why, and cuts the film. ',
      'It follows the length, mood and notes on the Project tab and the ranks on the People tab. Fine-tune the result on the Timeline tab.'),
    h('div', { class: 'card' }, h('h2', {}, 'Direct'),
      h('div', { id: 'smartBox' }),
      // A story film's outline comes with its script, shown below; this is for highlights.
      settings.story && !(F.data.script && F.data.script.passages.length)
        ? h('p', { style: 'margin-bottom:0' }, h('b', {}, 'The story it sees: '), settings.story) : null),
    items.length ? h('p', { class: 'dim' }, `The film now: ${(stats.seconds / 60).toFixed(1)} minutes of shots${cardSecs ? ` plus ${cardSecs} seconds of title cards` : ''} · ${num(stats.items)} shots · ` +
      `${pct('broll')} video over music · ${pct('talk')} speech · ${pct('photo')} photos`) : '');
  if (!items.length) {
    page.append(emptyState('No film yet', 'Scan the footage on the Scan tab, then press “Direct the film” above.'));
    return;
  }
  page.append(
    h('div', { class: 'card' }, h('h2', {}, 'Watch and export'),
      music ? null : h('p', { class: 'dim small', style: 'margin-top:0' }, 'No music has been added yet, so the film will only have the sound of the clips. Add tracks in the Project tab.'),
      h('div', { id: 'renderBox' }), h('div', { id: 'exportInfo', class: 'dim small', style: 'margin-top:8px' }),
      F.data.script && F.data.script.passages.length ? null : h('button', { style: 'margin-top:10px', onclick: openFullScript }, 'Read it as a script, shot by shot')));
  const sc = F.data.script;
  if (sc && sc.passages.length) page.append(scriptCard(sc));
  // Chapters: the script's where there is one, else the events the director named, else months.
  const events = F.data.events || {};
  const directed = items.some(i => events[i.event_id]);
  const chapterAt = new Map(((sc && sc.chapters) || []).filter(c => c.item).map(c => [c.item, c.title]));
  const months = new Map();
  let chapter = 'Opening';
  for (const item of items) {
    if (chapterAt.has(item.id)) chapter = chapterAt.get(item.id);
    const m = chapterAt.size ? `c:${chapter}` : directed ? `e${item.event_id}` : item.when.slice(0, 7);
    if (!months.has(m)) months.set(m, []);
    months.get(m).push(item);
  }
  for (const [m, list] of months) {
    const seconds = list.reduce((sum, i) => sum + i.src_out - i.src_in, 0);
    const ev = directed && !chapterAt.size ? events[list[0].event_id] : null;
    const heading = chapterAt.size ? m.slice(2) : directed ? `${fmtDay(list[0].when.slice(0, 10))}${ev ? ` · ${ev.title}` : ''}` : fmtMonth(m);
    const grid = h('div', { class: 'cgrid film' });
    for (const item of list) {
      const placed = item.anchor === 'start' ? 'Opens the film' : item.anchor === 'end' ? 'Closes the film' : item.manual ? 'Locked' : null;
      grid.append(h('div', { class: `tile ${item.manual ? 'pin' : ''}`, title: `${item.name} · click to adjust, lock or remove`, onclick: () => openTrim(item) },
        h('img', { src: item.thumb ? `/${item.thumb}` : `/api/quickthumb/${item.media_id}`, class: unlog(item.log), alt: '', loading: 'lazy' }),
        placed ? h('span', { class: 'state' }, placed) : null,
        item.heard === 'alone' ? h('span', { class: 'mark' }, 'own sound, no music')
          : item.role === 'broll' ? null : h('span', { class: 'mark' }, item.role === 'talk' ? 'speech' : 'photo'),
        h('span', { class: 'dur' }, fmtSecs(item.src_out - item.src_in))));
    }
    page.append(h('section', { class: 'month' },
      h('div', { class: 'mhead' }, h('h2', {}, heading), h('span', { class: 'dim small' }, `${list.length} ${list.length === 1 ? 'shot' : 'shots'} · ${fmtDur(seconds)}`)),
      ev && ev.summary ? h('div', { class: 'dim small', style: 'margin:-4px 0 8px' }, ev.summary) : null, grid));
  }
}

async function pollSmart() {
  clearTimeout(F.smartTimer);
  if (S.view !== 'film') return;
  let r;
  try { r = await api('/api/smart'); } catch { return; }
  const wasRunning = F.smartRunning;
  F.smartRunning = r.running;
  if (wasRunning && !r.running && r.done) {  // it finished while we watched: show the new film
    // Those changes are made. When none could be, what you typed stays, to put another way.
    if (r.revising && ((r.summary || {}).revised || {}).made) F.changes = '';
    try { F.data = await api('/api/edit'); } catch { /* keep what we have */ }
    drawFilm($('.page'));
    pollRender();
  }
  drawSmart(r);
  if (r.running) F.smartTimer = setTimeout(pollSmart, 2000);
}

const fmtEta = s => (s < 90 ? 'about a minute' : s < 3600 ? `about ${Math.round(s / 60)} minutes` : `about ${(s / 3600).toFixed(1)} hours`);

function drawSmart(r) {
  const box = $('#smartBox');
  if (!box) return;
  const total = r.described + r.describe_pending;
  const where = r.planner_elsewhere
    ? 'Clips and photos are watched on this computer. Planning sends ' + 'text only (descriptions and transcripts, never pictures) to ' + (({ claude: 'Anthropic.', openai: 'OpenAI.' })[S.project.settings.planner_provider] || 'the service you configured.')
    : 'Everything runs on this computer.';
  const lastLevel = LEVELS.find(l => l.key === (r.scan || {}).level);  // the level the last scan ran at, if it ran from the Scan tab
  const facts = `${lastLevel ? `From a ${lastLevel.name.toLowerCase()} scan` : 'Scanned so far'}: ${num(r.described)} of ${num(total)} clips and photos watched · ${num(r.looked || 0)} looked at closely · ${num(r.people || 0)} people · ${num(r.voices)} voices · ${num(r.events)} events read`;
  if (r.running) {
    box.replaceChildren(...runView(r, r.revising ? 'What it is changing, and why' : 'What it has decided so far, and why',
      async () => { try { await api('/api/smart', { action: 'stop' }); } catch (err) { toast(err.message); } pollSmart(); }));
    return;
  }
  const sc = r.scan || {};
  const scanNote = sc.running ? h('div', { class: 'small', style: 'margin:0 0 8px' }, 'The scan is running. Direct once it has finished, so it can use everything the scan finds.')
    : sc.never ? h('div', { class: 'small', style: 'margin:0 0 8px' }, 'Nothing has been scanned yet. Direct decides from what the scan finds, so scan first, on the Scan tab.')
    : sc.files_left ? h('div', { class: 'small dim', style: 'margin:0 0 8px' }, `${num(sc.files_left)} scanning steps are still to do on the Scan tab; Direct leaves those files out until they are scanned.`)
    : '';
  const sum = r.summary;
  const run = async (body, after) => {
    try { drawSmart(await api('/api/smart', body)); F.smartRunning = true; if (after) after(); } catch (err) { toast(err.message); }
    F.smartTimer = setTimeout(pollSmart, 1500);
  };
  // Once there is a cut, changes to it can be asked for in words: only those are made, and the
  // rest of the film stays as it is. Directing again plans the whole film afresh.
  const hasCut = !!(F.data && (F.data.items || []).length);
  const makeBtn = h('button', { class: 'big', disabled: !(F.changes || '').trim() || !!sc.running,
    title: 'Changes only what you ask for; every other shot stays where it is',
    onclick: () => run({ action: 'revise', request: F.changes || '' }) }, 'Make these changes');
  const changes = hasCut ? h('div', { class: 'changes' },
    h('textarea', { rows: 2, value: F.changes || '', 'aria-label': 'Changes to make to this cut',
      placeholder: 'Changes to this cut, in your own words. "Bring back the shot of Sam blowing out the candles." "At 2:30, show the view from the top of the hill." "Take out the second car journey." "Start from the shot at 0:06."',
      oninput: e => { F.changes = e.target.value; makeBtn.disabled = !e.target.value.trim() || !!sc.running; },
      onkeydown: e => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey) && !makeBtn.disabled) makeBtn.click(); } }),
    makeBtn) : '';
  const rev = sum && sum.revised;
  box.replaceChildren(scanNote,
    h('div', { class: 'toolbar', style: 'margin:0 0 8px' },
      h('button', { class: 'primary big', disabled: !!(sc.running || sc.never), title: 'Plans the whole film afresh, keeping the shots you locked',
        onclick: () => run({ action: 'start' }) }, r.events ? 'Direct the film again' : 'Direct the film'),
      h('span', { class: 'dim small' }, facts)),
    changes,
    r.error ? h('div', { class: 'small', style: 'color:var(--bad)' }, `It stopped: ${r.message}`)
      : r.stopped && r.revising ? h('div', { class: 'small dim' }, 'Stopped before the changes were made.')
      : (r.message && !r.done ? h('div', { class: 'small dim' }, r.message) : ''),
    rev ? h('div', { class: 'summary' },
      h('div', {}, h('b', {}, 'Last changes: '), rev.summary || (rev.made ? `${num(rev.made)} ${rev.made === 1 ? 'change' : 'changes'} made.` : 'nothing was changed.'),
        ` The film is now ${sum.minutes.toFixed(1)} minutes in ${num(sum.shots)} shots.`),
      rev.unmet && rev.unmet.length ? h('div', { style: 'margin-top:6px' }, h('b', {}, 'Not done: '), rev.unmet.join(' ')) : null,
      ...(rev.skipped || []).map(s => h('div', { style: 'margin-top:6px' }, s)),
      !rev.made && !(rev.unmet || []).length && !(rev.skipped || []).length ? h('div', { style: 'margin-top:6px' }, 'The planning model did not suggest any change for this. Try naming the shot or the time, such as "take out the shot at 0:19".') : null,
      h('div', { class: 'dim small', style: 'margin-top:6px' }, `You asked: ${rev.asked}`),
      sum.events == null ? h('details', { style: 'margin-top:8px' }, h('summary', { class: 'dim' }, `What it changed, and why (${(r.notes || []).length} notes)`), feed(r.notes)) : null) : '',
    sum && sum.events != null ? h('div', { class: 'summary' },
      h('div', {}, rev ? `When it was last directed: ${num(sum.events)} events weighed; ${num(sum.left_out)} were left out as routine or empty.`
        : `Last time: ${sum.minutes.toFixed(1)} minutes in ${num(sum.shots)} shots, from ${num(sum.events)} events, in ${fmtDur(r.elapsed || 0)}. ${num(sum.left_out)} events were left out as routine or empty.`),
      sum.headline && sum.headline.length ? h('div', { style: 'margin-top:6px' }, h('b', {}, 'Headline events: '), sum.headline.join(' · ')) : null,
      h('details', { style: 'margin-top:8px' }, h('summary', { class: 'dim' }, `Everything it decided, and why (${(r.notes || []).length} notes)`), feed(r.notes))) : '',
    h('div', { class: 'small dim', style: 'margin-top:8px' }, `${where} Reading a large library for the first time takes a while; directing again afterwards is quick, as unchanged events are remembered. `,
      `Models: ${r.vision_model} to watch, ${r.planner_model} to plan. `,
      h('a', { class: 'link', title: 'Chooses shots by sharpness, steadiness, faces and clear speech, without the models', onclick: async () => {
        try { F.data = await api('/api/edit/build', {}); } catch (err) { toast(err.message); return; }
        drawFilm($('.page')); pollRender(); pollSmart();
      } }, 'Make a quick cut by rule instead')));
}

async function pollRender() {
  clearTimeout(F.timer);
  if (S.view !== 'film') return;
  let r;
  try { r = await api('/api/edit/render'); } catch { return; }
  drawRender(r);
  if (r.running) F.timer = setTimeout(pollRender, 1500);
}

function drawRender(r) {
  const box = $('#renderBox');
  if (!box) return;
  const start = (seconds, preview) => async () => {
    try { drawRender(await api('/api/edit/render', { action: 'start', seconds, preview })); } catch (err) { toast(err.message); }
    F.timer = setTimeout(pollRender, 1500);
  };
  if (r.running) {
    box.replaceChildren(
      h('div', { class: 'small dim' }, r.message || 'Working…'),
      h('div', { class: 'bar' }, h('i', { style: `width:${Math.round(100 * (r.fraction || 0))}%` })),
      h('button', { onclick: async () => { try { await api('/api/edit/render', { action: 'stop' }); } catch (err) { toast(err.message); } pollRender(); } }, 'Stop'));
    return;
  }
  box.replaceChildren(
    h('div', { class: 'toolbar', style: 'margin-bottom:8px' },
      h('button', { class: 'primary', title: 'Uses the resolution, shape, quality and format from the Project tab', onclick: start(null, false) }, 'Render the finished film'),
      h('button', { title: 'A small file made quickly, to check the cut', onclick: start(null, true) }, 'Quick preview of the whole film'),
      h('button', { onclick: start(120, true) }, 'Quick preview of the first 2 minutes'),
      h('button', { onclick: async e => {
        e.target.disabled = true;
        try {
          const x = await api('/api/edit/export', {});
          $('#exportInfo').textContent = `Timeline written to ${x.fcpxml}. In DaVinci Resolve choose File > Import > Timeline and pick that file.`;
          const name = x.fcpxml.split(/[\\/]/).pop();
          const folder = x.fcpxml.slice(0, -name.length - 1);
          const said = await ask(h('div', {},
            h('h3', { style: 'margin:0 0 8px' }, `Saved ${name}`),
            h('div', { class: 'dim small', style: 'word-break:break-all' }, `In ${folder}`),
            h('p', { class: 'small', style: 'margin:12px 0 0' }, `${num(x.shots)} shots, ${fmtDur(x.seconds)}`,
              x.music ? `, with the music beside it as ${x.music.split(/[\\/]/).pop()}` : '', '.'),
            h('p', { class: 'small', style: 'margin:8px 0 0' }, 'In DaVinci Resolve choose File > Import > Timeline and pick that file.')),
            ['OK', 'Show in folder']);
          if (said === 'Show in folder') await api('/api/output/show', { name });
        } catch (err) { toast(err.message); }
        e.target.disabled = false;
      } }, 'Export for DaVinci Resolve')),
    r.error ? h('div', { class: 'small', style: 'color:var(--bad)' }, `The render stopped: ${r.message}`) : '',
    r.done && r.file ? h('div', {},
      h('video', { class: 'preview', controls: true, src: `/output/${r.file}?v=${Date.now()}` }),
      h('div', { class: 'small dim' }, `${fmtDur(r.seconds)} rendered · saved in the project's output folder as ${r.file}`)) : '',
    !r.done && !r.error && r.message ? h('div', { class: 'small dim' }, r.message) : '');
}

// Adjusting one shot: drag the ends of the highlighted stretch, or play and press I / O.
const T = { item: null, a: 0, b: 0, v0: 0, v1: 1, detail: null, video: null };

async function openTrim(item) {
  let d;
  try { d = await api(`/api/media/${item.media_id}`); } catch (err) { toast(err.message); return; }
  Object.assign(T, { item, a: item.src_in, b: item.src_out, detail: d, video: null });
  const box = $('#trim');
  box.hidden = false;
  const close = () => { if (T.video) T.video.pause(); box.hidden = true; box.replaceChildren(); T.item = null; };
  const after = async promise => {
    try { F.data = await promise; } catch (err) { toast(err.message); return; }
    close();
    if (S.view === 'film') { drawFilm($('.page')); pollRender(); pollSmart(); }
    if (S.view === 'timeline') { TL.data = F.data; drawTimeline($('.page')); }
  };
  const remove = never => () => {
    if (never) { const it = S.byId.get(item.media_id); if (it) it.c = 'exclude'; }
    after(api('/api/edit/remove', { id: item.id, never }));
  };
  const place = (label, body) => h('button', { onclick: () => after(api('/api/edit/lock', { id: item.id, ...body })) }, label);
  const lockRow = h('div', { class: 'btns' },
    item.manual ? place('Unlock', { locked: false }) : place('Lock as it is', { locked: true }),
    item.anchor === 'start' ? place('Stop opening with this', { anchor: 'none' }) : place('Open the film with this', { anchor: 'start' }),
    item.anchor === 'end' ? place('Stop closing with this', { anchor: 'none' }) : place('Close the film with this', { anchor: 'end' }));
  const lockNote = h('div', { class: 'dim small' }, 'A locked shot stays exactly as it is whenever the film is rebuilt.');
  const soundRow = item.has_audio ? h('div', {}, h('div', { class: 'dim small', style: 'margin-bottom:4px' }, 'Its sound'),
    soundSwitch(item, sound => after(api('/api/edit/sound', { id: item.id, sound })))) : null;
  const common = [
    h('div', {}, h('div', { class: 'name' }, d.name), h('div', { class: 'dim small' }, timeFmt.format(new Date(d.captured_at)))),
  ];
  if (item.kind !== 'video') {
    const secs = h('input', { type: 'number', min: 1, max: 15, step: 0.5, value: item.src_out - item.src_in, style: 'width:80px' });
    box.replaceChildren(
      h('div', { class: 'lb-stage' }, explainFailure(h('img', { src: `/file/${d.id}`, alt: '' }))),
      h('button', { class: 'lb-close', title: 'Close (Esc)', onclick: close }, '✕'),
      h('aside', { class: 'lb-info' }, ...common,
        h('label', {}, 'Show for ', secs, ' seconds'),
        h('div', { class: 'btns' }, h('button', { class: 'primary', onclick: () => after(api('/api/edit/item', { id: item.id, src_in: 0, src_out: +secs.value })) }, 'Save')),
        lockRow, lockNote,
        h('div', { class: 'btns' }, h('button', { onclick: remove(false) }, 'Take out of the film'), h('button', { class: 'bad', onclick: remove(true) }, 'Never use this photo'))));
    T.close = close;
    return;
  }
  const dur = d.duration;
  const video = explainFailure(h('video', { src: `/file/${d.id}`, class: unlog(d.log), controls: true, preload: 'auto' }));
  T.video = video;
  video.addEventListener('loadedmetadata', () => { video.currentTime = T.a; }, { once: true });
  const label = h('div', { class: 'dim small' });
  const snaps = d.speech.flatMap(s => [Math.max(0, s.t0 - 0.25), Math.min(dur, s.t1 + 0.4)]);
  const snapped = t => { const near = snaps.find(p => Math.abs(p - t) < 0.2); return near === undefined ? t : near; };
  const bars = [];
  const drawBar = () => { for (const b of bars) b.draw(); label.textContent = `Starts ${fmtClock(T.a)} · ends ${fmtClock(T.b)} · lasts ${fmtSecs(T.b - T.a)} · of a ${fmtDur(dur)} clip`; };
  const setEnd = (end, t, snap) => {
    if (snap) t = snapped(t);
    if (end === 'a') T.a = Math.max(0, Math.min(t, T.b - 0.5)); else T.b = Math.min(dur, Math.max(t, T.a + 0.5));
    drawBar();
  };
  T.setEnd = setEnd;
  // A strip of the clip from v0 to v1: speech in pale blocks, the part used in bright, its ends to drag.
  // Drag an end to trim, the bright middle to slide the part along, anywhere else to look at that moment.
  const strip = (span, cls) => {
    const el = h('div', { class: `trimbar ${cls || ''}` });
    const marks = h('div', { class: 'trimticks' });
    const bar = { el, marks, v0: 0, v1: dur, dragging: null };
    const x = t => `${(100 * (t - bar.v0)) / (bar.v1 - bar.v0)}%`;
    bar.draw = () => {
      if (!bar.dragging) [bar.v0, bar.v1] = span();
      const { v0, v1 } = bar;
      el.replaceChildren(
        ...d.speech.filter(s => s.t1 > v0 && s.t0 < v1).map(s => h('div', { class: 'said', title: s.text,
          style: `left:${x(Math.max(s.t0, v0))};width:calc(${x(Math.min(s.t1, v1))} - ${x(Math.max(s.t0, v0))})` })),
        h('div', { class: 'sel', style: `left:${x(T.a)};width:calc(${x(T.b)} - ${x(T.a)})` }),
        h('div', { class: 'handle', style: `left:${x(T.a)}` }),
        h('div', { class: 'handle', style: `left:${x(T.b)}` }),
        h('div', { class: 'playhead', style: `left:${x(Math.min(v1, Math.max(v0, video.currentTime || T.a)))}` }));
      const step = TL_STEPS.find(st => (v1 - v0) / st <= 12) || 600;
      marks.replaceChildren(...Array.from({ length: Math.floor(v1 / step) - Math.ceil(v0 / step) + 1 }, (_, k) => (Math.ceil(v0 / step) + k) * step)
        .map(t => h('span', { style: `left:${x(t)}` }, fmtDur(t))));
    };
    const timeAt = e => { const r = el.getBoundingClientRect(); return bar.v0 + Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) * (bar.v1 - bar.v0); };
    el.addEventListener('pointerdown', e => {
      const t = timeAt(e), grab = (bar.v1 - bar.v0) * (14 / el.clientWidth);
      bar.dragging = Math.abs(t - T.a) < grab ? 'a' : Math.abs(t - T.b) < grab ? 'b' : t > T.a && t < T.b ? 'both' : null;
      if (bar.dragging) { el.setPointerCapture(e.pointerId); video.pause(); bar.from = { t, a: T.a, b: T.b }; } else { video.currentTime = t; drawBar(); }
    });
    el.addEventListener('pointermove', e => {
      if (!bar.dragging) return;
      const t = timeAt(e);
      if (bar.dragging === 'both') {
        const len = bar.from.b - bar.from.a;
        let a = Math.max(0, Math.min(dur - len, bar.from.a + t - bar.from.t));
        const sa = snapped(a), sb = snapped(a + len);
        if (sa !== a) a = sa; else if (sb !== a + len) a = sb - len;
        T.a = Math.max(0, Math.min(dur - len, a)); T.b = T.a + len;
        drawBar();
        video.currentTime = T.a;
      } else {
        setEnd(bar.dragging, t, true);
        video.currentTime = bar.dragging === 'a' ? T.a : T.b;  // show the frame you are choosing
      }
    });
    el.addEventListener('pointerup', () => { bar.dragging = null; drawBar(); });
    bars.push(bar);
    return bar;
  };
  const whole = strip(() => [0, dur]);
  // A long clip also gets a close-up of the part used, for trimming to the word.
  const near = dur > 40 ? strip(() => [Math.max(0, T.a - 12), Math.min(dur, T.b + 12)], 'closeup') : null;
  video.addEventListener('timeupdate', () => {
    if (!video.paused && T.playSel && video.currentTime >= T.b) { video.pause(); T.playSel = false; }
    drawBar();
  });
  const play = () => { T.playSel = true; video.currentTime = T.a; video.play(); };
  T.play = play;
  box.replaceChildren(
    h('div', { class: 'lb-stage trimstage' }, video, h('div', { class: 'trimwrap' }, whole.el, whole.marks, near ? h('div', { class: 'dim small' }, 'Close-up of the part used') : null, near ? near.el : null, near ? near.marks : null, label)),
    h('button', { class: 'lb-close', title: 'Close (Esc)', onclick: close }, '✕'),
    h('aside', { class: 'lb-info' }, ...common,
      h('p', { class: 'dim small', style: 'margin:0' }, 'Drag either end of the bright stretch to trim it, or its middle to use another part of the clip; or play the clip and press I for the start and O for the end. ',
        d.speech.length ? 'The paler blocks are speech; the ends snap to them so words are not cut.' : ''),
      h('div', { class: 'btns' }, h('button', { title: 'Shortcut: Space', onclick: play }, 'Play this part'),
        h('button', { title: 'Shortcut: I', onclick: () => setEnd('a', video.currentTime, false) }, 'Start here'),
        h('button', { title: 'Shortcut: O', onclick: () => setEnd('b', video.currentTime, false) }, 'End here')),
      h('div', { class: 'btns' }, h('button', { class: 'primary', onclick: () => after(api('/api/edit/item', { id: item.id, src_in: T.a, src_out: T.b })) }, 'Save')),
      soundRow, lockRow, lockNote,
      h('div', { class: 'btns' }, h('button', { onclick: remove(false) }, 'Take out of the film'), h('button', { class: 'bad', onclick: remove(true) }, 'Never use this clip')),
      d.speech.length ? h('div', {}, h('h3', {}, 'What was said'),
        h('div', { class: 'transcript', style: 'margin-top:6px' }, ...d.speech.map(s =>
          h('button', { onclick: () => { video.currentTime = s.t0; video.play(); } }, h('time', {}, fmtDur(s.t0)), h('span', {}, s.speaker ? h('b', {}, `${s.speaker}: `) : null, s.text))))) : null));
  T.close = close;
  drawBar();
}

document.addEventListener('keydown', e => {
  if ($('#trim').hidden || !T.item || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.target instanceof Element && e.target.matches('input, select, textarea')) return;
  const key = e.key.toLowerCase();
  if (key === 'escape') T.close();
  else if (key === ' ' && T.video) T.play();
  else if (key === 'i' && T.video) T.setEnd('a', T.video.currentTime, false);
  else if (key === 'o' && T.video) T.setEnd('b', T.video.currentTime, false);
  else return;
  e.preventDefault();
});

// ------------------------------------------------------------------ timeline
// The film laid out left to right. Drag a shot to slide it earlier or later, drag its ends to trim,
// select it to lock or remove it. Zoom with the slider or Ctrl + wheel.

const TL = { pps: 30, sel: null, data: null };
const TL_STEPS = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600];

async function renderTimeline() {
  if (!S.project) return show('setup');
  const page = h('div', { class: 'page tlpage' });
  view.append(page);
  try { TL.data = await api('/api/edit'); } catch (err) { toast(err.message); return; }
  F.data = TL.data;
  if (S.view !== 'timeline') return;
  drawTimeline(page);
}

// A right-click menu. Each entry is { label, keys, run, bad, disabled }, or '-' for a divider.
// It closes on a choice, a click elsewhere, Escape, scrolling or leaving the window.
function contextMenu(e, entries) {
  e.preventDefault();
  closeMenu();
  const menu = h('div', { class: 'ctxmenu', role: 'menu' },
    ...entries.map(en => en === '-' ? h('hr', {}) : h('button', { role: 'menuitem', class: en.bad ? 'bad' : '', disabled: en.disabled,
      onclick: () => { closeMenu(); en.run(); } }, h('span', {}, en.label), en.keys ? h('kbd', {}, en.keys) : null)));
  document.body.append(menu);
  const r = menu.getBoundingClientRect();
  menu.style.left = `${Math.max(4, Math.min(e.clientX, innerWidth - r.width - 4))}px`;
  menu.style.top = `${Math.max(4, Math.min(e.clientY, innerHeight - r.height - 4))}px`;
  const items = [...menu.querySelectorAll('button:not(:disabled)')];
  if (items[0]) items[0].focus();
  menu.addEventListener('keydown', ev => {
    const k = items.indexOf(document.activeElement);
    if (ev.key === 'ArrowDown') items[(k + 1) % items.length].focus();
    else if (ev.key === 'ArrowUp') items[(k - 1 + items.length) % items.length].focus();
    else if (ev.key === 'Escape' || ev.key === 'Tab') closeMenu();
    else return;
    ev.preventDefault();
  });
  const away = ev => { if (!menu.contains(ev.target)) closeMenu(); };
  setTimeout(() => {
    addEventListener('pointerdown', away, true);
    addEventListener('scroll', closeMenu, true);
    addEventListener('blur', closeMenu);
    addEventListener('resize', closeMenu);
  });
  closeMenu.done = () => {
    removeEventListener('pointerdown', away, true);
    removeEventListener('scroll', closeMenu, true);
    removeEventListener('blur', closeMenu);
    removeEventListener('resize', closeMenu);
    menu.remove();
  };
}
function closeMenu() {
  if (closeMenu.done) { const done = closeMenu.done; closeMenu.done = null; done(); }
}

async function tlApply(promise) {
  try { TL.data = await promise; } catch (err) { toast(err.message); return; }
  F.data = TL.data;
  if (S.view === 'timeline') drawTimeline($('.page'));
}

// Playing the timeline. Two video players take turns, so the next shot is loaded and waiting at
// its first frame before the cut reaches it; photos are shown for their time; the music plays
// underneath and dips while someone speaks. A quick look at the edit: the render sets the final
// sound levels and adds the fades.
const TLP = { t: 0, total: 0, items: [], starts: [], sig: '', i: -1, playing: false, cur: null, slot: 0, clock: 0, raf: 0,
  root: null, vids: [], recs: [], img: null, note: null, btn: null, time: null, music: null, tracks: null, track: 0 };

function tlpMonitor() {
  if (TLP.root) return TLP.root;
  const player = () => {
    const v = h('video', { preload: 'auto', playsInline: true });
    v.addEventListener('error', async () => {
      if (!v.getAttribute('src')) return;
      v.dataset.broken = '1';
      const why = await whyNoFile(v.src);
      if (TLP.cur === v) TLP.note.textContent = why;
    });
    return v;
  };
  TLP.vids = [player(), player()];
  // Cutaways: pictures shown over a shot while its own sound carries on.
  TLP.cover = h('video', { class: 'tlp-cover', preload: 'auto', playsInline: true, muted: true });
  TLP.cover.muted = true;
  // Separate recordings heard in place of a shot's own sound: this shot's, and the next one's getting ready.
  TLP.recs = [new Audio(), new Audio()];
  for (const a of TLP.recs) { a.preload = 'auto'; a.addEventListener('error', () => { a.dataset.broken = '1'; }); }
  TLP.img = h('img', { alt: '', onerror: async () => {
    if (TLP.img.getAttribute('src') && !TLP.cur) TLP.note.textContent = await whyNoFile(TLP.img.src);
  } });
  TLP.note = h('div', { class: 'tlp-note' });
  TLP.screen = h('div', { class: 'tlp-screen' }, ...TLP.vids, TLP.img, TLP.cover, TLP.note);
  TLP.music = new Audio();
  TLP.music.addEventListener('ended', () => { if (TLP.tracks && TLP.tracks.length) tlpTrack((TLP.track + 1) % TLP.tracks.length, 0); });
  TLP.btn = h('button', { class: 'primary', title: 'Shortcut: Space', onclick: () => (TLP.playing ? tlpPause() : tlpPlay()) }, '▶ Play');
  TLP.time = h('span', { class: 'tlp-time' });
  TLP.root = h('div', { class: 'tlp' }, TLP.screen,
    h('div', { class: 'tlp-bar' },
      h('button', { title: 'Back to the start', onclick: () => tlpSeek(0) }, '⏮'), TLP.btn, TLP.time,
      h('span', { class: 'dim small' }, 'A quick preview: the render sets the final sound levels and adds the fades.')));
  return TLP.root;
}

const tlpDur = it => it.src_out - it.src_in;
function tlpShotAt(t) {
  let i = 0;
  while (i + 1 < TLP.starts.length && TLP.starts[i + 1] <= t) i++;
  return i;
}

// Rough levels from the project's sound settings: speech at full volume, video under music turned
// down, the music below speech level and lower again while someone talks. A shot you asked to hear
// on its own plays at full volume with no music.
function tlpLevels(it) {
  const set = S.project.settings;
  const val = (k, d) => (Number.isFinite(+set[k]) && set[k] !== null && set[k] !== '' ? +set[k] : d);
  const gain = db => Math.max(0, Math.min(1, Math.pow(10, db / 20)));
  const talk = it.role === 'talk';
  const heard = it.heard || (talk ? 'talk' : 'muted');
  if (heard === 'alone') return { clip: 1, music: 0 };
  return { clip: heard === 'talk' ? 1 : heard === 'mixed' ? gain(val('broll_gain_db', -6)) : 0,
    music: gain(val('music_db', -24) - val('speech_db', -18) + (heard === 'talk' ? val('duck_db', -14) : 0)) };
}

// How a shot is heard, in words, and the switch that chooses it. Auto follows the film's mix (the pie on
// the Project page); the other three are yours, and the shot keeps them when the film is rebuilt.
const HEARD = { talk: 'speech, with the music dipped', mixed: 'its sound mixed with the music', alone: 'its own sound only, no music', muted: 'muted, over music' };
function soundSwitch(it, choose) {
  const opts = [[null, 'Auto', `Follow the film's mix, set on the Project page${!it.sound && it.heard ? ` (now: ${HEARD[it.heard]})` : ''}`],
    ['muted', 'Muted', 'Only the music is heard'],
    ['mixed', 'With music', it.role === 'talk' ? 'Its sound, with the music dipped beneath' : 'Its own sound, mixed with the music'],
    ['alone', 'Own sound only', 'Its own sound at full volume: the music fades out just before and back in just after']];
  return h('div', { class: 'soundseg', role: 'radiogroup', 'aria-label': 'Its sound' }, ...opts.map(([v, label, about]) =>
    h('button', { class: (it.sound || null) === v ? 'on' : '', role: 'radio', 'aria-checked': (it.sound || null) === v, title: about,
      onclick: () => { if ((it.sound || null) !== v) choose(v); } }, label)));
}

const recUrl = it => (it && it.recording && it.recording.used && it.heard !== 'muted' ? `/api/shot-sound/${it.id}?at=${it.src_in}-${it.src_out}` : null);
function tlpRecLoad(url) {
  let a = TLP.recs.find(r => r.getAttribute('src') === url);
  if (!a) {
    a = TLP.recs.find(r => r.getAttribute('src') !== recUrl(TLP.items[TLP.i])) || TLP.recs[0];
    delete a.dataset.broken;
    a.src = url;
  }
  return a;
}
// Keep a shot's separate recording in step with its picture. Until it has loaded, and if it cannot be
// used, the camera's own sound is heard.
function tlpRec(off) {
  const it = TLP.items[TLP.i], url = recUrl(it), level = it ? tlpLevels(it).clip : 0;
  const a = url ? tlpRecLoad(url) : null;
  for (const r of TLP.recs) if (r !== a && !r.paused) r.pause();
  const ready = !!a && !a.dataset.broken && a.readyState >= 2;
  if (TLP.cur) TLP.cur.volume = ready ? 0 : level;
  if (!ready) return;
  a.volume = level;
  if (Math.abs(a.currentTime - off) > 0.08 && !a.seeking && off < a.duration) a.currentTime = off;
  if (TLP.playing && a.paused && off < a.duration) a.play().catch(() => {});
  if (!TLP.playing && !a.paused) a.pause();
}

// Whose sound a shot has, where a separate recording covers it. Auto takes whichever is clearer.
function micSwitch(it, choose) {
  const r = it.recording, now = r.used ? 'the recording' : 'the camera';
  const than = Math.abs(r.gain) < 0.5 ? 'about as clear as the camera here' : `${Math.abs(r.gain).toFixed(0)} dB ${r.gain > 0 ? 'clearer' : 'less clear'} than the camera here`;
  const opts = [[null, 'Auto', `The recording where it is clearly better, otherwise the camera${it.mic ? '' : ` (now: ${now})`}`],
    ['camera', 'Camera', 'The sound recorded by the camera'], ['recorder', 'Recording', `${r.name}: ${than}`]];
  return h('div', { class: 'tl-sound' }, h('span', { class: 'dim small' }, 'Recorded by '),
    h('div', { class: 'soundseg', role: 'radiogroup', 'aria-label': 'Whose sound' }, ...opts.map(([v, label, about]) =>
      h('button', { class: (it.mic || null) === v ? 'on' : '', role: 'radio', 'aria-checked': (it.mic || null) === v, title: about,
        onclick: () => { if ((it.mic || null) !== v) choose(v); } }, label))),
    h('span', { class: 'dim small' }, `Using ${now}. ${r.name} is ${than}.`));
}

// Make a player ready at a shot's moment without playing it.
function tlpLoad(v, i, off) {
  const it = TLP.items[i];
  const src = `/file/${it.media_id}`;
  v.dataset.for = String(i);
  v.classList.toggle('unlog', !!it.log);
  const seek = () => { if (v.dataset.for === String(i)) v.currentTime = it.src_in + off; };
  if (v.getAttribute('src') !== src) {
    delete v.dataset.broken;
    v.src = src;
    v.addEventListener('loadedmetadata', seek, { once: true });
  } else if (v.readyState >= 1) seek();
  else v.addEventListener('loadedmetadata', seek, { once: true });
  v.pause();
}

function tlpShow(i, off) {
  const it = TLP.items[i];
  TLP.i = i;
  TLP.note.textContent = '';
  const lv = tlpLevels(it);
  TLP.music.volume = lv.music;
  const prev = TLP.cur;
  if (it.kind === 'video') {
    let v = TLP.vids.find(x => x.dataset.for === String(i));
    if (v) { if (Math.abs(v.currentTime - (it.src_in + off)) > 0.25) v.currentTime = it.src_in + off; }
    else { v = TLP.vids[TLP.slot]; tlpLoad(v, i, off); }
    TLP.cur = v;
    TLP.slot = TLP.vids.indexOf(v) ^ 1;
    v.volume = lv.clip;
    if (v.dataset.broken) whyNoFile(v.src).then(why => { if (TLP.cur === v) TLP.note.textContent = why; });
    if (TLP.playing) v.play().catch(() => {});
  } else {
    TLP.cur = null;
    TLP.img.src = `/file/${it.media_id}`;
  }
  if (prev && prev !== TLP.cur) prev.pause();
  tlpRec(off);
  if (recUrl(TLP.items[i + 1])) tlpRecLoad(recUrl(TLP.items[i + 1]));
  for (const el of [...TLP.vids, TLP.img]) el.classList.toggle('on', el === (TLP.cur || TLP.img));
  TLP.clock = performance.now() - off * 1000;  // photos, and clips that cannot be read, run on this clock
  const next = TLP.items[i + 1];
  if (next && next.kind === 'video') tlpLoad(TLP.vids[TLP.slot], i + 1, 0);
  else if (next) new Image().src = `/file/${next.media_id}`;
  for (const el of document.querySelectorAll('.tl-clip.now')) el.classList.remove('now');
  const clip = document.querySelector(`.tl-clip[data-i="${i}"]`);
  if (clip) clip.classList.add('now');
}

async function tlpLoadTracks() {
  if (TLP.tracks) return;
  const n = (S.project.music || []).length;
  TLP.tracks = await Promise.all(Array.from({ length: n }, (_, k) => new Promise(done => {
    const a = new Audio();
    a.preload = 'metadata';
    a.addEventListener('loadedmetadata', () => done(a.duration || 0), { once: true });
    a.addEventListener('error', () => done(0), { once: true });
    a.src = `/music/${k}`;
  })));
}

function tlpTrack(k, at) {
  TLP.track = k;
  const src = `/music/${k}`;
  const go = () => { TLP.music.currentTime = at; if (TLP.playing) TLP.music.play().catch(() => {}); };
  if (TLP.music.getAttribute('src') !== src) { TLP.music.src = src; TLP.music.addEventListener('loadedmetadata', go, { once: true }); }
  else go();
}

// The music runs from the start of the film, track after track, and repeats if the film is longer.
function tlpMusicAt(t) {
  const lens = TLP.tracks || [];
  const all = lens.reduce((a, b) => a + b, 0);
  if (!all) { TLP.music.pause(); return; }
  let rest = t % all, k = 0;
  while (k < lens.length - 1 && rest >= lens[k]) { rest -= lens[k]; k++; }
  tlpTrack(k, rest);
}

function tlpPaint() {
  if (!TLP.time) return;
  TLP.time.textContent = `${fmtClock(TLP.t)} / ${fmtClock(TLP.total)}`;
  const head = $('.tl-playhead');
  if (head) head.style.left = `${TLP.t * TL.pps}px`;
  const sc = $('.tl-scroll');
  if (TLP.playing && sc) {
    const px = TLP.t * TL.pps;
    if (px < sc.scrollLeft || px > sc.scrollLeft + sc.clientWidth - 40) sc.scrollLeft = px - 40;
  }
}

// Show the cutaway that covers this moment of the current shot, if there is one.
function tlpCover(off) {
  const it = TLP.items[TLP.i];
  const cv = it && (it.covers || []).find(c => off >= c.at && off < c.at + c.src_out - c.src_in);
  const el = TLP.cover;
  if (!cv) {
    if (el.classList.contains('on')) { el.classList.remove('on'); el.pause(); }
    return;
  }
  const src = `/file/${cv.media_id}`, want = cv.src_in + off - cv.at;
  if (el.getAttribute('src') !== src) {
    el.src = src;
    el.addEventListener('loadedmetadata', () => { el.currentTime = cv.src_in + (TLP.t - TLP.starts[TLP.i]) - cv.at; }, { once: true });
  } else if (el.readyState >= 1 && Math.abs(el.currentTime - want) > 0.4) el.currentTime = want;
  el.classList.toggle('unlog', !!cv.log);
  el.classList.add('on');
  if (TLP.playing && el.paused) el.play().catch(() => {});
  if (!TLP.playing && !el.paused) el.pause();
}

function tlpTick() {
  if (!TLP.playing) return;
  if (!document.body.contains(TLP.root)) { tlpPause(); return; }
  const it = TLP.items[TLP.i];
  const v = TLP.cur;
  const off = v && !v.dataset.broken ? v.currentTime - it.src_in : (performance.now() - TLP.clock) / 1000;
  TLP.t = TLP.starts[TLP.i] + Math.max(0, Math.min(off, tlpDur(it)));
  tlpCover(off);
  tlpRec(off);
  if (off >= tlpDur(it) - 0.02 || (v && v.ended)) {
    if (TLP.i + 1 >= TLP.items.length) { tlpPause(); TLP.t = TLP.total; tlpPaint(); return; }
    tlpShow(TLP.i + 1, 0);
  }
  tlpPaint();
}

async function tlpPlay() {
  if (!TLP.items.length) return;
  if (TLP.t >= TLP.total - 0.05) TLP.t = 0;
  TLP.playing = true;
  TLP.btn.textContent = '⏸ Pause';
  const i = tlpShotAt(TLP.t);
  tlpShow(i, TLP.t - TLP.starts[i]);
  // A plain timer rather than animation frames, which stop whenever the window is covered.
  clearInterval(TLP.raf);
  TLP.raf = setInterval(tlpTick, 15);
  await tlpLoadTracks();
  if (TLP.playing) tlpMusicAt(TLP.t);
}

function tlpPause() {
  TLP.playing = false;
  clearInterval(TLP.raf);
  if (TLP.btn) TLP.btn.textContent = '▶ Play';
  for (const v of TLP.vids) v.pause();
  if (TLP.cover) TLP.cover.pause();
  for (const a of TLP.recs) a.pause();
  if (TLP.music) TLP.music.pause();
}

function tlpSeek(t) {
  TLP.t = Math.max(0, Math.min(TLP.total, t));
  if (!TLP.items.length) return;
  const i = tlpShotAt(TLP.t);
  tlpShow(i, TLP.t - TLP.starts[i]);
  tlpCover(TLP.t - TLP.starts[i]);
  if (TLP.playing) tlpMusicAt(TLP.t);
  tlpPaint();
}

document.addEventListener('keydown', e => {
  if (S.view !== 'timeline' || e.key !== ' ' || !$('#trim').hidden || !TLP.items.length) return;
  if (e.target instanceof Element && e.target.matches('input, select, textarea, button, a')) return;
  e.preventDefault();
  if (TLP.playing) tlpPause(); else tlpPlay();
});

function drawTimeline(page) {
  const { items, events } = TL.data;
  const keepScroll = $('.tl-scroll') ? $('.tl-scroll').scrollLeft : 0;
  const keepFocus = !!$('.tl-scroll') && $('.tl-scroll').contains(document.activeElement);  // so Delete and Ctrl+D carry on working
  // The player stays put while the rest is redrawn, so zooming or editing does not interrupt it.
  let head = page.querySelector(':scope > .tl-head'), body = page.querySelector(':scope > .tl-body');
  const fresh = !head;
  if (fresh) {
    head = h('div', { class: 'tl-head' });
    body = h('div', { class: 'tl-body' });
    page.replaceChildren(head, tlpMonitor(), body);
  }
  head.replaceChildren(h('h2', {}, 'Timeline'),
    h('p', { class: 'hint' }, 'The film from left to right. Press Play (or Space) to watch it; click the time ruler to jump. Drag a shot sideways to slide it earlier or later; drag either end to trim it; click it to lock, adjust or remove it; right-click it for more, such as Duplicate, to use two parts of one clip. ',
      'Anything you move or trim is locked in place. When you have made your changes, Rebuild fills the rest of the film around them.'));
  body.replaceChildren();
  TLP.root.hidden = !items.length;
  if (!items.length) {
    tlpPause();
    body.append(emptyState('Nothing on the timeline yet', 'Direct the film first.', h('button', { class: 'primary', onclick: () => show('film') }, 'Open the Film tab')));
    return;
  }
  const dur = i => i.src_out - i.src_in;
  const starts = [];
  let total = 0;
  for (const it of items) { starts.push(total); total += dur(it); }
  const size = (S.project.options && S.project.options.size) || [16, 9];
  TLP.screen.style.aspectRatio = `${size[0]} / ${size[1]}`;
  const sig = items.map(it => `${it.id}:${it.src_in}:${it.src_out}:${(it.covers || []).length}:${recUrl(it) ? 'r' : ''}:${it.log ? 'l' : ''}`).join(',');
  const changed = sig !== TLP.sig;
  Object.assign(TLP, { items, starts, total, sig });
  const pps = TL.pps;
  const x = t => t * pps;
  const sel = items.find(i => i.id === TL.sel) || null;

  const rebuild = h('button', { class: 'primary', title: 'Keeps everything locked, never brings back what you removed, and refills the rest', onclick: async () => {
    rebuild.disabled = true;
    rebuild.textContent = 'Rebuilding…';
    await tlApply(api('/api/edit/build', {}));
  } }, 'Rebuild around my changes');
  const zoom = h('input', { type: 'range', min: 0, max: 100, value: Math.round(100 * Math.log(pps / 2) / Math.log(120)), 'aria-label': 'Zoom', style: 'width:180px',
    oninput: e => { setZoom(2 * Math.pow(120, e.target.value / 100)); } });
  const setZoom = (value, anchorX) => {
    const sc = $('.tl-scroll');
    const centre = ((anchorX ?? sc.clientWidth / 2) + sc.scrollLeft) / TL.pps;
    TL.pps = Math.max(2, Math.min(240, value));
    drawTimeline(page);
    $('.tl-scroll').scrollLeft = centre * TL.pps - (anchorX ?? $('.tl-scroll').clientWidth / 2);
  };
  head.append(h('div', { class: 'toolbar' }, rebuild,
    h('label', { class: 'dim' }, 'Zoom ', zoom),
    h('span', { class: 'dim' }, `${fmtDur(total)} · ${num(items.length)} shots · ${num(items.filter(i => i.manual).length)} locked`)));

  const inner = h('div', { class: 'tl-inner', style: `width:${x(total) + 60}px` });
  const step = TL_STEPS.find(st => st * pps >= 70) || 600;
  const ruler = h('div', { class: 'tl-ruler' });
  for (let t = 0; t <= total; t += step) ruler.append(h('span', { style: `left:${x(t)}px` }, fmtDur(t)));
  const evRow = h('div', { class: 'tl-events' });
  for (let i = 0; i < items.length;) {
    let j = i;
    while (j + 1 < items.length && items[j + 1].event_id === items[i].event_id) j++;
    const ev = events[items[i].event_id];
    const label = ev ? ev.title : fmtDay(items[i].when.slice(0, 10));
    evRow.append(h('div', { class: `tl-event ${ev && ev.weight >= 10 ? 'headline' : ''}`, style: `left:${x(starts[i])}px;width:${x(starts[j] + dur(items[j]) - starts[i]) - 2}px`,
      title: `${fmtDay(items[i].when.slice(0, 10))}${ev ? ` · ${ev.title}: ${ev.summary}` : ''}` }, label));
    i = j + 1;
  }
  const track = h('div', { class: 'tl-track' });
  items.forEach((it, i) => {
    track.append(h('div', { class: `tl-clip ${it.role} ${it.manual ? 'locked' : ''} ${it.id === TL.sel ? 'sel' : ''}`, dataset: { i },
      style: `left:${x(starts[i])}px;width:${Math.max(3, x(dur(it)) - 1)}px;background-image:url("${it.thumb ? `/${it.thumb}` : `/api/quickthumb/${it.media_id}`}")`,
      title: `${it.name} · ${fmtSecs(dur(it))}${it.role === 'talk' ? ' · speech' : it.role === 'photo' ? ' · photo' : ''}${it.quiet ? ' · music only: its own sound would cut someone off' : ''}${it.kind === 'video' && it.heard ? ` · ${HEARD[it.heard]}` : ''}${it.moment && !it.moment.startsWith('around ') ? ` · ${it.moment}` : ''}` },
      h('i', { class: 'tl-h l' }), h('i', { class: 'tl-h r' }),
      ...(it.covers || []).map(cv => h('b', { class: 'tl-cover', title: 'Cutaway: these pictures are shown while the words carry on',
        style: `left:${x(cv.at)}px;width:${Math.max(2, x(cv.src_out - cv.src_in))}px;background-image:url("/api/quickthumb/${cv.media_id}")` })),
      h('span', { class: 'tl-tag' }, `${it.anchor === 'start' ? '⇤ ' : it.anchor === 'end' ? '⇥ ' : it.manual ? '🔒 ' : ''}${fmtSecs(dur(it))}`)));
  });
  const music = h('div', { class: 'tl-music', title: 'Music, dipping where someone speaks and stopping under shots heard on their own' },
    ...items.map((it, i) => (it.heard === 'alone' ? h('i', { class: 'off', style: `left:${x(starts[i])}px;width:${x(dur(it))}px` })
      : it.heard === 'talk' ? h('i', { style: `left:${x(starts[i])}px;width:${x(dur(it))}px` }) : null)));
  inner.append(ruler, evRow, track, music, h('div', { class: 'tl-playhead' }));
  const scroll = h('div', { class: 'tl-scroll', tabIndex: 0 }, inner);
  const inspect = h('div', { class: 'card', id: 'tlInspect', style: 'margin-top:14px' });
  body.append(scroll, inspect);
  scroll.scrollLeft = keepScroll;
  if (keepFocus) scroll.focus({ preventScroll: true });

  // Click or drag along the ruler to move the playhead.
  let scrubbing = false;
  const scrubTo = e => tlpSeek((e.clientX - inner.getBoundingClientRect().left) / pps);
  ruler.addEventListener('pointerdown', e => { scrubbing = true; ruler.setPointerCapture(e.pointerId); scrubTo(e); });
  ruler.addEventListener('pointermove', e => { if (scrubbing) scrubTo(e); });
  ruler.addEventListener('pointerup', () => { scrubbing = false; });
  if (fresh || changed) {
    // The shots have changed: whatever the players had waiting may no longer be the right shot.
    for (const v of TLP.vids) v.dataset.for = '';
    tlpSeek(Math.min(TLP.t, total));
  } else {
    tlpPaint();
    const now = document.querySelector(`.tl-clip[data-i="${TLP.i}"]`);
    if (now) now.classList.add('now');
  }

  // What is selected, and what can be done with it.
  const select = id => { TL.sel = id; drawTimeline(page); $('.tl-scroll').focus({ preventScroll: true }); };
  const refocus = () => { const sc = $('.tl-scroll'); if (sc) sc.focus({ preventScroll: true }); };
  const duplicate = it => tlApply(api('/api/edit/duplicate', { id: it.id }).then(d => { TL.sel = d.added; return d; })).then(refocus);
  const remove = it => { TL.sel = null; tlApply(api('/api/edit/remove', { id: it.id, never: false })).then(refocus); };
  if (!sel) {
    inspect.append(h('span', { class: 'dim' }, 'Click a shot to see it here.'));
  } else {
    const i = items.indexOf(sel);
    const ev = events[sel.event_id];
    const nudge = (label, din, dout) => h('button', { onclick: () => tlApply(api('/api/edit/item', { id: sel.id, src_in: Math.max(0, sel.src_in + din), src_out: sel.src_out + dout })) }, label);
    inspect.append(h('div', { class: 'tl-detail' },
      h('img', { src: sel.thumb ? `/${sel.thumb}` : `/api/quickthumb/${sel.media_id}`, class: unlog(sel.log), alt: '' }),
      h('div', {},
        h('div', { class: 'name' }, sel.name),
        h('div', { class: 'dim small' }, `${timeFmt.format(new Date(sel.when))}${ev ? ` · ${ev.title}` : ''} · ${sel.kind === 'video' ? HEARD[sel.heard] || 'video' : 'photo'}${sel.sound ? ' (your choice)' : ''}`),
        h('div', { class: 'small', style: 'margin:6px 0' }, sel.kind === 'video'
          ? `Uses ${fmtClock(sel.src_in)} to ${fmtClock(sel.src_out)} of a ${fmtDur(sel.media_duration)} clip (${fmtSecs(dur(sel))}); at ${fmtDur(starts[i])} in the film.`
          : `Shown for ${fmtSecs(dur(sel))}, at ${fmtDur(starts[i])} in the film.`),
        h('div', { class: 'btns' },
          sel.anchor ? null : h('button', { disabled: i === 0, onclick: () => tlApply(api('/api/edit/move', { id: sel.id, to: Math.max(0, i - 1) })) }, '◀ Earlier'),
          sel.anchor ? null : h('button', { disabled: i === items.length - 1, onclick: () => tlApply(api('/api/edit/move', { id: sel.id, to: i + 1 })) }, 'Later ▶'),
          sel.kind === 'video' ? nudge('Start ½s sooner', -0.5, 0) : null,
          sel.kind === 'video' ? nudge('Start ½s later', 0.5, 0) : null,
          nudge('End ½s sooner', 0, -0.5), nudge('End ½s later', 0, 0.5)),
        sel.has_audio ? h('div', { class: 'tl-sound' }, h('span', { class: 'dim small' }, 'Its sound '),
          soundSwitch(sel, sound => tlApply(api('/api/edit/sound', { id: sel.id, sound })))) : null,
        sel.recording && sel.heard !== 'muted' ? micSwitch(sel, mic => tlApply(api('/api/edit/mic', { id: sel.id, mic }))) : null,
        h('div', { class: 'btns', style: 'margin-top:6px' },
          h('button', { onclick: () => { tlpSeek(starts[i]); tlpPlay(); } }, '▶ Play from here'),
          h('button', { onclick: () => tlApply(api('/api/edit/lock', { id: sel.id, locked: !sel.manual })) }, sel.manual ? 'Unlock' : 'Lock'),

          h('button', { onclick: () => openTrim(sel) }, 'Adjust precisely…'),
          h('button', { onclick: () => duplicate(sel), title: 'A copy just in front of it, to trim to another part of the clip (Ctrl+D)' }, 'Duplicate'),
          h('button', { onclick: () => remove(sel) }, 'Take out of the film'),
          h('button', { class: 'bad', onclick: () => { TL.sel = null; tlApply(api('/api/edit/remove', { id: sel.id, never: true })); } }, 'Never use this')),
        (sel.covers || []).length ? h('div', { class: 'tl-covers' },
          h('div', { class: 'dim small', style: 'margin:10px 0 4px' }, 'Cutaways: pictures shown while the words carry on'),
          ...sel.covers.map((cv, k) => h('div', { class: 'tl-coverrow' },
            h('img', { src: `/api/quickthumb/${cv.media_id}`, class: unlog(cv.log), alt: '' }),
            h('span', { class: 'small' }, `${fmtClock(cv.at)} into the shot, for ${fmtSecs(cv.src_out - cv.src_in)}`),
            h('button', { class: 'small', onclick: () => { tlpSeek(starts[i] + cv.at); tlpPlay(); } }, '▶'),
            h('button', { class: 'small', onclick: () => tlApply(api('/api/edit/covers', { id: sel.id, index: k })) }, 'Remove'))),
          h('button', { class: 'small', style: 'margin-top:4px', onclick: () => tlApply(api('/api/edit/covers', { id: sel.id, index: null })) }, 'Show the speaker throughout')) : null)));
  }

  // Dragging: the middle of a shot slides it, either end trims it.
  let drag = null;
  track.addEventListener('pointerdown', e => {
    const el = e.target.closest('.tl-clip');
    if (!el || e.button !== 0) return;
    const i = +el.dataset.i;
    const it = items[i];
    const edge = e.target.classList.contains('tl-h') ? (e.target.classList.contains('l') ? 'l' : 'r') : null;
    drag = { el, i, it, edge, x0: e.clientX, moved: false, left: x(starts[i]), width: x(dur(it)) };
    el.setPointerCapture(e.pointerId);
  });
  track.addEventListener('pointermove', e => {
    if (!drag) return;
    const dx = e.clientX - drag.x0;
    if (Math.abs(dx) > 4) drag.moved = true;
    if (!drag.moved) return;
    const { el, it, edge } = drag;
    if (edge === 'r') {
      const limit = it.kind === 'video' ? it.media_duration : 15;
      drag.out = Math.max(it.src_in + 0.5, Math.min(limit, it.src_out + dx / pps));
      el.style.width = `${x(drag.out - it.src_in)}px`;
    } else if (edge === 'l' && it.kind === 'video') {
      drag.in = Math.max(0, Math.min(it.src_out - 0.5, it.src_in + dx / pps));
      el.style.left = `${drag.left + x(drag.in - it.src_in)}px`;
      el.style.width = `${x(it.src_out - drag.in)}px`;
    } else if (!edge && !it.anchor) {
      el.style.transform = `translateX(${dx}px)`;
      el.classList.add('dragging');
    }
    if (edge) el.querySelector('.tl-tag').textContent = fmtSecs((drag.out ?? it.src_out) - (drag.in ?? it.src_in));
  });
  track.addEventListener('pointerup', e => {
    if (!drag) return;
    const { i, it, edge, moved } = drag;
    const dx = e.clientX - drag.x0;
    drag = null;
    if (!moved) return select(it.id);
    TL.sel = it.id;
    if (edge) return tlApply(api('/api/edit/item', { id: it.id, src_in: edge === 'l' && it.kind === 'video' ? Math.max(0, it.src_in + dx / pps) : it.src_in,
      src_out: edge === 'r' ? Math.max(it.src_in + 0.5, it.src_out + dx / pps) : it.src_out }));
    if (it.anchor) return drawTimeline(page);
    // Where its middle was dropped decides its new place among the other shots.
    const centre = starts[i] + dur(it) / 2 + dx / pps;
    const to = items.filter((o, k) => k !== i && !o.anchor && starts[k] + dur(o) / 2 < centre).length;
    tlApply(api('/api/edit/move', { id: it.id, to }));
  });
  // Right-click a shot: it is selected, and a menu offers what can be done to it.
  track.addEventListener('contextmenu', e => {
    const el = e.target.closest('.tl-clip');
    if (!el) return;
    const it = items[+el.dataset.i];
    if (TL.sel !== it.id) select(it.id);
    contextMenu(e, [
      { label: 'Adjust precisely…', run: () => openTrim(it) },
      { label: 'Duplicate', keys: 'Ctrl+D', run: () => duplicate(it) },
      '-',
      { label: 'Remove', keys: 'Del', run: () => remove(it) },
    ]);
  });
  scroll.addEventListener('wheel', e => {
    if (!e.ctrlKey) return;
    e.preventDefault();
    setZoom(TL.pps * (e.deltaY < 0 ? 1.25 : 0.8), e.clientX - scroll.getBoundingClientRect().left);
  }, { passive: false });
  scroll.addEventListener('keydown', e => {
    if (!sel) return;
    const i = items.indexOf(sel);
    if (e.key === 'Delete') remove(sel);
    else if (e.key.toLowerCase() === 'd' && (e.ctrlKey || e.metaKey)) duplicate(sel);
    else if (e.key === 'ArrowRight' && i < items.length - 1) select(items[i + 1].id);
    else if (e.key === 'ArrowLeft' && i > 0) select(items[i - 1].id);
    else return;
    e.preventDefault();
  });
}

// ------------------------------------------------------------------ start

let tabClicked = false;  // a tab clicked while the library is still loading is kept once it has loaded
$('#tabs').addEventListener('click', e => {
  const b = e.target.closest('button');
  if (b) { tabClicked = true; show(b.dataset.view); }
});
$('#pill').addEventListener('click', () => show('scan'));
$('#quit').addEventListener('click', quitApp);

(async function boot() {
  try {
    applyState(await api('/api/state'));
    if (S.project) await Promise.all([loadLibrary(), loadPeople()]);
  } catch (err) {
    view.append(emptyState('Could not reach the app', err.message));
    return;
  }
  show(tabClicked ? S.view : S.project && S.items.length ? 'library' : 'setup');
  setInterval(poll, 4000);
})();
