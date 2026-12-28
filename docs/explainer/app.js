/* Attention, itemized: page logic. Reads window.QKN (see SCHEMA.md). No dependencies. */
(function () {
  'use strict';
  const D = window.QKN || { runs: { reproduction: [], cost: [] }, post: [], stability: [], explorer: null, built: '' };
  const X = D.explorer;
  const SVGNS = 'http://www.w3.org/2000/svg';
  const $ = (s, r) => (r || document).querySelector(s);

  // ---------- small helpers -------------------------------------------------------------
  function el(tag, props, ...kids) {
    const e = document.createElement(tag);
    for (const k in (props || {})) {
      const v = props[k];
      if (v === null || v === undefined || v === false) continue;
      if (k === 'class') e.className = v;
      else if (k === 'text') e.textContent = v;
      else if (k === 'style') e.style.cssText = v;
      else if (k.slice(0, 2) === 'on') e.addEventListener(k.slice(2), v);
      else e.setAttribute(k, v === true ? '' : v);
    }
    for (const kid of kids.flat()) if (kid !== null && kid !== undefined) e.append(kid);
    return e;
  }
  function sv(tag, attrs, ...kids) {
    const e = document.createElementNS(SVGNS, tag);
    for (const k in (attrs || {})) if (attrs[k] !== null && attrs[k] !== undefined) e.setAttribute(k, attrs[k]);
    for (const kid of kids.flat()) if (kid !== null && kid !== undefined) e.append(kid);
    return e;
  }
  const sig = (v, n) => (v === null || v === undefined || !isFinite(v)) ? 'n/a' : String(Number(Number(v).toPrecision(n || 3)));
  // KL values between 0.1 and 1 keep three decimals, so 0.2 prints as 0.200 like the post's table
  const klf = (v) => (typeof v === 'number' && isFinite(v) && v >= 0.1 && v < 1) ? v.toFixed(3) : sig(v);
  const pct = (p, d) => (p === null || p === undefined) ? 'n/a' : (100 * p).toFixed(d === undefined ? 1 : d) + '%';
  const signed = (v) => (v < 0 ? '\u2212' : '+') + Math.abs(v).toFixed(2);
  function tokCount(n) {
    if (n >= 1e6) return sig(n / 1e6, 3) + 'M';
    if (n >= 1e3) return sig(n / 1e3, 3) + 'k';
    return String(n);
  }
  // a token as readable text: keep spaces, make line breaks and empties visible
  const showTok = (t) => (t === '' ? '\u2205' : t.replace(/\n/g, '\u21b5').replace(/\t/g, '\u2192'));
  // for chips and labels: trimmed, with a visible mark when the token is only white space
  const chipTok = (t) => { const s = showTok(t).trim(); return s || (t.indexOf('\n') >= 0 ? '\u21b5' : '\u2423'); };
  const last = (a) => a[a.length - 1];
  const modelName = (m) => String(m || '').split('/').pop();

  // ---------- run line -------------------------------------------------------------------
  const repro = (D.runs.reproduction || []).filter((r) => r.evals && r.evals.length);
  const runDone = (r) => !!(r.evals && r.evals.length) && last(r.evals).train_tokens >= 0.99 * (r.args.tokens || 0);
  const closerShown = ['plain', 'standardised'].every((f) => (D.runs.kl_full || []).some((r) => r.family === f && runDone(r)));
  const mainRun = repro.slice().sort((a, b) => last(b.evals).train_tokens - last(a.evals).train_tokens)[0] || null;
  (function runline() {
    const host = $('#runline');
    const meta = X ? X.meta : null;
    const bits = [];
    if (meta) {
      bits.push(el('span', null, el('b', { text: modelName(meta.model) }), ' \u00b7 layer ' + meta.layer));
      bits.push(el('span', null, 'ledger from ', el('b', { text: tokCount(meta.train_tokens) + ' training tokens' }),
        ', ' + pct(meta.rate_cap, 0) + ' firing cap, seed ' + meta.seed));
    } else if (mainRun) {
      bits.push(el('span', null, el('b', { text: modelName(mainRun.args.model) }), ' \u00b7 layer ' + mainRun.args.layer));
    }
    if (D.built) bits.push(el('span', { text: 'built ' + D.built }));
    if ((meta && meta.toy) || (mainRun && mainRun.toy)) {
      bits.push(el('span', { class: 'flag', text: 'TOY DATA: placeholder numbers, not a finding' }));
    }
    host.append(...bits);
  })();

  // ---------- the ledger -----------------------------------------------------------------
  const S = { p: 0, h: 0, i: null, j: null, pair: 0 };
  const rowMaps = new Map();
  function headBlock() { return X.passages[S.p].heads[S.h]; }
  function rowAt(i) {
    const key = S.p + ':' + S.h;
    if (!rowMaps.has(key)) rowMaps.set(key, new Map(headBlock().rows.map((r) => [r.i, r])));
    return rowMaps.get(key).get(i);
  }
  function headInfo(h) { return X.heads.find((x) => x.head === h) || { head: h, k_head: 0 }; }
  function detailFor(row, j) { return (row.detail || []).find((d) => d.j === j) || null; }

  function pickDefault() {
    let best = null, bestScore = -1;
    const toks = X.passages[S.p].tokens;
    for (const row of headBlock().rows) {
      const d = row.detail && row.detail[0];
      if (!d || row.i < 6 || d.j === 0 || !d.pairs.length || d.pairs[0][2] <= 0 || d.score <= 0) continue;
      if (!/[A-Za-z]{2}/.test(toks[row.i]) || !/[A-Za-z]{2}/.test(toks[d.j])) continue;
      const k = row.keys.find((q) => q[0] === d.j) || [0, 0, 0];
      // prefer a word where the rebuilt layer and the original agree, one pair explains a lot,
      // and the word looks back at another word, not at itself
      const agree = Math.max(0, Math.min(k[1], k[2]) - Math.abs(k[1] - k[2]));
      const s = agree * Math.min(1, d.pairs[0][2] / d.score) * (row.i === d.j ? 0.5 : 1);
      if (s > bestScore) { bestScore = s; best = row; }
    }
    best = best || headBlock().rows[Math.floor(headBlock().rows.length / 2)];
    S.i = best.i;
    S.j = best.detail && best.detail.length ? best.detail[0].j : (best.keys[0] || [0])[0];
    S.pair = 0;
  }
  function setQuery(i) {
    const row = rowAt(i);
    if (!row) return;
    S.i = i;
    S.j = row.detail && row.detail.length ? row.detail[0].j : (row.keys[0] || [0])[0];
    S.pair = 0;
    renderLedger(true);
  }

  function renderControls() {
    const hs = $('#heads'), ps = $('#passages');
    hs.replaceChildren(...X.passages[S.p].heads.map((hb, idx) => {
      const info = headInfo(hb.head);
      return el('button', {
        type: 'button', 'aria-pressed': String(idx === S.h),
        title: 'Head ' + hb.head + ': attention-pattern KL ' + sig(info.kl) + ' nats on held-out text',
        onclick: () => { S.h = idx; pickDefault(); renderControls(); renderLedger(); },
      }, 'H' + hb.head, el('small', { text: 'KL ' + sig(info.kl, 2) }));
    }));
    ps.replaceChildren(...X.passages.map((p, idx) => el('button', {
      type: 'button', 'aria-pressed': String(idx === S.p),
      onclick: () => { S.p = idx; S.h = Math.min(S.h, X.passages[idx].heads.length - 1); pickDefault(); renderControls(); renderLedger(); },
    }, String(idx + 1))));
    ps.parentElement.style.display = X.passages.length > 1 ? '' : 'none';
  }

  function renderPassage(keepFocus) {
    const host = $('#passage');
    const toks = X.passages[S.p].tokens;
    const row = rowAt(S.i);
    const keyMap = new Map((row ? row.keys : []).map((k) => [k[0], k]));
    const nodes = toks.map((t, idx) => {
      const k = keyMap.get(idx);
      const cls = ['tok'];
      let style = '', title = '';
      if (idx === S.i) cls.push('query');
      else if (idx > S.i) cls.push('later');
      if (k && idx !== S.i) {
        cls.push('key');
        if (k[1] > 0.004) style += 'background:color-mix(in srgb, var(--key) ' + Math.round(100 * Math.min(0.92, 0.10 + 0.82 * k[1])) + '%, transparent);';
        if (k[2] > 0.02) style += 'border-bottom-color:color-mix(in srgb, var(--ink) ' + Math.round(100 * Math.min(1, 0.18 + 0.82 * k[2])) + '%, transparent);';
        if (idx === S.j) cls.push('picked');
        title = 'attention ' + pct(k[1]) + ' (original model ' + pct(k[2]) + ')';
      }
      const b = el('button', {
        type: 'button', class: cls.join(' '), style: style || null, title: title || null,
        tabindex: idx === S.i ? '0' : '-1', 'data-i': idx,
        'aria-label': chipTok(t) + (idx === S.i ? ', the word looking' : (title ? ', ' + title : '')),
        'aria-pressed': idx === S.i ? 'true' : null,
        onclick: () => { if (idx >= 1) setQuery(idx); },
      });
      b.textContent = showTok(t);
      if (t.indexOf('\n') >= 0) return [b, document.createTextNode('\n')];
      return b;
    }).flat();
    host.replaceChildren(...nodes);
    if (keepFocus) { const q = host.querySelector('.tok.query'); if (q) q.focus({ preventScroll: true }); }
    $('#where').textContent = 'token ' + S.i + ' of ' + (toks.length - 1);
  }
  $('#passage').addEventListener('keydown', (ev) => {
    if (ev.key !== 'ArrowLeft' && ev.key !== 'ArrowRight') return;
    const n = X.passages[S.p].tokens.length;
    const next = Math.max(1, Math.min(n - 1, S.i + (ev.key === 'ArrowRight' ? 1 : -1)));
    ev.preventDefault();
    if (next !== S.i) setQuery(next);
  });

  function renderEntry() {
    const host = $('#entry');
    const toks = X.passages[S.p].tokens;
    const row = rowAt(S.i);
    const hb = headBlock();
    const info = headInfo(hb.head);
    const d = row ? detailFor(row, S.j) : null;
    const kids = [el('div', { class: 'colhead' }, el('span', { text: 'Entry' }),
      el('span', { class: 'num', text: 'L' + X.meta.layer + ' \u00b7 H' + hb.head + ' \u00b7 ' + S.i + ' \u2190 ' + S.j }))];
    if (!row || !d) {
      kids.push(el('p', { class: 'empty', text: 'No itemised entry was exported for this word. Pick another word in the passage.' }));
      host.replaceChildren(...kids);
      return;
    }
    if (row.detail.length > 1) {
      kids.push(el('div', { class: 'controls', style: 'margin-bottom:12px' }, el('span', { class: 'label', text: 'Looking at' }),
        el('span', { class: 'seg', role: 'group', 'aria-label': 'Which key word' }, row.detail.map((dd) => {
          const k = row.keys.find((kk) => kk[0] === dd.j) || [dd.j, 0, 0];
          return el('button', { type: 'button', 'aria-pressed': String(dd.j === S.j), style: 'white-space:pre-wrap',
            onclick: () => { S.j = dd.j; S.pair = 0; renderLedger(); } }, chipTok(toks[dd.j]), el('small', { text: pct(k[1], 0) }));
        }))));
    }
    const kk = row.keys.find((k) => k[0] === S.j) || [S.j, 0, 0];
    kids.push(el('p', { class: 'entry-title' }, el('span', { class: 'q', text: chipTok(toks[S.i]) }),
      ' looks back at ', el('span', { class: 'k', text: chipTok(toks[S.j]) })));
    kids.push(el('div', { class: 'att' },
      el('div', null, el('div', { class: 'lab', text: 'Attention, rebuilt layer' }), el('div', { class: 'val', text: pct(kk[1]) })),
      el('div', null, el('div', { class: 'lab', text: 'Attention, original model' }), el('div', { class: 'val', text: pct(kk[2]) }))));

    const listed = d.pairs.slice(0, 8);
    const rest = d.score - listed.reduce((a, p) => a + p[2], 0);
    const nOther = Math.max(0, d.n_pairs - listed.length);
    const vals = listed.map((p) => p[2]).concat(nOther ? [rest] : []);
    const maxPos = Math.max(1e-9, ...vals.filter((v) => v > 0));
    const maxNeg = Math.max(1e-9, ...vals.filter((v) => v < 0).map((v) => -v));
    const unit = Math.min(78 / maxPos, 22 / maxNeg);
    const bar = (v) => {
      const w = Math.max(0.6, Math.abs(v) * unit);
      return el('span', { class: 'track' }, el('span', { class: 'bar' + (v < 0 ? ' neg' : ''), style: 'left:' + (v < 0 ? 22 - w : 22) + '%;width:' + w + '%' }));
    };
    const rows = listed.map((p, idx) => el('li', null, el('button', {
      type: 'button', class: 'row', 'aria-pressed': String(idx === S.pair),
      'aria-label': 'Query neuron ' + p[0] + ' with key neuron ' + p[1] + ', ' + signed(p[2]),
      onclick: () => { S.pair = idx; renderEntry(); renderCards(); },
      onmouseenter: () => { if (S.pair !== idx) { S.pair = idx; markPair(); renderCards(); } },
    }, el('span', { class: 'who' }, el('span', { class: 'dotq' }), 'Q' + p[0], el('i', { text: '\u00d7' }), el('span', { class: 'dotk' }), 'K' + p[1]),
      bar(p[2]), el('span', { class: 'amt', text: signed(p[2]) }))));
    if (nOther) {
      rows.push(el('li', null, el('div', { class: 'row other' }, el('span', { class: 'who', text: nOther + ' other pairs' }), bar(rest),
        el('span', { class: 'amt', text: signed(rest) }))));
    }
    kids.push(el('ul', { class: 'rows', id: 'rows' }, rows));
    kids.push(el('div', { class: 'total' }, el('span', { text: 'Score before softmax' }), el('span', { class: 'num', text: d.score.toFixed(2) }),
      el('small', { text: d.n_pairs + ' pairs are active here, from ' + X.meta.neurons + ' \u00d7 ' + X.meta.neurons + ' possible. The original model\u2019s score is ' + d.score_native.toFixed(2)
        + '; only differences between scores in a row change attention, so the two need not match.' })));
    if (d.drop && d.drop.length) {
      kids.push(el('div', { class: 'drops' }, el('p', null, el('b', { text: 'Switch one query neuron off' }), ' and recompute this word\u2019s attention:'),
        d.drop.map((x) => el('p', { class: 'num', style: 'font-size:13px' }, 'Q' + x[0] + ' off: ' + pct(kk[1]) + ' \u2192 ' + pct(x[1])))));
    }
    host.replaceChildren(...kids);
    void info;
  }
  function markPair() {
    document.querySelectorAll('#rows .row[aria-pressed]').forEach((b, idx) => b.setAttribute('aria-pressed', String(idx === S.pair)));
  }

  function neuronCard(side, head, idx) {
    const key = side + ':' + head + ':' + idx;
    const n = X.neurons[key];
    const name = (side === 'q' ? 'Query' : 'Key') + ' neuron ' + idx;
    const rate = n ? n.rate : ((X.rates[side][head] || [])[idx]);
    const kids = [el('h3', null, el('span', { class: 'chip ' + side, text: (side === 'q' ? 'Q' : 'K') + idx }), name)];
    const meta = el('p', { class: 'meta' }, (side === 'q' ? 'Query head ' : 'Key head ') + head + ' \u00b7 fires on ' + pct(rate, 1) + ' of words');
    if (n && n.top_tokens && n.top_tokens.length) {
      meta.append(' \u00b7 most often on ');
      n.top_tokens.slice(0, 4).forEach((t, i) => { if (i) meta.append(' '); meta.append(el('span', { class: 't', text: chipTok(t[0]) })); });
    }
    kids.push(meta);
    if (n && n.top && n.top.length) {
      kids.push(el('ul', { class: 'ctx' }, n.top.map((c) => el('li', null,
        el('span', { class: 't' }, c.tokens.map((t, i) => i === c.at ? el('mark', { text: showTok(t) }) : document.createTextNode(showTok(t)))),
        el('span', { class: 'a', text: c.act.toFixed(1) })))));
    } else {
      kids.push(el('p', { class: 'note', text: 'Example text is exported only for neurons in the three largest entries.' }));
    }
    return el('div', { class: 'card ' + side }, kids);
  }
  function renderCards() {
    const host = $('#cards');
    const row = rowAt(S.i);
    const d = row ? detailFor(row, S.j) : null;
    if (!d || !d.pairs.length) { host.replaceChildren(); return; }
    const p = d.pairs[Math.min(S.pair, d.pairs.length - 1)];
    const hb = headBlock();
    host.replaceChildren(neuronCard('q', hb.head, p[0]), neuronCard('k', headInfo(hb.head).k_head, p[1]));
  }
  // hand-picked examples (analysis/tour.json). A stop is "on" while the selection is exactly its word pair.
  const TOUR = (D.tour && D.tour.stops) || [];
  function stopHead(t) { return X.passages[t.passage] ? X.passages[t.passage].heads.findIndex((hb) => hb.head === t.head) : -1; }
  function gotoStop(k) {
    const t = TOUR[k], h = stopHead(t);
    if (h < 0) return;
    S.p = t.passage; S.h = h; S.i = t.i; S.j = t.j; S.pair = 0;
    renderControls(); renderLedger();
    try { history.replaceState(null, '', '#example-' + (k + 1)); } catch (err) { /* a sandboxed frame may refuse; the page works without it */ }
  }
  // #example-2 in the address opens that example, so a writeup can link to one
  function stopFromHash() { const m = /^#example-(\d+)$/.exec(location.hash || ''); const k = m ? Number(m[1]) - 1 : -1; return k >= 0 && k < TOUR.length && stopHead(TOUR[k]) >= 0 ? k : -1; }
  function renderTour() {
    const host = $('#tour');
    if (!host) return;
    if (!TOUR.length) { host.style.display = 'none'; return; }
    const at = TOUR.findIndex((t) => t.passage === S.p && stopHead(t) === S.h && t.i === S.i && t.j === S.j);
    $('#stops').replaceChildren(...TOUR.map((t, k) => el('button', { type: 'button', 'aria-pressed': String(k === at), onclick: () => gotoStop(k) },
      el('small', { text: String(k + 1) }), t.title)));
    const note = $('#tour-note');
    note.replaceChildren(...(at >= 0 ? [TOUR[at].note, el('small', { text: D.tour.caveat })] : []));
    note.style.display = at >= 0 ? '' : 'none';
  }
  function renderLedger(keepFocus) { renderPassage(keepFocus); renderEntry(); renderCards(); renderTour(); }

  if (X && X.passages && X.passages.length) {
    if (stopFromHash() >= 0) gotoStop(stopFromHash());
    else if (TOUR.length && stopHead(TOUR[0]) >= 0) { const t = TOUR[0]; S.p = t.passage; S.h = stopHead(t); S.i = t.i; S.j = t.j; S.pair = 0; renderControls(); renderLedger(); }
    else { pickDefault(); renderControls(); renderLedger(); }
    window.addEventListener('hashchange', () => { const k = stopFromHash(); if (k >= 0) gotoStop(k); });
    $('#ledger-note').textContent = 'Each entry is exact for the rebuilt layer: holding the two length-normalising factors at their actual values, the entries of all active pairs add up to the score. '
      + 'Example text for each neuron comes from ' + tokCount(X.meta.corpus_tokens) + ' tokens of training text. Use the arrow keys to step through the passage.';
  } else {
    $('#ledger').replaceChildren(el('p', { class: 'empty', text: 'The ledger has no data yet: explorer.json has not been exported from a trained run.' }));
  }

  // ---------- method diagrams -------------------------------------------------------------
  (function diagrams() {
    const a = $('#dia-neurons');
    if (a) {
      const lit = new Set([3, 27, 44, 62, 70, 89, 101, 118, 131, 148, 153, 172, 190, 199, 221, 230, 246]);
      a.append(sv('rect', { x: 6, y: 40, width: 54, height: 40, fill: 'none', stroke: 'var(--ink)' }),
        sv('text', { x: 33, y: 64, 'text-anchor': 'middle', 'font-family': 'var(--mono)', 'font-size': 12, fill: 'var(--ink)' }, 'x'),
        sv('line', { x1: 64, y1: 60, x2: 92, y2: 60, stroke: 'var(--ink)' }), sv('path', { d: 'M92 55l9 5-9 5z', fill: 'var(--ink)' }));
      for (let i = 0; i < 256; i++) {
        a.append(sv('rect', { x: 108 + (i % 16) * 5.5, y: 16 + Math.floor(i / 16) * 5.5, width: 4.2, height: 4.2,
          fill: lit.has(i) ? 'var(--query)' : 'var(--grid)' }));
      }
      a.append(sv('text', { x: 152, y: 116, 'text-anchor': 'middle', 'font-family': 'var(--display)', 'font-size': 11, fill: 'var(--ink-2)' }, '256 neurons, a few firing'),
        sv('line', { x1: 200, y1: 60, x2: 222, y2: 60, stroke: 'var(--ink)' }), sv('path', { d: 'M222 55l9 5-9 5z', fill: 'var(--ink)' }),
        sv('rect', { x: 236, y: 40, width: 58, height: 40, fill: 'var(--query-wash)', stroke: 'var(--query)' }),
        sv('text', { x: 265, y: 64, 'text-anchor': 'middle', 'font-family': 'var(--mono)', 'font-size': 12, fill: 'var(--ink)' }, 'q'));
    }
    const b = $('#dia-pairs');
    if (b) {
      const qLit = [2, 6, 9], kLit = [1, 5, 10];
      const xs = (i) => 24 + i * 23;
      const w = [[2, 5, 5.5], [2, 1, 1.4], [6, 5, 2.2], [9, 10, 1.2], [6, 10, 0.8]];
      w.forEach((t) => b.append(sv('line', { x1: xs(t[0]) + 6, y1: 34, x2: xs(t[1]) + 6, y2: 84, stroke: 'var(--ink)', 'stroke-width': t[2], 'stroke-linecap': 'round', opacity: 0.85 })));
      for (let i = 0; i < 12; i++) {
        b.append(sv('rect', { x: xs(i), y: 22, width: 12, height: 12, fill: qLit.indexOf(i) >= 0 ? 'var(--query)' : 'var(--grid)' }),
          sv('rect', { x: xs(i), y: 84, width: 12, height: 12, fill: kLit.indexOf(i) >= 0 ? 'var(--key)' : 'var(--grid)' }));
      }
      b.append(sv('text', { x: 24, y: 14, 'font-family': 'var(--display)', 'font-size': 11, fill: 'var(--ink-2)' }, 'query neurons, at the word looking'),
        sv('text', { x: 24, y: 112, 'font-family': 'var(--display)', 'font-size': 11, fill: 'var(--ink-2)' }, 'key neurons, at an earlier word'));
    }
  })();

  // ---------- chart kit -------------------------------------------------------------------
  function niceTicks(lo, hi, n) {
    const span = (hi - lo) || 1, raw = span / (n || 5), mag = Math.pow(10, Math.floor(Math.log10(raw)));
    let step = mag;
    for (const s of [1, 2, 2.5, 5, 10]) if (Math.abs(s * mag - raw) < Math.abs(step - raw)) step = s * mag;
    const out = [];
    for (let t = Math.ceil(lo / step - 1e-9) * step; t <= hi + 1e-9 * span; t += step) out.push(Number(t.toPrecision(12)));
    return out;
  }
  function logTicks(lo, hi) {
    const pick = (ms) => {
      const o = [];
      for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
        for (const m of ms) { const v = Number((m * Math.pow(10, e)).toPrecision(12)); if (v >= lo * 0.999 && v <= hi * 1.001) o.push(v); }
      }
      return o;
    };
    let out = pick([1, 2, 5]);
    if (out.length < 3) out = pick([1, 1.5, 2, 3, 4, 5, 6, 8]);   // a range well under one decade needs finer steps
    if (out.length > 7) out = out.filter((v) => Math.abs(Math.log10(v) - Math.round(Math.log10(v))) < 1e-9);
    return out;
  }
  function scale(lo, hi, p0, p1, log) {
    const f = log ? (v) => (Math.log10(v) - Math.log10(lo)) / ((Math.log10(hi) - Math.log10(lo)) || 1) : (v) => (v - lo) / ((hi - lo) || 1);
    const s = (v) => p0 + f(v) * (p1 - p0);
    s.ticks = () => (log ? logTicks(lo, hi) : niceTicks(lo, hi));
    return s;
  }
  function padRange(lo, hi, log, pad) {
    pad = pad === undefined ? 0.1 : pad;
    if (log) { const a = Math.log10(lo), b = Math.log10(hi), d = ((b - a) || 1) * pad; return [Math.pow(10, a - d), Math.pow(10, b + d)]; }
    const d = ((hi - lo) || Math.abs(hi) || 1) * pad;
    return [lo - d, hi + d];
  }
  const pctTick = (v) => String(Number((100 * v).toFixed(1))) + '%';
  const numFmt = (v) => {
    const a = Math.abs(v);
    if (v === 0) return '0';
    if (a >= 1000) return Math.round(v).toLocaleString('en-US');
    if (a >= 10) return String(Number(v.toFixed(1)));
    if (a >= 1) return String(Number(v.toFixed(2)));
    return String(Number(v.toPrecision(3)));
  };

  // A figure card: title, note, the plot, and a table view of the same numbers.
  function figure(parent, opts, draw, table) {
    const plot = el('div', { class: 'plot' });
    const tbl = el('div', { class: 'tablewrap', style: 'display:none' });
    const btn = el('button', { type: 'button', class: 'tbtn', 'aria-pressed': 'false', text: 'Table' });
    btn.addEventListener('click', () => {
      const on = btn.getAttribute('aria-pressed') !== 'true';
      btn.setAttribute('aria-pressed', String(on));
      plot.style.display = on ? 'none' : ''; tbl.style.display = on ? '' : 'none';
    });
    if (table) tbl.append(makeTable(table.cols, table.rows));
    const legendHost = el('div', { class: 'legend' });
    const fig = el('div', { class: 'fig' + (opts.wide ? ' wide' : '') },
      el('div', { class: 'fig-head' }, el('div', null, el('h3', { text: opts.title }), opts.note ? el('p', { class: 'note', text: opts.note }) : null), table ? btn : null),
      legendHost, plot, tbl);
    parent.append(fig);
    (opts.legend || []).forEach((it) => legendHost.append(el('span', null,
      el('span', { class: it.ring ? 'ring' : it.box ? 'box' : 'key', style: (it.box && !it.ring ? 'background:' : 'border-color:') + it.color }), it.name, it.value ? el('span', { class: 'v', text: it.value }) : null)));
    if (!(opts.legend || []).length) legendHost.remove();
    let lastW = 0;
    const redraw = () => { const w = Math.round(plot.clientWidth); if (w && w !== lastW) { lastW = w; draw(plot, w); } };
    if (window.ResizeObserver) new ResizeObserver(redraw).observe(plot); else window.addEventListener('resize', redraw);
    redraw();
    return fig;
  }
  function makeTable(cols, rows) {
    return el('table', null, el('thead', null, el('tr', null, cols.map((c) => el('th', { scope: 'col', text: c })))),
      el('tbody', null, rows.map((r) => el('tr', { class: r.ref ? 'ref' : null }, (r.cells || r).map((c) => el('td', { text: c }))))));
  }
  function tooltip(plot) {
    const tip = el('div', { class: 'tip', role: 'status' });
    plot.append(tip);
    return {
      show(x, y, head, rows) {
        tip.replaceChildren(head ? el('div', { class: 'h', text: head }) : null,
          ...rows.map((r) => el('div', { class: 'r' }, el('span', null, r.color ? el('span', { class: 'k', style: 'border-color:' + r.color }) : null, r.name), el('b', { text: r.value }))));
        tip.classList.add('on');
        const w = tip.offsetWidth, h = tip.offsetHeight, pw = plot.clientWidth;
        tip.style.left = Math.max(0, Math.min(pw - w, x + 14 > pw - w ? x - w - 14 : x + 14)) + 'px';
        tip.style.top = Math.max(0, y - h - 10) + 'px';
      },
      hide() { tip.classList.remove('on'); },
    };
  }
  function axes(svg, g, cfg) {
    const { x0, y0, w, h, xs, ys } = g;
    ys.ticks().forEach((t) => {
      const py = ys(t);
      svg.append(sv('line', { x1: x0, y1: py, x2: x0 + w, y2: py, stroke: 'var(--grid)' }),
        sv('text', { x: x0 - 8, y: py + 4, 'text-anchor': 'end', class: 'tick' }, (cfg.yFmt || numFmt)(t)));
    });
    (cfg.xTicks || xs.ticks()).forEach((t) => {
      const px = xs(t);
      svg.append(sv('line', { x1: px, y1: y0 + h, x2: px, y2: y0 + h + 4, stroke: 'var(--muted-mark)' }),
        sv('text', { x: px, y: y0 + h + 18, 'text-anchor': 'middle', class: 'tick' }, (cfg.xFmt || numFmt)(t)));
    });
    svg.append(sv('line', { x1: x0, y1: y0 + h, x2: x0 + w, y2: y0 + h, stroke: 'var(--muted-mark)' }));
    if (cfg.xLabel) svg.append(sv('text', { x: x0 + w / 2, y: y0 + h + 37, 'text-anchor': 'middle' }, cfg.xLabel));
    if (cfg.yLabel) svg.append(sv('text', { x: x0, y: y0 - 10 }, cfg.yLabel));
    (cfg.refs || []).forEach((r) => {
      const py = ys(r.value);
      svg.append(sv('line', { x1: x0, y1: py, x2: x0 + w, y2: py, stroke: 'var(--ink-2)', 'stroke-width': 1.5, 'stroke-dasharray': '6 4' }),
        sv('text', r.left ? { x: x0 + 6, y: r.below ? py + 14 : py - 6 } : { x: x0 + w - 4, y: r.below ? py + 14 : py - 6, 'text-anchor': 'end' }, r.label));
    });
    (cfg.vrefs || []).forEach((r) => {
      const px = xs(r.value);
      svg.append(sv('line', { x1: px, y1: y0, x2: px, y2: y0 + h, stroke: 'var(--ink-2)', 'stroke-width': 1.5, 'stroke-dasharray': '6 4' }),
        sv('text', r.side === 'left' ? { x: px - 5, y: y0 + 11, 'text-anchor': 'end' } : { x: px + 5, y: y0 + 11 }, r.label));
    });
  }
  function geometry(W, H, cfg, xr, yr) {
    const m = { l: 54, r: 18, t: 26, b: 46 };
    const w = W - m.l - m.r, h = H - m.t - m.b;
    return { x0: m.l, y0: m.t, w: w, h: h, xs: scale(xr[0], xr[1], m.l, m.l + w, cfg.xLog), ys: scale(yr[0], yr[1], m.t + h, m.t, cfg.yLog) };
  }

  // one thin line per item across a few named stages: {stages: [label], lines: [{name, values, color?, dash?}], color, yRange}
  // hovering picks the nearest line at the nearest stage and fades the rest. pointFmt prints each value above its dot,
  // for charts with only a few points
  function slopeChart(plot, W, cfg) {
    const H = cfg.height || 280, n = cfg.stages.length;
    const g = geometry(W, H, cfg, [-0.3, n - 1 + 0.3], cfg.yRange);
    const svg = sv('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': cfg.aria || '', tabindex: 0 });
    axes(svg, g, Object.assign({}, cfg, { xTicks: cfg.stages.map((_, i) => i), xFmt: (i) => cfg.stages[i] }));
    plot.replaceChildren(svg);
    const tip = tooltip(plot);
    const marks = cfg.lines.map((ln) => {
      const color = ln.color || cfg.color;
      const path = sv('path', { d: ln.values.map((v, i) => (i ? 'L' : 'M') + g.xs(i).toFixed(1) + ',' + g.ys(v).toFixed(1)).join(' '),
        fill: 'none', stroke: color, 'stroke-width': 1.5, 'stroke-linejoin': 'round', 'stroke-dasharray': ln.dash || null, opacity: 0.8 });
      const dots = ln.values.map((v, i) => sv('circle', { cx: g.xs(i), cy: g.ys(v), r: 4, fill: color, stroke: 'var(--surface)', 'stroke-width': 1.5 }));
      svg.append(path, ...dots);
      if (cfg.pointFmt) ln.values.forEach((v, i) => svg.append(sv('text', { x: g.xs(i), y: g.ys(v) - 10, 'text-anchor': 'middle', class: 'tick', style: 'fill:var(--ink)' }, cfg.pointFmt(v))));
      return { ln: ln, path: path, dots: dots };
    });
    const rest = () => { marks.forEach((q) => { q.path.setAttribute('opacity', 0.8); q.path.setAttribute('stroke-width', 1.5); q.dots.forEach((c) => c.setAttribute('opacity', 1)); }); tip.hide(); };
    svg.addEventListener('pointermove', (ev) => {
      const r = svg.getBoundingClientRect(), mx = (ev.clientX - r.left) * W / r.width, my = (ev.clientY - r.top) * H / r.height;
      const i = Math.max(0, Math.min(n - 1, Math.round((mx - g.xs(0)) / (g.xs(1) - g.xs(0)))));
      let m = null, bd = Infinity;
      marks.forEach((q) => { const dd = Math.abs(g.ys(q.ln.values[i]) - my); if (dd < bd) { bd = dd; m = q; } });
      if (!m) return;
      marks.forEach((q) => { q.path.setAttribute('opacity', q === m ? 1 : 0.22); q.path.setAttribute('stroke-width', q === m ? 2.5 : 1.5); q.dots.forEach((c) => c.setAttribute('opacity', q === m ? 1 : 0.25)); });
      tip.show(g.xs(i) * plot.clientWidth / W, g.ys(m.ln.values[i]), m.ln.name, cfg.stages.map((st, k) => ({ name: st, value: (cfg.tipFmt || numFmt)(m.ln.values[k]) })));
    });
    svg.addEventListener('pointerleave', rest);
  }

  // series: [{name, color, pts: [[x, y], ...]}]; band: {lo: [[x, y]], hi: [[x, y]], color}
  function lineChart(plot, W, cfg) {
    const H = cfg.height || 290;
    const all = cfg.series.flatMap((s) => s.pts).concat(cfg.band ? cfg.band.lo.concat(cfg.band.hi) : []);
    const xv = all.map((p) => p[0]), yv = all.map((p) => p[1]).concat((cfg.refs || []).map((r) => r.value));
    const xr = cfg.xLog ? [Math.min(...xv), Math.max(...xv)] : [Math.min(...xv), Math.max(...xv, Math.min(...xv) + 1e-9)];
    let yr = padRange(Math.min(...yv), Math.max(...yv), cfg.yLog);
    if (!cfg.yLog && Math.min(...yv) >= 0) yr[0] = 0;
    if (cfg.yMax !== undefined) yr[1] = cfg.yMax;
    const g = geometry(W, H, cfg, xr, yr);
    const svg = sv('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': cfg.aria || '', tabindex: 0 });
    axes(svg, g, cfg);
    if (cfg.band) {
      const d = cfg.band.hi.map((p, i) => (i ? 'L' : 'M') + g.xs(p[0]).toFixed(1) + ',' + g.ys(p[1]).toFixed(1)).join(' ')
        + cfg.band.lo.slice().reverse().map((p) => 'L' + g.xs(p[0]).toFixed(1) + ',' + g.ys(p[1]).toFixed(1)).join(' ') + 'Z';
      svg.append(sv('path', { d: d, fill: cfg.band.color, opacity: 0.12 }));
    }
    cfg.series.forEach((s) => {
      svg.append(sv('path', { d: s.pts.map((p, i) => (i ? 'L' : 'M') + g.xs(p[0]).toFixed(1) + ',' + g.ys(p[1]).toFixed(1)).join(' '),
        fill: 'none', stroke: s.color, 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
      const e = last(s.pts);
      (cfg.dots ? s.pts : [e]).forEach((q) => svg.append(sv('circle', { cx: g.xs(q[0]), cy: g.ys(q[1]), r: 4.5, fill: s.color, stroke: 'var(--surface)', 'stroke-width': 2 })));
    });
    const hair = sv('line', { y1: g.y0, y2: g.y0 + g.h, stroke: 'var(--ink-2)', 'stroke-width': 1, visibility: 'hidden' });
    const dots = cfg.series.map((s) => sv('circle', { r: 4, fill: s.color, stroke: 'var(--surface)', 'stroke-width': 2, visibility: 'hidden' }));
    svg.append(hair, ...dots);
    plot.replaceChildren(svg);
    const tip = tooltip(plot);
    const xsAll = Array.from(new Set(xv)).sort((a, b) => a - b);
    let cur = -1;
    const showAt = (k) => {
      cur = Math.max(0, Math.min(xsAll.length - 1, k));
      const xval = xsAll[cur], px = g.xs(xval), rows = [];
      cfg.series.forEach((s, si) => {
        const p = s.pts.find((q) => q[0] === xval);
        dots[si].setAttribute('visibility', p ? 'visible' : 'hidden');
        if (p) { dots[si].setAttribute('cx', px); dots[si].setAttribute('cy', g.ys(p[1])); rows.push({ name: s.name, color: s.color, value: (cfg.tipFmt || cfg.yFmt || numFmt)(p[1]) }); }
      });
      if (cfg.band) {
        const lo = cfg.band.lo.find((q) => q[0] === xval), hi = cfg.band.hi.find((q) => q[0] === xval);
        if (lo && hi) rows.push({ name: cfg.band.name, value: (cfg.tipFmt || numFmt)(lo[1]) + ' to ' + (cfg.tipFmt || numFmt)(hi[1]) });
      }
      hair.setAttribute('x1', px); hair.setAttribute('x2', px); hair.setAttribute('visibility', 'visible');
      tip.show(px * plot.clientWidth / W, g.y0 + 30, (cfg.tipHead || ((v) => (cfg.xFmt || numFmt)(v)))(xval), rows);
    };
    const hide = () => { hair.setAttribute('visibility', 'hidden'); dots.forEach((d) => d.setAttribute('visibility', 'hidden')); tip.hide(); cur = -1; };
    svg.addEventListener('pointermove', (ev) => {
      const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) * W / r.width;
      let best = 0, bd = Infinity;
      xsAll.forEach((v, k) => { const dd = Math.abs(g.xs(v) - px); if (dd < bd) { bd = dd; best = k; } });
      showAt(best);
    });
    svg.addEventListener('pointerleave', hide);
    svg.addEventListener('blur', hide);
    svg.addEventListener('keydown', (ev) => {
      if (ev.key === 'ArrowRight' || ev.key === 'ArrowLeft') { ev.preventDefault(); showAt(cur < 0 ? xsAll.length - 1 : cur + (ev.key === 'ArrowRight' ? 1 : -1)); }
      if (ev.key === 'Escape') hide();
    });
  }

  // bars: [{label, value, color, tip}]
  function columnChart(plot, W, cfg) {
    const H = cfg.height || 260, n = cfg.bars.length;
    const yv = cfg.bars.map((b) => b.value).concat((cfg.refs || []).map((r) => r.value)).concat(cfg.outline ? cfg.outline.values : []);
    const yr = [0, Math.max(...yv, 1e-9) * (cfg.headroom || 1.1)];
    const g = geometry(W, H, Object.assign({}, cfg, { xLog: false, yLog: false }), [0, n], yr);
    const svg = sv('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': cfg.aria || '' });
    const slot = g.w / n, bw = Math.max(2, Math.min(24, slot - 2));
    const every = cfg.labelEvery || Math.max(1, Math.ceil(n / (cfg.maxLabels || 16)));
    const xTicks = [];
    axes(svg, g, Object.assign({}, cfg, { xTicks: xTicks }));
    (cfg.vrefsAt || []).forEach((r) => {
      const px = g.x0 + r.at * slot;
      svg.append(sv('line', { x1: px, y1: g.y0, x2: px, y2: g.y0 + g.h, stroke: 'var(--ink-2)', 'stroke-width': 1.5, 'stroke-dasharray': '6 4' }),
        sv('text', r.side === 'left' ? { x: px - 6, y: g.y0 + 11, 'text-anchor': 'end' } : { x: px + 5, y: g.y0 + 11 }, r.label));
    });
    plot.replaceChildren(svg);
    const tip = tooltip(plot);
    cfg.bars.forEach((b, i) => {
      const cx = g.x0 + (i + 0.5) * slot, top = g.ys(b.value), hgt = Math.max(0, g.y0 + g.h - top), r = Math.min(4, bw / 2, hgt);
      const x = cx - bw / 2, base = g.y0 + g.h;
      const d = 'M' + x + ',' + base + 'V' + (top + r) + 'Q' + x + ',' + top + ' ' + (x + r) + ',' + top + 'H' + (x + bw - r) + 'Q' + (x + bw) + ',' + top + ' ' + (x + bw) + ',' + (top + r) + 'V' + base + 'Z';
      const mark = sv('path', { d: d, fill: b.color || 'var(--s1)' });
      const hit = sv('rect', { x: cx - slot / 2, y: g.y0, width: slot, height: g.h, fill: 'transparent', tabindex: 0, 'aria-label': b.label + ': ' + (cfg.yFmt || numFmt)(b.value) });
      const on = () => { mark.setAttribute('opacity', 0.72); tip.show(cx * plot.clientWidth / W, top, b.tipHead || b.label, b.tip || [{ name: cfg.yLabel || 'value', value: (cfg.yFmt || numFmt)(b.value) }]); };
      const off = () => { mark.setAttribute('opacity', 1); tip.hide(); };
      hit.addEventListener('pointerenter', on); hit.addEventListener('pointerleave', off);
      hit.addEventListener('focus', on); hit.addEventListener('blur', off);
      svg.append(mark, hit);
      // histograms label bin edges, other column charts label the bar
      if (i % every === 0 && b.label !== '') svg.append(sv('text', { x: cfg.edgeTicks ? cx - slot / 2 : cx, y: base + 18, 'text-anchor': 'middle', class: 'tick' }, b.axis !== undefined ? b.axis : b.label));
      if (cfg.values) svg.append(sv('text', { x: cx, y: top - 6, 'text-anchor': 'middle', 'pointer-events': 'none' }, (cfg.yFmt || numFmt)(b.value)));   // only for a handful of columns
    });
    if (cfg.outline) {
      // a second distribution over the same bins, drawn as a stepped line on top of the columns
      const d = cfg.outline.values.map((v, i) => (i ? 'L' : 'M') + (g.x0 + i * slot).toFixed(1) + ',' + g.ys(v).toFixed(1) + 'H' + (g.x0 + (i + 1) * slot).toFixed(1)).join(' ');
      svg.append(sv('path', { d: d, fill: 'none', stroke: cfg.outline.color || 'var(--ink-2)', 'stroke-width': 2, 'stroke-linejoin': 'round', 'pointer-events': 'none' }));
    }
  }

  // pts: [{x, y, label, color, tip: [{name, value}]}]
  function scatterChart(plot, W, cfg) {
    const H = cfg.height || 320;
    const xv = cfg.pts.map((p) => p.x).concat((cfg.vrefs || []).map((r) => r.value));
    const yv = cfg.pts.map((p) => p.y).concat((cfg.refs || []).map((r) => r.value));
    const g = geometry(W, H, cfg, padRange(Math.min(...xv), Math.max(...xv), cfg.xLog, 0.12), padRange(Math.min(...yv), Math.max(...yv), cfg.yLog, 0.14));
    const svg = sv('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': cfg.aria || '' });
    axes(svg, g, cfg);
    // optional thin lines that join points of one family, drawn under the points: [{color, pts: [[x, y], ...]}]
    (cfg.paths || []).forEach((ln) => svg.append(sv('path', { d: ln.pts.map((q, i) => (i ? 'L' : 'M') + g.xs(q[0]).toFixed(1) + ',' + g.ys(q[1]).toFixed(1)).join(' '),
      fill: 'none', stroke: ln.color, 'stroke-width': 2, 'stroke-linejoin': 'round', opacity: 0.55 })));
    plot.replaceChildren(svg);
    const tip = tooltip(plot);
    const boxes = cfg.pts.map((p) => { const px = g.xs(p.x), py = g.ys(p.y); return [px - 8, py - 8, px + 8, py + 8]; });
    // reference lines and their labels are obstacles too, so point labels do not sit on them
    // the lines themselves are soft obstacles: a label may cross one if it has nowhere else to go
    const lines = [];
    (cfg.vrefs || []).forEach((r) => { const px = g.xs(r.value); lines.push([px - 3, g.y0, px + 3, g.y0 + g.h]); boxes.push([px + 3, g.y0, px + 12 + r.label.length * 6.3, g.y0 + 16]); });
    (cfg.refs || []).forEach((r) => { const py = g.ys(r.value); lines.push([g.x0, py - 3, g.x0 + g.w, py + 3]); });
    const hits = (b, o) => b[0] < o[2] && o[0] < b[2] && b[1] < o[3] && o[1] < b[3];
    const free = (b) => b[0] >= g.x0 && b[2] <= W - 2 && b[1] >= g.y0 - 6 && b[3] <= g.y0 + g.h && !boxes.some((o) => hits(b, o));
    // when every spot is taken: the spot that covers least of what is already there, anywhere inside the picture
    // (the left margin counts, as long as the label keeps off the axis numbers)
    const tickBoxes = g.ys.ticks().map((t) => { const py = g.ys(t), n = String((cfg.yFmt || numFmt)(t)).length; return [g.x0 - 10 - n * 6.6, py - 8, g.x0 - 4, py + 8]; });
    const inside = (b) => b[0] >= 2 && b[2] <= W - 2 && b[1] >= g.y0 - 6 && b[3] <= g.y0 + g.h;
    const cover = (b) => boxes.concat(tickBoxes).reduce((a, o) => a + Math.max(0, Math.min(b[2], o[2]) - Math.max(b[0], o[0])) * Math.max(0, Math.min(b[3], o[3]) - Math.max(b[1], o[1])), 0);
    const leastBad = (opts) => opts.filter((q) => inside(q[3])).sort((a, b) => cover(a[3]) - cover(b[3]))[0];
    const marks = cfg.pts.map((p) => {
      const px = g.xs(p.x), py = g.ys(p.y), tw = p.label.length * 6.6, r0 = p.hollow ? 8 : 5.5;
      const opts = [[px + 10, py + 4, 'start', [px + 10, py - 8, px + 10 + tw, py + 6]], [px - 10, py + 4, 'end', [px - 10 - tw, py - 8, px - 10, py + 6]],
        [px, py - 11, 'middle', [px - tw / 2, py - 23, px + tw / 2, py - 9]], [px, py + 20, 'middle', [px - tw / 2, py + 9, px + tw / 2, py + 23]],
        [px + 8, py - 9, 'start', [px + 8, py - 21, px + 8 + tw, py - 7]], [px + 8, py + 18, 'start', [px + 8, py + 7, px + 8 + tw, py + 21]],
        [px - 8, py - 9, 'end', [px - 8 - tw, py - 21, px - 8, py - 7]], [px - 8, py + 18, 'end', [px - 8 - tw, py + 7, px - 8, py + 21]]];
      const o = opts.find((q) => free(q[3]) && !lines.some((l) => hits(q[3], l))) || opts.find((q) => free(q[3])) || leastBad(opts) || opts[0];
      if (p.label) boxes.push(o[3]);
      const c = p.hollow ? sv('circle', { cx: px, cy: py, r: r0, fill: 'none', stroke: p.color || 'var(--ink-2)', 'stroke-width': 1.5 })
        : sv('circle', { cx: px, cy: py, r: r0, fill: p.color || 'var(--s1)', stroke: 'var(--surface)', 'stroke-width': 2 });
      svg.append(c);
      if (p.label) svg.append(sv('text', { x: o[0], y: o[1], 'text-anchor': o[2], style: 'fill:var(--ink)' }, p.label));
      return { c: c, px: px, py: py, p: p, r0: r0 };
    });
    const nearest = (ev) => {
      const r = svg.getBoundingClientRect(), mx = (ev.clientX - r.left) * W / r.width, my = (ev.clientY - r.top) * H / r.height;
      let best = null, bd = Infinity;
      marks.forEach((m) => { const dd = Math.hypot(m.px - mx, m.py - my); if (dd < bd) { bd = dd; best = m; } });
      return best;
    };
    svg.addEventListener('pointermove', (ev) => {
      const m = nearest(ev);
      marks.forEach((q) => q.c.setAttribute('r', q === m ? q.r0 + 1.5 : q.r0));
      if (m) tip.show(m.px * plot.clientWidth / W, m.py, m.p.name || m.p.label, m.p.tip || []);
    });
    svg.addEventListener('pointerleave', () => { marks.forEach((q) => q.c.setAttribute('r', q.r0)); tip.hide(); });
  }

  // rows: [{label, total, segs: [{name, value, color}]}], drawn as horizontal stacked bars on one axis
  function stackedRows(plot, W, cfg) {
    const rowH = 34, m = { l: cfg.labelWidth || 150, r: 64, t: 24, b: 44 };
    const H = m.t + m.b + rowH * cfg.rows.length, w = W - m.l - m.r;
    const top = Math.max(...cfg.rows.map((r) => r.total), ...(cfg.vrefs || []).map((r) => r.value)) * 1.04;
    const xs = scale(0, top, m.l, m.l + w, false);
    const svg = sv('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': cfg.aria || '' });
    xs.ticks().forEach((t) => {
      svg.append(sv('line', { x1: xs(t), y1: m.t, x2: xs(t), y2: H - m.b, stroke: 'var(--grid)' }),
        sv('text', { x: xs(t), y: H - m.b + 18, 'text-anchor': 'middle', class: 'tick' }, (cfg.xFmt || numFmt)(t)));
    });
    svg.append(sv('text', { x: m.l + w / 2, y: H - m.b + 37, 'text-anchor': 'middle' }, cfg.xLabel || ''));
    plot.replaceChildren(svg);
    const tip = tooltip(plot);
    cfg.rows.forEach((r, i) => {
      const cy = m.t + rowH * (i + 0.5);
      svg.append(sv('text', { x: m.l - 10, y: cy + 4, 'text-anchor': 'end', style: 'fill:var(--ink)' }, r.label));
      let at = 0;
      r.segs.filter((s) => s.value > 0).forEach((s) => {
        const x0 = xs(at), x1 = xs(at + s.value); at += s.value;
        const mark = sv('rect', { x: x0 + 1, y: cy - 9, width: Math.max(0.5, x1 - x0 - 2), height: 18, fill: s.color, rx: 2, tabindex: 0,
          'aria-label': r.label + ', ' + s.name + ': ' + (cfg.xFmt || numFmt)(s.value) });
        const on = () => { mark.setAttribute('opacity', 0.75); tip.show((x0 + x1) / 2 * plot.clientWidth / W, cy - 9, r.label, [{ name: s.name, color: s.color, value: (cfg.tipFmt || cfg.xFmt || numFmt)(s.value) }]); };
        const off = () => { mark.setAttribute('opacity', 1); tip.hide(); };
        ['pointerenter', 'focus'].forEach((e) => mark.addEventListener(e, on));
        ['pointerleave', 'blur'].forEach((e) => mark.addEventListener(e, off));
        svg.append(mark);
      });
      svg.append(sv('text', { x: xs(r.total) + 8, y: cy + 4, class: 'tick', style: 'fill:var(--ink)' }, r.endLabel !== undefined ? r.endLabel : (cfg.tipFmt || cfg.xFmt || numFmt)(r.total)));
    });
    (cfg.vrefs || []).forEach((r) => {
      svg.append(sv('line', { x1: xs(r.value), y1: m.t - 6, x2: xs(r.value), y2: H - m.b, stroke: 'var(--ink-2)', 'stroke-width': 1.5, 'stroke-dasharray': '6 4' }),
        sv('text', { x: xs(r.value) + 5, y: m.t - 10 }, r.label));
    });
  }

  // ---------- fidelity --------------------------------------------------------------------
  const SER = ['var(--s1)', 'var(--s2)', 'var(--s3)', 'var(--s4)', 'var(--s5)', 'var(--s6)'];
  const postFor = (cap) => (D.post || []).find((p) => Math.abs(p.rate_cap - cap) < 1e-9) || (D.post || [])[0] || null;
  const label = (r) => (r.toy ? 'toy: ' : '') + r.label;
  (function fidelity() {
    const tiles = $('#tiles'), figs = $('#fid-figs'), text = $('#fid-text');
    if (!mainRun) {
      text.textContent = 'No training run has finished yet.';
      tiles.remove(); figs.append(el('p', { class: 'empty', text: 'Charts appear here once a run has written results.json.' }));
      $('#fid-table').append(el('p', { class: 'empty', text: 'No runs yet.' }));
      return;
    }
    const e = last(mainRun.evals), post = postFor(mainRun.args.rate_cap), C = D.controls || null;
    const stab = (D.stability || []).find((s) => s.ckpt !== 'ckpt_init.pt') || null;
    const stabInit = (D.stability || []).find((s) => s.ckpt === 'ckpt_init.pt') || null;
    const passes = mainRun.cache ? e.train_tokens / mainRun.cache.unique_tokens : 0;   // passes made so far, not planned
    const gap = (a, b) => pct(Math.abs(a / b - 1), 0) + (a >= b ? ' higher' : ' lower');
    const other = repro.filter((r) => r !== mainRun && r.args.rate_cap === mainRun.args.rate_cap && r.args.seed !== mainRun.args.seed
      && (r.args.variant || '') === (mainRun.args.variant || '') && last(r.evals).train_tokens >= 0.99 * e.train_tokens)[0];
    const second = other ? ' A second run that differs only in its random seed ends at ' + klf(last(other.evals).kl_attn_pattern) + ' and ' + klf(last(other.evals).kl_next_token) + ', so the gap is not run-to-run noise.' : '';
    const repeat = passes > 1.05
      ? ' Training made ' + sig(passes, 3) + ' passes over ' + tokCount(mainRun.cache.unique_tokens) + ' saved tokens, where the post gives no sign of repeating data.' : '';
    text.textContent = 'Two checks, both on text the neurons never trained on. First, how far each attention pattern of the rebuilt layer is from the original layer\u2019s (KL divergence per attention row). '
      + 'Second, how much the whole model\u2019s next-word predictions move when the rebuilt layer is swapped in. '
      + 'After ' + tokCount(e.train_tokens) + ' training tokens this run reaches ' + klf(e.kl_attn_pattern) + ' and ' + klf(e.kl_next_token) + ' nats.'
      + (post ? ' The post reports ' + klf(post.kl_attn_pattern) + ' and ' + klf(post.kl_next_token) + ' after 100M tokens.' : '')
      + (post && e.train_tokens >= 0.99e8 ? ' So this run is ' + gap(e.kl_attn_pattern, post.kl_attn_pattern) + ' than the post on the first and '
        + gap(e.kl_next_token, post.kl_next_token) + ' on the second.' + (closerShown ? ' One training step that these runs lack accounts for most of that; see the next section.' : ' The cause is not yet known.') : '') + second + repeat
      + (C ? ' For scale, on the same text: giving every head uniform attention has a pattern KL of ' + sig(C.uniform.kl_attn_pattern) + ', and deleting this layer\u2019s attention altogether moves next-word predictions by only '
        + sig(C.removed.kl_next_token) + ' nats. So the second number should be read against ' + sig(C.removed.kl_next_token) + ', not against zero: this run costs ' + pct(e.kl_next_token / C.removed.kl_next_token, 0) + ' of what deleting the attention would.' : '');
    const tile = (lab, val, sub) => el('div', { class: 'tile' }, el('div', { class: 'lab', text: lab }), el('div', { class: 'val', text: val }), el('div', { class: 'sub', text: sub }));
    tiles.append(
      tile('Attention-pattern KL', klf(e.kl_attn_pattern), post ? 'nats per row. Post: ' + klf(post.kl_attn_pattern) : 'nats per row'),
      tile('Next-token KL', klf(e.kl_next_token), (C ? pct(e.kl_next_token / C.removed.kl_next_token, 0) + ' of the cost of deleting the attention. ' : 'nats per token. ') + (post ? 'Post: ' + klf(post.kl_next_token) : '')),
      stab ? tile('Neurons with a twin in a second run', pct(stab.query, 0) + ' / ' + pct(stab.key, 0),
        'query / key, correlation above ' + stab.r_min + '.' + (post ? ' Post: ' + pct(post.stability_q, 0) + ' / ' + pct(post.stability_k, 0) + '.' : '')
        + (stabInit ? ' Before training: ' + pct(stabInit.query, 0) + ' / ' + pct(stabInit.key, 0) + '.' : ''))
        : tile('Neurons with a twin in a second run', 'not run', 'needs two finished seeds'));
    const mk = (key, title, note) => {
      const ctl = !C ? null : key === 'kl_attn_pattern' ? { value: C.uniform.kl_attn_pattern, label: 'uniform attention: ' + sig(C.uniform.kl_attn_pattern) }
        : { value: C.removed.kl_next_token, label: 'attention deleted: ' + sig(C.removed.kl_next_token) };
      const series = repro.map((r, i) => ({ name: label(r), color: SER[i % SER.length], pts: r.evals.filter((x) => x[key] > 0).map((x) => [x.train_tokens / 1e6, x[key]]) }));
      const xsAll = Array.from(new Set(series.flatMap((s) => s.pts.map((p) => p[0])))).sort((a, b) => a - b);
      figure(figs, { title: title, note: note, legend: series.map((s, i) => ({ name: s.name, color: s.color, value: klf(last(repro[i].evals)[key]) })) },
        (plot, W) => lineChart(plot, W, { series: series, yLog: true, xLabel: 'training tokens (millions)', yLabel: 'nats, log scale',
          refs: (post ? [{ value: post[key], label: 'post, ' + pct(post.rate_cap, 0) + ' cap: ' + klf(post[key]), below: true }] : []).concat(ctl ? [ctl] : []), tipHead: (v) => sig(v, 3) + 'M tokens', tipFmt: (v) => sig(v, 3), aria: title }),
        { cols: ['training tokens (M)'].concat(series.map((s) => s.name)),
          rows: xsAll.map((xv) => [sig(xv, 3)].concat(series.map((s) => { const p = s.pts.find((q) => q[0] === xv); return p ? sig(p[1]) : ''; }))) });
    };
    if (C) {
      // one bar per way of changing this layer: the neurons against cruder changes, all on the same text
      const NEU = 'var(--s1)', CRUDE = 'var(--muted-mark)';
      const bars = [{ label: 'neurons, this run', value: e.kl_next_token, color: NEU, kind: 'rebuilt with neurons' }];
      if (post) bars.push({ label: 'neurons, the post', value: post.kl_next_token, color: NEU, kind: 'rebuilt with neurons (the post\u2019s own text)' });
      [['mean_ablated', 'replaced by its mean'], ['removed', 'attention deleted'], ['first_token', 'first token only'], ['uniform', 'uniform attention']].forEach((c) => {
        if (C[c[0]] && isFinite(C[c[0]].kl_next_token)) bars.push({ label: c[1], value: C[c[0]].kl_next_token, color: CRUDE, kind: 'cruder change' });
      });
      bars.sort((a, b) => a.value - b.value);
      figure(figs, { title: 'What changing this layer costs', wide: true,
        note: 'How far the whole model\u2019s next-word predictions move when this layer\u2019s attention is rebuilt with neurons, or changed in cruder ways. Same held-out text for every bar except the post\u2019s, which is its own number on its own text.',
        legend: [{ name: 'rebuilt with neurons', color: NEU, box: true }, { name: 'cruder changes to the same layer', color: CRUDE, box: true }] },
        (plot, W) => stackedRows(plot, W, { rows: bars.map((b) => ({ label: b.label, total: b.value, segs: [{ name: b.kind, value: b.value, color: b.color }] })),
          xLabel: 'next-token KL (nats per token)', labelWidth: 150, tipFmt: (v) => sig(v), aria: 'Next-token KL of the rebuilt layer against cruder changes to the same layer' }),
        { cols: ['change to this layer', 'next-token KL (nats)'], rows: bars.map((b) => [b.label, sig(b.value)]) });
    }
    mk('kl_attn_pattern', 'Attention-pattern KL during training', 'Held-out text. The dashed line is the post\u2019s final value at the ' + (post ? pct(post.rate_cap, 0) : '') + ' cap.');
    mk('kl_next_token', 'Next-token KL during training', 'Whole model with the rebuilt layer swapped in.');
    // each of the post's rows beside the first finished run here at the same firing-rate cap
    const capRows = (D.post || []).map((p) => ({ p: p, e: (repro.filter((r) => Math.abs(r.args.rate_cap - p.rate_cap) < 1e-9 && last(r.evals).train_tokens >= 0.99 * r.args.tokens).map((r) => last(r.evals))[0] || null) }))
      .filter((x) => x.e).sort((a, b) => b.p.rate_cap - a.p.rate_cap);
    if (capRows.length >= 2) {
      const a = capRows[0], b = last(capRows);
      const KEYS = [['kl_attn_pattern', 'attention-pattern KL', 3], ['kl_next_token', 'next-token KL', 4]];
      const rise = (side, k) => pct(b[side][k] / a[side][k] - 1, 1), over = (x, k) => pct(x.e[k] / x.p[k] - 1, 0);
      const capName = (x) => pct(x.p.rate_cap, 0) + ' cap';
      const both2 = (k) => rise('e', k) === rise('p', k) ? rise('e', k) + ' in both' : rise('e', k) + ' here and ' + rise('p', k) + ' in the post';
      figure(figs, { title: 'A tighter cap costs the same here as in the post', wide: true,
        note: 'The post reports this layer at two firing-rate caps, and both are now run here. Tightening the cap from ' + pct(a.p.rate_cap, 0) + ' to ' + pct(b.p.rate_cap, 0)
          + ' raises attention-pattern KL by ' + both2('kl_attn_pattern') + ', and next-token KL by ' + both2('kl_next_token')
          + '. So the trend between the two rows reproduces and the level does not: these runs are ' + over(a, 'kl_attn_pattern') + ' and ' + over(a, 'kl_next_token') + ' above the post at the ' + capName(a) + ', and '
          + over(b, 'kl_attn_pattern') + ' and ' + over(b, 'kl_next_token') + ' above it at the ' + capName(b) + '. A gap that does not move with the cap points at something the two rows share, such as the optimizer or the data. '
          + 'The axes are logarithmic, so parallel lines mean the same percentage change. One seed at the ' + capName(b) + '.',
        legend: [{ name: 'this repo (held-out text)', color: 'var(--s1)' }, { name: 'the post (dashed, its own text)', color: 'var(--ink-2)' }] },
        (plot, W) => {
          const n = W > 640 ? 2 : 1, gap = 24, w = Math.floor((W - gap * (n - 1)) / n);
          const row = el('div', { style: 'display:flex;flex-wrap:wrap;gap:' + gap + 'px' });
          plot.replaceChildren(row);
          KEYS.forEach((kt) => {
            const sub = el('div', { class: 'plot', style: 'width:' + w + 'px' });
            row.append(sub);
            const vals = capRows.flatMap((x) => [x.e[kt[0]], x.p[kt[0]]]);
            slopeChart(sub, w, { stages: capRows.map(capName), yRange: padRange(Math.min(...vals), Math.max(...vals), true, 0.2), yLog: true, height: 260,
              lines: [{ name: 'the post', color: 'var(--ink-2)', dash: '6 4', values: capRows.map((x) => x.p[kt[0]]) }, { name: 'this repo', color: 'var(--s1)', values: capRows.map((x) => x.e[kt[0]]) }],
              yLabel: kt[1] + ' (nats, log scale)', pointFmt: (v) => v.toFixed(kt[2]), tipFmt: (v) => v.toFixed(kt[2]), aria: kt[1] + ' at each firing-rate cap, this repo and the post' });
          });
        },
        { cols: ['cap'].concat(KEYS.flatMap((kt) => [kt[1] + ', this repo', kt[1] + ', the post', 'above the post by'])),
          rows: capRows.map((x) => [capName(x)].concat(KEYS.flatMap((kt) => [x.e[kt[0]].toFixed(kt[2] + 1), x.p[kt[0]].toFixed(kt[2]), over(x, kt[0])]))) });
    }
    if (X && X.heads && X.heads.length) {
      const chosen = new Set(X.passages.flatMap((p) => p.heads.map((h) => h.head)));
      figure(figs, { title: 'Attention-pattern KL by head', wide: true,
        note: 'Some heads are rebuilt much more closely than others. Blue heads are the ones offered in the ledger above.',
        legend: [{ name: 'in the ledger', color: 'var(--s1)', box: true }, { name: 'other heads', color: 'var(--muted-mark)', box: true }] },
        (plot, W) => columnChart(plot, W, { bars: X.heads.map((h) => ({ label: 'Head ' + h.head, axis: 'H' + h.head, value: h.kl, color: chosen.has(h.head) ? 'var(--s1)' : 'var(--muted-mark)',
          tip: [{ name: 'KL', value: sig(h.kl) }, { name: 'attention on first token', value: pct(h.first_token_mass, 0) }, { name: 'query neurons firing', value: sig(h.q_active) }] })),
          yLabel: 'nats per attention row', aria: 'Attention-pattern KL of each head', height: 240 }),
        { cols: ['head', 'KL (nats)', 'attention on first token', 'query neurons firing', 'key neurons firing'],
          rows: X.heads.map((h) => ['H' + h.head, sig(h.kl), pct(h.first_token_mass, 0), sig(h.q_active), sig(h.k_active)]) });
    }
    if (stab && stab.hist_query) {
      const sh = (side, name, color) => {
        const h = stab['hist_' + side], nb = h.length, total = h.reduce((a, b) => a + b, 0);
        const h0 = stabInit && stabInit['hist_' + side] && stabInit['hist_' + side].length === nb ? stabInit['hist_' + side] : null;
        const init = h0 ? ' Before any training the figure was ' + pct(stabInit[side], 1) + ': both runs start from the same kind of decomposition of the same inputs, and training moved them apart. So a twin is not proof that training found the same neuron twice.' : '';
        const bin = (i) => (i / nb).toFixed(2) + ' to ' + ((i + 1) / nb).toFixed(2);
        figure(figs, { title: name + ': closest twin in a second run',
          note: pct(stab[side], 1) + ' of ' + total.toLocaleString('en-US') + ' trained neurons have a twin in the other run (correlation above ' + stab.r_min + ').' + init,
          legend: h0 ? [{ name: 'after training', color: color, box: true }, { name: 'before training', color: 'var(--ink-2)' }] : null },
          (plot, W) => columnChart(plot, W, { bars: h.map((c, i) => ({ label: 'r ' + bin(i), axis: (i / nb).toFixed(1), value: c, color: color,
            tip: [{ name: 'after training', value: String(c), color: color }].concat(h0 ? [{ name: 'before training', value: String(h0[i]), color: 'var(--ink-2)' }] : []) })),
            outline: h0 ? { values: h0 } : null, headroom: 1.22, labelEvery: 4, edgeTicks: true, yLabel: 'neurons', xLabel: 'highest correlation with any neuron of the same head in the other run',
            vrefsAt: [{ at: stab.r_min * nb, side: 'left', label: 'twin: r > ' + stab.r_min }], aria: name + ' best-match correlation histogram, after and before training', height: 260 }),
          { cols: ['best correlation', 'neurons, after training'].concat(h0 ? ['neurons, before training'] : []), rows: h.map((c, i) => [bin(i), String(c)].concat(h0 ? [String(h0[i])] : [])) });
      };
      sh('query', 'Query neurons', 'var(--query)');
      sh('key', 'Key neurons', 'var(--key)');
    }
    const SO = D.stability_origin || null;
    if (SO && SO.query && SO.key) {
      // every neuron falls in exactly one of four groups; the first two together are the twins after training
      const GROUPS = [['same', 'twin after training: the same pair as at the start', 'var(--s1)'], ['other', 'twin after training: not the same pair', 'var(--s2)'],
        ['lost', 'twin only at the start', 'var(--s3)'], ['none', 'no twin at either time', 'var(--muted-mark)']];
      const split = (o) => ({ same: o.inherited.same_partner, other: o.inherited.remainder, lost: o.table.counts.init_only, none: o.table.counts.neither });
      const sides = [['Query neurons', SO.query], ['Key neurons', SO.key]].map((x) => ({ label: x[0], o: x[1], n: x[1].neurons, c: split(x[1]) }));
      const both = (f, d) => sides.map((sd) => pct(f(sd.o), d)).join(' and ');
      figure(figs, { title: 'Where the twins come from', wide: true,
        note: 'Each neuron of the first run, sorted by whether it had a twin in the second run before training and after it. Of the twins after training, '
          + both((o) => o.inherited.same_partner_share, 0) + ' (query and key) are the same pair that were already twins at the start. Twins with no twin at the start are '
          + both((o) => o.table.shares.final_only, 1) + ' of all neurons, about what unrelated heads give by chance (' + both((o) => o.wrong_head.final.share, 1) + '). '
          + 'The pairs did not stand still: only ' + both((o) => o.stay.seed_a.share, 0) + ' of neurons still fire like their own starting selves. So the shared start decides who is paired with whom, and the pair then changes the same way in both runs.',
        legend: GROUPS.map((gp) => ({ name: gp[1], color: gp[2], box: true })) },
        (plot, W) => stackedRows(plot, W, { rows: sides.map((sd) => ({ label: sd.label, total: 1, endLabel: '', segs: GROUPS.map((gp) => ({ name: gp[1], value: sd.c[gp[0]] / sd.n, color: gp[2] })) })),
          xLabel: 'share of the first run\u2019s neurons', labelWidth: 120, xFmt: (v) => pct(v, 0), tipFmt: (v) => pct(v, 1), aria: 'Neurons by whether they had a twin in the other run before and after training' }),
        { cols: ['group'].concat(sides.map((sd) => sd.label + ' (of ' + sd.n.toLocaleString('en-US') + ')')),
          rows: GROUPS.map((gp) => [gp[1]].concat(sides.map((sd) => sd.c[gp[0]].toLocaleString('en-US') + ' (' + pct(sd.c[gp[0]] / sd.n, 1) + ')')))
            .concat([['control: twin in an unrelated head, after training'].concat(sides.map((sd) => pct(sd.o.wrong_head.final.share, 1))),
              ['control: trained neuron against the other run\u2019s start'].concat(sides.map((sd) => pct(sd.o.trained_vs_other_start.a_final_vs_b_init.share, 1))),
              ['still fires like its own start'].concat(sides.map((sd) => pct(sd.o.stay.seed_a.share, 1)))]) });
    }
    const stabOf = (lab) => (D.stability || []).find((s) => s.label === lab && s.ckpt !== 'ckpt_init.pt');
    const rows = (D.post || []).map((p) => ({ ref: true, cells: [p.label, '100M', pct(p.rate_cap, 0), klf(p.kl_attn_pattern), klf(p.kl_next_token), '', '', '', pct(p.stability_q, 1) + ' / ' + pct(p.stability_k, 1)] }));
    repro.forEach((r) => {
      const x = last(r.evals), s = stabOf(r.label) || (r === mainRun ? stab : null);
      rows.push({ cells: [label(r), tokCount(x.train_tokens), pct(r.args.rate_cap, 0), klf(x.kl_attn_pattern), klf(x.kl_next_token),
        sig(x.q_neurons_active_per_token) + ' / ' + sig(x.k_neurons_active_per_token), pct(x.q_firing_rate_max, 1) + ' / ' + pct(x.k_firing_rate_max, 1),
        pct(x.q_dead_fraction, 1) + ' / ' + pct(x.k_dead_fraction, 1), s ? pct(s.query, 1) + ' / ' + pct(s.key, 1) : ''] });
    });
    if (C) {
      rows.push({ ref: true, cells: ['Control: uniform attention in this layer', 'none', '', sig(C.uniform.kl_attn_pattern), sig(C.uniform.kl_next_token), '', '', '', ''] },
        { ref: true, cells: ['Control: attention block deleted', 'none', '', '', sig(C.removed.kl_next_token), '', '', '', ''] });
    }
    $('#fid-table').append(makeTable(['run', 'tokens', 'cap', 'attention KL', 'next-token KL', 'firing per word (Q / K)',
      'busiest (Q / K)', 'dead (Q / K)', 'twin in 2nd run (Q / K)'], rows));
  })();

  // ---------- closer: a lower KL at the same firing cap -------------------------------------------
  (function closer() {
    const sec = $('#closer');
    const full = (D.runs.kl_full || []).filter(runDone);
    const plain = full.find((r) => r.family === 'plain'), std = full.find((r) => r.family === 'standardised');
    if (!plain || !std) { sec.remove(); return; }
    const text = $('#cl-text'), tiles = $('#cl-tiles'), figs = $('#cl-figs'), open = $('#cl-open');
    const CL = D.closer || { firing: [], trimmed: null, seen: [] }, C = D.controls || null;
    const PLAIN = 'var(--s1)', STD = 'var(--s2)', ARCH = 'var(--s3)', OTHER = 'var(--muted-mark)';
    // the best full run (a changed design) and, once it has finished, its matched control at the same learning rate
    const arch = full.find((r) => r.family === 'architecture'), ctl = full.find((r) => r.family === 'control');
    const B = arch && CL.best && CL.best.run === arch.path ? CL.best : null;
    // each run on text it never read and on text it trained on, from a cache twice the size (closer.fresh)
    const FR = CL.fresh || null, frOf = (path) => (FR ? FR.runs.find((r) => r.run === path) : null);
    const frP = frOf(plain.path), frS = frOf(std.path), frB = B ? frOf(B.run) : null, frC = B && B.control ? frOf(B.control.run) : null;
    const mem = (r) => pct(r.memorised.kl_attn_pattern, 1) + ' and ' + pct(r.memorised.kl_next_token, 1);
    const ep = last(plain.evals), es = last(std.evals), cap = std.args.rate_cap, post = postFor(cap);
    const act = (r) => { const e = last(r.evals); return (e.q_neurons_active_per_token + e.k_neurons_active_per_token) / 2; };
    const lower = (a, b) => pct(1 - a / b, 0);
    const against = (a, b) => (Math.abs(a / b - 1) < 0.005 ? 'level with it' : pct(Math.abs(a / b - 1), 0) + (a < b ? ' under it' : ' above it'));
    const perHead = std.args.neurons_per_head || 256;
    const KEYS = [['kl_attn_pattern', 'attention-pattern KL'], ['kl_next_token', 'next-token KL']];
    const panels = (plot, W, draw) => {
      const n = W > 640 ? 2 : 1, gap = 24, w = Math.floor((W - gap * (n - 1)) / n);
      const row = el('div', { style: 'display:flex;flex-wrap:wrap;gap:' + gap + 'px' });
      plot.replaceChildren(row);
      KEYS.forEach((kt) => { const sub = el('div', { class: 'plot', style: 'width:' + w + 'px' }); row.append(sub); draw(sub, w, kt); });
    };
    text.textContent = 'The runs above end about a quarter above the post\u2019s numbers. One step of the post\u2019s training was missing from them. '
      + 'Before a neuron\u2019s threshold is applied, its input is rescaled so that over the words of a batch it averages 0 with a spread of 1. The threshold then sets how often the neuron fires, whatever the weights do. '
      + 'This is batch normalisation, a method from 2015. The post applies it to key neurons. Applied to query neurons as well, the same ' + tokCount(es.train_tokens) + '-token run ends at '
      + klf(es.kl_attn_pattern) + ' and ' + klf(es.kl_next_token) + ' nats: ' + lower(es.kl_attn_pattern, ep.kl_attn_pattern) + ' and ' + lower(es.kl_next_token, ep.kl_next_token)
      + ' lower than the plain method at the same ' + pct(cap, 0) + ' firing cap.'
      + (post ? ' The post reports ' + klf(post.kl_attn_pattern) + ' and ' + klf(post.kl_next_token) + ', so this run is ' + against(es.kl_attn_pattern, post.kl_attn_pattern) + ' on the first and '
        + against(es.kl_next_token, post.kl_next_token) + ' on the second.' : '')
      + ' It is a changed recipe, not a reproduction of the post\u2019s row: the post standardises keys only, uses a different optimizer and does not repeat its training text.'
      + ' After training the rescaling is folded into the weights, so the saved neurons have the same form as before.';
    const stdT = CL.trimmed && CL.trimmed.run === std.path ? CL.trimmed : es;   // the standardised run with the cap enforced
    const bestFiring = B && B.firing ? (B.firing.query.trimmed_firing + B.firing.key.trimmed_firing) / 2 : null;
    if (B) {
      const bu = B.unseen, ec = ctl ? (B.control && B.control.run === ctl.path ? B.control.unseen : last(ctl.evals)) : null;   // the control, trimmed if that was measured
      const two = (a, b) => (a === b ? a + ' on both numbers' : a + ' and ' + b);
      const abl = (name) => ((B.ablation && B.ablation.variants) || []).find((v) => v.variant === name);   // the trained layer with part of the second pass off
      $('#cl-best').textContent = 'The best run so far changes the design further. Its neurons fire in two passes. Each makes a first guess from its own reading of the word, as before. '
        + 'Then every neuron\u2019s input is shifted by a learned amount for each other neuron of its head that fired, and the neurons fire again; only this second firing is used. '
        + 'This is one step of learned iterative sparse coding, a method from 2010. '
        + (B.lateral ? 'The learned shifts follow that method\u2019s pattern: a neuron is pushed down when a neuron with a similar reading fires, and pushed up when one with an opposite reading fires. '
          + (B.lateral.query.held_back != null ? 'On text it works mostly as a veto. On their own reading ' + sig((B.lateral.query.own_read_firing + B.lateral.key.own_read_firing) / 2, 2)
            + ' neurons per word would fire; the other neurons cancel ' + pct((B.lateral.query.held_back + B.lateral.key.held_back) / 2, 0) + ' of them. Only '
            + pct((B.lateral.query.pushed_up + B.lateral.key.pushed_up) / 2, 0) + ' of the final firing needs a push from other neurons, so a neuron still fires where its own reading passes its threshold. '
            + (abl('no silencing') && abl('as trained') ? 'The run depends on the cancelling: with it switched off in the trained layer, attention-pattern KL rises from '
              + klf(abl('as trained').kl_attn_pattern) + ' to ' + klf(abl('no silencing').kl_attn_pattern) + '. ' : '') : '') : '')
        + 'A controller also holds each neuron\u2019s firing rate at the cap during training, and the learning rate is doubled. '
        + 'With every neuron trimmed back to the ' + pct(cap, 0) + ' cap afterwards, the run ends at ' + klf(bu.kl_attn_pattern) + ' and ' + klf(bu.kl_next_token) + ' nats. That is lower than standardising alone by '
        + two(lower(bu.kl_attn_pattern, stdT.kl_attn_pattern), lower(bu.kl_next_token, stdT.kl_next_token)) + ', and lower than the plain method by '
        + two(lower(bu.kl_attn_pattern, ep.kl_attn_pattern), lower(bu.kl_next_token, ep.kl_next_token)) + '.'
        + (ec ? ' A matched run shows what the learning rate is worth on its own: doubling it, with nothing else changed, lowers the standardised run by only '
          + two(lower(ec.kl_attn_pattern, stdT.kl_attn_pattern), lower(ec.kl_next_token, stdT.kl_next_token)) + ', to ' + klf(ec.kl_attn_pattern) + ' and ' + klf(ec.kl_next_token)
          + '. The second pass with the controller is lower than that by ' + two(lower(bu.kl_attn_pattern, ec.kl_attn_pattern), lower(bu.kl_next_token, ec.kl_next_token)) + '.'
          : ' Three things changed at once, so this run does not show what each is worth at full length; a matched run that changes only the learning rate has not finished.')
        + ' The layer is ' + pct(arch.param_budget, 0) + ' of the original query and key size, against ' + pct(std.param_budget, 0) + ', and its scores are harder to read (see the notes under the figures).';
    } else { const pb = $('#cl-best'); if (pb) pb.remove(); }
    const tile = (lab, val, sub) => el('div', { class: 'tile' }, el('div', { class: 'lab', text: lab }), el('div', { class: 'val', text: val }), el('div', { class: 'sub', text: sub }));
    const tb = B ? B.unseen : es, tag = B ? ', best run' : '';
    const alone = (v) => (B ? 'Standardised only: ' + v + '. ' : '');
    tiles.append(
      tile('Attention-pattern KL' + tag, klf(tb.kl_attn_pattern), alone(klf(es.kl_attn_pattern)) + 'Plain method: ' + klf(ep.kl_attn_pattern) + '.' + (post ? ' Post: ' + klf(post.kl_attn_pattern) + '.' : '')),
      tile('Next-token KL' + tag, klf(tb.kl_next_token), alone(klf(es.kl_next_token)) + 'Plain method: ' + klf(ep.kl_next_token) + '.' + (post ? ' Post: ' + klf(post.kl_next_token) + '.' : '')
        + (C ? ' ' + pct(tb.kl_next_token / C.removed.kl_next_token, 0) + ' of the cost of deleting the attention.' : '')),
      tile('Neurons firing per word' + tag, sig(bestFiring || act(std), 3), (bestFiring ? alone(sig(act(std), 3)) : '') + 'Plain method: ' + sig(act(plain), 3) + '. The cap allows ' + sig(cap * perHead, 3) + ' of a head\u2019s ' + perHead + '. Part of the gain is this.'));

    // the two full runs, checkpoint by checkpoint
    const curve = (r, key) => r.evals.filter((x) => x.train_tokens > 0).map((x) => [Number((x.train_tokens / 1e6).toPrecision(3)), x[key]]);
    const firstS = std.evals.find((x) => x.train_tokens > 0), firstP = plain.evals.find((x) => x.train_tokens > 0);
    const passAt = std.evals.find((x) => x.train_tokens > 0 && x.kl_attn_pattern <= ep.kl_attn_pattern && x.kl_next_token <= ep.kl_next_token);
    const xsA = curve(std, 'kl_attn_pattern').map((p) => p[0]);
    const extra = (arch ? [{ run: arch, name: 'second pass + cap controller', short: 'second pass', color: ARCH }] : [])
      .concat(ctl ? [{ run: ctl, name: 'standardised, twice the learning rate', short: 'standardised, 2x rate', color: OTHER }] : []);
    figure(figs, { title: arch ? 'The full-length runs' : 'The same run with and without the step', wide: true,
      note: 'Held-out text, checked every ' + tokCount(firstS.train_tokens) + ' training tokens. ' + (arch ? 'The plain and standardised runs share seed, data, firing cap and learning rate; the only difference between them' : 'Same seed, data, firing cap and learning rate; the only difference') + ' is the rescaling of each neuron\u2019s input.'
        + (passAt && passAt !== es ? ' The standardised run passes the plain run\u2019s final result after ' + tokCount(passAt.train_tokens) + ' tokens.' : '')
        + (firstP ? ' Its lead is widest early (' + lower(firstS.kl_attn_pattern, firstP.kl_attn_pattern) + ' at the first check) and narrows to ' + lower(es.kl_attn_pattern, ep.kl_attn_pattern)
          + ' by the end, as the plain run\u2019s neurons slowly move up towards the cap.' : '')
        + (B ? ' The green run adds the second pass, the cap controller and twice the learning rate. Its line is the run as trained, with most neurons slightly over the cap; with the cap enforced it ends at '
          + klf(B.unseen.kl_attn_pattern) + ' and ' + klf(B.unseen.kl_next_token) + '.' : '')
        + (ctl ? ' Grey: the standardised run at that learning rate, without the second pass or the controller. Its lead over the orange run narrows from '
          + lower(ctl.evals.find((x) => x.train_tokens > 0).kl_attn_pattern, firstS.kl_attn_pattern) + ' at the first check to ' + lower(last(ctl.evals).kl_attn_pattern, es.kl_attn_pattern)
          + ' at the end: a higher learning rate gets there sooner and ends in nearly the same place.' : '')
        + (post ? ' Dashed: the post\u2019s final value, on its own text.' : '') + ' Logarithmic vertical axes.',
      legend: [{ name: 'plain method', color: PLAIN, value: klf(ep.kl_attn_pattern) + ' / ' + klf(ep.kl_next_token) },
        { name: 'inputs standardised', color: STD, value: klf(es.kl_attn_pattern) + ' / ' + klf(es.kl_next_token) }]
        .concat(extra.map((x) => ({ name: x.name + (x.run === arch ? ', as trained' : ''), color: x.color, value: klf(last(x.run.evals).kl_attn_pattern) + ' / ' + klf(last(x.run.evals).kl_next_token) }))) },
      (plot, W) => panels(plot, W, (sub, w, kt) => lineChart(sub, w, { series: [{ name: 'plain method', color: PLAIN, pts: curve(plain, kt[0]) }, { name: 'inputs standardised', color: STD, pts: curve(std, kt[0]) }]
          .concat(extra.map((x) => ({ name: x.name, color: x.color, pts: curve(x.run, kt[0]) }))),
        yLog: true, xLabel: 'training tokens (millions)', yLabel: kt[1] + ' (nats)', refs: post ? [{ value: post[kt[0]], label: 'post: ' + klf(post[kt[0]]), below: true, left: true }] : [],
        tipHead: (v) => sig(v, 3) + 'M tokens', tipFmt: (v) => klf(v), aria: kt[1] + ' during training, ' + (2 + extra.length) + ' full-length runs' })),
      { cols: ['training tokens (M)', 'attention-pattern KL, plain', 'attention-pattern KL, standardised'].concat(extra.map((x) => 'attention-pattern KL, ' + x.short))
          .concat(['next-token KL, plain', 'next-token KL, standardised']).concat(extra.map((x) => 'next-token KL, ' + x.short)),
        rows: xsA.map((xv) => { const f = (r, k) => { const p = curve(r, k).find((q) => q[0] === xv); return p ? klf(p[1]) : ''; };
          return [sig(xv, 3), f(plain, 'kl_attn_pattern'), f(std, 'kl_attn_pattern')].concat(extra.map((x) => f(x.run, 'kl_attn_pattern')))
            .concat([f(plain, 'kl_next_token'), f(std, 'kl_next_token')]).concat(extra.map((x) => f(x.run, 'kl_next_token'))); }) });

    // what the second pass of the best run does: counted per word, and with parts of it switched off
    const LQ = B && B.lateral ? B.lateral.query : null, LK = B && B.lateral ? B.lateral.key : null;
    if (LQ && LQ.held_back != null && LQ.final_firing != null) {
      const sides = [LQ, LK], avg = (f) => (f(LQ) + f(LK)) / 2;
      const steps = [
        { axis: 'alone', label: 'would fire on its own reading', f: (s) => s.own_read_firing },
        { axis: 'cancelled', label: 'cancelled by other neurons', f: (s) => s.own_read_firing * s.held_back },
        { axis: 'pushed', label: 'fires only with a push from other neurons', f: (s) => s.final_firing * s.pushed_up },
        { axis: 'final', label: 'fires in the end', f: (s) => s.final_firing }];
      figure(figs, { title: 'What the other neurons do to a neuron',
        note: 'Neurons per word in one head of the best run, mean of the query and key sides. \u201cAlone\u201d counts the neurons whose own reading of the word passes the threshold. '
          + 'Other neurons of the head cancel ' + pct(avg((s) => s.held_back), 0) + ' of those and push a few others over, which leaves the final count. '
          + pct(1 - avg((s) => s.pushed_up), 0) + ' of the neurons that fire in the end passed the threshold on their own reading.',
        }, (plot, W) => columnChart(plot, W, { bars: steps.map((st) => ({ label: st.label, axis: st.axis, value: avg(st.f), color: ARCH,
          tip: [{ name: 'query side', value: sig(st.f(LQ), 3) }, { name: 'key side', value: sig(st.f(LK), 3) }] })),
          values: true, yFmt: (v) => (v % 1 ? v.toFixed(1) : String(v)), yLabel: 'neurons per word', headroom: 1.18, height: 250, aria: 'Neurons per word: passing alone, cancelled, pushed over, firing in the end' }),
        { cols: ['', 'query side', 'key side'], rows: steps.map((st) => [st.label].concat(sides.map((s) => sig(st.f(s), 3)))) });
    }
    const AB = B && B.ablation ? B.ablation.variants : null;
    if (AB) {
      const names = [['as trained', 'as trained', 'the second pass as trained'], ['no pushing up', 'no push', 'no neuron pushed up (negative shifts only)'],
        ['no silencing', 'no cancel', 'no neuron cancelled (positive shifts only)'], ['second pass off', 'neither', 'no shifts at all (own reading only)']];
      const rowsA = names.map((nm) => ({ v: AB.find((x) => x.variant === nm[0]), axis: nm[1], label: nm[2] })).filter((r) => r.v);
      const ecT = ctl && B.control && B.control.run === ctl.path ? B.control.unseen : null;
      figure(figs, { title: 'The run depends on the cancelling',
        note: 'The best run\u2019s finished layer, re-measured on held-out text with part of the second pass switched off and nothing retrained. Without the cancelling it is as bad as with no second pass at all. '
          + 'This shows what the trained layer leans on, not what training without that part would give'
          + (ecT ? ': the matched run trained with no second pass (grey, \u201ccontrol\u201d) reaches ' + klf(ecT.kl_attn_pattern) + '.' : '.'),
        }, (plot, W) => columnChart(plot, W, { bars: rowsA.map((r) => ({ label: r.label, axis: r.axis, value: r.v.kl_attn_pattern, color: ARCH,
          tip: [{ name: 'attention-pattern KL', value: klf(r.v.kl_attn_pattern) }, { name: 'neurons firing per word', value: sig(r.v.firing, 3) }] }))
            .concat(ecT ? [{ label: 'the matched run, trained with no second pass', axis: 'control', value: ecT.kl_attn_pattern, color: OTHER }] : []),
          values: true, yFmt: (v) => klf(v), yLabel: 'attention-pattern KL (nats)', headroom: 1.18, height: 250,
          aria: 'Attention-pattern KL of the best run with parts of its second pass switched off' }),
        { cols: ['second pass', 'attention-pattern KL', 'neurons firing per word'], rows: rowsA.map((r) => [r.label, klf(r.v.kl_attn_pattern), sig(r.v.firing, 3)])
            .concat(ecT ? [['the matched run, trained with no second pass', klf(ecT.kl_attn_pattern), sig(act(ctl), 3)]] : []) });
    }

    // the best run on three kinds of text: what its distance from "training text" is made of
    if (frB) {
      const kinds = [
        { axis: 'held-out', label: 'the ' + FR.heldout_docs + ' held-out documents', v: (r) => r.held_out },
        { axis: 'never read', label: FR.sequences + ' sequences it never read', v: (r) => r.never_read },
        { axis: 'trained on', label: FR.sequences + ' sequences it trained on', v: (r) => r.trained_on }];
      const up = (a, b) => pct(a.kl_next_token / b.kl_next_token - 1, 0);
      figure(figs, { title: 'The held-out documents are a hard sample',
        note: 'Next-token KL of the best run on three kinds of text. A cache twice the size gave text cut like its training text that it never read. The held-out documents are '
          + up(frB.held_out, frB.never_read) + ' above that text, and the text it trained on is ' + pct(frB.memorised.kl_next_token, 0)
          + ' below it once the difference between the two samples is taken out. So most of the distance between held-out and training text is the held-out sample, not memory. '
          + 'Every run shows the same pattern (table view), so comparisons between runs are unaffected.',
        }, (plot, W) => columnChart(plot, W, { bars: kinds.map((k) => ({ label: k.label, axis: k.axis, value: k.v(frB).kl_next_token, color: ARCH,
          tip: [{ name: 'next-token KL', value: klf(k.v(frB).kl_next_token) }, { name: 'attention-pattern KL', value: klf(k.v(frB).kl_attn_pattern) }] })),
          values: true, yFmt: (v) => klf(v), yLabel: 'next-token KL (nats)', headroom: 1.18, height: 250,
          aria: 'Next-token KL of the best run on held-out documents, on text it never read and on text it trained on' }),
        { cols: ['run (next-token KL)'].concat(kinds.map((k) => k.label.replace('it ', ''))).concat(['lower on trained-on text, text difference taken out']),
          rows: FR.runs.map((r) => [r.label].concat(kinds.map((k) => klf(k.v(r).kl_next_token))).concat([pct(r.memorised.kl_next_token, 1)])) });
    }

    // every short screen placed by how many neurons fire: the plain method at several caps is the yardstick
    const screens = (D.runs.kl_screens || []).filter(runDone);
    const caps = screens.filter((r) => r.family === 'caps').sort((a, b) => act(a) - act(b));
    const stds = screens.filter((r) => r.family === 'standardised'), sets = screens.filter((r) => r.family === 'settings');
    const archs = screens.filter((r) => r.family === 'architecture');
    const base = caps.find((r) => Math.abs(r.args.rate_cap - cap) < 1e-9);
    const arg = (r, k, d) => (r.args[k] === undefined || r.args[k] === null ? d : r.args[k]);
    const DEF = { lr: 6e-4, batch: 8, w_out: 1, opt: 'adamw', act: 'relu', out_bias: false };
    const sameBut = (r) => base && Object.keys(DEF).every((k) => arg(r, k, DEF[k]) === arg(base, k, DEF[k]));
    const both = stds.find((r) => r.args.pin === 'qk' && sameBut(r)), keysOnly = stds.find((r) => r.args.pin === 'k' && sameBut(r));
    if (caps.length > 2 && base && both) {
      const v = (r, key) => last(r.evals)[key];
      // the plain method's line read off at some firing count, straight between neighbours on the log-log chart
      const at = (x, key) => { for (let i = 1; i < caps.length; i++) { const a = caps[i - 1], b = caps[i];
        if (act(a) <= x && x <= act(b)) { const u = Math.log(x / act(a)) / Math.log(act(b) / act(a)); return Math.exp(Math.log(v(a, key)) + u * (Math.log(v(b, key)) - Math.log(v(a, key)))); } } return null; };
      const onLine = at(act(both), 'kl_attn_pattern');
      const twin = caps.filter((r) => r !== base).sort((a, b) => Math.abs(Math.log(act(a) / act(both))) - Math.abs(Math.log(act(b) / act(both))))[0];
      const famOf = (r) => (r.family === 'caps' ? 'plain method, ' + r.label : r.family === 'standardised' ? 'inputs standardised' : r.family === 'architecture' ? 'larger change' : 'other training setting');
      // the larger changes are built on the standardised design at twice the learning rate, so that run is their baseline
      const base2 = stds.find((r) => r.args.pin === 'qk' && arg(r, 'lr', DEF.lr) === 2 * DEF.lr && ['batch', 'w_out', 'opt', 'act', 'out_bias'].every((k) => arg(r, k, DEF[k]) === DEF[k]));
      const ARCH_LABELS = { 'second pass': 'second pass', 'hidden layer of 1,024': 'hidden layer', 'mixture of experts (1,024 neurons, 4 routed blocks)': 'experts', 'second pass + cap controller': '2nd pass + controller' };
      const pass2 = archs.find((r) => r.label === 'second pass'), moe = archs.find((r) => /^mixture of experts/.test(r.label));
      const tipOf = (r) => { const y0 = at(act(r), 'kl_attn_pattern');
        return [{ name: 'neurons firing per word', value: sig(act(r), 3) }, { name: 'attention-pattern KL', value: klf(v(r, 'kl_attn_pattern')) }, { name: 'next-token KL', value: klf(v(r, 'kl_next_token')) }]
          .concat(y0 && r.family !== 'caps' ? [{ name: 'against the line', value: (v(r, 'kl_attn_pattern') < y0 ? '\u2212' : '+') + pct(Math.abs(v(r, 'kl_attn_pattern') / y0 - 1), 0) }] : []); };
      const ptsFor = (key) => caps.map((r) => ({ x: act(r), y: v(r, key), color: PLAIN, label: r.label, name: 'plain method, ' + r.label, run: r, tip: tipOf(r) }))
        .concat(sets.map((r) => ({ x: act(r), y: v(r, key), color: OTHER, label: '', name: r.label, run: r, tip: tipOf(r) })))
        .concat(stds.map((r) => ({ x: act(r), y: v(r, key), color: STD, label: r === both ? 'both sides' : r === keysOnly ? 'keys only' : '', name: r.label, run: r, tip: tipOf(r) })))
        .concat(archs.map((r) => ({ x: act(r), y: v(r, key), color: ARCH, label: ARCH_LABELS[r.label] || '', name: r.label, run: r, tip: tipOf(r).concat(r.note ? [{ name: 'note', value: r.note }] : []) })));
      const rel = (r, key) => { const d = v(r, key) / v(base, key) - 1; return r === base ? '' : (d < 0 ? '\u2212' : '+') + pct(Math.abs(d), 0); };
      const order = { caps: 0, standardised: 1, architecture: 2, settings: 3 };
      const tableRuns = screens.slice().sort((a, b) => (order[a.family] - order[b.family]) || (v(a, 'kl_attn_pattern') - v(b, 'kl_attn_pattern')));
      figure(figs, { title: 'More neurons firing, or the same number used better?', wide: true,
        note: 'Short runs of ' + tokCount(base.args.tokens) + ' training tokens, each changing one or two things from the plain method. A run can lower KL by firing more neurons or by using the same number better, and only the second is a real gain, because a looser cap always lowers KL. '
          + 'The line joins the plain method at ' + caps.length + ' firing caps, so it shows what firing more buys by itself. Runs below it do better than their firing count explains. '
          + 'Standardising on both sides fires ' + sig(act(both), 3) + ' neurons per word where the plain method fires ' + sig(act(base), 3) + ' under the same ' + pct(cap, 0) + ' cap'
          + (onLine ? ', and still sits ' + pct(1 - v(both, 'kl_attn_pattern') / onLine, 0) + ' below the line' : '') + '.'
          + (twin ? ' The cleanest comparison is the plain method at a ' + pct(twin.args.rate_cap, 0) + ' cap, which fires about as many (' + sig(act(twin), 3) + '): the standardised run is '
            + lower(v(both, 'kl_attn_pattern'), v(twin, 'kl_attn_pattern')) + ' and ' + lower(v(both, 'kl_next_token'), v(twin, 'kl_next_token')) + ' better than it.' : '')
          + (keysOnly ? ' Standardising keys only, as the post does, gains ' + lower(v(keysOnly, 'kl_attn_pattern'), v(base, 'kl_attn_pattern')) + ' on attention-pattern KL against '
            + lower(v(both, 'kl_attn_pattern'), v(base, 'kl_attn_pattern')) + ' for both sides.' : '')
          + (archs.length && base2 ? ' Green points are larger changes to the design, built on the standardised design at twice the learning rate (' + klf(v(base2, 'kl_attn_pattern')) + ' and ' + klf(v(base2, 'kl_next_token')) + ').'
            + (pass2 ? ' The best single one is a second pass in which the neurons that fired can suppress or excite each other within a head: ' + lower(v(pass2, 'kl_attn_pattern'), v(base2, 'kl_attn_pattern')) + ' and '
              + lower(v(pass2, 'kl_next_token'), v(base2, 'kl_next_token')) + ' better with the same number firing.' : '')
            + (moe ? ' A mixture of experts (a router sends each token to one block of neurons) is ' + pct(v(moe, 'kl_attn_pattern') / v(base2, 'kl_attn_pattern') - 1, 0) + ' worse.' : '')
            + ' Runs with a cap controller sit to the right because, as trained, most of their neurons end slightly over the cap; their numbers with the cap enforced are in the table notes.' : '')
          + ' Both axes are logarithmic.',
        legend: [{ name: 'plain method at ' + caps.length + ' firing caps', color: PLAIN }, { name: 'inputs standardised, ' + pct(cap, 0) + ' cap', color: STD, box: true }]
          .concat(archs.length ? [{ name: 'larger changes to the design', color: ARCH, box: true }] : []).concat([
          { name: 'other training settings, ' + pct(cap, 0) + ' cap', color: OTHER, box: true }]) },
        (plot, W) => panels(plot, W, (sub, w, kt) => scatterChart(sub, w, { pts: ptsFor(kt[0]), paths: [{ color: PLAIN, pts: caps.map((r) => [act(r), v(r, kt[0])]) }], xLog: true, yLog: true, height: 360,
          xLabel: 'neurons firing per word, log scale', yLabel: kt[1] + ' (nats, log scale)', aria: kt[1] + ' against neurons firing per word, for every short run' })),
        { cols: ['group', 'run', 'neurons firing per word', 'attention-pattern KL', 'next-token KL', 'against the plain method (attention / next-token)', 'note'],
          rows: tableRuns.map((r) => [famOf(r).replace(', ' + r.label, ''), r.label, sig(act(r), 3), klf(v(r, 'kl_attn_pattern')), klf(v(r, 'kl_next_token')),
            r === base ? '' : rel(r, 'kl_attn_pattern') + ' / ' + rel(r, 'kl_next_token'), r.note || '']) });
    }

    // where each neuron's firing rate sits against the cap, in the two full runs
    const fp = (CL.firing || []).find((f) => f.run === plain.path), fs = (CL.firing || []).find((f) => f.run === std.path);
    if (fp && fs) {
      const bw = fs.bin_width_of_cap * fs.rate_cap, pts1 = (x) => (100 * x).toFixed(1);
      const hist = (side, name, note) => {
        const a = fs[side].counts, b = fp[side].counts;
        let top = 0; a.forEach((c, i) => { if (c || b[i]) top = i; });
        const nb = Math.min(a.length, Math.ceil((top + 2) / 4) * 4);
        const rng = (i) => pct(i * bw, 2) + ' to ' + pct((i + 1) * bw, 2);
        figure(figs, { title: name + ' neurons: how often each one fires', note: note,
          legend: [{ name: 'inputs standardised', color: STD, box: true }, { name: 'plain method (outline)', color: PLAIN }] },
          (plot, W) => columnChart(plot, W, { bars: a.slice(0, nb).map((c, i) => ({ label: rng(i), axis: pctTick(i * bw), value: c, color: STD, tipHead: 'fires on ' + rng(i) + ' of words',
            tip: [{ name: 'inputs standardised', color: STD, value: String(c) }, { name: 'plain method', color: PLAIN, value: String(b[i]) }] })),
            outline: { values: b.slice(0, nb), color: PLAIN }, labelEvery: 4, edgeTicks: true, yLabel: 'neurons', xLabel: 'share of words the neuron fires on',
            vrefsAt: [{ at: Math.round(1 / fs.bin_width_of_cap), label: 'cap ' + pct(cap, 0) }], aria: name + ' neurons: firing-rate histogram of the two full runs', height: 250 }),
          { cols: ['firing rate', 'inputs standardised (neurons)', 'plain method (neurons)'], rows: a.slice(0, nb).map((c, i) => [rng(i), String(c), String(b[i])]) });
      };
      hist('query', 'Query', 'Counted on ' + fs.sequences + ' saved sequences' + (fs.unseen ? ' neither run trained on' : ', text both runs trained on') + '. Training enforces the cap through a penalty on each neuron\u2019s rate in a single batch. '
        + 'For the plain method that measurement moves by about ' + pts1(fp.query.batch_sd) + ' points from one batch to the next, so a neuron sitting at the cap would be penalised on half its batches, and neurons settle well under it (median '
        + pct(fp.query.median, 1) + '). Standardising on each batch cuts the movement to ' + pts1(fs.query.batch_sd_restandardised) + ' points, and neurons sit at ' + pct(fs.query.median, 1) + '.');
      hist('key', 'Key', pct(fs.query.over_cap, 0) + ' of the standardised query neurons and ' + pct(fs.key.over_cap, 0) + ' of the key neurons fire slightly above the cap, the largest at '
        + pct(Math.max(fs.query.max, fs.key.max), 1) + '. No neuron of the plain method does.'
        + (CL.trimmed ? ' Lowering those thresholds until each neuron fires on exactly ' + pct(cap, 0) + ' of words leaves the result at ' + klf(CL.trimmed.kl_attn_pattern) + ' and ' + klf(CL.trimmed.kl_next_token)
          + ', so the gain does not come from neurons over the cap.' : ''));
    }

    const items = ['What this does not show: that the post\u2019s recipe gives the post\u2019s numbers in this code. Its version of the step, keys only, has had a short run here and no full-length one, and its optimizer has not been tried in the post\u2019s form.'];
    const sp = (CL.seen || []).find((s) => s.run === plain.path), ss = (CL.seen || []).find((s) => s.run === std.path);
    if (FR && frP && frS) {
      const BH = FR.both_halves, ch = BH && BH.fresh_change ? BH.fresh_change : null, se = ch ? BH.fresh_change_se.kl_next_token : 0;
      items.push('Re-reading the training text is not what holds these runs back.'
        + (std.cache ? ' Training reads the same ' + tokCount(std.cache.unique_tokens) + ' tokens ' + sig(std.cache.epochs, 3) + ' times.' : '')
        + ' A cache twice the size holds text that these runs never read, cut the same way as the text they trained on. Compared on ' + FR.sequences
        + ' sequences of each, with the difference between the two samples taken out, the plain run scores ' + mem(frP) + ' lower on text it trained on, and the standardised run ' + mem(frS)
        + (frB ? ' (the best run: ' + mem(frB) + ')' : '') + '. So the runs do remember a little of what they re-read.'
        + (ch ? ' It does not cost them on new text: the best design trained on the larger cache, where each token is read half as often, is ' + pct(-ch.kl_attn_pattern, 1)
          + ' better on attention-pattern KL and ' + (Math.abs(ch.kl_next_token) < 2 * se ? 'no better' : pct(-ch.kl_next_token, 1) + ' better') + ' on next-token KL, on ' + FR.sequences
          + ' fresh sequences that neither run read.' : ''));
      if (frB) {
        const drop = (a, b, k) => pct(1 - a[k] / b[k], 0);
        items.push('The ' + FR.heldout_docs + ' held-out documents behind the KL numbers on this page are a hard sample. On ' + FR.sequences + ' sequences it never read, the best run scores '
          + klf(frB.never_read.kl_attn_pattern) + ' and ' + klf(frB.never_read.kl_next_token) + '; on the held-out documents ' + klf(frB.held_out.kl_attn_pattern) + ' and ' + klf(frB.held_out.kl_next_token)
          + '. Every run is worse on them, so the order of the runs is the same either way: the best run is ' + drop(frB.never_read, frP.never_read, 'kl_attn_pattern') + ' and ' + drop(frB.never_read, frP.never_read, 'kl_next_token')
          + ' below the plain one on the larger sample, and ' + drop(frB.held_out, frP.held_out, 'kl_attn_pattern') + ' and ' + drop(frB.held_out, frP.held_out, 'kl_next_token') + ' on the held-out documents.'
          + (frB.never_read_first && frB.never_read_later ? ' It is not that held-out documents are all openings of documents: on never-read text the best run scores ' + klf(frB.never_read_first.kl_next_token)
            + ' on openings and ' + klf(frB.never_read_later.kl_next_token) + ' on later parts (next-token KL).' : ''));
      }
    } else if (sp && ss) {
      const gapOf = (s, k) => pct(1 - s.seen.reduce((a, g) => a + g[k], 0) / s.seen.length / s.unseen[k], 0);
      items.push('The standardised run fits its training text a little more closely than the plain one. On text it trained on, its two KLs are ' + gapOf(ss, 'kl_attn_pattern') + ' and ' + gapOf(ss, 'kl_next_token')
        + ' lower than on held-out text; for the plain run those are ' + gapOf(sp, 'kl_attn_pattern') + ' and ' + gapOf(sp, 'kl_next_token') + '.'
        + (std.cache ? ' Training reads the same ' + tokCount(std.cache.unique_tokens) + ' tokens ' + sig(std.cache.epochs, 3) + ' times, so some of what is left of the gap to the post may be that repetition. This is not tested yet.' : ''));
    }
    const pp = (CL.pairs || []).find((x) => x.run === plain.path), ps = (CL.pairs || []).find((x) => x.run === std.path);
    if (pp && ps) {
      items.splice(0, 0, 'What it costs: longer ledgers. More neurons fire under the same cap, so each attention score is a sum over more pairs. On the ' + pp.strong_links.toLocaleString('en-US')
        + ' strong links of the held-out text, the pairs needed for 80% of a link\u2019s positive credit go from ' + sig(pp.pairs_for_80pct, 3) + ' to ' + sig(ps.pairs_for_80pct, 3)
        + ' (median), and credits cancel a little more (' + pp.cancellation.toFixed(2) + ' to ' + ps.cancellation.toFixed(2) + ', where 1 means none).'
        + ' The ledger and the neuron cards on this page are still those of the plain run.');
    }
    const cp = (CL.cards || []).find((x) => x.run === plain.path), cs = (CL.cards || []).find((x) => x.run === std.path);
    if (cp && cs) {
      items.splice(pp && ps ? 1 : 0, 0, 'The neurons themselves look about as specific as before, by one crude measure. For half of the neurons that matter in the sampled scores, the single most common token accounts for under '
        + pct(cs.top_token_share_median, 0) + ' of the 200 strongest firings (plain run: ' + pct(cp.top_token_share_median, 0) + '), and ' + pct(cs.one_word_share, 1) + ' are one-word neurons (plain run: ' + pct(cp.one_word_share, 1)
        + '). What changes is the score, not the neuron: the 40 largest pairs carry ' + pct(cs.top40_pair_share, 0) + ' of a typical score\u2019s positive credit, against ' + pct(cp.top40_pair_share, 0)
        + '. This measure sees tokens, not meanings; a handful of cards from each run were read and looked alike, which is weak evidence.');
    }
    if (B && B.pairs && ps) {
      const gap = (k) => pct(1 - B.seen.reduce((a, g) => a + g[k], 0) / B.seen.length / B.unseen[k], 0);
      items.splice((pp && ps ? 1 : 0) + (cp && cs ? 1 : 0), 0, 'The best run pays more of the same price. With the cap enforced, a strong link needs ' + sig(B.pairs.pairs_for_80pct, 3)
        + ' pairs for 80% of its positive credit (' + sig(ps.pairs_for_80pct, 3) + ' with standardising alone) and credits cancel more (' + B.pairs.cancellation.toFixed(2) + ' against ' + ps.cancellation.toFixed(2) + ').'
        + (B.cards && cs ? ' Its neurons are about as token-specific as the others by the same crude measure (most common token: ' + pct(B.cards.top_token_share_median, 1) + ' of the strongest firings; one-word neurons: '
          + pct(B.cards.one_word_share, 1) + '), but the 40 largest pairs carry only ' + pct(B.cards.top40_pair_share, 0) + ' of a typical score\u2019s positive credit.' : '')
        + (frB && frC ? ' It remembers its training text about as much as the matched run without a second pass: ' + mem(frB) + ' lower on text it trained on, against ' + mem(frC) + '.'
          : B.seen && B.seen.length ? ' On text it trained on, its two KLs are ' + gap('kl_attn_pattern') + ' and ' + gap('kl_next_token') + ' lower than on held-out text.' : '')
        + ' A neuron is also harder to explain: whether it fires now depends on which of the other ' + (perHead - 1) + ' neurons of its head fired first, not on one reading of the word alone. Whether these neurons still mean one thing each has not been checked beyond a handful of cards.'
        + (B.firing ? ' As trained, ' + pct(B.firing.query.over_cap, 0) + ' of its query neurons and ' + pct(B.firing.key.over_cap, 0) + ' of its key neurons fire slightly over the cap (the largest at '
          + pct(Math.max(B.firing.query.max, B.firing.key.max), 1) + '), which is why its numbers are quoted after trimming.' : ''));
    }
    items.push('One seed for every run in this section. Two seeds of the plain method differ by about 1%.');
    open.append(...items.map((t) => el('p', { text: t })));
  })();

  // ---------- one head's wiring: mean credit of every (query neuron, key neuron) pair ---------
  function wiringFigure(parent) {
    const heads = Object.keys((X && X.wiring) || {}).map(Number).sort((a, b) => a - b);
    if (!heads.length) return;
    let cur = heads[0], grid = null, pick = null, strongest = [];
    const decode = (b64) => { const bin = atob(b64), a = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) a[i] = bin.charCodeAt(i); return a; };
    const value = (w, v) => w.scale * (v / 255) * (v / 255);   // undo the square-root coding
    const labelsOf = (side, head, idx) => (((X.labels || {})[side] || {})[String(head)] || [])[idx] || [];
    const canvas = el('canvas', { tabindex: 0, role: 'img' });
    const mark = el('div', { class: 'wire-mark' });
    const read = el('div', { class: 'wire-read' });
    const seg = el('span', { class: 'seg', role: 'group', 'aria-label': 'Head' });
    const tbl = el('div', { class: 'tablewrap', style: 'display:none' });
    const body = el('div', { class: 'wire-grid' }, el('div', null, el('div', { class: 'wire-box' }, canvas, mark),
      el('div', { class: 'wire-axis' }, el('span', { text: 'key neuron 0' }), el('span', { text: 'key neurons, left to right \u2192' }), el('span', { text: '255' }))), read);
    const btn = el('button', { type: 'button', class: 'tbtn', 'aria-pressed': 'false', text: 'Table' });
    btn.addEventListener('click', () => { const on = btn.getAttribute('aria-pressed') !== 'true'; btn.setAttribute('aria-pressed', String(on)); body.style.display = on ? 'none' : ''; tbl.style.display = on ? '' : 'none'; });
    parent.append(el('div', { class: 'fig wide', id: 'wiring' }, el('div', { class: 'fig-head' }, el('div', null, el('h3', { text: 'One head\u2019s wiring' }),
      el('p', { class: 'note', text: 'Each dot is one pair: a query neuron (row) with a key neuron (column). Darker means the pair carries more of the head\u2019s scores on average. A clean diagonal would mean every query neuron has one partner.' })), btn),
      el('div', { class: 'controls', style: 'margin:8px 0 0' }, el('span', { class: 'label', text: 'Head' }), seg), body, tbl));

    function paint() {
      const w = X.wiring[cur], n = w.n, ctx = canvas.getContext('2d');
      canvas.width = n; canvas.height = n;
      const ink = getComputedStyle(document.documentElement).getPropertyValue('--ink').trim().replace('#', '');
      const rgb = [0, 2, 4].map((k) => parseInt(ink.substr(k, 2), 16));
      const img = ctx.createImageData(n, n);
      for (let k = 0; k < n * n; k++) { img.data[4 * k] = rgb[0]; img.data[4 * k + 1] = rgb[1]; img.data[4 * k + 2] = rgb[2]; img.data[4 * k + 3] = grid[k]; }
      ctx.putImageData(img, 0, 0);
      canvas.setAttribute('aria-label', 'Mean credit of each query and key neuron pair in head ' + cur + '. ' + pct(w.diag_share, 0) + ' lies on the diagonal.');
    }
    function show(r, c) {
      const w = X.wiring[cur], n = w.n, khead = headInfo(cur).k_head, v = value(w, grid[r * n + c]);
      pick = [r, c];
      mark.style.left = ((c + 0.5) / n * 100) + '%'; mark.style.top = ((r + 0.5) / n * 100) + '%';
      const toks = (side, head, idx) => { const l = labelsOf(side, head, idx); return l.length ? l.map((t) => el('span', { class: 't', text: chipTok(t) })) : [el('span', { text: 'no label exported' })]; };
      read.replaceChildren(el('h3', { text: 'Head ' + cur }),
        el('div', { class: 'big', text: pct(w.diag_share, 0) }),
        el('p', { class: 'note', text: 'of this head\u2019s average credit sits on same-numbered pairs, from ' + w.cells.toLocaleString('en-US') + ' scores (each word\u2019s top key, not counting the first token).' }),
        el('p', { class: 'pair', style: 'margin-top:18px' }, 'Q' + r + ' \u00d7 K' + c),
        el('p', { class: 'note', text: 'mean credit ' + sig(v, 2) + ' per score' + (r === c ? ' \u00b7 same-numbered pair' : '') }),
        el('dl', null, el('dt', { text: 'Q' + r + ' fires on' }), el('dd', null, toks('q', cur, r)), el('dt', { text: 'K' + c + ' fires on' }), el('dd', null, toks('k', khead, c))),
        el('h3', { text: 'Strongest pairs in this head', style: 'margin-top:22px' }),
        el('ul', { class: 'rows' }, strongest.map((p) => el('li', null, el('button', { type: 'button', class: 'row', style: 'grid-template-columns:minmax(118px,auto) 1fr 52px',
          'aria-pressed': String(p[0] === r && p[1] === c), onclick: () => show(p[0], p[1]) },
          el('span', { class: 'who' }, el('span', { class: 'dotq' }), 'Q' + p[0], el('i', { text: '\u00d7' }), el('span', { class: 'dotk' }), 'K' + p[1]),
          el('span', { class: 'note', style: 'white-space:nowrap;overflow:hidden;text-overflow:ellipsis', text: labelsOf('q', cur, p[0]).map(chipTok).join(' ') + '  \u2192  ' + labelsOf('k', khead, p[1]).map(chipTok).join(' ') }),
          el('span', { class: 'amt', text: sig(p[2], 2) }))))));
    }
    function strongestNear(r, c, rad) {
      const n = X.wiring[cur].n; let best = [r, c], bv = -1;
      for (let a = Math.max(0, r - rad); a <= Math.min(n - 1, r + rad); a++) for (let b = Math.max(0, c - rad); b <= Math.min(n - 1, c + rad); b++) if (grid[a * n + b] > bv) { bv = grid[a * n + b]; best = [a, b]; }
      return best;
    }
    function topPairs(k) {
      const w = X.wiring[cur], n = w.n, idx = Array.from(grid.keys()).sort((a, b) => grid[b] - grid[a]).slice(0, k), khead = headInfo(cur).k_head;
      return idx.map((i) => { const r = Math.floor(i / n), c = i % n; return ['Q' + r, labelsOf('q', cur, r).map(chipTok).join('  '), 'K' + c, labelsOf('k', khead, c).map(chipTok).join('  '), sig(value(w, grid[i]), 2)]; });
    }
    function setHead(h) {
      cur = h; grid = decode(X.wiring[cur].data);
      seg.replaceChildren(...heads.map((x) => el('button', { type: 'button', 'aria-pressed': String(x === cur), onclick: () => setHead(x) }, 'H' + x)));
      paint();
      const n = X.wiring[cur].n; let bi = 0; for (let i = 1; i < grid.length; i++) if (grid[i] > grid[bi]) bi = i;
      strongest = Array.from(grid.keys()).sort((a, b) => grid[b] - grid[a]).slice(0, 8).map((i) => [Math.floor(i / n), i % n, value(X.wiring[cur], grid[i])]);
      show(Math.floor(bi / n), bi % n);
      tbl.replaceChildren(makeTable(['query neuron', 'fires on', 'key neuron', 'fires on', 'mean credit'], topPairs(25)));
    }
    canvas.addEventListener('pointermove', (ev) => {
      const b = canvas.getBoundingClientRect(), n = X.wiring[cur].n;
      const p = strongestNear(Math.min(n - 1, Math.floor((ev.clientY - b.top) / b.height * n)), Math.min(n - 1, Math.floor((ev.clientX - b.left) / b.width * n)), 3);
      show(p[0], p[1]);
    });
    canvas.addEventListener('keydown', (ev) => {
      const d = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[ev.key];
      if (!d || !pick) return;
      ev.preventDefault();
      const n = X.wiring[cur].n;
      show(Math.max(0, Math.min(n - 1, pick[0] + d[0])), Math.max(0, Math.min(n - 1, pick[1] + d[1])));
    });
    if (window.matchMedia) window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', paint);
    setHead(cur);
  }

  // ---------- sparsity --------------------------------------------------------------------
  (function sparsity() {
    const figs = $('#sp-figs'), text = $('#sp-text');
    if (!X) { text.textContent = 'These charts need an exported run.'; figs.append(el('p', { class: 'empty', text: 'No explorer.json yet.' })); return; }
    const ps = X.pair_share, n = X.meta.neurons;
    const qa = X.heads.reduce((a, h) => a + h.q_active, 0) / X.heads.length, ka = X.heads.reduce((a, h) => a + h.k_active, 0) / X.heads.length;
    const at = (k) => { const i = ps.k.indexOf(k); return i >= 0 ? ps.median[i] : null; };
    text.textContent = 'On average ' + sig(qa) + ' of a head\u2019s ' + n + ' query neurons and ' + sig(ka) + ' of its key neurons fire on a word, so a score has about '
      + Math.round(qa * ka) + ' active pairs out of ' + (n * n).toLocaleString('en-US') + '. How concentrated is it within those? For the earlier word a word attends to most, the largest pair carries '
      + pct(at(1), 0) + ' of the positive total in the median case, the top five carry ' + pct(at(5), 0) + ' and the top forty ' + pct(at(40), 0) + '.'
      + (ps.same_index_median !== undefined ? ' Training starts with query neuron a lined up with key neuron a. After training, ' + pct(ps.same_index_median, 0)
        + ' of the positive credit in the median score still sits on those same-numbered pairs.' : '')
      + (ps.first_token_share !== undefined ? ' These numbers leave out the document\u2019s first token, which gets the single largest weight in ' + pct(ps.first_token_share, 0) + ' of rows: most heads rest their attention there when they have nothing to look for.' : '');
    figure(figs, { title: 'How much of a score the top pairs carry', wide: true,
      note: 'Share of the positive credit held by the k largest pairs, over ' + ps.cells.toLocaleString('en-US') + ' scores (each word\u2019s most-attended key, not counting the first token). Line: median. Band: 10th to 90th percentile.' },
      (plot, W) => lineChart(plot, W, { series: [{ name: 'median', color: 'var(--s1)', pts: ps.k.map((k, i) => [k, ps.median[i]]) }],
        band: { lo: ps.k.map((k, i) => [k, ps.p10[i]]), hi: ps.k.map((k, i) => [k, ps.p90[i]]), color: 'var(--s1)', name: '10th to 90th pct' },
        xLog: true, xTicks: ps.k, xLabel: 'number of pairs kept (largest first)', yLabel: 'share of positive credit', yFmt: (v) => Math.round(100 * v) + '%', tipFmt: (v) => pct(v, 0),
        tipHead: (v) => 'top ' + v + (v === 1 ? ' pair' : ' pairs'), yMax: 1, aria: 'Share of positive credit against number of pairs', height: 300 }),
      { cols: ['pairs kept', '10th pct', 'median', '90th pct'], rows: ps.k.map((k, i) => [String(k), pct(ps.p10[i], 0), pct(ps.median[i], 0), pct(ps.p90[i], 0)]) });
    if (X.heads.some((h) => h.same_index_share !== undefined && h.same_index_share !== null)) {
      figure(figs, { title: 'Credit on same-numbered pairs, by head', wide: true,
        note: 'Median share of a score’s positive credit carried by pairs of query neuron a with key neuron a. 100% would mean each query neuron talks to exactly one key neuron.' },
        (plot, W) => columnChart(plot, W, { bars: X.heads.map((h) => ({ label: 'Head ' + h.head, axis: 'H' + h.head, value: h.same_index_share || 0, color: 'var(--s1)',
          tip: [{ name: 'same-numbered pairs', value: pct(h.same_index_share, 0) }, { name: 'pairs for 90% of credit', value: String(h.pairs_for_90) }] })),
          yLabel: 'share of positive credit', yFmt: pctTick, aria: 'Share of credit on same-numbered pairs for each head', height: 230 }),
        { cols: ['head', 'credit on same-numbered pairs', 'pairs needed for 90% of credit'], rows: X.heads.map((h) => ['H' + h.head, pct(h.same_index_share, 0), String(h.pairs_for_90)]) });
    }
    wiringFigure(figs);
    const cap = X.meta.rate_cap;
    const hist = (side, name, color) => {
      // half-percent bins up to a multiple of 2%, so every labelled tick is an exact bin edge
      const flat = X.rates[side].flat(), top = Math.ceil(Math.max(cap * 1.6, Math.min(0.2, Math.max(...flat))) / 0.02 - 1e-9) * 0.02, nb = Math.round(top / 0.005), bins = new Array(nb).fill(0);
      flat.forEach((r) => { bins[Math.min(nb - 1, Math.floor(r / top * nb))]++; });
      const dead = flat.filter((r) => r === 0).length;
      figure(figs, { title: name + ': how often each neuron fires', note: flat.length.toLocaleString('en-US') + ' neurons. ' + dead + ' never fired on the scanned text. The cap is a soft penalty, so some neurons sit above it.' },
        (plot, W) => columnChart(plot, W, { bars: bins.map((c, i) => ({ label: pct(i * top / nb, 1) + ' to ' + pct((i + 1) * top / nb, 1), axis: pct(i * top / nb, 0), value: c, color: color,
          tip: [{ name: 'neurons', value: String(c) }] })), labelEvery: nb > 28 ? 8 : 4, edgeTicks: true, yLabel: 'neurons', xLabel: 'share of words the neuron fires on',
          vrefsAt: [{ at: cap / top * nb, label: 'cap ' + pct(cap, 0) }], aria: name + ' firing-rate histogram', height: 250 }),
        { cols: ['firing rate', 'neurons'], rows: bins.map((c, i) => [pct(i * top / nb, 1) + ' to ' + pct((i + 1) * top / nb, 1), String(c)]) });
    };
    hist('q', 'Query neurons', 'var(--query)');
    hist('k', 'Key neurons', 'var(--key)');
  })();

  // ---------- neuron browser ---------------------------------------------------------------
  (function gallery() {
    const sec = $('#gallery');
    if (!sec) return;
    const keys = X && X.neurons ? Object.keys(X.neurons) : [];
    if (!keys.length) { sec.style.display = 'none'; return; }
    const groups = new Map();                                   // "q:4" -> neuron numbers that have a card
    keys.forEach((k) => { const a = k.split(':'), g = a[0] + ':' + a[1]; if (!groups.has(g)) groups.set(g, []); groups.get(g).push(Number(a[2])); });
    const names = Array.from(groups.keys()).sort((a, b) => (a[0] === b[0] ? Number(a.slice(2)) - Number(b.slice(2)) : (a[0] === 'q' ? -1 : 1)));
    const focus = (g, i) => { const n = X.neurons[g + ':' + i]; return n.top_tokens && n.top_tokens.length ? n.top_tokens[0][1] : 0; };
    const ORDERS = [['number', 'by number', (g) => (a, b) => a - b], ['focus', 'one-token neurons first', (g) => (a, b) => focus(g, b) - focus(g, a)],
      ['broad', 'broadest first', (g) => (a, b) => focus(g, a) - focus(g, b)]];
    const STEP = 8, G = { g: names[0], order: 'number', shown: STEP };
    const shares = keys.map((k) => { const t = X.neurons[k].top_tokens; return t && t.length ? t[0][1] : 0; }).sort((a, b) => a - b);
    const med = shares[Math.floor(shares.length / 2)], n = (X.meta && X.meta.neurons) || 256;
    $('#gal-text').textContent = 'The ledger shows two neurons at a time. Here are all ' + keys.length.toLocaleString('en-US') + ' that carried one of the largest entries in the passages above, '
      + pct(keys.length / (n * names.length), 0) + ' of the neurons in these heads. Each card lists a neuron\u2019s five strongest firings in ' + tokCount(X.meta.corpus_tokens)
      + ' tokens of training text. Strong firings flatter a neuron, and weaker ones are often on different text. For half of these neurons the single most common token accounts for under '
      + pct(med, 0) + ' of the 200 strongest firings, so most are not one-word detectors. The two orderings put the tidiest and the hardest to describe first.';
    const render = () => {
      const side = G.g[0], head = Number(G.g.slice(2));
      const list = groups.get(G.g).slice().sort(ORDERS.find((o) => o[0] === G.order)[2](G.g));
      $('#gal-heads').replaceChildren(...names.map((g) => el('button', { type: 'button', 'aria-pressed': String(g === G.g),
        onclick: () => { G.g = g; G.shown = STEP; render(); } }, (g[0] === 'q' ? 'Query head ' : 'Key head ') + g.slice(2), el('small', { text: String(groups.get(g).length) }))));
      $('#gal-order').replaceChildren(...ORDERS.map((o) => el('button', { type: 'button', 'aria-pressed': String(o[0] === G.order),
        onclick: () => { G.order = o[0]; G.shown = STEP; render(); } }, o[1])));
      $('#gal-grid').replaceChildren(...list.slice(0, G.shown).map((i) => neuronCard(side, head, i)));
      const more = $('#gal-more'), left = list.length - G.shown;
      more.style.display = left > 0 ? '' : 'none';
      more.textContent = 'Show ' + Math.min(STEP, left) + ' more';
      more.onclick = () => { G.shown += STEP; render(); };
      $('#gal-count').textContent = Math.min(G.shown, list.length) + ' of ' + list.length + ' shown';
    };
    render();
  })();

  // ---------- cost ------------------------------------------------------------------------
  (function cost() {
    // a run still in training has only a half-way number, so it is listed in the table but kept off the charts
    const finished = (r) => last(r.evals).train_tokens >= 0.99 * (r.args.tokens || 0);
    const listed = (D.runs.cost || []).filter((r) => r.param_budget && r.evals.length);
    const figs = $('#cost-figs'), text = $('#cost-text'), allRuns = listed.filter(finished);
    const runs = allRuns.filter((r) => !r.repeat_of), repeats = allRuns.filter((r) => r.repeat_of && allRuns.some((o) => o.label === r.repeat_of));
    const C = D.controls || null;
    const base = mainRun && mainRun.param_budget ? mainRun.param_budget : (runs[0] ? runs[0].param_budget : null);
    const PH0 = D.posthoc && D.posthoc.rows && D.posthoc.rows.length ? D.posthoc : null;
    let cutText = '';
    if (PH0) {
      const b = PH0.rows.find((r) => r.kind === 'baseline');
      const small = PH0.rows.filter((r) => r.kind === 'rank_input' && r.pct_native <= 100).sort((x, y) => y.pct_native - x.pct_native)[0];
      const ks = PH0.rows.filter((r) => r.kind === 'keep_size').sort((x, y) => y.pct_native - x.pct_native)[0];
      const rest = X && X.heads && X.heads.length ? X.heads.reduce((a, h) => a + h.first_token_mass, 0) / X.heads.length : null;
      cutText = ' The second set of charts takes the finished layer and cuts it with nothing retrained, which is the worst case for each cut.'
        + (b && small ? ' Making each head read its input through ' + small.rank + ' numbers brings the layer to ' + pct(small.pct_native / 100, 0) + ' of the original size and moves next-token KL from ' + klf(b.kl_next_token) + ' to ' + klf(small.kl_next_token) + '.' : '')
        + (b && ks ? ' Removing neurons costs far more: dropping the ' + (b.neurons_per_head - ks.neurons_per_head) + ' that add least per head takes attention-pattern KL from ' + klf(b.kl_attn_pattern) + ' to ' + klf(ks.kl_attn_pattern)
          + ', worse than dropping neurons at random. A side check on training text traces this to one vector, the key for the first token'
          + (rest ? ', where these heads rest ' + pct(rest, 0) + ' of their attention' : '') + ': putting that one key back undoes most of the damage.' : '');
    }
    // the smallest design that no other design beats on both size and attention-pattern KL
    const akl = (r) => last(r.evals).kl_attn_pattern;
    // how many neurons fire per word decides a lot by itself, so designs that fire many more than the first run are set apart
    const act = (r) => { const e = last(r.evals); return (e.q_neurons_active_per_token + e.k_neurons_active_per_token) / 2; };
    const act0 = runs[0] ? act(runs[0]) : 0;
    const dense = (r) => act0 > 0 && act(r) > 1.4 * act0;
    const like = runs.filter((r) => !dense(r) && !r.control), denseRuns = runs.filter(dense);   // controls test a reading; they are not designs on offer
    const front = like.filter((r) => !like.some((o) => o !== r && o.param_budget <= r.param_budget && akl(o) <= akl(r) && (o.param_budget < r.param_budget || akl(o) < akl(r))))
      .sort((a, b) => a.param_budget - b.param_budget);
    const full = like.slice().sort((a, b) => b.param_budget - a.param_budget)[0];
    const denseText = denseRuns.length ? ' Orange points are designs in which about ' + sig(denseRuns.reduce((a, r) => a + act(r), 0) / denseRuns.length, 2) + ' neurons fire per word, against about ' + sig(act0, 2)
      + ' in the rest. Firing more neurons improves the copy by itself, so they are not a like-for-like comparison and are left out of the best trade-offs.' : '';
    const lead = front.length && full && front[0] !== full
      ? ' The smallest design that nothing else beats is the ' + label(front[0]) + ': it stores ' + pct(front[0].param_budget, 0) + ' of the original size and reaches an attention-pattern KL of ' + klf(akl(front[0]))
        + ' after ' + sig(last(front[0].evals).train_tokens / 1e6, 2) + 'M training tokens, against ' + klf(akl(full)) + ' for the full design on the same budget.' : '';
    // how far a second seed of the same design lands from the first: the size of gap that means nothing
    const spread = repeats.map((r) => Math.abs(akl(r) / akl(allRuns.find((o) => o.label === r.repeat_of)) - 1));
    const noise = spread.length ? ' Rings are second-seed repeats of ' + (spread.length === 1 ? 'one design' : spread.length + ' designs') + '. They land within ' + pct(Math.max(...spread), Math.max(...spread) < 0.0095 ? 1 : 0)
      + ' of the first seed on attention-pattern KL, so gaps smaller than that between designs mean nothing.' : ' These are single runs, so small gaps between designs mean little.';
    // the same design in a short run and in a full-length one: does the short-run ranking hold up?
    const shortOf = (r) => allRuns.find((o) => o.args.variant === r.args.variant && o.param_budget === r.param_budget && o.args.seed === r.args.seed && o.args.lr === r.args.lr
      && o.args.rate_cap === r.args.rate_cap && last(o.evals).train_tokens < 0.5 * last(r.evals).train_tokens);
    const cf = (D.runs.cost_full || []).filter((r) => r.param_budget && r.evals.length && last(r.evals).train_tokens >= 0.99 * (r.args.tokens || Infinity));
    let fullText = '';
    if (cf.length > 1 && shortOf(cf[0]) && shortOf(cf[1])) {
      const gapFull = akl(cf[1]) / akl(cf[0]) - 1, gapShort = akl(shortOf(cf[1])) / akl(shortOf(cf[0])) - 1;
      fullText = ' Those are short runs, and the picture ' + (gapFull > 1.2 * gapShort ? 'gets worse' : gapFull < 0.8 * gapShort ? 'gets better' : 'stays about the same') + ' with more training: after the full '
        + tokCount(cf[0].args.tokens) + ' tokens the ' + label(cf[1]) + ' design is ' + pct(gapFull, 0) + ' worse than the full design on attention-pattern KL, against ' + pct(gapShort, 0)
        + ' worse in the short runs. The full-budget charts below show what happened.';
    }
    text.textContent = (base ? 'The 256-neuron layer stores ' + pct(base, 1) + ' as many numbers as the query and key matrices it replaces, almost all of it in the weights each neuron uses to read the 2,048-wide residual stream. ' : '')
      + (runs.length > 1 ? 'In the first two charts each point is a different design trained from the start on the same data for the same number of tokens. Down and to the left is better.' + lead + denseText + fullText + noise
        : 'Cheaper designs have not been trained yet; this section fills in as those runs finish.');
    if (cutText) text.after(el('p', { text: cutText.trim() }));
    if (!runs.length) { figs.append(el('p', { class: 'empty', text: 'No cost runs yet.' })); $('#cost-table').append(el('p', { class: 'empty', text: 'No runs yet.' })); return; }
    const mk = (key, title) => {
      const pts = runs.map((r) => { const e = last(r.evals); return { x: 100 * r.param_budget, y: e[key], label: label(r), dense: dense(r), control: !!r.control,
        tip: [{ name: 'parameters', value: pct(r.param_budget, 1) + ' of native' }, { name: 'attention-pattern KL', value: klf(e.kl_attn_pattern) }, { name: 'next-token KL', value: klf(e.kl_next_token) },
          { name: 'neurons firing per word', value: sig(act(r), 3) }] }; });
      const likePts = pts.filter((p) => !p.dense && !p.control);
      pts.forEach((p) => { p.color = p.dense ? 'var(--s2)' : p.control ? 'var(--muted-mark)' : likePts.some((o) => o !== p && o.x <= p.x && o.y <= p.y && (o.x < p.x || o.y < p.y)) ? 'var(--muted-mark)' : 'var(--s1)'; });
      // with many designs, name only the best trade-offs, the largest design and the denser ones; the rest are named on hover and in the table
      const biggest = likePts.slice().sort((a, b) => b.x - a.x)[0];
      if (pts.length > 7) pts.forEach((p) => { if ((p.color === 'var(--muted-mark)' || p.control) && p !== biggest) { p.name = p.label; p.label = ''; } });
      const tablePts = pts.slice();
      repeats.forEach((r) => { const e = last(r.evals); pts.push({ x: 100 * r.param_budget, y: e[key], label: '', name: label(r), hollow: true, color: 'var(--ink-2)',
        tip: [{ name: 'repeats', value: r.repeat_of }, { name: 'attention-pattern KL', value: klf(e.kl_attn_pattern) }, { name: 'next-token KL', value: klf(e.kl_next_token) }] }); });
      figure(figs, { title: title, note: 'Blue: no other variant is both smaller and closer to the original.' + (pts.length > tablePts.length || tablePts.some((p) => !p.label) ? ' Unnamed points are named on hover and in the table.' : ''),
        legend: [{ name: 'best trade-offs', color: 'var(--s1)', box: true }, { name: 'beaten by another variant', color: 'var(--muted-mark)', box: true }]
          .concat(pts.some((p) => p.dense) ? [{ name: 'more neurons firing per word: not like-for-like', color: 'var(--s2)', box: true }] : [])
          .concat(repeats.length ? [{ name: 'same design, second seed', color: 'var(--ink-2)', ring: true }] : []) },
        (plot, W) => scatterChart(plot, W, { pts: pts, yLog: true, height: 380, xLabel: 'neuron parameters (% of the original query and key weights)', yLabel: 'nats, log scale',
          xFmt: (v) => Math.round(v) + '%', vrefs: [{ value: 100, label: 'original size' }], aria: title }),
        { cols: ['variant', 'parameters', title, 'neurons firing per word'], rows: pts.map((p) => [p.name || p.label, sig(p.x, 4) + '%', sig(p.y), p.tip[3] ? p.tip[3].value : '']) });
    };
    mk('kl_attn_pattern', 'Size against attention-pattern KL');
    mk('kl_next_token', 'Size against next-token KL');
    // the same runs placed by how many neurons fire per word. Runs that share a reader form one line,
    // whether they differ in neuron count or in firing cap
    const FAMS = [{ name: 'full reader', color: 'var(--s1)', test: (v) => /^(baseline|n\d+)$/.test(v) },
      { name: 'frozen rank-64 reader', color: 'var(--s2)', test: (v) => /^(n\d+_)?r64_frozenP$/.test(v) },
      { name: 'frozen rank-32 reader', color: 'var(--s3)', test: (v) => /^(n\d+_)?r32_frozenP$/.test(v) }];
    const sameSetup = (r) => runs[0] && r.args.lr === runs[0].args.lr && last(r.evals).train_tokens === last(runs[0].evals).train_tokens;
    const fams = FAMS.map((f) => Object.assign({}, f, { runs: runs.filter((r) => sameSetup(r) && f.test(r.args.variant || '')).sort((a, b) => act(a) - act(b)) })).filter((f) => f.runs.length > 1);
    if (fams.length > 1 && fams[0].name === 'full reader' && fams[0].runs.length > 2) {
      const inFam = new Set(fams.flatMap((f) => f.runs));
      const others = runs.filter((r) => sameSetup(r) && !inFam.has(r));
      const what = (r) => (r.args.neurons_per_head || 256) + ' neurons, ' + String(Number((100 * r.args.rate_cap).toFixed(1))) + '% cap';
      const sizes = (f) => { const b = Array.from(new Set(f.runs.slice().sort((x, y) => x.param_budget - y.param_budget).map((r) => pct(r.param_budget, 0)))); return b.length === 1 ? b[0] + ' of original size' : b[0] + ' to ' + last(b) + ' of original size'; };
      // a family's line read off at some firing count, straight between neighbours on the log-log chart
      const at = (f, x, key) => { for (let i = 1; i < f.runs.length; i++) { const a = f.runs[i - 1], b = f.runs[i];
        if (act(a) <= x && x <= act(b)) { const u = Math.log(x / act(a)) / Math.log(act(b) / act(a)); return Math.exp(Math.log(last(a.evals)[key]) + u * (Math.log(last(b.evals)[key]) - Math.log(last(a.evals)[key]))); } } return null; };
      const F0 = fams[0], F1 = fams[1];
      const over = F1.runs.map((r) => { const y0 = at(F0, act(r), 'kl_attn_pattern'); return y0 ? akl(r) / y0 - 1 : null; }).filter((v) => v !== null);
      const lo = F0.runs[0], hi = last(F0.runs);
      const perDouble = Math.pow(akl(hi) / akl(lo), Math.log(2) / Math.log(act(hi) / act(lo)));
      const note = 'The same short runs as above, placed by how many of a head\u2019s neurons fire on a word, not by size. Both axes are logarithmic. Runs that share a reader fall close to one line, whether they got their firing count from fewer neurons, more neurons or a different firing cap: for the full reader that covers '
        + Array.from(new Set(F0.runs.map((r) => (r.args.neurons_per_head || 256)))).sort((x, y) => x - y).join(', ') + ' neurons per head and caps from ' + pct(Math.min(...F0.runs.map((r) => r.args.rate_cap)), 0) + ' to ' + pct(Math.max(...F0.runs.map((r) => r.args.rate_cap)), 0)
        + '. So the number of neurons matters little by itself; what matters is how many fire. Along the full reader\u2019s line, firing twice as many neurons lowers attention-pattern KL by about ' + pct(1 - perDouble, 0) + '.'
        + (over.length ? ' The ' + F1.name + ' sits ' + pct(Math.min(...over), 0) + (Math.max(...over) - Math.min(...over) > 0.015 ? ' to ' + pct(Math.max(...over), 0) : '') + ' above that line at the same firing count, at ' + sizes(F1).replace(' of original size', '') + ' of the size.' : '')
        + ' So a smaller layer can be had at the same fidelity by letting more neurons fire, and each score is then a longer list of pairs.';
      const tipOf = (r) => { const e = last(r.evals); return [{ name: 'neurons firing per word', value: sig(act(r), 3) }, { name: 'size', value: pct(r.param_budget, 1) + ' of original' },
        { name: 'attention-pattern KL', value: klf(e.kl_attn_pattern) }, { name: 'next-token KL', value: klf(e.kl_next_token) }]; };
      // only the first family's points are named on the chart; the rest are named by the legend, on hover and in the table
      const ptsFor = (key) => fams.flatMap((f, fi) => f.runs.map((r, i) => ({ x: act(r), y: last(r.evals)[key], color: f.color, label: fi === 0 ? what(r) : '',
        name: f.name + ': ' + what(r), fam: f.name, run: r, tip: tipOf(r) })))
        .concat(others.map((r) => ({ x: act(r), y: last(r.evals)[key], color: 'var(--muted-mark)', label: '', name: label(r), fam: 'other design', run: r, tip: tipOf(r) })));
      const KEYS2 = [['kl_attn_pattern', 'attention-pattern KL'], ['kl_next_token', 'next-token KL']];
      const tablePts = ptsFor('kl_attn_pattern').sort((x, y) => (x.fam < y.fam ? -1 : x.fam > y.fam ? 1 : x.x - y.x));
      figure(figs, { title: 'Fidelity against how many neurons fire', wide: true, note: note,
        legend: fams.map((f) => ({ name: f.name + ' (' + sizes(f) + ')', color: f.color })).concat(others.length ? [{ name: 'other designs', color: 'var(--muted-mark)', box: true }] : []) },
        (plot, W) => {
          const n = W > 640 ? 2 : 1, gap = 24, w = Math.floor((W - gap * (n - 1)) / n);
          const row = el('div', { style: 'display:flex;flex-wrap:wrap;gap:' + gap + 'px' });
          plot.replaceChildren(row);
          KEYS2.forEach((kt) => {
            const sub = el('div', { class: 'plot', style: 'width:' + w + 'px' });
            row.append(sub);
            scatterChart(sub, w, { pts: ptsFor(kt[0]), paths: fams.map((f) => ({ color: f.color, pts: f.runs.map((r) => [act(r), last(r.evals)[kt[0]]]) })), xLog: true, yLog: true, height: 360,
              xLabel: 'neurons firing per word, log scale', yLabel: kt[1] + ' (nats, log scale)', aria: kt[1] + ' against neurons firing per word' });
          });
        },
        { cols: ['reader', 'design', 'neurons firing per word', 'size (% of original)', 'attention-pattern KL', 'next-token KL'],
          rows: tablePts.map((q) => [q.fam, q.fam === 'other design' ? q.name : what(q.run), sig(q.x, 3), pct(q.run.param_budget, 1), klf(last(q.run.evals).kl_attn_pattern), klf(last(q.run.evals).kl_next_token)]) });
    }
    // the cheap design against the full one, both trained for the full budget
    const fullRuns = (D.runs.cost_full || []).filter((r) => r.param_budget && r.evals.length);
    if (fullRuns.length > 1) {
      const done = (r) => last(r.evals).train_tokens >= 0.99 * (r.args.tokens || Infinity);
      const nm = (r) => label(r) + ', ' + pct(r.param_budget, 0) + ' of original size' + (done(r) ? '' : r.stopped ? ' (stopped early)' : ' (still training)');
      const a = fullRuns[0], bq = fullRuns[1], ea = last(a.evals), eb = last(bq.evals);
      const bothDone = done(a) && done(bq);
      // where the learning rate leaves its peak (train.py holds it flat, then lowers it over the last quarter)
      const cool = a.cooldown_from ? a.cooldown_from / 1e6 : null;
      const coolRef = cool ? [{ value: cool, label: 'learning rate starts to fall', side: 'left' }] : [];
      const verdict = bothDone
        ? 'At the end the ' + label(bq) + ' design is ' + pct(Math.abs(eb.kl_attn_pattern / ea.kl_attn_pattern - 1), 0) + (eb.kl_attn_pattern >= ea.kl_attn_pattern ? ' worse' : ' better') + ' on attention-pattern KL and '
          + pct(Math.abs(eb.kl_next_token / ea.kl_next_token - 1), 0) + (eb.kl_next_token >= ea.kl_next_token ? ' worse' : ' better') + ' on next-token KL, at ' + pct(bq.param_budget / a.param_budget, 0) + ' of the size.'
        : 'One of these runs is still training, so the curves stop where it has got to.';
      // any further design in this group gets one sentence: where it is, against the full design at the same point
      const more = fullRuns.slice(2).filter((r) => !r.stopped).map((r) => {
        const ev = r.evals.filter((x) => x.train_tokens > 0 && x.kl_attn_pattern > 0), e = last(ev);
        if (!e) return '';
        const ref = a.evals.find((x) => Math.abs(x.train_tokens - e.train_tokens) < 0.02 * e.train_tokens);
        const rises = ev.filter((x, i) => i > 0 && x.kl_attn_pattern > ev[i - 1].kl_attn_pattern).length;
        return ' The ' + label(r) + ' design (' + pct(r.param_budget, 0) + ' of the original size) ' + (done(r) ? 'ends at ' : 'is still training: after ' + sig(e.train_tokens / 1e6, 2) + 'M tokens it is at ')
          + klf(e.kl_attn_pattern) + ' and ' + klf(e.kl_next_token)
          + (ref ? ', ' + pct(e.kl_attn_pattern / ref.kl_attn_pattern - 1, 0) + ' and ' + pct(e.kl_next_token / ref.kl_next_token - 1, 0) + ' above the full design' + (done(r) ? '' : ' at the same point') : '')
          + (ev.length > 2 ? (rises ? ', and it got worse at ' + rises + ' of its ' + (ev.length - 1) + ' later checks' : ', and it ' + (done(r) ? 'improved' : 'has improved') + ' at every check') : '') + '.';
      }).join('');
      // did the smaller design get worse while it trained? compare its first check with its worst later one
      const evs = bq.evals.filter((x) => x.train_tokens > 0 && x.kl_attn_pattern > 0);
      const peak = evs.slice(1).reduce((m, x) => (!m || x.kl_attn_pattern > m.kl_attn_pattern ? x : m), null);
      const rose = bothDone && peak && peak.kl_attn_pattern > 1.1 * evs[0].kl_attn_pattern;
      const quick = allRuns.find((r) => r.args.variant === bq.args.variant && r.param_budget === bq.param_budget && r.args.seed === bq.args.seed && r.args.lr === bq.args.lr
        && r.args.rate_cap === bq.args.rate_cap && last(r.evals).train_tokens < 0.5 * eb.train_tokens);
      const flat = quick && Math.abs(eb.kl_attn_pattern / last(quick.evals).kl_attn_pattern - 1) < 0.05;
      const roseText = rose
        ? ' The ' + label(bq) + ' design did not improve steadily: on held-out text its attention-pattern KL went from ' + klf(evs[0].kl_attn_pattern) + ' at ' + sig(evs[0].train_tokens / 1e6, 2) + 'M tokens up to '
          + klf(peak.kl_attn_pattern) + ' at ' + sig(peak.train_tokens / 1e6, 2) + 'M' + (cool ? ', and came back down only once the learning rate started to fall at ' + sig(cool, 2) + 'M' : '') + '.'
          + (flat ? ' It ends about where the same design ended in a run of only ' + sig(last(quick.evals).train_tokens / 1e6, 2) + 'M tokens (' + klf(last(quick.evals).kl_attn_pattern) + '), so '
            + sig(eb.train_tokens / last(quick.evals).train_tokens, 2) + ' times the training bought nothing.' : '')
        : '';
      const withTrain = fullRuns.filter((r) => r.train && r.train.length > 2), hasTrain = withTrain.includes(a) && withTrain.includes(bq);
      const sameLr = fullRuns.every((r) => r.args.lr === a.args.lr);
      const setup = (fullRuns.length === 2 ? 'The same two designs as above, each' : 'Designs from above, each') + ' trained for the full ' + tokCount(a.args.tokens || ea.train_tokens)
        + ' tokens with the same seed and data' + (sameLr ? ' and the same learning rate. ' : '. The learning rate is the default unless the name says otherwise. ');
      [['kl_attn_pattern', 'Full budget: attention-pattern KL'], ['kl_next_token', 'Full budget: next-token KL']].forEach((kt) => {
        const ser = fullRuns.map((r, i) => ({ name: nm(r), color: SER[i % SER.length], pts: r.evals.filter((x) => x[kt[0]] > 0 && x.train_tokens > 0).map((x) => [x.train_tokens / 1e6, x[kt[0]]]) })).filter((x) => x.pts.length);
        if (ser.length < 2) return;
        const xsAll = Array.from(new Set(ser.flatMap((x) => x.pts.map((p) => p[0])))).sort((p, q) => p - q);
        figure(figs, { title: kt[1], note: setup + verdict + more + (kt[0] === 'kl_attn_pattern' && !hasTrain ? roseText : ''),
          legend: ser.map((x, i) => ({ name: x.name, color: x.color, value: klf(last(fullRuns[i].evals)[kt[0]]) })) },
          (plot, W) => lineChart(plot, W, { series: ser, yLog: true, dots: true, xLabel: 'training tokens (millions)', yLabel: 'nats, log scale', vrefs: coolRef, tipHead: (v) => sig(v, 3) + 'M tokens', tipFmt: (v) => klf(v), aria: kt[1] }),
          { cols: ['training tokens (M)'].concat(ser.map((x) => x.name)), rows: xsAll.map((xv) => [sig(xv, 3)].concat(ser.map((x) => { const p = x.pts.find((q) => q[0] === xv); return p ? klf(p[1]) : ''; }))) });
      });
      // the same comparison on the batches being trained on: separates "training went wrong" from "does not carry over to new text"
      if (hasTrain) {
        const ser = withTrain.map((r) => ({ name: label(r), color: SER[fullRuns.indexOf(r) % SER.length], pts: r.train.slice(1).map((x) => [x.tokens / 1e6, x.attn_kl]) }));
        const win = (fullRuns[0].train[1].tokens - fullRuns[0].train[0].tokens) / 1e6;
        // the same design rerun at a lower learning rate, if it is among the runs
        const slow = fullRuns.find((r) => r !== bq && r.args.variant === bq.args.variant && r.param_budget === bq.param_budget && r.args.lr < bq.args.lr);
        const slowEv = slow ? slow.evals.filter((x) => x.train_tokens > 0) : [];
        const best = (evs) => evs.reduce((m, x) => (x.kl_attn_pattern < m.kl_attn_pattern ? x : m), evs[0]);
        const frac = (v) => (Math.abs(v - 1 / 3) < 0.01 ? 'a third of' : Math.abs(v - 0.5) < 0.01 ? 'half' : Math.abs(v - 0.25) < 0.01 ? 'a quarter of' : sig(v, 2) + ' times');
        const slowUp = slowEv.some((x, i) => i > 0 && x.kl_attn_pattern > 1.01 * slowEv[i - 1].kl_attn_pattern);
        const slowText = !slow ? ' A lower learning rate for this design is the next check.'
          : ' The ' + label(slow) + ' line is the same design at ' + frac(slow.args.lr / bq.args.lr) + ' the learning rate' + (done(slow) ? '' : slow.stopped ? ', ' + slow.stopped : ', still training')
            + (slowEv.length > 2 && slow.stopped ? ': on held-out text it went ' + slowEv.slice(-3).map((x) => klf(x.kl_attn_pattern)).join(', ') + ' over its last three checks. It did not break as the default-rate run did, but it stopped improving after ' + sig(best(slowEv).train_tokens / 1e6, 2) + 'M tokens, where the full design kept falling. It was stopped while its learning rate was still at its peak, so it has no end-of-schedule number.'
              : slowEv.length > 1 ? ': on held-out text it ' + (slowUp ? 'has also got worse at one check or more.' : (done(slow) ? 'fell' : 'has fallen') + ' at every check' + (done(slow) ? '.' : ' so far.')) : '.');
        const trainUp = rose && bq.train.length > 4 && Math.max(...bq.train.slice(2).map((x) => x.attn_kl)) > 1.1 * bq.train[2].attn_kl;
        figure(figs, { title: 'Full budget: attention-pattern KL on the training batches', wide: true,
          note: 'The loss the training itself sees, averaged over each ' + sig(win, 2) + 'M tokens (the first average, which is the fall from the start, is left out).' + roseText
            + (trainUp ? ' It gets worse on the training batches too. So its training went wrong while the learning rate was at its peak; it is not a case of neurons that fit the training text and fail on new text.' + slowText
              : ' If a design got worse on held-out text but not here, it would be fitting the training text too closely.'),
          legend: ser.map((x) => ({ name: x.name, color: x.color, value: klf(last(x.pts)[1]) })) },
          (plot, W) => lineChart(plot, W, { series: ser, yLog: true, xLabel: 'training tokens (millions)', yLabel: 'nats, log scale', vrefs: coolRef, tipHead: (v) => sig(v, 3) + 'M tokens', tipFmt: (v) => klf(v), aria: 'Attention-pattern KL on the training batches' }),
          { cols: ['training tokens (M, middle of the average)'].concat(ser.map((x) => x.name)), rows: ser[0].pts.map((p, j) => [sig(p[0], 3)].concat(ser.map((x) => (x.pts[j] ? klf(x.pts[j][1]) : '')))) });
      }
    }
    // what the neurons themselves were doing at each check, key side: three small charts on one shared time axis
    const inside = (D.runs.cost_full || []).filter((r) => r.param_budget && r.evals.filter((x) => x.train_tokens > 0).length > 2);
    if (inside.length > 1) {
      const ev = (r) => r.evals.filter((x) => x.train_tokens > 0);
      const cap = inside[0].args.rate_cap, cool = inside[0].cooldown_from ? inside[0].cooldown_from / 1e6 : null;
      const PANELS = [
        { key: 'k_neurons_active_per_token', name: 'key neurons firing per word', f: (v) => v, fmt: (v) => sig(v, 3) },
        { key: 'k_firing_rate_max', name: 'busiest key neuron, share of words', f: (v) => 100 * v, fmt: (v) => sig(v, 3) + '%', refs: cap ? [{ value: 100 * cap, label: 'cap ' + pct(cap, 0), below: true }] : [] },
        { key: 'k_dead_fraction', name: 'key neurons that never fire', f: (v) => 100 * v, fmt: (v) => sig(v, 3) + '%' }];
      const sm = inside[1], es = ev(sm);
      const lowAct = es.reduce((m, x) => (x.k_neurons_active_per_token < m.k_neurons_active_per_token ? x : m), es[0]);
      const hiMax = es.reduce((m, x) => (x.k_firing_rate_max > m.k_firing_rate_max ? x : m), es[0]);
      const hiDead = es.reduce((m, x) => (x.k_dead_fraction > m.k_dead_fraction ? x : m), es[0]);
      const sick = hiDead.k_dead_fraction > 0.02 || hiMax.k_firing_rate_max > 1.3 * cap;
      const mt = (x) => sig(x.train_tokens / 1e6, 2) + 'M';
      figure(figs, { title: 'Full budget: what the key neurons were doing', wide: true,
        note: 'The same runs, checked on held-out text. A healthy run keeps a steady number of neurons firing, keeps its busiest neuron near the cap and loses none.'
          + (sick ? ' In the ' + label(sm) + ' design the key neurons firing per word fell to ' + sig(lowAct.k_neurons_active_per_token, 2) + ' at ' + mt(lowAct) + ', the busiest one reached '
            + pct(hiMax.k_firing_rate_max, 1) + ' of words at ' + mt(hiMax) + ', and ' + pct(hiDead.k_dead_fraction, 1) + ' had gone silent by ' + mt(hiDead) + '; '
            + pct(last(es).k_dead_fraction, 1) + ' were still silent at the end. Query neurons moved the same way, less strongly (see the table).' : ''),
        legend: inside.map((r, i) => ({ name: label(r), color: SER[i % SER.length] })) },
        (plot, W) => {
          const n = W > 760 ? 3 : 1, gap = 20, w = Math.floor((W - gap * (n - 1)) / n);
          const row = el('div', { style: 'display:flex;flex-wrap:wrap;gap:' + gap + 'px' });
          plot.replaceChildren(row);
          PANELS.forEach((pn, pi) => {
            const sub = el('div', { class: 'plot', style: 'width:' + w + 'px' });
            row.append(sub);
            lineChart(sub, w, { series: inside.map((r, i) => ({ name: label(r), color: SER[i % SER.length], pts: ev(r).map((x) => [x.train_tokens / 1e6, pn.f(x[pn.key])]) })),
              dots: true, height: 230, xLabel: 'training tokens (millions)', yLabel: pn.name, yFmt: pn.fmt, tipFmt: pn.fmt, tipHead: (v) => sig(v, 3) + 'M tokens',
              refs: pn.refs || [], vrefs: cool ? [{ value: cool, label: pi === 0 ? 'learning rate starts to fall' : '', side: 'left' }] : [], aria: pn.name });
          });
        },
        { cols: ['training tokens (M)'].concat(inside.flatMap((r) => [label(r) + ': firing per word (Q / K)', 'busiest (Q / K)', 'never fire (Q / K)'])),
          rows: ev(inside[0]).map((x0) => [sig(x0.train_tokens / 1e6, 3)].concat(inside.flatMap((r) => { const x = ev(r).find((q) => q.train_tokens === x0.train_tokens);
            return x ? [sig(x.q_neurons_active_per_token) + ' / ' + sig(x.k_neurons_active_per_token), pct(x.q_firing_rate_max, 1) + ' / ' + pct(x.k_firing_rate_max, 1), pct(x.q_dead_fraction, 1) + ' / ' + pct(x.k_dead_fraction, 1)] : ['', '', '']; }))) });
    }
    // the shared projection of the cheap reader, head by head, at a few named points (analysis/reader_health.py)
    (D.reader_health || []).filter((x) => x.stages && x.stages.length > 1).forEach((RH) => {
      const st = RH.stages, f = st[0], e = last(st);
      const med = (a) => { const b = a.slice().sort((x, y) => x - y), h = b.length >> 1; return b.length % 2 ? b[h] : (b[h - 1] + b[h]) / 2; };
      const allV = (D.reader_health || []).flatMap((x) => x.stages.flatMap((y) => y.query.p_eff_rank.concat(y.key.p_eff_rank)));
      const yRange = padRange(Math.min(...allV), Math.max(...allV), true, 0.08);   // one scale for every such figure, so they can be compared
      const low = e.key.p_eff_rank.filter((v) => v < 5).length;
      const SIDES = [['key', 'var(--key)'], ['query', 'var(--query)']];
      figure(figs, { title: RH.title, wide: true,
        note: 'In the ' + RH.design + ' design every neuron of a head reads its input through one shared projection. This counts how many directions carry that projection\u2019s weight (its effective rank): '
          + 'many means the neurons can tell many things apart, one means they all look at the same thing. On the key side the typical head went from ' + sig(med(f.key.p_eff_rank), 2) + ' directions at the first point to '
          + sig(med(e.key.p_eff_rank), 2) + ' at the last' + (low ? ', with ' + low + ' of ' + e.key.p_eff_rank.length + ' heads under 5' : '') + '. The query side went from ' + sig(med(f.query.p_eff_rank), 2) + ' to ' + sig(med(e.query.p_eff_rank), 2)
          + '. ' + RH.caption,
        legend: SIDES.map((sd) => ({ name: sd[0] + ' side, one line per head', color: sd[1] })) },
        (plot, W) => {
          const n = W > 640 ? 2 : 1, gap = 24, w = Math.floor((W - gap * (n - 1)) / n);
          const row = el('div', { style: 'display:flex;flex-wrap:wrap;gap:' + gap + 'px' });
          plot.replaceChildren(row);
          SIDES.forEach((sd) => {
            const sub = el('div', { class: 'plot', style: 'width:' + w + 'px' });
            row.append(sub);
            slopeChart(sub, w, { stages: st.map((x) => x.label), color: sd[1], yRange: yRange, yLog: true, height: 270,
              lines: f[sd[0]].p_eff_rank.map((_, h) => ({ name: sd[0] + ' head ' + h, values: st.map((x) => x[sd[0]].p_eff_rank[h]) })),
              yLabel: sd[0] + ' side: directions in use, log scale', tipFmt: (v) => sig(v, 3), aria: 'Effective rank of the shared ' + sd[0] + ' projection per head at each point' });
          });
        },
        { cols: ['head'].concat(st.map((x) => 'directions in use: ' + x.label), ['neurons that never fire, ' + e.label]),
          rows: SIDES.flatMap((sd) => f[sd[0]].p_eff_rank.map((_, h) => [sd[0] + ' ' + h].concat(st.map((x) => sig(x[sd[0]].p_eff_rank[h], 3)), [String(e[sd[0]].dead_per_head[h])]))) });
    });
    const withParts = runs.filter((r) => r.parts).slice().sort((a, b) => b.param_budget - a.param_budget);
    if (withParts.length) {
      const PARTS = [['read', 'reading the residual stream (W, or P)', 'var(--p1)'], ['mix', 'mixing into neurons (U)', 'var(--p2)'], ['write', 'write directions (D)', 'var(--p3)']];
      figure(figs, { title: 'Where the parameters go', wide: true,
        note: 'Stored parameters of each variant as a share of the original query and key weights. Biases and gains are under 0.2% and not drawn.',
        legend: PARTS.map((p) => ({ name: p[1], color: p[2], box: true })) },
        (plot, W) => stackedRows(plot, W, { rows: withParts.map((r) => ({ label: label(r), total: 100 * r.param_budget,
          segs: PARTS.map((p) => ({ name: p[1], value: 100 * r.parts[p[0]], color: p[2] })) })),
          xLabel: 'share of the original query and key weights', xFmt: (v) => Math.round(v) + '%', tipFmt: (v) => v.toFixed(1) + '%',
          vrefs: [{ value: 100, label: 'original size' }], aria: 'Parameter breakdown of each variant', labelWidth: Math.min(190, Math.max(110, W * 0.2)) }),
        { cols: ['variant', 'reading (W or P)', 'mixing (U)', 'write directions (D)', 'total', 'trained'],
          rows: withParts.map((r) => [label(r), pct(r.parts.read, 1), pct(r.parts.mix, 1), pct(r.parts.write, 1), pct(r.param_budget, 1), pct(r.trainable, 1)]) });
    }
    const PH = D.posthoc && D.posthoc.rows && D.posthoc.rows.length ? D.posthoc : null;
    if (PH) {
      // cuts made to the finished layer with no retraining: the worst case for each cut
      const b0 = PH.rows.find((r) => r.kind === 'baseline');
      const fam = (kind) => PH.rows.filter((r) => r.kind === kind).sort((a, b) => b.pct_native - a.pct_native);
      const KIND = { baseline: 'as trained', rank_svd: 'lower-rank reader (plain)', rank_input: 'lower-rank reader', keep_size: 'fewer neurons, least useful removed',
        keep_rate: 'fewer neurons, quietest removed', keep_random: 'fewer neurons, removed at random', both: 'fewer neurons and lower-rank reader' };
      const what = (r) => (r.neurons_per_head + ' neurons, ' + (r.rank ? 'rank ' + r.rank : 'full') + ' reader');
      const mkPH = (key, title) => {
        // a cut that wrecks the layer would squash every other point flat; such points stay in the table only
        const top = key === 'kl_next_token' && C ? 2 * C.removed.kl_next_token : Infinity, off = [];
        const ser = [['rank_input', 'var(--s1)'], ['keep_size', 'var(--s2)'], ['keep_random', 'var(--muted-mark)']]
          .map((k) => ({ name: KIND[k[0]], color: k[1], pts: (b0 ? [b0] : []).concat(fam(k[0])).filter((r) => { if (r[key] > top) { off.push(what(r) + ' (' + KIND[r.kind] + '): ' + sig(r[key])); return false; } return true; })
            .map((r) => [r.pct_native, r[key]]).reverse() }))
          .filter((x) => x.pts.length > 1);
        if (!ser.length) return;
        figure(figs, { title: title, note: 'Each point is the finished ' + PH.label + ' layer with something removed and nothing retrained. Read right to left: the rightmost point is the layer as trained.'
          + (off.length ? ' Off the chart: ' + off.join('; ') + '.' : ''),
          legend: ser.map((x) => ({ name: x.name, color: x.color })) },
          (plot, W) => lineChart(plot, W, { series: ser, dots: true, yLog: true, xLabel: 'stored parameters (% of the original query and key weights)', yLabel: 'nats, log scale',
            xFmt: (v) => Math.round(v) + '%', tipHead: (v) => sig(v, 4) + '% of original size', tipFmt: (v) => klf(v), vrefs: [{ value: 100, label: 'original size' }],
            refs: key === 'kl_next_token' && C ? [{ value: C.removed.kl_next_token, label: 'attention deleted: ' + sig(C.removed.kl_next_token) }] : [], aria: title }),
          { cols: ['what was removed', 'layer after the cut', 'stored parameters', 'attention-pattern KL', 'next-token KL', 'neurons firing per word (Q / K)', 'busiest neuron (Q / K)'],
            rows: PH.rows.map((r) => [KIND[r.kind] || r.kind, what(r), pct(r.pct_native / 100, 1), klf(r.kl_attn_pattern), klf(r.kl_next_token),
              sig(r.q_neurons_active_per_token) + ' / ' + sig(r.k_neurons_active_per_token), pct(r.q_firing_rate_max, 1) + ' / ' + pct(r.k_firing_rate_max, 1)]) });
      };
      mkPH('kl_attn_pattern', 'Cutting the finished layer: attention-pattern KL');
      mkPH('kl_next_token', 'Cutting the finished layer: next-token KL');
    }
    $('#cost-table').append(makeTable(['variant', 'size (% of original)', 'tokens', 'attention KL', 'next-token KL', 'firing per word (Q / K)', 'dead (Q / K)', 'note'],
      listed.map((r) => { const e = last(r.evals); return [label(r), pct(r.param_budget, 1), tokCount(e.train_tokens), klf(e.kl_attn_pattern), klf(e.kl_next_token),
        sig(e.q_neurons_active_per_token) + ' / ' + sig(e.k_neurons_active_per_token), pct(e.q_dead_fraction, 1) + ' / ' + pct(e.k_dead_fraction, 1),
        [r.note, finished(r) ? '' : 'still training: numbers from its latest check'].filter(Boolean).join('; ')]; })));
  })();

  // ---------- limits and footer -----------------------------------------------------------
  (function limits() {
    const host = $('#limits-text');
    const items = [
      'This is one attention layer of one model. Nothing here tests other layers, or what happens when every layer is rebuilt at once.',
      'The ledger explains the rebuilt layer, which only approximates the original. The gap is the KL reported above; where a head\u2019s KL is high, its entries say less about the original model.',
      'A neuron\u2019s example text shows its strongest activations. Weaker activations of the same neuron can fire on quite different text.',
      'The optimizer here is AdamW, where the post uses its own (NorMuonH). The learning rate, loss weights, batch size and training data are this project\u2019s guesses. Differences from the post\u2019s numbers may come from any of these.'
        + (mainRun && repro.some((r) => r.args.rate_cap !== mainRun.args.rate_cap) ? ' What is known so far: the gap is not run-to-run noise, it is about the same at both firing-rate caps, and a smaller batch helped by a few percent in one short run.'
          : ' None has been tested yet.') + (closerShown ? ' One of them is now known to matter most: standardising the neurons\u2019 inputs, which these runs lack, closes most of the gap (see \u201cCan it get closer to the original?\u201d).' : ''),
    ];
    const passes = mainRun && mainRun.cache ? last(mainRun.evals).train_tokens / mainRun.cache.unique_tokens : 0;
    if (passes > 1.05) {
      items.push('Training reuses ' + tokCount(mainRun.cache.unique_tokens) + ' saved tokens for ' + sig(passes, 3) + ' passes. All evaluation is on documents left out of that set.');
    }
    const stAfter = (D.stability || []).find((x) => x.ckpt !== 'ckpt_init.pt'), stBefore = (D.stability || []).find((x) => x.ckpt === 'ckpt_init.pt');
    if (stAfter) {
      items.splice(3, 0, 'The neurons are one way to write this layer, not the only way. A second run that differs only in its random seed reaches the same accuracy, but only '
        + pct(stAfter.query, 0) + ' of this run\u2019s query neurons and ' + pct(stAfter.key, 0) + ' of its key neurons have a twin there.'
        + (stBefore ? ' Before training the two runs shared more (' + pct(stBefore.query, 0) + ' and ' + pct(stBefore.key, 0) + '), so the shared part may be left over from the common starting point and not something training found twice.' : ''));
    }
    host.append(...items.map((t) => el('p', { text: t })));
    $('#foot').append('Method from Goodfire, ', el('a', { href: 'https://www.goodfire.com/research/neuron-based-attention-might-just-work', text: 'Neuron-Based Attention Might Just Work' }),
      ' (Dec 23, 2026). This page is an independent small-scale reproduction of its Qwen3-1.7B experiment. Data: ', el('code', { text: 'analysis/export_explorer.py' }), ' and ',
      el('code', { text: 'analysis/build_explainer.py' }), '.');
  })();
})();
