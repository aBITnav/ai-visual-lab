/*
 * Copyright (c) 2018-2026 eAbhiSoft — Abhinav Jha (aBITnav)
 * Licensed under the eAbhiSoft Public License v1.0 (EASL-1.0)
 * SPDX-License-Identifier: LicenseRef-EASL-1.0
 * https://eabhisoft.github.io/eAbhiSoft/license.html
 */

/* ==========================================================================
   AI Visual Lab — Unified 5-Mode Controller
     Modes: lab | shaders | graphs | lineage | quiz
   ========================================================================== */
(() => {
  const shellEl = document.getElementById('workspaceShell');
  const modeTabsEl = document.getElementById('modeTabs');
  const toggleSidebarBtn = document.getElementById('toggleSidebarBtn');
  const searchWrapEl = document.getElementById('searchWrap');
  const searchEl = document.getElementById('sidebarSearch');
  const filtersEl = document.getElementById('sidebarFilters');
  const listEl = document.getElementById('sidebarList');

  const panes = {
    lab: document.getElementById('view-lab'),
    shaders: document.getElementById('view-shaders'),
    graphs: document.getElementById('view-graphs'),
    lineage: document.getElementById('view-lineage'),
    quiz: document.getElementById('view-quiz'),
  };

  // Lab DOM
  const modBadge = document.getElementById('modBadge');
  const modTitle = document.getElementById('modTitle');
  const simLabelEl = document.getElementById('simCanvasLabel');
  const graphLabelEl = document.getElementById('graphCanvasLabel');
  const eqEl = document.getElementById('mainEquation');
  const readoutEl = document.getElementById('liveReadout');
  const controlsEl = document.getElementById('controlsContainer');
  const metricsEl = document.getElementById('metricsStrip');
  const insightEl = document.getElementById('insightContainer');
  const modelsEl = document.getElementById('modelsContainer');
  const simCanvas = document.getElementById('simCanvas');
  const graphCanvas = document.getElementById('graphCanvas');
  const btnPlayPause = document.getElementById('btnPlayPause');
  const btnReset = document.getElementById('btnReset');
  const btnSlowMo = document.getElementById('btnSlowMo');
  const btnAutoSpin = document.getElementById('btnAutoSpin');
  const btnPrev = document.getElementById('btnPrev');
  const btnNext = document.getElementById('btnNext');
  const inspectorTabsEl = document.getElementById('inspectorTabs');

  // Shader DOM
  const webglCanvas = document.getElementById('webglCanvas');
  const shaderBadge = document.getElementById('shaderBadge');
  const shaderTitle = document.getElementById('shaderTitle');
  const shaderEq = document.getElementById('shaderEq');
  const shaderControls = document.getElementById('shaderControls');
  const shaderDesc = document.getElementById('shaderDesc');
  const shaderInsight = document.getElementById('shaderInsight');
  const shaderModels = document.getElementById('shaderModels');
  const shPlayBtn = document.getElementById('shPlayBtn');
  const shResetBtn = document.getElementById('shResetBtn');

  // Graphs, Lineage & Quiz DOM
  const genGraphsGrid = document.getElementById('genGraphsGrid');
  const lineageGrid = document.getElementById('lineageGrid');
  const qzScore = document.getElementById('qzScore');
  const qzStreak = document.getElementById('qzStreak');
  const qzResetBtn = document.getElementById('qzResetBtn');
  const quizStageCard = document.getElementById('quizStageCard');

  const GEN_NAMES = {
    1: 'Gen I · Foundations (Reg → RNN)',
    2: 'Gen II · Transformers & Attention',
    3: 'Gen III · Efficiency & Sparse',
    4: 'Gen IV · Media, RL & Reasoning',
  };

  let currentMode = 'lab';
  let genFilter = 'all';
  let playing = true;
  let slowMo = false;
  let lastTs = 0;

  let activeMod = AILab.modules.find((m) => m.id === 'ai-05') || AILab.modules[0];
  let params = {};
  let simState = {};

  let activeShader = AILab.shaders[0];
  let shaderParams = {};
  let shaderTime = 0;
  const shaderMouse = { x: 0.5, y: 0.5 };

  let genChartsMounted = false;
  const genChartState = {};

  let quizIdx = 0;
  let quizAnswered = {};
  let quizCorrect = 0;
  let quizTotal = 0;
  let quizStreak = 0;

  function setMode(mode, skipHash) {
    currentMode = mode;
    genFilter = 'all';
    searchEl.value = '';
    modeTabsEl.querySelectorAll('.mode-tab').forEach((b) => b.classList.toggle('active', b.dataset.mode === mode));
    Object.values(panes).forEach((p) => p.classList.remove('active'));
    panes[mode].classList.add('active');

    const hasSidebar = mode === 'lab' || mode === 'shaders';
    shellEl.classList.toggle('sidebar-collapsed', !hasSidebar);

    if (mode === 'lab') {
      selectModule(activeMod.id, skipHash);
    } else if (mode === 'shaders') {
      selectShader(activeShader.id, skipHash);
    } else if (mode === 'graphs') {
      if (!skipHash) window.history.replaceState(null, '', '#graphs');
      mountGenGraphs();
    } else if (mode === 'lineage') {
      if (!skipHash) window.history.replaceState(null, '', '#lineage');
      renderLineage();
    } else if (mode === 'quiz') {
      if (!skipHash) window.history.replaceState(null, '', '#quiz');
      renderQuizArena();
    }
    renderSidebarFilters();
    renderSidebarList();
  }

  function renderSidebarFilters() {
    filtersEl.innerHTML = '';
    searchWrapEl.style.display = currentMode === 'lab' ? 'block' : 'none';
    if (currentMode !== 'lab') return;
    [
      { k: 'all', l: 'All (14)' }, { k: '1', l: 'I · Classic' },
      { k: '2', l: 'II · Attn' }, { k: '3', l: 'III · Scale' }, { k: '4', l: 'IV · Frontier' },
    ].forEach((o) => {
      const b = document.createElement('button');
      b.className = 'sec-pill' + (genFilter === o.k ? ' active' : '');
      b.textContent = o.l;
      b.addEventListener('click', () => {
        genFilter = o.k;
        filtersEl.querySelectorAll('.sec-pill').forEach((p) => p.classList.remove('active'));
        b.classList.add('active');
        renderSidebarList();
      });
      filtersEl.appendChild(b);
    });
  }

  function renderSidebarList() {
    listEl.innerHTML = '';
    const q = (searchEl.value || '').trim().toLowerCase();
    if (currentMode === 'lab') {
      const grouped = { 1: [], 2: [], 3: [], 4: [] };
      for (const m of AILab.modules) {
        if (genFilter !== 'all' && String(m.gen) !== genFilter) continue;
        if (q && !(m.title.toLowerCase().includes(q) || m.keywords.toLowerCase().includes(q))) continue;
        grouped[m.gen].push(m);
      }
      for (const g of [1, 2, 3, 4]) {
        if (!grouped[g].length) continue;
        const hdr = document.createElement('div');
        hdr.className = 'nav-section-header';
        hdr.innerHTML = `<span>${GEN_NAMES[g]}</span><span>${grouped[g].length}</span>`;
        listEl.appendChild(hdr);
        grouped[g].forEach((m) => {
          const btn = document.createElement('button');
          btn.className = 'nav-item' + (activeMod && activeMod.id === m.id ? ' active' : '');
          btn.innerHTML = `<span class="nav-num">${String(m.num).padStart(2, '0')}</span><span>${m.title}</span>`;
          btn.addEventListener('click', () => { selectModule(m.id); shellEl.classList.remove('mobile-sidebar-open'); });
          listEl.appendChild(btn);
        });
      }
    } else if (currentMode === 'shaders') {
      const hdr = document.createElement('div');
      hdr.className = 'nav-section-header';
      hdr.innerHTML = `<span>GPU GLSL AI Shaders</span><span>${AILab.shaders.length}</span>`;
      listEl.appendChild(hdr);
      AILab.shaders.forEach((sh, i) => {
        const btn = document.createElement('button');
        btn.className = 'nav-item' + (activeShader.id === sh.id ? ' active' : '');
        btn.innerHTML = `<span class="nav-num">GL${i + 1}</span><span>${sh.title}</span>`;
        btn.addEventListener('click', () => { selectShader(sh.id); shellEl.classList.remove('mobile-sidebar-open'); });
        listEl.appendChild(btn);
      });
    }
  }

  /* ---------- Mode 1: Interactive Era Lab ---------- */
  function selectModule(id, skipHash) {
    const m = AILab.modules.find((x) => x.id === id) || AILab.modules[0];
    activeMod = m;
    if (!skipHash) window.history.replaceState(null, '', '#' + m.id);

    modBadge.textContent = `Module ${String(m.num).padStart(2, '0')} · Gen ${['', 'I', 'II', 'III', 'IV'][m.gen]} · ${m.era}`;
    modTitle.textContent = m.title;
    simLabelEl.textContent = m.simTitle;
    graphLabelEl.textContent = m.graphTitle;
    eqEl.textContent = m.equation;

    controlsEl.innerHTML = '';
    params = {};
    m.controls.forEach((c) => {
      params[c.key] = c.default;
      const row = document.createElement('div');
      row.className = 'control-row';
      if (c.type === 'select') {
        row.innerHTML = `<div class="control-top"><span class="control-label">${c.label}</span></div>
          <select class="control-select">${c.options.map((o) => `<option value="${o.value}" ${o.value === c.default ? 'selected' : ''}>${o.label}</option>`).join('')}</select>`;
        const sel = row.querySelector('select');
        sel.addEventListener('change', () => { params[c.key] = sel.value; resetSim(); });
      } else {
        const fmt = (v) => `${Number(v).toFixed(c.step < 0.1 ? 2 : c.step < 1 ? 1 : 0)}${c.unit ? ' ' + c.unit : ''}`;
        row.innerHTML = `<div class="control-top"><span class="control-label">${c.label}</span><span class="control-val">${fmt(c.default)}</span></div>
          <input type="range" min="${c.min}" max="${c.max}" step="${c.step}" value="${c.default}" />`;
        const inp = row.querySelector('input');
        const val = row.querySelector('.control-val');
        inp.addEventListener('input', () => {
          params[c.key] = parseFloat(inp.value);
          val.textContent = fmt(params[c.key]);
          if (c.resetOnChange) resetSim();
        });
      }
      controlsEl.appendChild(row);
    });

    insightEl.innerHTML = `
      <div class="info-block bottleneck"><h4>Prior Bottleneck (Why It Was Needed)</h4><p>${m.insight.bottleneck}</p></div>
      <div class="info-block breakthrough"><h4>Key Optimization Breakthrough</h4><p>${m.insight.breakthrough}</p><div class="formula-strip">${m.insight.formula}</div></div>
    `;
    modelsEl.innerHTML = m.models.map((md) => `
      <div class="model-card">
        <div class="model-head"><span class="model-name">${md.name}</span><span class="model-year">${md.year}</span></div>
        <p>${md.impact}</p>
      </div>`).join('');

    metricsEl.innerHTML = '';
    resetSim();
    renderSidebarList();
  }

  function resetSim() {
    if (activeMod) simState = activeMod.init ? activeMod.init(params) : { t: 0 };
  }

  function updateMetrics(items) {
    if (!items || !items.length) return;
    if (metricsEl.childElementCount !== items.length) {
      metricsEl.innerHTML = items.map((m, i) => `
        <div class="metric-chip"><div class="metric-k" id="mk-${i}">${m.k}</div><div class="metric-v" id="mv-${i}">${m.v}</div></div>`).join('');
    } else {
      items.forEach((m, i) => {
        const kel = document.getElementById(`mk-${i}`);
        if (kel && kel.textContent !== m.k) kel.textContent = m.k;
        const vel = document.getElementById(`mv-${i}`);
        if (vel) vel.textContent = m.v;
      });
    }
  }

  /* ---------- Mode 2: WebGL Shaders ---------- */
  function selectShader(id, skipHash) {
    const sh = AILab.shaders.find((s) => s.id === id) || AILab.shaders[0];
    activeShader = sh;
    if (!skipHash) window.history.replaceState(null, '', '#' + sh.id);
    shaderBadge.textContent = sh.badge;
    shaderTitle.textContent = sh.title;
    shaderEq.textContent = sh.equation;
    shaderDesc.textContent = sh.description;
    shaderInsight.textContent = sh.insight;
    shaderModels.textContent = 'Famous Models: ' + sh.models;

    shaderControls.innerHTML = '';
    shaderParams = {};
    sh.controls.forEach((c) => {
      shaderParams[c.key] = c.default;
      const fmt = (v) => `${Number(v).toFixed(2)}${c.unit ? ' ' + c.unit : ''}`;
      const row = document.createElement('div');
      row.className = 'control-row';
      row.innerHTML = `<div class="control-top"><span class="control-label">${c.label}</span><span class="control-val">${fmt(c.default)}</span></div>
        <input type="range" min="${c.min}" max="${c.max}" step="${c.step}" value="${c.default}" />`;
      const inp = row.querySelector('input');
      const val = row.querySelector('.control-val');
      inp.addEventListener('input', () => {
        shaderParams[c.key] = parseFloat(inp.value);
        val.textContent = fmt(shaderParams[c.key]);
      });
      shaderControls.appendChild(row);
    });
    renderSidebarList();
  }

  /* ---------- Mode 3: Multi-Generation AI Graphs ---------- */
  function mountGenGraphs() {
    if (!genChartsMounted) {
      genChartsMounted = true;
      genGraphsGrid.innerHTML = '';
      AILab.genCharts.forEach((ch) => {
        genChartState[ch.id] = ch.default;
        const card = document.createElement('div');
        card.className = 'canvas-card';
        card.innerHTML = `
          <div class="card-header">
            <span class="card-label">${ch.title}</span>
            <span class="readout-pill">${ch.badge}</span>
          </div>
          <div class="canvas-wrap gen-graph-wrap"><canvas id="gc-${ch.id}"></canvas></div>
          <div class="gen-graph-footer">
            <p class="gen-graph-summary">${ch.summary}</p>
            <div class="gen-slider-row">
              <span class="control-label">${ch.sliderLabel}</span>
              <input type="range" min="${ch.min}" max="${ch.max}" step="${ch.step}" value="${ch.default}" />
              <span class="control-val">${ch.default}</span>
            </div>
          </div>`;
        const inp = card.querySelector('input');
        const valEl = card.querySelector('.control-val');
        const cvs = card.querySelector('canvas');
        inp.addEventListener('input', () => {
          genChartState[ch.id] = parseFloat(inp.value);
          valEl.textContent = inp.value;
          ch.render(cvs, genChartState[ch.id]);
        });
        genGraphsGrid.appendChild(card);
      });
    }
    requestAnimationFrame(() => {
      AILab.genCharts.forEach((ch) => {
        const cvs = document.getElementById(`gc-${ch.id}`);
        if (cvs) ch.render(cvs, genChartState[ch.id]);
      });
    });
  }

  /* ---------- Mode 4: Evolution Lineage Map ---------- */
  function renderLineage() {
    if (lineageGrid.childElementCount) return;
    lineageGrid.innerHTML = AILab.lineage.map((item) => `
      <div class="lineage-card">
        <div class="model-head">
          <span class="pill-badge gold">${item.year}</span>
          <span class="pill-badge purple">${item.era}</span>
        </div>
        <h3>${item.title}</h3>
        <div class="lin-row"><strong>Bottleneck:</strong> ${item.bottleneck}</div>
        <div class="lin-row unlock"><strong>Key Unlock:</strong> ${item.unlock}</div>
        <div class="lin-row models"><strong>Famous Models:</strong> ${item.models}</div>
        <div><button class="ctrl-btn primary" data-jump="${item.jump}">🧠 Launch Live Simulation →</button></div>
      </div>`).join('');
    lineageGrid.querySelectorAll('[data-jump]').forEach((b) => {
      b.addEventListener('click', () => {
        activeMod = AILab.modules.find((m) => m.id === b.dataset.jump) || AILab.modules[0];
        setMode('lab');
      });
    });
  }

  /* ---------- Mode 5: Quiz Arena ---------- */
  function renderQuizArena() {
    const list = AILab.quizzes;
    quizIdx = ((quizIdx % list.length) + list.length) % list.length;
    const item = list[quizIdx];
    qzScore.textContent = `${quizCorrect} / ${quizTotal}`;
    qzStreak.textContent = `${quizStreak} 🔥`;
    const chosen = quizAnswered[item.id];
    const done = chosen !== undefined;
    const letters = ['A', 'B', 'C', 'D'];
    quizStageCard.innerHTML = `
      <div class="panel-header">
        <span class="pill-badge purple">${item.tag}</span>
        <span class="muted-tag">Question ${quizIdx + 1} of ${list.length}</span>
      </div>
      <div class="quiz-q-text">${item.q}</div>
      <div class="quiz-options">
        ${item.options.map((opt, i) => {
          let cls = 'quiz-opt';
          if (done) { if (i === item.ans) cls += ' correct'; else if (i === chosen) cls += ' wrong'; }
          return `<button class="${cls}" data-i="${i}" ${done ? 'disabled' : ''}>
            <span class="opt-letter">${letters[i]}</span><span>${opt}</span></button>`;
        }).join('')}
      </div>
      ${done ? `<div class="quiz-explain"><strong>${chosen === item.ans ? '✅ Spot on! ' : '❌ Key Insight: '}</strong>${item.explain}</div>` : ''}
      <div class="quiz-footer">
        <button class="ctrl-btn" data-jump="${item.jump}">🧠 Explore Concept in Lab →</button>
        <div class="transport-bar">
          <button class="ctrl-btn" id="qzPrev">← Prev</button>
          <button class="ctrl-btn primary" id="qzNext">Next Question →</button>
        </div>
      </div>`;
    quizStageCard.querySelectorAll('.quiz-opt').forEach((b) => {
      b.addEventListener('click', () => {
        const pick = parseInt(b.dataset.i, 10);
        if (quizAnswered[item.id] === undefined) {
          quizAnswered[item.id] = pick;
          quizTotal++;
          if (pick === item.ans) { quizCorrect++; quizStreak++; } else { quizStreak = 0; }
        }
        renderQuizArena();
      });
    });
    quizStageCard.querySelector('[data-jump]').addEventListener('click', (e) => {
      activeMod = AILab.modules.find((m) => m.id === e.currentTarget.dataset.jump) || AILab.modules[0];
      setMode('lab');
    });
    quizStageCard.querySelector('#qzPrev').addEventListener('click', () => { quizIdx--; renderQuizArena(); });
    quizStageCard.querySelector('#qzNext').addEventListener('click', () => { quizIdx++; renderQuizArena(); });
  }

  /* ---------- Animation Loop & Camera Orbit ---------- */
  function tick(ts) {
    if (!lastTs) lastTs = ts;
    const rawDt = Math.min(0.05, (ts - lastTs) / 1000);
    lastTs = ts;
    const dt = playing ? rawDt * (slowMo ? 0.3 : 1.0) : 0;
    AILab.stepCamera(rawDt);

    if (currentMode === 'lab' && activeMod) {
      if (activeMod.step && dt > 0) activeMod.step(simState, params, dt);
      const s = AILab.prepCanvas(simCanvas);
      const g = AILab.prepCanvas(graphCanvas);
      const out = activeMod.render(s, g, simState, params) || {};
      if (out.readout) readoutEl.textContent = out.readout;
      if (out.metrics) updateMetrics(out.metrics);
    } else if (currentMode === 'shaders' && activeShader) {
      shaderTime += dt;
      AILab.renderWebGL(webglCanvas, activeShader, shaderTime, shaderParams, shaderMouse);
    }
    requestAnimationFrame(tick);
  }

  function attachOrbit(canvas, trackMouse) {
    let lastPos = null;
    canvas.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      lastPos = { x: e.clientX, y: e.clientY };
      AILab.cam.dragging = true; AILab.cam.velYaw = 0; AILab.cam.velPitch = 0;
      canvas.style.cursor = 'grabbing'; canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener('pointermove', (e) => {
      if (!lastPos) return;
      const dx = e.clientX - lastPos.x, dy = e.clientY - lastPos.y;
      lastPos = { x: e.clientX, y: e.clientY };
      AILab.cam.yaw += dx * 0.0085;
      AILab.cam.pitch = Math.max(-1.25, Math.min(1.25, AILab.cam.pitch + dy * 0.0075));
      AILab.cam.velYaw = dx * 0.0022; AILab.cam.velPitch = dy * 0.0018;
      if (trackMouse) {
        const r = canvas.getBoundingClientRect();
        shaderMouse.x = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
        shaderMouse.y = Math.max(0, Math.min(1, 1 - (e.clientY - r.top) / r.height));
      }
    });
    const end = () => { lastPos = null; AILab.cam.dragging = false; canvas.style.cursor = 'grab'; };
    canvas.addEventListener('pointerup', end); canvas.addEventListener('pointercancel', end);
    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      AILab.cam.targetZoom = Math.max(0.55, Math.min(2.2, AILab.cam.targetZoom * (e.deltaY > 0 ? 0.92 : 1.08)));
    }, { passive: false });
  }
  attachOrbit(simCanvas, false);
  attachOrbit(webglCanvas, true);

  /* ---------- Event Wiring & Hash Router ---------- */
  modeTabsEl.addEventListener('click', (e) => {
    const b = e.target.closest('.mode-tab');
    if (b) setMode(b.dataset.mode);
  });
  toggleSidebarBtn.addEventListener('click', () => {
    if (window.innerWidth <= 860) shellEl.classList.toggle('mobile-sidebar-open');
    else shellEl.classList.toggle('sidebar-collapsed');
  });
  searchEl.addEventListener('input', renderSidebarList);
  inspectorTabsEl.addEventListener('click', (e) => {
    const b = e.target.closest('.insp-tab');
    if (!b) return;
    inspectorTabsEl.querySelectorAll('.insp-tab').forEach((t) => t.classList.remove('active'));
    b.classList.add('active');
    document.querySelectorAll('.insp-body').forEach((p) => p.classList.remove('active'));
    document.getElementById('insp-' + b.dataset.tab).classList.add('active');
  });

  function togglePlay() {
    playing = !playing;
    const lbl = playing ? '⏸ Pause' : '▶ Play';
    btnPlayPause.textContent = lbl; shPlayBtn.textContent = lbl;
  }
  btnPlayPause.addEventListener('click', togglePlay);
  shPlayBtn.addEventListener('click', togglePlay);
  btnReset.addEventListener('click', () => { AILab.cam.yaw = 0.65; AILab.cam.pitch = 0.42; AILab.cam.targetZoom = 1; resetSim(); });
  shResetBtn.addEventListener('click', () => { AILab.cam.yaw = 0.65; AILab.cam.pitch = 0.42; AILab.cam.targetZoom = 1; shaderTime = 0; });
  btnSlowMo.addEventListener('click', () => { slowMo = !slowMo; btnSlowMo.textContent = slowMo ? '🐢 0.3×' : '🐢 1.0×'; btnSlowMo.classList.toggle('active-toggle', slowMo); });
  btnAutoSpin.addEventListener('click', () => { AILab.cam.autoSpin = !AILab.cam.autoSpin; btnAutoSpin.classList.toggle('active-toggle', AILab.cam.autoSpin); });
  btnPrev.addEventListener('click', () => {
    const idx = AILab.modules.findIndex((m) => m.id === activeMod.id);
    selectModule(AILab.modules[(idx - 1 + AILab.modules.length) % AILab.modules.length].id);
  });
  btnNext.addEventListener('click', () => {
    const idx = AILab.modules.findIndex((m) => m.id === activeMod.id);
    selectModule(AILab.modules[(idx + 1) % AILab.modules.length].id);
  });
  qzResetBtn.addEventListener('click', () => { quizAnswered = {}; quizCorrect = 0; quizTotal = 0; quizStreak = 0; quizIdx = 0; renderQuizArena(); });

  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
    if (e.code === 'Space') { e.preventDefault(); togglePlay(); }
    else if (e.key === 'r' || e.key === 'R') resetSim();
    else if (e.key === 'ArrowRight' && currentMode === 'lab') btnNext.click();
    else if (e.key === 'ArrowLeft' && currentMode === 'lab') btnPrev.click();
  });

  function routeFromHash() {
    const h = (window.location.hash || '').replace('#', '').trim();
    if (!h || h.startsWith('ai-')) {
      if (h) activeMod = AILab.modules.find((m) => m.id === h) || activeMod;
      setMode('lab', true);
    } else if (h.startsWith('gl-')) {
      activeShader = AILab.shaders.find((s) => s.id === h) || AILab.shaders[0];
      setMode('shaders', true);
    } else if (h === 'graphs' || h === 'lineage' || h === 'quiz') {
      setMode(h, true);
    } else {
      setMode('lab', true);
    }
  }
  window.addEventListener('hashchange', routeFromHash);
  routeFromHash();
  requestAnimationFrame(tick);
})();
