/*
 * Copyright (c) 2018-2026 eAbhiSoft — Abhinav Jha (aBITnav)
 * Licensed under the eAbhiSoft Public License v1.0 (EASL-1.0)
 * SPDX-License-Identifier: LicenseRef-EASL-1.0
 * https://eabhisoft.github.io/eAbhiSoft/license.html
 */

/* ==========================================================================
   AI Visual Lab — Shared 3Blue1Brown / Manim HiDPI 2D, 3D & Plot Engine
   ========================================================================== */
window.AILab = window.AILab || {};

AILab.COLORS = {
  bg: '#050810',
  grid: 'rgba(148, 163, 184, 0.085)',
  axis: 'rgba(203, 213, 225, 0.42)',
  cyan: '#58c4dd',
  blue: '#3b82f6',
  gold: '#f0c419',
  coral: '#fc6255',
  green: '#83c167',
  purple: '#b388eb',
  teal: '#2dd4bf',
  pink: '#f472b6',
  white: '#eef2ff',
  muted: '#94a3b8',
};

AILab.modules = [];
AILab.register = function (mod) {
  AILab.modules.push(mod);
};

AILab.prepCanvas = function (canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(300, Math.floor(rect.width));
  const h = Math.max(220, Math.floor(rect.height));
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
};

AILab.clearGrid = function (ctx, w, h, step = 36) {
  ctx.fillStyle = AILab.COLORS.bg;
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = AILab.COLORS.grid;
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = step; x < w; x += step) { ctx.moveTo(x, 0); ctx.lineTo(x, h); }
  for (let y = step; y < h; y += step) { ctx.moveTo(0, y); ctx.lineTo(w, y); }
  ctx.stroke();
};

AILab.drawVector = function (ctx, x1, y1, x2, y2, color, label = '', width = 2.2) {
  const dx = x2 - x1, dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len < 2) return;
  const ux = dx / len, uy = dy / len;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = width;
  ctx.shadowColor = color;
  ctx.shadowBlur = 7;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2 - ux * 7, y2 - uy * 7);
  ctx.stroke();
  const ah = 9, aw = 4.6;
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - ux * ah - uy * aw, y2 - uy * ah + ux * aw);
  ctx.lineTo(x2 - ux * ah + uy * aw, y2 - uy * ah - ux * aw);
  ctx.closePath();
  ctx.fill();
  ctx.shadowBlur = 0;
  if (label) {
    ctx.font = '600 11px "JetBrains Mono", monospace';
    ctx.fillText(label, x2 + 5, y2 - 4);
  }
  ctx.restore();
};

AILab.drawGlowDot = function (ctx, x, y, r, color, stroke = null) {
  ctx.save();
  ctx.shadowColor = color;
  ctx.shadowBlur = 12;
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.shadowBlur = 0;
  if (stroke) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1.8;
    ctx.stroke();
  }
  ctx.restore();
};

AILab.drawRoundRect = function (ctx, x, y, w, h, r, fill, stroke, lineWidth = 1.5) {
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lineWidth; ctx.stroke(); }
  ctx.restore();
};

/* Multi-series 2D Manim Plotter (with non-overlapping 2-row header, log ticks, bars, annotations) */
AILab.drawPlot = function (ctx, w, h, opts) {
  AILab.clearGrid(ctx, w, h, 36);
  const pad = { l: 58, r: 22, t: 44, b: 38 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  const xMin = opts.xMin ?? 0, xMax = opts.xMax ?? 10;
  const yMin = opts.yMin ?? 0, yMax = opts.yMax ?? 1;
  const mapX = (x) => pad.l + ((x - xMin) / (xMax - xMin || 1)) * pw;
  const mapY = (y) => pad.t + ph - ((y - yMin) / (yMax - yMin || 1)) * ph;

  ctx.strokeStyle = 'rgba(148, 163, 184, 0.28)';
  ctx.lineWidth = 1;
  ctx.strokeRect(pad.l, pad.t, pw, ph);

  if (yMin < 0 && yMax > 0) {
    const zy = mapY(0);
    ctx.strokeStyle = AILab.COLORS.axis;
    ctx.beginPath(); ctx.moveTo(pad.l, zy); ctx.lineTo(pad.l + pw, zy); ctx.stroke();
  }
  if (xMin < 0 && xMax > 0) {
    const zx = mapX(0);
    ctx.strokeStyle = AILab.COLORS.axis;
    ctx.beginPath(); ctx.moveTo(zx, pad.t); ctx.lineTo(zx, pad.t + ph); ctx.stroke();
  }

  // Labels & ticks
  ctx.fillStyle = AILab.COLORS.muted;
  ctx.font = '10.5px "JetBrains Mono", monospace';
  ctx.textAlign = 'right';
  const fmtY = opts.yFmt || ((v) => v.toFixed(opts.yDec ?? 1));
  const fmtX = opts.xFmt || ((v) => v.toFixed(opts.xDec ?? 0));
  ctx.fillText(fmtY(yMax), pad.l - 7, pad.t + 9);
  ctx.fillText(fmtY((yMax + yMin) / 2), pad.l - 7, pad.t + ph / 2 + 4);
  ctx.fillText(fmtY(yMin), pad.l - 7, pad.t + ph);

  ctx.textAlign = 'left';
  ctx.fillText(fmtX(xMin), pad.l, pad.t + ph + 14);
  ctx.textAlign = 'right';
  ctx.fillText(fmtX(xMax), pad.l + pw, pad.t + ph + 14);

  ctx.textAlign = 'center';
  ctx.fillText(opts.xLabel || 'x', pad.l + pw / 2, h - 8);
  ctx.textAlign = 'left';
  ctx.fillText(opts.yLabel || 'y', pad.l + 4, 15);

  // Reference lines
  (opts.hLines || []).forEach((hl) => {
    const py = mapY(hl.y);
    if (py < pad.t || py > pad.t + ph) return;
    ctx.save();
    ctx.strokeStyle = hl.color || 'rgba(240,196,25,0.45)';
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + pw, py); ctx.stroke();
    if (hl.label) {
      ctx.fillStyle = hl.color || '#f0c419';
      ctx.font = '600 10px "JetBrains Mono", monospace';
      ctx.fillText(hl.label, pad.l + 6, py - 4);
    }
    ctx.restore();
  });
  (opts.vLines || []).forEach((vl) => {
    const px = mapX(vl.x);
    if (px < pad.l || px > pad.l + pw) return;
    ctx.save();
    ctx.strokeStyle = vl.color || 'rgba(88,196,221,0.45)';
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, pad.t + ph); ctx.stroke();
    if (vl.label) {
      ctx.fillStyle = vl.color || '#58c4dd';
      ctx.font = '600 10px "JetBrains Mono", monospace';
      ctx.fillText(vl.label, px + 4, pad.t + 12);
    }
    ctx.restore();
  });

  // Optional Bars
  if (opts.bars && opts.bars.length) {
    const bw = (pw / opts.bars.length) * 0.62;
    opts.bars.forEach((b, i) => {
      const cx = pad.l + ((i + 0.5) / opts.bars.length) * pw;
      const top = mapY(b.v);
      const base = mapY(Math.max(yMin, 0));
      ctx.save();
      ctx.fillStyle = b.color || AILab.COLORS.cyan;
      ctx.shadowColor = b.color || AILab.COLORS.cyan;
      ctx.shadowBlur = 8;
      ctx.fillRect(cx - bw / 2, top, bw, Math.max(2, base - top));
      ctx.shadowBlur = 0;
      ctx.fillStyle = AILab.COLORS.muted;
      ctx.font = '10px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.fillText(b.label, cx, pad.t + ph + 14);
      ctx.fillStyle = AILab.COLORS.white;
      ctx.fillText(b.valText || b.v.toFixed(2), cx, top - 5);
      ctx.restore();
    });
  }

  // Series lines
  (opts.series || []).forEach((s) => {
    if (!s.pts || s.pts.length < 2) return;
    ctx.save();
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width || 2.3;
    if (s.dashed) ctx.setLineDash([6, 4]);
    ctx.shadowColor = s.color;
    ctx.shadowBlur = s.glow === false ? 0 : 6;
    ctx.beginPath();
    let started = false;
    for (const [x, y] of s.pts) {
      if (!Number.isFinite(x) || !Number.isFinite(y)) { started = false; continue; }
      const px = mapX(x), py = Math.max(pad.t, Math.min(pad.t + ph, mapY(y)));
      if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();
  });

  // Scatter / Callout Markers
  (opts.markers || []).forEach((m) => {
    if (!Number.isFinite(m.x) || !Number.isFinite(m.y)) return;
    const px = mapX(m.x), py = mapY(m.y);
    if (px < pad.l - 4 || px > pad.l + pw + 4 || py < pad.t - 4 || py > pad.t + ph + 4) return;
    AILab.drawGlowDot(ctx, px, py, m.r || 5, m.color, m.stroke || '#eef2ff');
    if (m.label) {
      ctx.save();
      ctx.fillStyle = m.labelColor || m.color;
      ctx.font = '600 10.5px "JetBrains Mono", monospace';
      ctx.textAlign = m.align || (px > pad.l + pw * 0.72 ? 'right' : 'left');
      ctx.fillText(m.label, px + (ctx.textAlign === 'right' ? -8 : 8), py + (m.dy ?? -6));
      ctx.restore();
    }
  });

  // Dedicated 2nd-row Legend (never overlaps yLabel!)
  let lx = pad.l + pw - 4;
  ctx.font = '600 10.5px "JetBrains Mono", monospace';
  ctx.textAlign = 'right';
  for (let i = (opts.series || []).length - 1; i >= 0; i--) {
    const s = opts.series[i];
    if (!s.label) continue;
    ctx.fillStyle = s.color;
    ctx.fillText('● ' + s.label, lx, pad.t - 10);
    lx -= ctx.measureText('● ' + s.label).width + 12;
  }
  ctx.textAlign = 'left';
};

/* ==========================================================================
   Interactive 3D Perspective Camera with Inertia & Scroll Zoom
   ========================================================================== */
AILab.cam = {
  yaw: 0.65,
  pitch: 0.42,
  dist: 7.4,
  fov: 500,
  zoom: 1.0,
  targetZoom: 1.0,
  velYaw: 0,
  velPitch: 0,
  autoSpin: false,
  dragging: false,
};

AILab.stepCamera = function (dt) {
  const c = AILab.cam;
  if (!c.dragging) {
    c.yaw += c.velYaw * dt * 60;
    c.pitch = Math.max(-1.25, Math.min(1.25, c.pitch + c.velPitch * dt * 60));
    const damp = Math.pow(0.88, dt * 60);
    c.velYaw *= damp; c.velPitch *= damp;
    if (Math.abs(c.velYaw) < 1e-4) c.velYaw = 0;
    if (Math.abs(c.velPitch) < 1e-4) c.velPitch = 0;
    if (c.autoSpin) c.yaw += dt * 0.25;
  }
  c.zoom += (c.targetZoom - c.zoom) * Math.min(1, dt * 10);
};

AILab.project3D = function (x, y, z, w, h, camOverride) {
  const c = Object.assign({}, AILab.cam, camOverride || {});
  const cy = Math.cos(c.yaw), sy = Math.sin(c.yaw);
  const cp = Math.cos(c.pitch), sp = Math.sin(c.pitch);
  const x1 = x * cy - z * sy;
  const z1 = x * sy + z * cy;
  const y2 = y * cp - z1 * sp;
  const z2 = y * sp + z1 * cp + c.dist;
  const safeZ = Math.max(0.6, z2);
  const scale = (c.fov * (c.zoom || 1.0)) / safeZ;
  return { sx: w * 0.5 + x1 * scale, sy: h * 0.54 - y2 * scale, depth: z2, scale };
};

AILab.drawLine3D = function (ctx, w, h, p1, p2, color, width = 1.8, dashed = false, cam) {
  const a = AILab.project3D(p1[0], p1[1], p1[2], w, h, cam);
  const b = AILab.project3D(p2[0], p2[1], p2[2], w, h, cam);
  ctx.save();
  ctx.strokeStyle = color; ctx.lineWidth = width;
  if (dashed) ctx.setLineDash([5, 4]);
  ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke();
  ctx.restore();
};

AILab.drawVector3D = function (ctx, w, h, p1, p2, color, label = '', width = 2.2, cam) {
  const a = AILab.project3D(p1[0], p1[1], p1[2], w, h, cam);
  const b = AILab.project3D(p2[0], p2[1], p2[2], w, h, cam);
  AILab.drawVector(ctx, a.sx, a.sy, b.sx, b.sy, color, label, width);
};

AILab.drawSphere3D = function (ctx, w, h, p, radiusWorld, color, label = '', cam) {
  const pr = AILab.project3D(p[0], p[1], p[2], w, h, cam);
  const r = Math.max(3, radiusWorld * pr.scale);
  ctx.save();
  const grad = ctx.createRadialGradient(pr.sx - r * 0.3, pr.sy - r * 0.3, r * 0.1, pr.sx, pr.sy, r);
  grad.addColorStop(0, '#ffffff');
  grad.addColorStop(0.35, color);
  grad.addColorStop(1, '#090d1a');
  ctx.shadowColor = color; ctx.shadowBlur = 12;
  ctx.fillStyle = grad;
  ctx.beginPath(); ctx.arc(pr.sx, pr.sy, r, 0, Math.PI * 2); ctx.fill();
  ctx.shadowBlur = 0;
  if (label) {
    ctx.fillStyle = AILab.COLORS.white;
    ctx.font = '600 10.5px "JetBrains Mono", monospace';
    ctx.fillText(label, pr.sx + r + 5, pr.sy + 4);
  }
  ctx.restore();
  return pr;
};

AILab.drawBox3D = function (ctx, w, h, cx, cy, cz, sx, sy, sz, stroke = 'rgba(88,196,221,0.55)', fill = null, cam) {
  const hx = sx / 2, hy = sy / 2, hz = sz / 2;
  const v = [
    [cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz],
    [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz],
    [cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz],
    [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz],
  ].map((p) => AILab.project3D(p[0], p[1], p[2], w, h, cam));
  if (fill) {
    const faces = [[0,1,2,3],[4,5,6,7],[0,1,5,4],[2,3,7,6],[1,2,6,5],[0,3,7,4]];
    ctx.save(); ctx.fillStyle = fill;
    faces.forEach((f) => {
      ctx.beginPath();
      f.forEach((idx, k) => k === 0 ? ctx.moveTo(v[idx].sx, v[idx].sy) : ctx.lineTo(v[idx].sx, v[idx].sy));
      ctx.closePath(); ctx.fill();
    });
    ctx.restore();
  }
  const edges = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
  ctx.save(); ctx.strokeStyle = stroke; ctx.lineWidth = 1.5; ctx.beginPath();
  edges.forEach(([a, b]) => { ctx.moveTo(v[a].sx, v[a].sy); ctx.lineTo(v[b].sx, v[b].sy); });
  ctx.stroke(); ctx.restore();
};

AILab.draw3DHint = function (ctx, w, h) {
  ctx.save();
  ctx.fillStyle = 'rgba(148, 163, 184, 0.62)';
  ctx.font = '10.5px "JetBrains Mono", monospace';
  ctx.textAlign = 'right';
  ctx.fillText('3D · Drag orbit · Scroll zoom', w - 12, h - 10);
  ctx.restore();
};

AILab.softmax = function (arr, temp = 1.0) {
  const scaled = arr.map((x) => x / Math.max(0.05, temp));
  const m = Math.max(...scaled);
  const exps = scaled.map((x) => Math.exp(x - m));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
};
