"""Interactive browser dashboard for the Intelligent Courier Planning System.

Uses only Python standard library (`http.server`, `json`, `webbrowser`) so it runs
out-of-the-box without installing extra web frameworks.
"""

from __future__ import annotations

import argparse
import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict
from urllib.parse import parse_qs, urlparse

from main import ensure_standard_datasets
from src.benchmarks import run_all_benchmarks
from src.data_loader import load_dataset
from src.planner import CourierPlanner

PROJECT_ROOT = Path(__file__).resolve().parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
BENCHMARKS_DIR = PROJECT_ROOT / "outputs" / "benchmarks"
BENCHMARKS_JSON = BENCHMARKS_DIR / "benchmark_results.json"

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Intelligent Courier Planning System</title>
  <style>
    :root {
      --bg: #0f172a;
      --panel: #1e293b;
      --panel-2: #0b1220;
      --border: #334155;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --green: #22c55e;
      --amber: #f59e0b;
      --purple: #a78bfa;
      --red: #f87171;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }
    header {
      padding: 18px 28px;
      background: #0b1220;
      border-bottom: 1px solid var(--border);
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
    }
    header h1 { margin: 0; font-size: 1.35rem; color: #f8fafc; }
    header p { margin: 2px 0 0; font-size: 0.88rem; color: var(--muted); }
    .controls {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: end;
    }
    .field { display: flex; flex-direction: column; gap: 4px; font-size: 0.78rem; color: var(--muted); }
    select, input[type="number"] {
      background: var(--panel);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 7px 10px;
      font-size: 0.88rem;
    }
    .check-field {
      display: flex;
      align-items: center;
      gap: 6px;
      padding: 7px 10px;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 8px;
      font-size: 0.85rem;
    }
    button {
      background: linear-gradient(135deg, #0284c7, #2563eb);
      color: white;
      border: none;
      border-radius: 8px;
      padding: 9px 15px;
      font-weight: 600;
      cursor: pointer;
      font-size: 0.86rem;
    }
    button.secondary {
      background: #1e293b;
      border: 1px solid var(--border);
      color: #e2e8f0;
      padding: 6px 11px;
      font-size: 0.8rem;
    }
    button:hover { filter: brightness(1.12); }
    button:disabled { opacity: 0.55; cursor: not-allowed; }
    main { padding: 22px 28px 40px; max-width: 1460px; margin: 0 auto; }
    .kpis {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 14px;
      margin-bottom: 20px;
    }
    .kpi {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px 16px;
    }
    .kpi .label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi .val { font-size: 1.45rem; font-weight: 700; margin-top: 4px; color: #f8fafc; }
    .kpi .sub { font-size: 0.8rem; color: var(--accent); margin-top: 2px; }
    .grid-2 {
      display: grid;
      grid-template-columns: 1.15fr 1fr;
      gap: 18px;
      margin-bottom: 18px;
    }
    .charts-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
      gap: 18px;
      margin-bottom: 18px;
    }
    @media (max-width: 1020px) {
      .grid-2, .charts-grid { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 18px;
      overflow: hidden;
    }
    .card h2 {
      margin: 0 0 10px;
      font-size: 1.02rem;
      color: var(--accent);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }
    .badge {
      font-size: 0.75rem;
      padding: 2px 8px;
      border-radius: 999px;
      background: rgba(56, 189, 248, 0.14);
      color: var(--accent);
      font-weight: 600;
    }
    .toolbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      margin-bottom: 10px;
    }
    .step-status {
      font-size: 0.82rem;
      color: #fde047;
      margin-left: auto;
      font-weight: 500;
    }
    .table-wrap { max-height: 350px; overflow: auto; border: 1px solid var(--border); border-radius: 8px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.83rem; }
    th, td { padding: 7px 10px; border-bottom: 1px solid #263449; text-align: left; white-space: nowrap; }
    th { background: var(--panel-2); color: var(--muted); position: sticky; top: 0; z-index: 1; }
    .pill-ok { background: rgba(34, 197, 94, 0.18); color: #4ade80; padding: 2px 7px; border-radius: 6px; font-weight: 600; font-size: 0.75rem; }
    .pill-no { background: rgba(148, 163, 184, 0.16); color: #cbd5e1; padding: 2px 7px; border-radius: 6px; font-size: 0.75rem; }
    .route-box {
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      font-family: ui-monospace, Consolas, monospace;
      font-size: 0.82rem;
      margin-bottom: 10px;
      overflow-x: auto;
    }
    svg#map, svg.chart-svg {
      width: 100%;
      background: #0b1220;
      border: 1px solid var(--border);
      border-radius: 10px;
      display: block;
    }
    svg#map { height: 420px; }
    svg.chart-svg { height: 290px; }
    .dp-cell { text-align: center; font-family: ui-monospace, Consolas, monospace; font-size: 0.75rem; }
    .legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.78rem; color: var(--muted); margin-top: 8px; }
    .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; vertical-align: middle; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Intelligent Courier Planning System</h1>
      <p>Phase 1-5 Interactive Dashboard: Merge Sort &bull; 0/1 Knapsack DP &bull; Dijkstra APSP &bull; Nearest-Neighbor TSP (+ 2-Opt)</p>
    </div>
    <div class="controls">
      <div class="field">
        <label for="dataset">Dataset</label>
        <select id="dataset">
          <option value="small_courier.json">small_courier (10p / 8n)</option>
          <option value="medium_courier.json">medium_courier (40p / 25n)</option>
          <option value="large_courier.json">large_courier (150p / 80n)</option>
        </select>
      </div>
      <div class="field">
        <label for="capacity">Capacity (kg)</label>
        <input id="capacity" type="number" min="1" max="2000" value="25" style="width:92px" />
      </div>
      <div class="field">
        <label for="sortAlgo">Sorting Algorithm</label>
        <select id="sortAlgo">
          <option value="merge_sort">Merge Sort (O(n log n))</option>
          <option value="quick_sort">Quick Sort</option>
          <option value="insertion_sort">Insertion Sort (O(n^2))</option>
        </select>
      </div>
      <label class="check-field">
        <input id="twoOpt" type="checkbox" checked />
        2-Opt Refinement
      </label>
      <button onclick="runPlan()">Run Planner</button>
      <button class="secondary" id="benchBtn" onclick="runLiveBenchmarks()">Run Live Benchmarks</button>
    </div>
  </header>

  <main>
    <section class="kpis" id="kpis"></section>

    <section class="grid-2">
      <div class="card">
        <h2>Interactive City Graph &amp; Animated Delivery Route <span class="badge" id="routeBadge">-</span></h2>
        <div class="toolbar">
          <button class="secondary" onclick="togglePlay()" id="playBtn">&#9654; Animate Route</button>
          <button class="secondary" onclick="stepRoute(1)">Next Leg &rarr;</button>
          <button class="secondary" onclick="resetRoute()">Reset</button>
          <span class="step-status" id="stepStatus">Showing full tour</span>
        </div>
        <div class="route-box" id="routeSummary">Loading...</div>
        <svg id="map" viewBox="0 0 100 100" preserveAspectRatio="xMidYMid meet"></svg>
        <div class="legend">
          <span><span class="dot" style="background:#f59e0b"></span>Depot (D0)</span>
          <span><span class="dot" style="background:#2563eb"></span>Delivery Stop</span>
          <span><span class="dot" style="background:#64748b"></span>Unvisited Zone</span>
          <span><span class="dot" style="background:#38bdf8"></span>Active Route Leg</span>
          <span><span class="dot" style="background:#facc15"></span>Courier Position</span>
        </div>
      </div>

      <div class="card">
        <h2>Dijkstra Shortest-Path Legs <span class="badge" id="legsBadge">-</span></h2>
        <div class="table-wrap">
          <table id="legsTable">
            <thead>
              <tr><th>Leg</th><th>From &rarr; To</th><th>Dist (km)</th><th>Shortest Road Path</th></tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
    </section>

    <section class="charts-grid">
      <div class="card">
        <h2>0/1 Knapsack Packing Graph (Value &amp; Weight) <span class="badge" id="packChartBadge">-</span></h2>
        <svg class="chart-svg" id="packingChart" viewBox="0 0 560 280"></svg>
      </div>
      <div class="card">
        <h2>Current Run Step Runtimes (ms) <span class="badge" id="stepChartBadge">-</span></h2>
        <svg class="chart-svg" id="stepRuntimeChart" viewBox="0 0 560 280"></svg>
      </div>
      <div class="card">
        <h2>Phase 4: Pipeline Scaling Runtime Graph <span class="badge" id="scaleChartBadge">-</span></h2>
        <svg class="chart-svg" id="scalingChart" viewBox="0 0 560 280"></svg>
      </div>
      <div class="card">
        <h2>Phase 4: Sorting Algorithms &amp; 2-Opt Route Graph <span class="badge" id="sortChartBadge">-</span></h2>
        <svg class="chart-svg" id="sortingChart" viewBox="0 0 560 280"></svg>
      </div>
    </section>

    <section class="grid-2">
      <div class="card">
        <h2>Prioritized Parcels &amp; 0/1 Knapsack Packing <span class="badge" id="packBadge">-</span></h2>
        <div class="table-wrap">
          <table id="parcelTable">
            <thead>
              <tr><th>Rank</th><th>ID</th><th>Status</th><th>Pri</th><th>Deadline</th><th>Wt</th><th>Val</th><th>Dest</th><th>Item</th></tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <h2>0/1 Knapsack DP Table Snapshot <span class="badge" id="dpBadge">-</span></h2>
        <div class="table-wrap" id="dpWrap"></div>
      </div>
    </section>

    <section class="charts-grid" id="benchmarkSection"></section>
  </main>

  <script>
    const defaultCaps = {
      "small_courier.json": 25,
      "medium_courier.json": 90,
      "large_courier.json": 250
    };

    let currentData = null;
    let animLegIndex = -1; // -1 = show full tour
    let animTimer = null;

    document.getElementById("dataset").addEventListener("change", (e) => {
      const cap = defaultCaps[e.target.value];
      if (cap) document.getElementById("capacity").value = cap;
      runPlan();
    });

    async function runPlan() {
      stopAnim();
      animLegIndex = -1;
      const dataset = document.getElementById("dataset").value;
      const capacity = document.getElementById("capacity").value;
      const sortAlgo = document.getElementById("sortAlgo").value;
      const twoOpt = document.getElementById("twoOpt").checked ? "1" : "0";

      const res = await fetch(`/api/plan?dataset=${encodeURIComponent(dataset)}&capacity=${encodeURIComponent(capacity)}&sort_algo=${encodeURIComponent(sortAlgo)}&two_opt=${twoOpt}`);
      currentData = await res.json();
      renderKPIs(currentData);
      renderMap(currentData);
      renderLegs(currentData);
      renderPackingChart(currentData);
      renderStepRuntimeChart(currentData);
      renderParcels(currentData);
      renderDP(currentData);
      renderBenchmarks(currentData.benchmarks);
    }

    async function runLiveBenchmarks() {
      const btn = document.getElementById("benchBtn");
      btn.disabled = true;
      btn.textContent = "Benchmarking...";
      try {
        const res = await fetch("/api/benchmarks");
        const benchmarks = await res.json();
        if (currentData) currentData.benchmarks = benchmarks;
        renderBenchmarks(benchmarks);
      } finally {
        btn.disabled = false;
        btn.textContent = "Run Live Benchmarks";
      }
    }

    function getActiveTour(d) {
      const r = d.route;
      const useTwoOpt = document.getElementById("twoOpt").checked && r.optimized_stop_sequence;
      return {
        seq: useTwoOpt ? r.optimized_stop_sequence : r.stop_sequence,
        dist: useTwoOpt ? r.optimized_distance : r.total_distance
      };
    }

    function stopAnim() {
      if (animTimer) {
        clearInterval(animTimer);
        animTimer = null;
      }
      document.getElementById("playBtn").innerHTML = "&#9654; Animate Route";
    }

    function togglePlay() {
      if (!currentData) return;
      if (animTimer) {
        stopAnim();
        return;
      }
      const totalLegs = getActiveTour(currentData).seq.length - 1;
      if (animLegIndex < 0 || animLegIndex >= totalLegs) animLegIndex = 0;
      document.getElementById("playBtn").innerHTML = "&#10074;&#10074; Pause";
      renderMap(currentData);
      animTimer = setInterval(() => {
        if (animLegIndex < totalLegs) {
          animLegIndex += 1;
          renderMap(currentData);
        } else {
          stopAnim();
        }
      }, 950);
    }

    function stepRoute(delta) {
      if (!currentData) return;
      stopAnim();
      const totalLegs = getActiveTour(currentData).seq.length - 1;
      if (animLegIndex < 0) animLegIndex = 1;
      else animLegIndex = Math.min(totalLegs, Math.max(0, animLegIndex + delta));
      renderMap(currentData);
    }

    function resetRoute() {
      stopAnim();
      animLegIndex = -1;
      if (currentData) renderMap(currentData);
    }

    function renderKPIs(d) {
      const p = d.packing;
      const r = d.route;
      const s = d.sorting;
      const twoOptLine = r.optimized_distance !== null ? `2-Opt: ${r.optimized_distance.toFixed(2)} km` : "2-Opt disabled";
      document.getElementById("kpis").innerHTML = `
        <div class="kpi"><div class="label">Parcels Packed</div><div class="val">${p.selected_count} / ${d.total_parcels}</div><div class="sub">${s.algorithm} (${s.comparisons} comps)</div></div>
        <div class="kpi"><div class="label">Capacity Used</div><div class="val">${p.total_weight} / ${p.capacity} kg</div><div class="sub">${p.utilization_pct.toFixed(1)}% utilization</div></div>
        <div class="kpi"><div class="label">Optimal DP Value</div><div class="val">${p.total_value}</div><div class="sub">DP runtime: ${p.runtime_ms.toFixed(3)} ms</div></div>
        <div class="kpi"><div class="label">Route Distance (NN)</div><div class="val">${r.total_distance.toFixed(2)} km</div><div class="sub">${twoOptLine}</div></div>
        <div class="kpi"><div class="label">Total Pipeline Time</div><div class="val">${d.total_runtime_ms.toFixed(3)} ms</div><div class="sub">${r.required_stops.length} delivery stops</div></div>
      `;
    }

    function renderMap(d) {
      const svg = document.getElementById("map");
      const r = d.route;
      const tour = getActiveTour(d);
      const activeSeq = tour.seq;
      const totalLegs = Math.max(0, activeSeq.length - 1);
      const legsToShow = animLegIndex < 0 ? totalLegs : Math.min(animLegIndex, totalLegs);

      document.getElementById("routeBadge").textContent = `${tour.dist.toFixed(2)} km`;
      document.getElementById("routeSummary").innerHTML =
        `<div><b>NN Tour:</b> ${r.stop_sequence.join(" &rarr; ")} (${r.total_distance.toFixed(2)} km)</div>` +
        (r.optimized_stop_sequence ? `<div><b>2-Opt Tour:</b> ${r.optimized_stop_sequence.join(" &rarr; ")} (${r.optimized_distance.toFixed(2)} km)</div>` : "") +
        `<div><b>Expanded Road Path:</b> ${r.expanded_road_path.join(" &rarr; ")}</div>`;

      if (animLegIndex < 0) {
        document.getElementById("stepStatus").textContent = `Showing full tour (${totalLegs} legs)`;
      } else if (legsToShow === 0) {
        document.getElementById("stepStatus").textContent = `At Depot ${activeSeq[0]} (ready to depart)`;
      } else {
        document.getElementById("stepStatus").textContent = `Leg ${legsToShow}/${totalLegs}: ${activeSeq[legsToShow - 1]} -> ${activeSeq[legsToShow]}`;
      }

      const nodesById = {};
      d.graph.nodes.forEach(n => nodesById[n.node_id] = n);
      const reqSet = new Set(r.required_stops);
      const orderMap = {};
      activeSeq.slice(1, -1).forEach((sid, idx) => { orderMap[sid] = idx + 1; });

      let out = `<defs><marker id="arrow" markerWidth="4" markerHeight="4" refX="3.2" refY="2" orient="auto"><path d="M0,0 L4,2 L0,4 z" fill="#38bdf8"/></marker></defs>`;

      for (const e of d.graph.edges) {
        const a = nodesById[e.source], b = nodesById[e.target];
        out += `<line x1="${a.x}" y1="${100 - a.y}" x2="${b.x}" y2="${100 - b.y}" stroke="#334155" stroke-width="0.45" />`;
        if (d.graph.nodes.length <= 15) {
          const mx = (a.x + b.x) / 2, my = 100 - (a.y + b.y) / 2;
          out += `<text x="${mx}" y="${my - 0.6}" fill="#64748b" font-size="2.1" text-anchor="middle">${e.distance}</text>`;
        }
      }

      for (let i = 0; i < legsToShow; i++) {
        const key = `${activeSeq[i]}->${activeSeq[i+1]}`;
        const road = r.pairwise_paths[key] || [activeSeq[i], activeSeq[i+1]];
        const isCurrent = animLegIndex >= 0 && i === legsToShow - 1;
        const strokeCol = isCurrent ? "#facc15" : "#38bdf8";
        for (let k = 0; k < road.length - 1; k++) {
          const a = nodesById[road[k]], b = nodesById[road[k+1]];
          out += `<line x1="${a.x}" y1="${100 - a.y}" x2="${b.x}" y2="${100 - b.y}" stroke="${strokeCol}" stroke-width="${isCurrent ? 1.25 : 0.9}" marker-end="url(#arrow)" opacity="0.92" />`;
        }
      }

      for (const n of d.graph.nodes) {
        const cy = 100 - n.y;
        const fill = n.is_depot ? "#f59e0b" : (reqSet.has(n.node_id) ? "#2563eb" : "#64748b");
        const rad = n.is_depot ? 2.4 : (reqSet.has(n.node_id) ? 1.85 : 1.25);
        const tag = n.is_depot ? `${n.node_id} (Depot)` : (orderMap[n.node_id] ? `[${orderMap[n.node_id]}] ${n.node_id}` : n.node_id);
        out += `<circle cx="${n.x}" cy="${cy}" r="${rad}" fill="${fill}" stroke="#f8fafc" stroke-width="0.35"><title>${n.node_id}: ${n.name}</title></circle>`;
        if (d.graph.nodes.length <= 35 || n.is_depot || reqSet.has(n.node_id)) {
          out += `<text x="${n.x}" y="${cy - 2.6}" fill="#e2e8f0" font-size="2.55" text-anchor="middle">${tag}</text>`;
        }
      }

      if (animLegIndex >= 0 && activeSeq.length > 0) {
        const curNode = nodesById[activeSeq[legsToShow]];
        if (curNode) {
          out += `<circle cx="${curNode.x}" cy="${100 - curNode.y}" r="3.4" fill="none" stroke="#facc15" stroke-width="0.8" />`;
        }
      }

      svg.innerHTML = out;
    }

    function renderPackingChart(d) {
      const svg = document.getElementById("packingChart");
      const parcels = d.sorting.parcels.slice(0, 14);
      const selected = new Set(d.packing.selected_ids);
      document.getElementById("packChartBadge").textContent = `${d.packing.selected_count}/${d.total_parcels} packed`;

      const maxVal = Math.max(...parcels.map(p => p.value), 10);
      const leftPad = 70, rightPad = 75, topPad = 14, rowH = Math.min(22, 245 / Math.max(1, parcels.length));
      const barMaxW = 560 - leftPad - rightPad;

      let out = "";
      parcels.forEach((p, idx) => {
        const y = topPad + idx * rowH;
        const bw = (p.value / maxVal) * barMaxW;
        const isSel = selected.has(p.parcel_id);
        const color = isSel ? "#22c55e" : "#475569";
        out += `<text x="${leftPad - 6}" y="${y + rowH * 0.65}" fill="#cbd5e1" font-size="10.5" text-anchor="end">${p.parcel_id} (${p.weight}kg)</text>`;
        out += `<rect x="${leftPad}" y="${y + 2}" width="${bw.toFixed(1)}" height="${(rowH - 5).toFixed(1)}" rx="3" fill="${color}" />`;
        out += `<text x="${leftPad + bw + 5}" y="${y + rowH * 0.65}" fill="#94a3b8" font-size="10">${p.value} (${isSel ? "IN" : "OUT"})</text>`;
      });
      if (d.sorting.parcels.length > 14) {
        out += `<text x="280" y="274" fill="#64748b" font-size="10" text-anchor="middle">Showing top 14 prioritized parcels</text>`;
      }
      svg.innerHTML = out;
    }

    function renderStepRuntimeChart(d) {
      const svg = document.getElementById("stepRuntimeChart");
      document.getElementById("stepChartBadge").textContent = `${d.total_runtime_ms.toFixed(3)} ms total`;
      const steps = [
        { name: "Sorting", ms: d.sorting.runtime_ms, color: "#f59e0b" },
        { name: "Knapsack DP", ms: d.packing.runtime_ms, color: "#3b82f6" },
        { name: "Dijkstra APSP", ms: d.route.dijkstra_runtime_ms, color: "#10b981" },
        { name: "NN TSP", ms: d.route.tsp_runtime_ms, color: "#a78bfa" },
        { name: "2-Opt", ms: d.route.two_opt_runtime_ms || 0, color: "#ec4899" }
      ];
      const maxMs = Math.max(...steps.map(s => s.ms), 0.01);
      const padL = 55, padR = 20, padT = 20, padB = 46;
      const plotW = 560 - padL - padR, plotH = 280 - padT - padB;
      const slotW = plotW / steps.length;

      let out = `<line x1="${padL}" y1="${padT + plotH}" x2="${560 - padR}" y2="${padT + plotH}" stroke="#475569" stroke-width="1"/>`;
      for (let g = 0; g <= 4; g++) {
        const gy = padT + (plotH * g) / 4;
        const val = ((1 - g / 4) * maxMs).toFixed(2);
        out += `<line x1="${padL}" y1="${gy}" x2="${560 - padR}" y2="${gy}" stroke="#1e293b" stroke-dasharray="3 3"/>`;
        out += `<text x="${padL - 6}" y="${gy + 3}" fill="#64748b" font-size="9.5" text-anchor="end">${val}</text>`;
      }
      steps.forEach((s, i) => {
        const bh = (s.ms / maxMs) * plotH;
        const bx = padL + i * slotW + slotW * 0.2;
        const bw = slotW * 0.6;
        const by = padT + plotH - bh;
        out += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="4" fill="${s.color}" />`;
        out += `<text x="${(bx + bw / 2).toFixed(1)}" y="${(by - 5).toFixed(1)}" fill="#e2e8f0" font-size="10" text-anchor="middle">${s.ms.toFixed(3)}ms</text>`;
        out += `<text x="${(bx + bw / 2).toFixed(1)}" y="${padT + plotH + 16}" fill="#cbd5e1" font-size="10.5" text-anchor="middle">${s.name}</text>`;
      });
      svg.innerHTML = out;
    }

    function renderScalingChart(rows) {
      const svg = document.getElementById("scalingChart");
      document.getElementById("scaleChartBadge").textContent = `${rows.length} dataset scales`;
      const padL = 48, padR = 20, padT = 22, padB = 52;
      const plotW = 560 - padL - padR, plotH = 280 - padT - padB;
      const series = [
        { key: "knapsack_dp_ms", label: "Knapsack DP", color: "#3b82f6" },
        { key: "dijkstra_ms", label: "Dijkstra", color: "#10b981" },
        { key: "sorting_ms", label: "Merge Sort", color: "#f59e0b" },
        { key: "tsp_nn_ms", label: "NN TSP", color: "#a78bfa" }
      ];
      const maxY = Math.max(...rows.flatMap(r => series.map(s => r[s.key])), 1);

      let out = `<line x1="${padL}" y1="${padT + plotH}" x2="${560 - padR}" y2="${padT + plotH}" stroke="#475569"/>`;
      for (let g = 0; g <= 4; g++) {
        const gy = padT + (plotH * g) / 4;
        const val = ((1 - g / 4) * maxY).toFixed(1);
        out += `<line x1="${padL}" y1="${gy}" x2="${560 - padR}" y2="${gy}" stroke="#1e293b" stroke-dasharray="3 3"/>`;
        out += `<text x="${padL - 6}" y="${gy + 3}" fill="#64748b" font-size="9.5" text-anchor="end">${val}</text>`;
      }
      rows.forEach((r, idx) => {
        const x = padL + (idx / Math.max(1, rows.length - 1)) * plotW;
        out += `<text x="${x}" y="${padT + plotH + 15}" fill="#94a3b8" font-size="9.5" text-anchor="middle">${r.label.split(" ")[0]}</text>`;
        out += `<text x="${x}" y="${padT + plotH + 27}" fill="#64748b" font-size="8.5" text-anchor="middle">${r.num_parcels}p/${r.num_nodes}n</text>`;
      });

      series.forEach((s, si) => {
        const pts = rows.map((r, idx) => {
          const x = padL + (idx / Math.max(1, rows.length - 1)) * plotW;
          const y = padT + plotH - (r[s.key] / maxY) * plotH;
          return `${x.toFixed(1)},${y.toFixed(1)}`;
        }).join(" ");
        out += `<polyline fill="none" stroke="${s.color}" stroke-width="2.2" points="${pts}" />`;
        rows.forEach((r, idx) => {
          const x = padL + (idx / Math.max(1, rows.length - 1)) * plotW;
          const y = padT + plotH - (r[s.key] / maxY) * plotH;
          out += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.2" fill="${s.color}"><title>${s.label} (${r.label}): ${r[s.key]} ms</title></circle>`;
        });
        out += `<rect x="${padL + 10 + si * 115}" y="6" width="9" height="9" rx="2" fill="${s.color}" />`;
        out += `<text x="${padL + 23 + si * 115}" y="14" fill="#cbd5e1" font-size="9.5">${s.label}</text>`;
      });
      svg.innerHTML = out;
    }

    function renderSortingChart(rows) {
      const svg = document.getElementById("sortChartBadge");
      svg.textContent = "O(n log n) vs O(n^2)";
      const chart = document.getElementById("sortingChart");
      const padL = 48, padR = 20, padT = 22, padB = 42;
      const plotW = 560 - padL - padR, plotH = 280 - padT - padB;
      const series = [
        { key: "merge_sort_ms", label: "Merge Sort", color: "#38bdf8" },
        { key: "quick_sort_ms", label: "Quick Sort", color: "#22c55e" },
        { key: "insertion_sort_ms", label: "Insertion Sort", color: "#f87171" }
      ];
      const maxY = Math.max(...rows.flatMap(r => series.map(s => r[s.key])), 1);

      let out = `<line x1="${padL}" y1="${padT + plotH}" x2="${560 - padR}" y2="${padT + plotH}" stroke="#475569"/>`;
      for (let g = 0; g <= 4; g++) {
        const gy = padT + (plotH * g) / 4;
        const val = ((1 - g / 4) * maxY).toFixed(0);
        out += `<line x1="${padL}" y1="${gy}" x2="${560 - padR}" y2="${gy}" stroke="#1e293b" stroke-dasharray="3 3"/>`;
        out += `<text x="${padL - 6}" y="${gy + 3}" fill="#64748b" font-size="9.5" text-anchor="end">${val}ms</text>`;
      }
      rows.forEach((r, idx) => {
        const x = padL + (idx / Math.max(1, rows.length - 1)) * plotW;
        out += `<text x="${x}" y="${padT + plotH + 16}" fill="#94a3b8" font-size="9.5" text-anchor="middle">n=${r.num_parcels}</text>`;
      });
      series.forEach((s, si) => {
        const pts = rows.map((r, idx) => {
          const x = padL + (idx / Math.max(1, rows.length - 1)) * plotW;
          const y = padT + plotH - (r[s.key] / maxY) * plotH;
          return `${x.toFixed(1)},${y.toFixed(1)}`;
        }).join(" ");
        out += `<polyline fill="none" stroke="${s.color}" stroke-width="2.2" points="${pts}" />`;
        rows.forEach((r, idx) => {
          const x = padL + (idx / Math.max(1, rows.length - 1)) * plotW;
          const y = padT + plotH - (r[s.key] / maxY) * plotH;
          out += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.2" fill="${s.color}"><title>${s.label} (n=${r.num_parcels}): ${r[s.key]} ms</title></circle>`;
        });
        out += `<rect x="${padL + 10 + si * 135}" y="6" width="9" height="9" rx="2" fill="${s.color}" />`;
        out += `<text x="${padL + 23 + si * 135}" y="14" fill="#cbd5e1" font-size="9.5">${s.label}</text>`;
      });
      chart.innerHTML = out;
    }

    function renderLegs(d) {
      document.getElementById("legsBadge").textContent = `${d.route.legs.length} legs`;
      const tbody = document.querySelector("#legsTable tbody");
      tbody.innerHTML = d.route.legs.map((leg, i) => `
        <tr>
          <td>${i + 1}</td>
          <td><b>${leg.from_stop} &rarr; ${leg.to_stop}</b></td>
          <td>${leg.distance.toFixed(2)}</td>
          <td>${leg.road_path.join(" &rarr; ")}</td>
        </tr>
      `).join("");
    }

    function renderParcels(d) {
      document.getElementById("packBadge").textContent = `${d.packing.selected_count} selected`;
      const selected = new Set(d.packing.selected_ids);
      const tbody = document.querySelector("#parcelTable tbody");
      tbody.innerHTML = d.sorting.parcels.map((p, idx) => `
        <tr>
          <td>${idx + 1}</td>
          <td><b>${p.parcel_id}</b></td>
          <td>${selected.has(p.parcel_id) ? '<span class="pill-ok">SELECTED</span>' : '<span class="pill-no">DEFERRED</span>'}</td>
          <td>P${p.priority}</td>
          <td>${p.deadline_hours.toFixed(1)}h</td>
          <td>${p.weight} kg</td>
          <td>${p.value}</td>
          <td>${p.destination}</td>
          <td>${p.description}</td>
        </tr>
      `).join("");
    }

    function renderDP(d) {
      const dp = d.packing.dp_snapshot;
      document.getElementById("dpBadge").textContent = `${dp.rows.length} rows x ${dp.cols.length} cols`;
      let html = `<table><thead><tr><th>i \\ w</th>${dp.cols.map(c => `<th class="dp-cell">${c}</th>`).join("")}</tr></thead><tbody>`;
      for (const r of dp.rows) {
        html += `<tr><td><b>${r.label}</b></td>${r.values.map(v => `<td class="dp-cell">${v}</td>`).join("")}</tr>`;
      }
      html += `</tbody></table>`;
      document.getElementById("dpWrap").innerHTML = html;
    }

    function renderBenchmarks(b) {
      const el = document.getElementById("benchmarkSection");
      if (!b) {
        document.getElementById("scalingChart").innerHTML = `<text x="280" y="140" fill="#94a3b8" font-size="12" text-anchor="middle">Click "Run Live Benchmarks" to generate scaling graph</text>`;
        document.getElementById("sortingChart").innerHTML = `<text x="280" y="140" fill="#94a3b8" font-size="12" text-anchor="middle">Click "Run Live Benchmarks" to generate sorting graph</text>`;
        el.innerHTML = "";
        return;
      }
      renderScalingChart(b.pipeline_benchmarks);
      renderSortingChart(b.sorting_benchmarks);

      const pRows = b.pipeline_benchmarks.map(r => `
        <tr>
          <td><b>${r.label}</b></td><td>${r.sorting_ms}</td><td>${r.knapsack_dp_ms}</td>
          <td>${r.dijkstra_ms}</td><td>${r.tsp_nn_ms}</td><td>${r.two_opt_ms}</td>
          <td><b>${r.total_ms}</b></td><td>-${r.route_improvement_pct}%</td>
        </tr>
      `).join("");
      const sRows = b.sorting_benchmarks.map(r => `
        <tr>
          <td><b>${r.num_parcels}</b></td>
          <td>${r.merge_sort_ms} ms (${r.merge_sort_comparisons})</td>
          <td>${r.quick_sort_ms} ms (${r.quick_sort_comparisons})</td>
          <td>${r.insertion_sort_ms} ms (${r.insertion_sort_comparisons})</td>
        </tr>
      `).join("");
      el.innerHTML = `
        <div class="card">
          <h2>Phase 4: Pipeline Runtime Benchmarks (ms) <span class="badge">${b.trials_per_scale} trials avg</span></h2>
          <div class="table-wrap"><table>
            <thead><tr><th>Scale</th><th>Sort</th><th>DP</th><th>Dijkstra</th><th>NN TSP</th><th>2-Opt</th><th>Total</th><th>2-Opt Saved</th></tr></thead>
            <tbody>${pRows}</tbody>
          </table></div>
        </div>
        <div class="card">
          <h2>Phase 4: Sorting Algorithm Comparison <span class="badge">ms (comparisons)</span></h2>
          <div class="table-wrap"><table>
            <thead><tr><th>Parcels (n)</th><th>Merge Sort</th><th>Quick Sort</th><th>Insertion Sort</th></tr></thead>
            <tbody>${sRows}</tbody>
          </table></div>
        </div>
      `;
    }

    runPlan();
  </script>
</body>
</html>
"""


def build_plan_payload(
    dataset_file: str,
    capacity_override: int | None,
    sort_algo: str,
    enable_two_opt: bool,
) -> Dict[str, Any]:
    """Run CourierPlanner and serialize everything needed for the browser UI."""
    safe_name = Path(dataset_file).name
    dataset_path = DATASETS_DIR / safe_name
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {safe_name}")

    name, capacity, depot_id, parcels, graph = load_dataset(dataset_path)
    if capacity_override is not None and capacity_override > 0:
        capacity = capacity_override

    planner = CourierPlanner(sort_algorithm=sort_algo, enable_two_opt=enable_two_opt)
    plan = planner.plan(
        dataset_name=name,
        parcels=parcels,
        graph=graph,
        depot_id=depot_id,
        vehicle_capacity=capacity,
    )

    dp = plan.packing_result.dp_table
    cap = plan.packing_result.capacity
    col_step = 1 if cap <= 25 else max(1, cap // 16)
    col_indices = list(range(0, cap + 1, col_step))
    if col_indices[-1] != cap:
        col_indices.append(cap)

    row_step = 1 if len(dp) <= 20 else max(1, len(dp) // 16)
    row_indices = list(range(0, len(dp), row_step))
    if row_indices[-1] != len(dp) - 1:
        row_indices.append(len(dp) - 1)

    dp_rows = []
    for r_idx in row_indices:
        label = "0 (Empty)" if r_idx == 0 else plan.sorting_result.sorted_parcels[r_idx - 1].parcel_id
        dp_rows.append({"label": label, "values": [dp[r_idx][c] for c in col_indices]})

    benchmarks = None
    if BENCHMARKS_JSON.exists():
        benchmarks = json.loads(BENCHMARKS_JSON.read_text(encoding="utf-8"))

    route = plan.route_result
    return {
        "dataset_name": plan.dataset_name,
        "total_parcels": len(parcels),
        "total_runtime_ms": plan.total_runtime_ms,
        "sorting": {
            "algorithm": plan.sorting_result.algorithm,
            "comparisons": plan.sorting_result.comparisons,
            "runtime_ms": plan.sorting_result.runtime_ms,
            "parcels": [
                {
                    "parcel_id": p.parcel_id,
                    "destination": p.destination,
                    "weight": p.weight,
                    "value": p.value,
                    "priority": p.priority,
                    "deadline_hours": p.deadline_hours,
                    "description": p.description,
                }
                for p in plan.sorting_result.sorted_parcels
            ],
        },
        "packing": {
            "capacity": plan.packing_result.capacity,
            "total_weight": plan.packing_result.total_weight,
            "total_value": plan.packing_result.total_value,
            "utilization_pct": plan.packing_result.utilization_pct,
            "selected_count": len(plan.packing_result.selected_parcels),
            "selected_ids": [p.parcel_id for p in plan.packing_result.selected_parcels],
            "runtime_ms": plan.packing_result.runtime_ms,
            "dp_snapshot": {"cols": col_indices, "rows": dp_rows},
        },
        "route": {
            "depot_id": route.depot_id,
            "required_stops": route.required_stops,
            "stop_sequence": route.stop_sequence,
            "expanded_road_path": route.expanded_road_path,
            "total_distance": route.total_distance,
            "dijkstra_runtime_ms": route.dijkstra_runtime_ms,
            "tsp_runtime_ms": route.tsp_runtime_ms,
            "two_opt_runtime_ms": route.two_opt_runtime_ms,
            "optimized_stop_sequence": route.optimized_stop_sequence,
            "optimized_distance": route.optimized_distance,
            "legs": [
                {
                    "from_stop": leg.from_stop,
                    "to_stop": leg.to_stop,
                    "distance": leg.distance,
                    "road_path": leg.road_path,
                }
                for leg in route.legs
            ],
            "pairwise_paths": {f"{a}->{b}": path for (a, b), path in route.pairwise_paths.items()},
        },
        "graph": {
            "nodes": [
                {
                    "node_id": n.node_id,
                    "name": n.name,
                    "x": n.x,
                    "y": n.y,
                    "is_depot": n.is_depot,
                }
                for n in graph.nodes.values()
            ],
            "edges": [{"source": u, "target": v, "distance": dist} for u, v, dist in graph.unique_edges()],
        },
        "benchmarks": benchmarks,
    }


class CourierWebHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the dashboard HTML and JSON planning API."""

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/plan":
            params = parse_qs(parsed.query)
            dataset = params.get("dataset", ["small_courier.json"])[0]
            cap_str = params.get("capacity", [""])[0]
            capacity = int(cap_str) if cap_str.isdigit() else None
            sort_algo = params.get("sort_algo", ["merge_sort"])[0]
            two_opt = params.get("two_opt", ["1"])[0] == "1"

            try:
                payload = build_plan_payload(dataset, capacity, sort_algo, two_opt)
                body = json.dumps(payload).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as exc:
                err = json.dumps({"error": str(exc)}).encode("utf-8")
                self.send_response(HTTPStatus.BAD_REQUEST)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
            return

        if parsed.path == "/api/benchmarks":
            payload = run_all_benchmarks(BENCHMARKS_DIR, trials=3)
            body = json.dumps(payload).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def log_message(self, format: str, *args: Any) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Courier Planning web dashboard in browser")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    args = parser.parse_args()

    ensure_standard_datasets(DATASETS_DIR)
    server = ThreadingHTTPServer((args.host, args.port), CourierWebHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"Intelligent Courier Dashboard running at {url}")
    print("Press Ctrl+C to stop.")

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.server_close()


if __name__ == "__main__":
    main()
