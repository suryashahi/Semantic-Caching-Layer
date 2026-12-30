"""Analytics JSON endpoint and interactive live demo dashboard."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from app.api.security import require_admin_token

router = APIRouter()

_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Semantic Caching Layer — Live Demo & Analytics</title>
<style>
  :root {
    --bg: #0b1020;
    --card: #131b31;
    --card-alt: #0f1629;
    --border: #253152;
    --text: #e8eefc;
    --muted: #93a3c8;
    --hit: #22c55e;
    --miss: #f59e0b;
    --bypass: #60a5fa;
    --accent: #7c3aed;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 24px; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); max-width: 1180px; margin-inline: auto;
  }
  .header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; flex-wrap: wrap; gap: 12px; }
  h1 { margin: 0; font-size: 1.45rem; }
  .subtitle { color: var(--muted); font-size: 0.9rem; margin-top: 4px; }
  .btn {
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    padding: 8px 14px; border-radius: 8px; cursor: pointer; font-size: 0.85rem; transition: 0.15s;
  }
  .btn:hover { border-color: var(--accent); background: #1a2442; }
  .btn-primary { background: var(--accent); border-color: var(--accent); font-weight: 600; }
  .btn-primary:hover { background: #6d28d9; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 14px; margin-bottom: 20px; }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 18px;
  }
  .label { color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; font-weight: 600; }
  .value { font-size: 1.65rem; font-weight: 700; margin-top: 6px; }
  .sub { color: var(--muted); font-size: 0.8rem; margin-top: 4px; }
  .demo-row { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 10px; align-items: center; }
  input[type=text], select {
    background: var(--card-alt); color: var(--text); border: 1px solid var(--border);
    padding: 10px 12px; border-radius: 8px; font-size: 0.92rem;
  }
  #promptInput { flex: 1; min-width: 240px; }
  .presets { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; }
  .preset { font-size: 0.8rem; padding: 6px 10px; }
  .result-box {
    margin-top: 14px; padding: 14px; border-radius: 10px; background: var(--card-alt);
    border: 1px solid var(--border); display: none;
  }
  .result-meta { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; font-size: 0.85rem; margin-bottom: 8px; }
  .result-text { white-space: pre-wrap; line-height: 1.45; font-size: 0.92rem; color: #dbe5ff; }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
  th, td { text-align: left; padding: 9px 8px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; }
  .badge { padding: 2px 9px; border-radius: 999px; font-size: 0.75rem; font-weight: 700; }
  .HIT { background: rgba(34,197,94,0.18); color: var(--hit); }
  .MISS { background: rgba(245,158,11,0.18); color: var(--miss); }
  .BYPASS { background: rgba(96,165,250,0.18); color: var(--bypass); }
  a { color: #a78bfa; text-decoration: none; }
</style>
</head>
<body>
  <div class="header">
    <div>
      <h1>⚡ Semantic Caching Layer — Live Demo</h1>
      <div class="subtitle" id="meta">Loading runtime...</div>
    </div>
    <div style="display:flex; gap:8px; align-items:center;">
      <a class="btn" href="/docs" target="_blank">API Docs</a>
      <button class="btn" onclick="refresh()">Refresh</button>
      <button class="btn" onclick="resetMetrics()">Reset Metrics</button>
    </div>
  </div>

  <div class="card">
    <div class="label">Try It Live (Miss → Paraphrase Hit → Guard Block → Volatile Bypass)</div>
    <div class="demo-row">
      <input id="promptInput" type="text" placeholder="Ask a question..." value="Steps to reset a forgotten password?" />
      <select id="nsSelect">
        <option value="support_v2">support_v2</option>
        <option value="billing_v1">billing_v1</option>
      </select>
      <label style="font-size:0.84rem; color:var(--muted); display:flex; align-items:center; gap:5px;">
        <input id="bypassChk" type="checkbox" /> Bypass
      </label>
      <button class="btn btn-primary" id="sendBtn" onclick="sendQuery()">Send Prompt</button>
    </div>
    <div class="presets">
      <button class="btn preset" onclick="runPreset('Steps to reset a forgotten password?', 'support_v2', false)">1. Seed Password Reset</button>
      <button class="btn preset" onclick="runPreset('How can I change my account password if I forgot it?', 'support_v2', false)">2. Paraphrase HIT</button>
      <button class="btn preset" onclick="runPreset('What is the refund window for Pro plans in 2025?', 'billing_v1', false)">3. Seed Billing 2025</button>
      <button class="btn preset" onclick="runPreset('What is the refund window for Pro plans in 2026?', 'billing_v1', false)">4. Guard Block (2026 ≠ 2025)</button>
      <button class="btn preset" onclick="runPreset('What is the latest refund window?', 'billing_v1', false)">5. Volatile Bypass ("latest")</button>
    </div>
    <div class="result-box" id="resultBox">
      <div class="result-meta" id="resultMeta"></div>
      <div class="result-text" id="resultText"></div>
    </div>
  </div>

  <div class="grid">
    <div class="card" style="margin:0;"><div class="label">Total Requests</div><div class="value" id="total">0</div><div class="sub" id="breakdown">0 hit / 0 miss / 0 bypass</div></div>
    <div class="card" style="margin:0;"><div class="label">Cache Hit Rate</div><div class="value" id="hitRate">0%</div><div class="sub" id="guards">0 guard rejections</div></div>
    <div class="card" style="margin:0;"><div class="label">Avg Latency Saved</div><div class="value" id="latSaved">0 ms</div><div class="sub" id="p95">Hit P95: 0 ms | Miss P95: 0 ms</div></div>
    <div class="card" style="margin:0;"><div class="label">Tokens Saved</div><div class="value" id="tokens">0</div><div class="sub" id="embed">Embed P95: 0 ms</div></div>
    <div class="card" style="margin:0;"><div class="label">Est. Dollars Saved</div><div class="value" id="dollars">$0.0000</div><div class="sub" id="entries">0 cached vectors</div></div>
  </div>

  <div class="card">
    <div class="label" style="margin-bottom:10px;">Namespaces</div>
    <table>
      <thead><tr><th>Namespace</th><th>Requests</th><th>Hits</th><th>Misses</th><th>Hit Rate</th><th>Guard Blocks</th><th>Tokens Saved</th><th>$ Saved</th></tr></thead>
      <tbody id="nsRows"><tr><td colspan="8" style="color:var(--muted);">No traffic yet.</td></tr></tbody>
    </table>
  </div>

  <div class="card">
    <div class="label" style="margin-bottom:10px;">Recent Requests</div>
    <table>
      <thead><tr><th>Outcome</th><th>Namespace</th><th>Query</th><th>Sim</th><th>Latency</th><th>Tokens Saved</th><th>Detail</th></tr></thead>
      <tbody id="evRows"><tr><td colspan="7" style="color:var(--muted);">No events yet.</td></tr></tbody>
    </table>
  </div>

<script>
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

function runPreset(query, ns, bypass) {
  document.getElementById('promptInput').value = query;
  document.getElementById('nsSelect').value = ns;
  document.getElementById('bypassChk').checked = bypass;
  sendQuery();
}

async function sendQuery() {
  const btn = document.getElementById('sendBtn');
  const query = document.getElementById('promptInput').value.trim();
  if (!query) return;
  btn.disabled = true;
  btn.textContent = 'Running...';
  try {
    const res = await fetch('/v1/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        query,
        namespace: document.getElementById('nsSelect').value,
        bypass_cache: document.getElementById('bypassChk').checked,
      }),
    });
    const d = await res.json();
    const box = document.getElementById('resultBox');
    box.style.display = 'block';
    if (!res.ok) {
      document.getElementById('resultMeta').innerHTML = `<span class="badge MISS">ERROR ${res.status}</span>`;
      document.getElementById('resultText').textContent = d.detail || 'Request failed';
      return;
    }
    const outcome = d.bypassed ? 'BYPASS' : (d.cache_hit ? 'HIT' : 'MISS');
    document.getElementById('resultMeta').innerHTML =
      `<span class="badge ${outcome}">${outcome}</span>` +
      `<span>Latency: <b>${d.latency_ms} ms</b></span>` +
      `<span>Similarity: <b>${d.similarity ?? '-'}</b></span>` +
      `<span>Tokens saved: <b>${d.tokens_saved}</b></span>` +
      `<span>Reason: <code>${esc(d.reason)}</code></span>`;
    document.getElementById('resultText').textContent = d.response;
    await refresh();
  } finally {
    btn.disabled = false;
    btn.textContent = 'Send Prompt';
  }
}

async function refresh() {
  const res = await fetch('/v1/analytics');
  const d = await res.json();
  document.getElementById('meta').textContent =
    `Backend: ${d.runtime.store_backend} · Embedder: ${d.runtime.embedder} · LLM: ${d.runtime.llm_provider} (${d.runtime.llm_model}) · Threshold τ = ${d.runtime.similarity_threshold}`;
  document.getElementById('total').textContent = d.total_requests;
  document.getElementById('breakdown').textContent = `${d.cache_hits} hit / ${d.cache_misses} miss / ${d.cache_bypasses} bypass`;
  document.getElementById('hitRate').textContent = `${d.hit_rate_pct.toFixed(1)}%`;
  document.getElementById('guards').textContent = `${d.guard_rejections} guard rejections`;
  document.getElementById('latSaved').textContent = `${d.avg_latency_saved_ms.toFixed(1)} ms`;
  document.getElementById('p95').textContent = `Hit P95: ${d.hit_latency_p95_ms.toFixed(1)} ms | Miss P95: ${d.miss_latency_p95_ms.toFixed(1)} ms`;
  document.getElementById('tokens').textContent = d.total_tokens_saved.toLocaleString();
  document.getElementById('embed').textContent = `Embed P95: ${d.embed_latency_p95_ms.toFixed(1)} ms`;
  document.getElementById('dollars').textContent = `$${d.estimated_dollars_saved.toFixed(4)}`;
  document.getElementById('entries').textContent = `${d.runtime.stored_entries} cached entries`;

  const nsEntries = Object.entries(d.namespaces || {});
  document.getElementById('nsRows').innerHTML = nsEntries.length ? nsEntries.map(([name, s]) =>
    `<tr><td>${esc(name)}</td><td>${s.requests}</td><td>${s.hits}</td><td>${s.misses}</td><td>${(s.hit_rate*100).toFixed(1)}%</td><td>${s.guard_rejections}</td><td>${s.tokens_saved}</td><td>$${s.estimated_dollars_saved.toFixed(4)}</td></tr>`
  ).join('') : '<tr><td colspan="8" style="color:var(--muted);">No traffic yet.</td></tr>';

  const events = d.recent_events || [];
  document.getElementById('evRows').innerHTML = events.length ? events.map(e =>
    `<tr><td><span class="badge ${esc(e.outcome)}">${esc(e.outcome)}</span></td><td>${esc(e.namespace)}</td><td>${esc(e.query)}</td><td>${e.similarity ?? '-'}</td><td>${e.latency_ms} ms</td><td>${e.tokens_saved}</td><td>${esc(e.reason ?? '')}</td></tr>`
  ).join('') : '<tr><td colspan="7" style="color:var(--muted);">No events yet.</td></tr>';
}

async function resetMetrics() {
  let res = await fetch('/v1/analytics/reset', { method: 'POST' });
  if (res.status === 403) {
    const token = window.prompt('Admin token required to reset analytics:');
    if (!token) return;
    res = await fetch('/v1/analytics/reset', {
      method: 'POST',
      headers: { 'X-Admin-Token': token },
    });
    if (!res.ok) {
      window.alert('Invalid admin token (403 Forbidden).');
      return;
    }
  }
  await refresh();
}

refresh();
setInterval(refresh, 4000);
</script>
</body>
</html>
"""


@router.get("/v1/analytics", tags=["analytics"])
async def analytics_summary(request: Request) -> dict[str, Any]:
    orch = request.app.state.orchestrator
    snap = orch.metrics.snapshot()
    snap["runtime"] = {
        "store_backend": orch.store.backend_name,
        "embedder": orch.embedder.model_name,
        "llm_provider": orch.llm.provider_name,
        "llm_model": orch.llm.model_name,
        "similarity_threshold": orch.config.similarity_threshold,
        "active_vectors_by_namespace": orch.lookup.namespace_stats(),
        "stored_entries": orch.store.count(),
    }
    return snap


@router.post("/v1/analytics/reset", tags=["analytics"])
async def reset_analytics(request: Request) -> dict[str, str]:
    require_admin_token(request)
    request.app.state.orchestrator.metrics.reset()
    return {"status": "reset"}


@router.get("/dashboard", response_class=HTMLResponse, tags=["analytics"])
async def analytics_dashboard() -> str:
    return _DASHBOARD_HTML
