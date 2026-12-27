let activeArm = "B";
let currentZoom = 1.0;
let activeCitations = [];
let activeCiteIndex = 0;
let isWorking = false;

const el = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

async function loadStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    const pillModel = el("pill-model");
    const docCard = el("doc-card");
    const hwBox = el("hw-telemetry");

    if (data.ready) {
      pillModel.className = "pill pill-ok";
      pillModel.innerHTML = `<span class="dot"></span> ${escapeHtml(data.model)} Ready`;
      const s = data.source || {};
      docCard.innerHTML = `
        <h3>${escapeHtml(s.title || "Syllabus")}</h3>
        <div class="doc-meta">
          <span><strong>Institution:</strong> ${escapeHtml(s.university || "")}</span>
          <span><strong>Scheme:</strong> ${escapeHtml(s.scheme || "")} (${escapeHtml(s.edition || "")})</span>
          <span><strong>Scale:</strong> ${escapeHtml(s.pages)} pages &bull; ${escapeHtml(data.chunks)} chunks</span>
        </div>
        <div class="doc-hash">SHA-256: ${escapeHtml((s.doc_id || "").slice(0, 14))}...</div>
      `;
    } else {
      pillModel.className = "pill pill-err";
      pillModel.innerHTML = `<span class="dot"></span> Setup Incomplete`;
      const errs = (data.missing || []).map((m) => `<div>&bull; ${escapeHtml(m.desc)}</div>`).join("");
      docCard.innerHTML = `<h3>Offline Setup Incomplete</h3><div class="doc-meta">${errs}</div>`;
    }

    if (data.hardware) {
      hwBox.innerHTML = `
        <span><strong>Free RAM:</strong> ${escapeHtml(data.hardware.available_ram_mib)} MiB / ${escapeHtml(data.hardware.total_ram_mib)} MiB</span>
        <span><strong>CPU Cores:</strong> ${escapeHtml(data.hardware.cpu_cores_logical)} logical</span>
        <span><strong>Combined RSS:</strong> ${escapeHtml(data.rss_mib)} MiB</span>
      `;
    }
  } catch (err) {
    el("pill-model").className = "pill pill-err";
    el("pill-model").textContent = "Backend Unreachable";
  }
}

async function showCitation(index) {
  if (!activeCitations.length) return;
  activeCiteIndex = Math.max(0, Math.min(index, activeCitations.length - 1));
  const cite = activeCitations[activeCiteIndex];

  document.querySelectorAll(".cite-tab-btn").forEach((btn, i) => {
    btn.classList.toggle("active", i === activeCiteIndex);
  });

  el("quote-card").style.display = "block";
  el("quote-card").textContent = cite.quote || "";
  el("page-label").textContent = `PDF Page ${cite.pdf_page} (${cite.id})`;
  el("hl-badge").textContent = "Rendering...";

  try {
    const url = `/api/page/${encodeURIComponent(cite.pdf_page)}?quote=${encodeURIComponent(cite.quote || "")}`;
    const res = await fetch(url);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Failed to render page");

    el("hl-badge").textContent = `${data.highlight_count} highlight(s)`;
    el("hl-badge").className = "pill pill-ok";
    el("pdf-viewer").innerHTML = `<img id="pdf-page-img" src="data:image/png;base64,${data.image_base64}" alt="PDF Page ${cite.pdf_page}" style="transform:scale(${currentZoom});" />`;
    el("plain-text-box").textContent = data.plain_text || "";
  } catch (err) {
    el("hl-badge").textContent = "Render Error";
    el("hl-badge").className = "pill pill-err";
    el("pdf-viewer").innerHTML = `<div style="color:#f87171; padding:20px;">${escapeHtml(err.message)}</div>`;
  }
}

function renderCiteTabs(citations) {
  const wrap = el("cite-tabs");
  wrap.innerHTML = "";
  citations.forEach((c, idx) => {
    const btn = document.createElement("button");
    btn.className = "cite-chip cite-tab-btn" + (idx === 0 ? " active" : "");
    btn.textContent = `${c.id} • PDF Page ${c.pdf_page}`;
    btn.onclick = () => showCitation(idx);
    wrap.appendChild(btn);
  });
}

async function submitQuestion() {
  const qBox = el("q-input");
  const question = qBox.value.trim();
  if (!question || isWorking) return;

  const hero = el("empty-hero");
  if (hero) hero.style.display = "none";

  const scroll = el("chat-scroll");
  const userDiv = document.createElement("div");
  userDiv.className = "turn-user";
  userDiv.textContent = question;
  scroll.appendChild(userDiv);

  const aiDiv = document.createElement("div");
  aiDiv.className = "turn-ai";
  aiDiv.innerHTML = `
    <span class="badge badge-warn">Finding pages &amp; verifying answer...</span>
    <div style="color:var(--text-secondary); font-size:13px;">Running local retrieval (Arm ${escapeHtml(activeArm)}) and qwen2.5:1.5b on loopback...</div>
  `;
  scroll.appendChild(aiDiv);
  scroll.scrollTop = scroll.scrollHeight;

  isWorking = true;
  el("btn-ask").disabled = true;
  el("btn-cancel").style.display = "inline-block";

  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, arm: activeArm }),
    });
    const data = await res.json();

    let badgeHtml = `<span class="badge badge-ok">Verified Answer</span>`;
    let bodyHtml = "";

    if (data.status === "answered") {
      activeCitations = data.citations || [];
      const items = (data.claims || []).map((cl) => {
        const chips = (cl.refs || []).map((r) => {
          const cIdx = activeCitations.findIndex((c) => c.chunk_id === r.chunk_id && c.quote === r.quote);
          return `<button class="cite-chip" data-cidx="${Math.max(0, cIdx)}">PDF Page ${escapeHtml(r.pdf_page)} (${escapeHtml(r.id)})</button>`;
        }).join("");
        return `<li>${escapeHtml(cl.text)}${chips}</li>`;
      }).join("");
      bodyHtml = `<ul class="claims-list">${items}</ul>`;
      if (data.warning) {
        bodyHtml += `<div style="font-size:12px; color:var(--warn-text);">Note: ${escapeHtml(data.warning)}</div>`;
      }
      if (activeCitations.length) {
        renderCiteTabs(activeCitations);
        showCitation(0);
      }
    } else if (data.status === "insufficient") {
      badgeHtml = `<span class="badge badge-warn">Insufficient Evidence (Refused)</span>`;
      bodyHtml = `<div style="color:var(--text-primary);">I couldn't verify that in this syllabus. Try narrowing your query with a specific course code or semester.</div>`;
      if (data.warning) {
        bodyHtml += `<div style="font-size:12px; color:var(--text-secondary);">Detail: ${escapeHtml(data.warning)}</div>`;
      }
      activeCitations = [];
      el("cite-tabs").innerHTML = "";
      el("quote-card").style.display = "none";
      el("hl-badge").textContent = "No citation";
      el("hl-badge").className = "pill";
      el("pdf-viewer").innerHTML = `<div style="color:var(--text-muted); padding:40px 16px;">No supporting page references are shown for an unverified query.</div>`;
    } else if (data.status === "clarify") {
      badgeHtml = `<span class="badge badge-warn">Clarification Needed</span>`;
      bodyHtml = `<div>${escapeHtml(data.clarification || "Please specify the course code or semester.")}</div>`;
    } else {
      badgeHtml = `<span class="badge badge-err">Operational Error (${escapeHtml(data.error_code || "ERROR")})</span>`;
      bodyHtml = `<div style="color:var(--err-text);">${escapeHtml(data.warning || "Request failed.")}</div>`;
    }

    const traceJson = JSON.stringify({
      request_id: data.request_id,
      status: data.status,
      arm: activeArm,
      included_ids: data.included_ids,
      dropped_ids: data.dropped_ids,
      resource_allocation: data.resource_allocation,
      completeness: data.completeness,
    }, null, 2);

    aiDiv.innerHTML = `
      ${badgeHtml}
      ${bodyHtml}
      <div class="telemetry-bar">
        <span><strong>Response Time:</strong> ${escapeHtml(Math.round(data.duration_ms || 0))} ms</span>
        <span><strong>Combined RAM:</strong> ${escapeHtml(data.rss_mib || 0)} MiB</span>
        <span><strong>Mode:</strong> Arm ${escapeHtml(activeArm)}</span>
      </div>
      <details class="trace-box">
        <summary>Developer Trace &amp; Grounding Details</summary>
        <pre>${escapeHtml(traceJson)}</pre>
      </details>
    `;

    aiDiv.querySelectorAll(".cite-chip[data-cidx]").forEach((btn) => {
      btn.addEventListener("click", () => showCitation(parseInt(btn.dataset.cidx, 10)));
    });
    loadStatus();
  } catch (err) {
    aiDiv.innerHTML = `<span class="badge badge-err">Network / Backend Error</span><div>${escapeHtml(err.message)}</div>`;
  } finally {
    isWorking = false;
    el("btn-ask").disabled = false;
    el("btn-cancel").style.display = "none";
    scroll.scrollTop = scroll.scrollHeight;
  }
}

function renderTable(containerId, rows) {
  const wrap = el(containerId);
  if (!rows || !rows.length) {
    wrap.innerHTML = `<div style="color:var(--text-secondary); font-size:13px;">No rows available yet.</div>`;
    return;
  }
  const head = rows[0].map((c) => `<th>${escapeHtml(c ?? "")}</th>`).join("");
  const body = rows.slice(1).map((r) => `<tr>${r.map((c) => `<td>${escapeHtml(c ?? "")}</td>`).join("")}</tr>`).join("");
  wrap.innerHTML = `<table class="data-table"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

async function loadDashboard() {
  try {
    const res = await fetch("/api/dashboard");
    const d = await res.json();
    const kpi = el("kpi-grid");
    const dev = d.dev35 || {};
    kpi.innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">Dev Retrieval Recall</div>
        <div class="kpi-val">${escapeHtml(dev.recall_pct ?? "—")}%</div>
        <div class="kpi-sub">${escapeHtml(dev.hits ?? 0)} / ${escapeHtml(dev.answerable ?? 0)} answerable</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Peak Combined RSS</div>
        <div class="kpi-val">${escapeHtml(dev.peak_rss_mib ?? "—")} MiB</div>
        <div class="kpi-sub">Python + Local Ollama</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Absent Refusals</div>
        <div class="kpi-val">${escapeHtml(dev.absent_refused ?? 0)} / ${escapeHtml(dev.absent_total ?? 0)}</div>
        <div class="kpi-sub">Out-of-scope protection</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">University Pool</div>
        <div class="kpi-val">25</div>
        <div class="kpi-sub">${escapeHtml(d.uni_status || "DRAFT")}</div>
      </div>
    `;
    el("eval-title").textContent = `Retrieval Comparison — ${d.eval_status || "Pending"}`;
    renderTable("eval-table-wrap", d.eval_rows);
    el("uni-title").textContent = `University Pilot Ranking — ${d.uni_status || "DRAFT"}`;
    renderTable("uni-table-wrap", d.uni_rows);
  } catch (err) {
    el("kpi-grid").innerHTML = `<div style="color:var(--err-text);">Failed to load dashboard: ${escapeHtml(err.message)}</div>`;
  }
}

// Event bindings
el("btn-ask").onclick = submitQuestion;
el("q-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    submitQuestion();
  }
});
el("btn-cancel").onclick = () => fetch("/api/cancel", { method: "POST" });
el("btn-clear").onclick = () => {
  el("q-input").value = "";
  el("chat-scroll").innerHTML = `
    <div class="empty-hero" id="empty-hero">
      <h2>Ask anything about the R-2025 Syllabus</h2>
      <p>Every factual claim is verified against exact passages in the PDF and linked to a highlighted page preview.</p>
    </div>`;
  activeCitations = [];
  el("cite-tabs").innerHTML = "";
  el("quote-card").style.display = "none";
  el("hl-badge").textContent = "No page selected";
  el("hl-badge").className = "pill";
  el("pdf-viewer").innerHTML = `<div style="color:var(--text-muted); padding:40px 16px; font-size:13px;">Highlighted PDF page preview will appear here when you ask a question.</div>`;
  el("plain-text-box").textContent = "No page loaded.";
  el("q-input").focus();
};

document.querySelectorAll(".mode-btn").forEach((btn) => {
  btn.onclick = () => {
    activeArm = btn.dataset.arm;
    document.querySelectorAll(".mode-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
  };
});

document.querySelectorAll(".quick-btn").forEach((btn) => {
  btn.onclick = () => {
    el("q-input").value = btn.dataset.q;
    submitQuestion();
  };
});

el("zoom-in").onclick = () => {
  currentZoom = Math.min(2.2, currentZoom + 0.2);
  const img = el("pdf-page-img");
  if (img) img.style.transform = `scale(${currentZoom})`;
  el("zoom-reset").textContent = `${Math.round(currentZoom * 100)}%`;
};
el("zoom-out").onclick = () => {
  currentZoom = Math.max(0.6, currentZoom - 0.2);
  const img = el("pdf-page-img");
  if (img) img.style.transform = `scale(${currentZoom})`;
  el("zoom-reset").textContent = `${Math.round(currentZoom * 100)}%`;
};
el("zoom-reset").onclick = () => {
  currentZoom = 1.0;
  const img = el("pdf-page-img");
  if (img) img.style.transform = "scale(1)";
  el("zoom-reset").textContent = "100%";
};

el("tab-assistant").onclick = () => {
  el("tab-assistant").classList.add("active");
  el("tab-dashboard").classList.remove("active");
  el("view-assistant").classList.remove("hidden");
  el("view-dashboard").classList.remove("active");
};
el("tab-dashboard").onclick = () => {
  el("tab-dashboard").classList.add("active");
  el("tab-assistant").classList.remove("active");
  el("view-assistant").classList.add("hidden");
  el("view-dashboard").classList.add("active");
  loadDashboard();
};
el("btn-refresh-dash").onclick = loadDashboard;

loadStatus();
