/* ForgePilot Frontend Controller — SSE Streaming, Tool Inspector, Multi-LLM Router & Media Studio */

const TOKEN_STORAGE_KEY = "agent_sharp_access_token";

const state = {
  sessions: [],
  activeSessionId: null,
  skills: [],
  activeSkillId: "tri_core_studio",
  mode: "auto",
  providers: {},
  tools: [],
  streaming: false,
  voiceAutoRead: false,
  listening: false,
  recognition: null,
  activeAudio: null,
  accessToken: sessionStorage.getItem(TOKEN_STORAGE_KEY) || "",
  dryRun: false,
  planMode: false,
  enforcePermissions: false,
  pendingApproval: null,
  lastPromptText: "",
  streamBuffer: "",
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function announceSR(msg) {
  const el = $("#sr-announcer");
  if (!el) return;
  el.textContent = "";
  setTimeout(() => {
    el.textContent = msg;
  }, 30);
}

function stripMarkdownForSpeech(md) {
  return String(md || "")
    .replace(/```[\s\S]*?```/g, " Code block omitted. ")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/[#>*_~]/g, " ")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/\s+/g, " ")
    .trim();
}

function stopSpeaking() {
  if ("speechSynthesis" in window) {
    window.speechSynthesis.cancel();
  }
  if (state.activeAudio) {
    state.activeAudio.pause();
    state.activeAudio = null;
  }
}

function speakTextBrowser(text) {
  const clean = stripMarkdownForSpeech(text);
  if (!clean) return;
  if (!("speechSynthesis" in window)) {
    announceSR("Browser speech synthesis is not supported here.");
    return;
  }
  stopSpeaking();
  const utter = new SpeechSynthesisUtterance(clean.slice(0, 1800));
  utter.rate = 1.02;
  utter.pitch = 1.0;
  window.speechSynthesis.speak(utter);
  announceSR("Reading response aloud.");
}

async function speakTextElevenLabs(text, triggerBtn) {
  const clean = stripMarkdownForSpeech(text).slice(0, 1400);
  if (!clean) return;
  const origLabel = triggerBtn ? triggerBtn.textContent : "";
  if (triggerBtn) {
    triggerBtn.disabled = true;
    triggerBtn.textContent = "Generating...";
  }
  try {
    const res = await api("/api/voice/speak", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: clean }),
    });
    stopSpeaking();
    const audio = new Audio(`${res.output_url}&t=${Date.now()}`);
    state.activeAudio = audio;
    await audio.play();
    announceSR("Playing studio HD voiceover.");
  } catch (err) {
    // Graceful fallback to instant browser TTS if ElevenLabs isn't reachable
    speakTextBrowser(clean);
    $("#composer-status").textContent = `HD Voice unavailable (${err.message}); using browser voice instead.`;
  } finally {
    if (triggerBtn) {
      triggerBtn.disabled = false;
      triggerBtn.textContent = origLabel;
    }
  }
}

function toggleVoiceMic() {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  const micBtn = $("#btn-mic");
  if (!SpeechRec) {
    $("#composer-status").textContent =
      "Voice dictation requires a browser with Web Speech API (Chrome/Edge/Safari).";
    announceSR("Voice microphone is not supported in this browser.");
    return;
  }

  if (state.listening && state.recognition) {
    state.recognition.stop();
    return;
  }

  const rec = new SpeechRec();
  rec.lang = "en-US";
  rec.interimResults = true;
  rec.continuous = false;
  state.recognition = rec;

  rec.onstart = () => {
    state.listening = true;
    micBtn.classList.add("listening");
    micBtn.setAttribute("aria-pressed", "true");
    micBtn.textContent = "Listening...";
    $("#composer-status").textContent = "Listening — speak your command for AGENT # now...";
    announceSR("Microphone listening.");
  };

  rec.onresult = (event) => {
    let transcript = "";
    for (let i = 0; i < event.results.length; i++) {
      transcript += event.results[i][0].transcript;
    }
    $("#chat-input").value = transcript.trim();
  };

  rec.onerror = (ev) => {
    $("#composer-status").textContent = `Voice input error: ${ev.error}`;
    announceSR(`Voice input error: ${ev.error}`);
  };

  rec.onend = () => {
    state.listening = false;
    micBtn.classList.remove("listening");
    micBtn.setAttribute("aria-pressed", "false");
    micBtn.textContent = "Mic";
    const spoken = $("#chat-input").value.trim();
    if (spoken) {
      $("#composer-status").textContent = `Captured voice command: "${spoken.slice(0, 60)}" — press Enter to send.`;
      announceSR("Voice command captured.");
      $("#chat-input").focus();
    } else {
      $("#composer-status").textContent =
        "Enter to send · Alt+M Voice Mic · Alt+S Auto-Read Aloud · Esc Stop Speech";
    }
  };

  rec.start();
}

function escHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderMarkdown(md) {
  if (!md) return "";
  let text = escHtml(md);

  // Code fences
  text = text.replace(/```([\w-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    return `<pre><code>${code.trim()}</code></pre>`;
  });

  // Inline code
  text = text.replace(/`([^`\n]+)`/g, "<code>$1</code>");
  // Bold
  text = text.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  // Italic
  text = text.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
  // Headings
  text = text.replace(/^### (.+)$/gm, "<h3>$1</h3>");
  text = text.replace(/^## (.+)$/gm, "<h2>$1</h2>");
  text = text.replace(/^# (.+)$/gm, "<h1>$1</h1>");
  // Blockquotes
  text = text.replace(/^&gt; (.+)$/gm, "<blockquote>$1</blockquote>");
  // Bullet lists
  text = text.replace(/(?:^- .+(?:\n|$))+/gm, (block) => {
    const items = block
      .trim()
      .split("\n")
      .map((line) => `<li>${line.replace(/^- /, "")}</li>`)
      .join("");
    return `<ul>${items}</ul>`;
  });
  // Line breaks
  text = text.replace(/\n\n/g, "</p><p>");
  text = `<p>${text}</p>`.replace(/<p>\s*<(h[1-3]|ul|pre|blockquote)/g, "<$1").replace(/<\/(h[1-3]|ul|pre|blockquote)>\s*<\/p>/g, "</$1>");
  return text;
}

function authHeaders(extra = {}) {
  const headers = { ...extra };
  if (state.accessToken) {
    headers["Authorization"] = `Bearer ${state.accessToken}`;
  }
  return headers;
}

function showAuthModal(message = "") {
  const modal = $("#auth-modal");
  if (!modal) return;
  modal.classList.remove("hidden");
  $("#auth-status-pill").textContent = "Locked";
  $("#auth-status-pill").className = "status-pill";
  if (message) {
    $("#auth-feedback").textContent = message;
  }
  setTimeout(() => $("#access-token-input")?.focus(), 40);
}

function hideAuthModal() {
  const modal = $("#auth-modal");
  if (modal) modal.classList.add("hidden");
}

async function api(path, options = {}) {
  const opts = {
    credentials: "same-origin",
    ...options,
    headers: authHeaders(options.headers || {}),
  };
  const res = await fetch(path, opts);
  if (res.status === 401) {
    state.accessToken = "";
    sessionStorage.removeItem(TOKEN_STORAGE_KEY);
    showAuthModal("Access token required or invalid. Enter FORGEPILOT_ACCESS_TOKEN to continue.");
    throw new Error("Unauthorized (HTTP 401)");
  }
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch (_) {}
    throw new Error(detail);
  }
  return res.json();
}

/* ---------- Boot & Config ---------- */

async function bootstrapWorkspace() {
  await api("/api/auth/session", { method: "POST" });
  hideAuthModal();
  const cfg = await api("/api/config");
  state.providers = cfg.providers || {};
  state.skills = cfg.skills || [];
  state.tools = cfg.tools || [];

  $("#topbar-tools-badge").textContent = `${state.tools.length} tools active`;
  renderSkills();
  renderProviders();
  await loadSessions();
  await Promise.all([loadWorkflows(), loadTasks(), loadMemory(), loadFiles()]);
}

async function init() {
  bindEvents();
  if (!state.accessToken) {
    showAuthModal("Enter FORGEPILOT_ACCESS_TOKEN to unlock AGENT # Studio.");
    return;
  }
  try {
    await bootstrapWorkspace();
  } catch (_) {
    // 401 handler already opens the unlock modal
  }
}

function renderSkills() {
  const sel = $("#skill-select");
  sel.innerHTML = state.skills
    .map((s) => `<option value="${escHtml(s.id)}">${escHtml(s.name)}</option>`)
    .join("");
  sel.value = state.activeSkillId;
  updateSkillTagline();
}

function updateSkillTagline() {
  const skill = state.skills.find((s) => s.id === state.activeSkillId);
  if (skill) {
    $("#skill-tagline").textContent = skill.tagline;
  }
}

function updateUsageBadge(usage) {
  const el = $("#topbar-usage-badge");
  if (!el || !usage) return;
  const tok = Number(usage.total_tokens || 0).toLocaleString();
  const cost = Number(usage.estimated_cost_usd || 0).toFixed(5);
  el.textContent = `${tok} tok · $${cost}`;
}

function showApprovalBanner(kind, title, desc, payload = {}) {
  state.pendingApproval = { kind, ...payload };
  const banner = $("#approval-banner");
  if (!banner) return;
  $("#approval-title").textContent = title;
  $("#approval-desc").textContent = desc;
  $("#btn-approval-accept").textContent =
    kind === "plan" ? "Approve Plan & Execute" : `Approve ${payload.level || "Action"} & Retry`;
  banner.classList.remove("hidden");
}

function hideApprovalBanner() {
  state.pendingApproval = null;
  $("#approval-banner")?.classList.add("hidden");
}

function renderProviders() {
  const p = state.providers;
  const order = [
    ["anthropic", "Claude"],
    ["gemini", "Gemini"],
    ["openai", "OpenAI"],
    ["openai_compat", "OpenAI-Compat"],
    ["elevenlabs", "ElevenLabs"],
  ];
  $("#provider-dots").innerHTML = order
    .map(([key, label]) => {
      const ok = p[key]?.configured;
      return `<span class="p-dot ${ok ? "online" : ""}" title="${label}: ${ok ? "Connected" : "Not configured"}"></span>`;
    })
    .join("");

  // Modal status badges
  for (const [key] of order) {
    const el = $(`#status-${key}`);
    if (!el) continue;
    const ok = p[key]?.configured;
    el.textContent = ok ? "Connected" : "Not set";
    el.className = `status-pill ${ok ? "ready" : ""}`;
  }

  if (p.anthropic?.model) $("#model-anthropic").value = p.anthropic.model;
  if (p.gemini?.model) $("#model-gemini").value = p.gemini.model;
  if (p.openai?.model) $("#model-openai").value = p.openai.model;
  if (p.openai_compat?.model && $("#model-openai-compat")) {
    $("#model-openai-compat").value = p.openai_compat.model;
  }
  if (p.openai_compat?.base_url && $("#url-openai-compat")) {
    $("#url-openai-compat").value = p.openai_compat.base_url;
  }
}

/* ---------- Sessions & Chat ---------- */

async function loadSessions() {
  const data = await api("/api/sessions");
  state.sessions = data.sessions || [];
  if (!state.activeSessionId && state.sessions.length) {
    state.activeSessionId = state.sessions[0].id;
  }
  renderSessionsList();
  if (state.activeSessionId) {
    await selectSession(state.activeSessionId);
  }
}

function renderSessionsList() {
  const list = $("#session-list");
  list.innerHTML = state.sessions
    .map(
      (s) => `
      <div class="session-item ${s.id === state.activeSessionId ? "active" : ""}" data-id="${escHtml(s.id)}">
        <span class="session-title">${escHtml(s.title)}</span>
        <button class="session-del" data-del="${escHtml(s.id)}" title="Delete session">&times;</button>
      </div>`
    )
    .join("");
}

async function selectSession(sessionId) {
  state.activeSessionId = sessionId;
  hideApprovalBanner();
  renderSessionsList();
  const detail = await api(`/api/sessions/${sessionId}`);
  const sess = detail.session;
  state.activeSkillId = sess.skill_id || "tri_core_studio";
  state.mode = sess.mode || "auto";
  $("#skill-select").value = state.activeSkillId;
  $("#mode-select").value = state.mode;
  updateSkillTagline();
  if (detail.usage) updateUsageBadge(detail.usage);
  renderMessages(detail.messages || []);
}

function renderMessages(messages) {
  const container = $("#chat-stream");
  if (!messages.length) {
    const skill = state.skills.find((s) => s.id === state.activeSkillId) || state.skills[0];
    const prompts = (skill?.quick_prompts || []).slice(0, 4);
    container.innerHTML = `
      <div class="empty-welcome">
        <h2>Build, Edit, and Automate in One Studio</h2>
        <p><strong>AGENT #</strong> combines <strong>Gemini</strong>, <strong>OpenAI</strong>, and <strong>Anthropic</strong> with real developer, FFmpeg video editing, ElevenLabs voiceover, and workflow tools.</p>
        <div class="starter-grid">
          ${prompts
            .map(
              (pr, idx) => `
            <button class="starter-card" data-starter="${escHtml(pr)}">
              <span class="starter-card-label">Workflow 0${idx + 1}</span>
              ${escHtml(pr)}
            </button>`
            )
            .join("")}
        </div>
      </div>`;
    return;
  }

  container.innerHTML = messages.map((m) => buildMessageHtml(m)).join("");
  container.scrollTop = container.scrollHeight;
}

function extractAssetsFromTrace(trace) {
  const assets = [];
  const seen = new Set();
  for (const item of trace || []) {
    const r = item.result || {};
    if (r.output_url && !seen.has(r.output_url)) {
      seen.add(r.output_url);
      assets.push({
        url: r.output_url,
        path: r.output_path || r.output_url,
        media_type: r.media_type || guessMediaType(r.output_path || ""),
      });
    }
    if (Array.isArray(r.step_results)) {
      for (const sr of r.step_results) {
        const sub = sr.result || {};
        if (sub.output_url && !seen.has(sub.output_url)) {
          seen.add(sub.output_url);
          assets.push({
            url: sub.output_url,
            path: sub.output_path || sub.output_url,
            media_type: sub.media_type || guessMediaType(sub.output_path || ""),
          });
        }
      }
    }
  }
  return assets;
}

function guessMediaType(path) {
  const lower = path.toLowerCase();
  if (lower.endsWith(".mp4") || lower.endsWith(".webm") || lower.endsWith(".mov")) return "video";
  if (lower.endsWith(".mp3") || lower.endsWith(".wav")) return "audio";
  if (lower.endsWith(".png") || lower.endsWith(".jpg") || lower.endsWith(".webp")) return "image";
  return "file";
}

function buildAssetPreviewCard(asset) {
  const bustUrl = `${asset.url}&t=${Date.now()}`;
  let preview = "";
  if (asset.media_type === "video") {
    preview = `<video controls preload="metadata" src="${escHtml(bustUrl)}"></video>`;
  } else if (asset.media_type === "audio") {
    preview = `<audio controls src="${escHtml(bustUrl)}"></audio>`;
  } else if (asset.media_type === "image") {
    preview = `<img src="${escHtml(bustUrl)}" alt="${escHtml(asset.path)}" />`;
  } else {
    return "";
  }
  return `
    <div class="asset-preview-card">
      ${preview}
      <div class="asset-preview-caption">
        <span>${escHtml(asset.path)}</span>
        <a href="${escHtml(asset.url)}" target="_blank" rel="noopener noreferrer">Open</a>
      </div>
    </div>`;
}

function buildMessageHtml(m) {
  if (m.role === "user") {
    return `
      <div class="msg-row user">
        <div class="msg-bubble">${escHtml(m.content).replace(/\n/g, "<br>")}</div>
      </div>`;
  }

  const prov = (m.provider || "local").toLowerCase();
  const badgeCls = prov.includes("tri-core") ? "ensemble" : prov === "local" ? "local" : "";
  const assets = extractAssetsFromTrace(m.tool_trace).map(buildAssetPreviewCard).filter(Boolean).join("");
  const toolsHtml = (m.tool_trace || [])
    .map((t) => {
      const ok = t.result?.ok !== false;
      const ms = t.result?.duration_ms ?? 0;
      return `<span class="tool-chip ${ok ? "" : "fail"}">${escHtml(t.tool)} &middot; ${ms}ms</span>`;
    })
    .join("");

  const ensembleHtml =
    Array.isArray(m.ensemble_notes) && m.ensemble_notes.length > 1
      ? `<details style="margin-top:10px;font-size:12px;color:var(--text-secondary)">
           <summary style="cursor:pointer">Tri-Core Ensemble Perspectives (${m.ensemble_notes.length} LLMs combined)</summary>
           ${m.ensemble_notes
             .map(
               (n) =>
                 `<div style="margin-top:6px;padding:8px;background:var(--bg-canvas);border-radius:6px;">
                    <strong>${escHtml(n.provider.toUpperCase())}</strong> (${escHtml(n.model)}): ${escHtml(n.excerpt)}
                  </div>`
             )
             .join("")}
         </details>`
      : "";

  return `
    <div class="msg-row assistant">
      <div class="msg-meta">
        <span class="provider-badge ${badgeCls}">${escHtml(m.provider || "local")}</span>
        <span>${escHtml(m.model || "")}</span>
        ${m.routing_reason ? `<span>&middot; ${escHtml(m.routing_reason)}</span>` : ""}
        <span class="msg-voice-actions">
          <button type="button" class="voice-mini-btn" data-speak-text="${escHtml(m.content)}" aria-label="Read this message aloud">Listen</button>
          <button type="button" class="voice-mini-btn" data-speak-hd="${escHtml(m.content)}" aria-label="Play ElevenLabs HD voiceover">HD Voice</button>
        </span>
      </div>
      <div class="msg-bubble">
        <div class="msg-body">${renderMarkdown(m.content)}</div>
        ${assets ? `<div class="inline-assets">${assets}</div>` : ""}
        ${toolsHtml ? `<div class="inline-tools-summary">${toolsHtml}</div>` : ""}
        ${ensembleHtml}
      </div>
    </div>`;
}

/* ---------- Live SSE Streaming & Tool Inspector ---------- */

function clearTraceFeed() {
  $("#trace-feed").innerHTML = "";
}

function appendTraceCard(id, title, pillText, pillCls, detail) {
  const feed = $("#trace-feed");
  const empty = feed.querySelector(".trace-empty");
  if (empty) empty.remove();

  let card = id ? feed.querySelector(`[data-trace-id="${id}"]`) : null;
  if (!card) {
    card = document.createElement("div");
    card.className = "trace-entry";
    if (id) card.dataset.traceId = id;
    feed.appendChild(card);
  }
  card.innerHTML = `
    <div class="trace-head">
      <span class="trace-name">${escHtml(title)}</span>
      <span class="trace-pill ${pillCls}">${escHtml(pillText)}</span>
    </div>
    ${detail ? `<div class="trace-detail">${escHtml(detail)}</div>` : ""}`;
  feed.scrollTop = feed.scrollHeight;
}

async function sendPrompt(promptText, opts = {}) {
  const text = promptText.trim();
  if (!text || state.streaming) return;
  if (!state.activeSessionId) {
    const created = await api("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ skill_id: state.activeSkillId, mode: state.mode }),
    });
    state.activeSessionId = created.session.id;
  }

  hideApprovalBanner();
  if (!text.startsWith("/")) {
    state.lastPromptText = text;
  }
  state.streamBuffer = "";

  // Switch to chat view if triggered from quick action
  switchView("chat");
  state.streaming = true;
  $("#btn-send").disabled = true;
  $("#inspector-status").textContent = "Running agent loop...";
  $("#composer-status").textContent = "Streaming Tri-Core router & tool executions...";

  const stream = $("#chat-stream");
  const welcome = stream.querySelector(".empty-welcome");
  if (welcome) welcome.remove();

  stream.insertAdjacentHTML("beforeend", buildMessageHtml({ role: "user", content: text }));

  // Placeholder streaming assistant card
  const pendingId = `pending-${Date.now()}`;
  stream.insertAdjacentHTML(
    "beforeend",
    `<div class="msg-row assistant" id="${pendingId}">
       <div class="msg-meta"><span class="provider-badge">Routing...</span><span>Executing tools</span></div>
       <div class="msg-bubble"><div class="msg-body"><p>Thinking &amp; coordinating tools...</p></div></div>
     </div>`
  );
  stream.scrollTop = stream.scrollHeight;

  clearTraceFeed();

  try {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      credentials: "same-origin",
      headers: authHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({
        session_id: state.activeSessionId,
        message: text,
        skill_id: state.activeSkillId,
        mode: state.mode,
        dry_run: opts.dry_run !== undefined ? opts.dry_run : state.dryRun,
        plan_mode: opts.plan_mode !== undefined ? opts.plan_mode : state.planMode,
        plan_approved: Boolean(opts.plan_approved),
        enforce_permissions:
          opts.enforce_permissions !== undefined ? opts.enforce_permissions : state.enforcePermissions,
        approve_write: Boolean(opts.approve_write),
        approve_dangerous: Boolean(opts.approve_dangerous),
      }),
    });

    if (res.status === 401) {
      state.accessToken = "";
      sessionStorage.removeItem(TOKEN_STORAGE_KEY);
      showAuthModal("Session locked. Re-enter FORGEPILOT_ACCESS_TOKEN.");
      throw new Error("Unauthorized (HTTP 401)");
    }

    if (!res.ok || !res.body) {
      throw new Error(`Stream request failed (HTTP ${res.status})`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const chunks = buffer.split("\n\n");
      buffer = chunks.pop() || "";

      for (const chunk of chunks) {
        const line = chunk.trim();
        if (!line.startsWith("data:")) continue;
        const payload = JSON.parse(line.slice(5).trim());
        handleStreamEvent(payload, pendingId);
      }
    }
  } catch (err) {
    const el = document.getElementById(pendingId);
    if (el) {
      el.outerHTML = buildMessageHtml({
        role: "assistant",
        provider: "system",
        model: "error",
        content: `**Request failed:** ${err.message}`,
      });
    }
    appendTraceCard(null, "stream_error", "ERR", "err", err.message);
  } finally {
    state.streaming = false;
    $("#btn-send").disabled = false;
    $("#inspector-status").textContent = "Idle — ready";
    $("#composer-status").textContent =
      "Enter to send · Alt+M Voice Mic · Alt+S Auto-Read Aloud · Esc Stop Speech";
    await Promise.all([refreshSessionsMetadata(), loadTasks(), loadWorkflows(), loadMemory(), loadFiles()]);
  }
}

function handleStreamEvent(ev, pendingId) {
  if (ev.type === "routing") {
    const tierTag = ev.complexity ? ` [${ev.complexity}]` : "";
    appendTraceCard(
      `route-${ev.step}`,
      `Router -> ${ev.provider}${tierTag}`,
      `${ev.latency_ms}ms`,
      "",
      `${ev.model}\n${ev.reason || ""}`
    );
    const pending = document.getElementById(pendingId);
    if (pending) {
      pending.querySelector(".msg-meta").innerHTML =
        `<span class="provider-badge">${escHtml(ev.provider)}</span><span>${escHtml(ev.model)}</span>`;
    }
  } else if (ev.type === "usage") {
    updateUsageBadge(ev.session_usage);
    appendTraceCard(
      "session-usage",
      "Session Usage & Cost",
      `$${Number(ev.session_usage?.estimated_cost_usd || 0).toFixed(5)}`,
      "ok",
      ev.formatted || ""
    );
  } else if (ev.type === "plan") {
    const files = (ev.plan?.candidate_files || []).join(", ");
    appendTraceCard(
      "plan-preview",
      `Plan Mode (${ev.plan?.complexity || "medium"})`,
      "REVIEW",
      "running",
      `Candidate files: ${files}\nClick Approve Plan or reply /approve to execute.`
    );
    showApprovalBanner(
      "plan",
      `Plan Mode (${ev.plan?.complexity || "medium"}) — Approval Required`,
      `Candidate files: ${files}`,
      { plan: ev.plan }
    );
  } else if (ev.type === "approval_required") {
    appendTraceCard(
      `gate-${ev.tool_call_id}`,
      `Safety Gate [${ev.level}] ${ev.tool}`,
      "BLOCKED",
      "err",
      ev.reason || "Explicit approval required."
    );
    showApprovalBanner(
      "safety_gate",
      `Safety Gate [${ev.level}] — ${ev.tool}`,
      ev.reason || "Explicit approval required before executing this tool.",
      { level: ev.level, tool: ev.tool }
    );
  } else if (ev.type === "rollback") {
    appendTraceCard(
      "rollback",
      "Checkpoint Rollback",
      ev.result?.ok ? "OK" : "ERR",
      ev.result?.ok ? "ok" : "err",
      ev.result?.summary || ev.result?.error || ""
    );
  } else if (ev.type === "token") {
    state.streamBuffer += String(ev.delta || "");
    const pending = document.getElementById(pendingId);
    if (pending) {
      const body = pending.querySelector(".msg-body");
      if (body) body.innerHTML = renderMarkdown(state.streamBuffer);
      const stream = $("#chat-stream");
      stream.scrollTop = stream.scrollHeight;
    }
  } else if (ev.type === "tool_start") {
    $("#inspector-status").textContent = `Running ${ev.tool}...`;
    appendTraceCard(
      ev.tool_call_id,
      ev.tool,
      "RUNNING",
      "running",
      JSON.stringify(ev.arguments || {}, null, 2)
    );
  } else if (ev.type === "tool_result") {
    const ok = ev.ok !== false;
    const summary = ev.result?.summary || ev.result?.error || JSON.stringify(ev.result, null, 2);
    appendTraceCard(
      ev.tool_call_id,
      ev.tool,
      `${ok ? "OK" : "ERR"} ${ev.duration_ms}ms`,
      ok ? "ok" : "err",
      summary
    );
  } else if (ev.type === "assistant_message") {
    const pending = document.getElementById(pendingId);
    if (pending) {
      pending.outerHTML = buildMessageHtml(ev.message);
      const stream = $("#chat-stream");
      stream.scrollTop = stream.scrollHeight;
    }
    if (state.voiceAutoRead && ev.message?.content) {
      speakTextBrowser(ev.message.content);
    } else {
      announceSR("AGENT # replied.");
    }
  } else if (ev.type === "done") {
    if (ev.usage) updateUsageBadge(ev.usage);
  } else if (ev.type === "error") {
    appendTraceCard(null, "agent_error", "ERR", "err", ev.error);
  }
}

async function refreshSessionsMetadata() {
  const data = await api("/api/sessions");
  state.sessions = data.sessions || [];
  renderSessionsList();
}

/* ---------- Workflows, Tasks & Memory Views ---------- */

async function loadWorkflows() {
  const data = await api("/api/workflows");
  const wfs = data.workflows || [];
  const el = $("#workflows-list");
  if (!wfs.length) {
    el.innerHTML = `<div class="muted">No workflows saved yet. Ask the agent to save a multi-step pipeline!</div>`;
    return;
  }
  el.innerHTML = wfs
    .map(
      (wf) => `
      <div class="list-card">
        <div class="list-card-main">
          <div class="list-card-title">${escHtml(wf.name)}</div>
          <div class="list-card-sub">${escHtml(wf.description || "")} &middot; <code>${wf.steps.length} steps</code></div>
        </div>
        <button class="btn-primary" data-run-wf="${escHtml(wf.id)}">Run</button>
      </div>`
    )
    .join("");
}

async function loadTasks() {
  const data = await api("/api/tasks");
  const tasks = data.tasks || [];
  const el = $("#tasks-list");
  if (!tasks.length) {
    el.innerHTML = `<div class="muted">Your creator &amp; dev task board is clear.</div>`;
    return;
  }
  el.innerHTML = tasks
    .map(
      (t) => `
      <div class="list-card">
        <div class="list-card-main">
          <div class="list-card-title ${t.status === "done" ? "done" : ""}">${escHtml(t.title)}</div>
          <div class="list-card-sub">${escHtml(t.category)} &middot; priority: ${escHtml(t.priority)} &middot; ${escHtml(t.status)}</div>
        </div>
        <div style="display:flex;gap:6px">
          <button class="btn-secondary" data-toggle-task="${escHtml(t.id)}" data-status="${escHtml(t.status)}">
            ${t.status === "done" ? "Reopen" : "Done"}
          </button>
          <button class="btn-ghost-sm" data-del-task="${escHtml(t.id)}">&times;</button>
        </div>
      </div>`
    )
    .join("");
}

async function loadMemory() {
  const data = await api("/api/memory");
  const items = data.memories || [];
  const el = $("#memory-list");
  if (!items.length) {
    el.innerHTML = `<div class="muted">No saved memory items yet. Save brand or coding preferences above.</div>`;
    return;
  }
  el.innerHTML = items
    .map(
      (m) => `
      <div class="list-card">
        <div class="list-card-main">
          <div class="list-card-title"><code>${escHtml(m.key)}</code></div>
          <div class="list-card-sub">${escHtml(m.value)}</div>
        </div>
        <button class="btn-ghost-sm" data-del-mem="${escHtml(m.key)}">&times;</button>
      </div>`
    )
    .join("");
}

async function loadFiles() {
  const data = await api("/api/files");
  const files = data.files || [];
  const el = $("#media-gallery");
  if (!files.length) {
    el.innerHTML = `<div class="muted">Workspace is empty. Upload an asset or generate a demo clip from Studio Chat.</div>`;
    return;
  }
  el.innerHTML = files
    .map((f) => {
      const bustUrl = `${f.url}&t=${Date.now()}`;
      let body = `<div class="code-file-preview">${escHtml(f.path)}<br>(${Math.round(f.size_bytes / 1024)} KB)</div>`;
      if (f.kind === "video") body = `<video controls preload="metadata" src="${escHtml(bustUrl)}"></video>`;
      else if (f.kind === "audio") body = `<audio controls src="${escHtml(bustUrl)}"></audio>`;
      else if (f.kind === "image") body = `<img src="${escHtml(bustUrl)}" alt="${escHtml(f.path)}" />`;
      return `
        <div class="asset-preview-card">
          ${body}
          <div class="asset-preview-caption">
            <span>${escHtml(f.path)}</span>
            <a href="${escHtml(f.url)}" target="_blank" rel="noopener noreferrer">Open</a>
          </div>
        </div>`;
    })
    .join("");
}

/* ---------- Navigation & Events ---------- */

function switchView(viewName) {
  $$(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === viewName));
  $$(".view-panel").forEach((p) => p.classList.toggle("active", p.id === `view-${viewName}`));
  const titles = {
    chat: "Studio Chat",
    workflows: "Workflows & Tasks",
    media: "Media & Files",
    reel: "Visual Reel Studio",
    design: "Canva & Motion Design Studio",
  };
  $("#topbar-title").textContent = titles[viewName] || "Studio Chat";
  if (viewName === "media") loadFiles();
  if (viewName === "workflows") {
    loadWorkflows();
    loadTasks();
    loadMemory();
  }
}

async function handleUploadFile(file, insertIntoChat = false) {
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  const ext = file.name.split(".").pop().toLowerCase();
  const folder = ["py", "js", "ts", "json", "md", "txt", "html", "css"].includes(ext) ? "projects" : "media";
  const res = await api(`/api/files/upload?folder=${folder}`, { method: "POST", body: form });
  await loadFiles();
  if (insertIntoChat) {
    const input = $("#chat-input");
    input.value = `${input.value ? input.value + " " : ""}Use uploaded file ${res.path}`;
    input.focus();
  }
}

function bindEvents() {
  $$(".nav-btn").forEach((btn) =>
    btn.addEventListener("click", () => switchView(btn.dataset.view))
  );

  $("#skill-select").addEventListener("change", (e) => {
    state.activeSkillId = e.target.value;
    updateSkillTagline();
    if (!$("#chat-stream .msg-row")) {
      renderMessages([]);
    }
  });

  $("#mode-select").addEventListener("change", (e) => {
    state.mode = e.target.value;
  });

  const toggleVoiceAutoRead = () => {
    state.voiceAutoRead = !state.voiceAutoRead;
    const btn = $("#btn-voice-toggle");
    btn.textContent = state.voiceAutoRead ? "Voice: On" : "Voice: Off";
    btn.setAttribute("aria-pressed", String(state.voiceAutoRead));
    btn.classList.toggle("btn-voice-active", state.voiceAutoRead);
    if (!state.voiceAutoRead) stopSpeaking();
    announceSR(state.voiceAutoRead ? "Auto read aloud enabled." : "Auto read aloud disabled.");
  };

  $("#btn-voice-toggle").addEventListener("click", toggleVoiceAutoRead);
  $("#btn-mic").addEventListener("click", toggleVoiceMic);

  $("#btn-toggle-inspector").addEventListener("click", () => {
    $(".app-shell").classList.toggle("inspector-collapsed");
  });

  document.addEventListener("keydown", (e) => {
    if (e.altKey && e.key.toLowerCase() === "m") {
      e.preventDefault();
      toggleVoiceMic();
    } else if (e.altKey && e.key.toLowerCase() === "s") {
      e.preventDefault();
      toggleVoiceAutoRead();
    } else if (e.key === "Escape") {
      stopSpeaking();
    }
  });

  $("#btn-clear-trace").addEventListener("click", () => {
    $("#trace-feed").innerHTML = `<div class="trace-empty">Trace cleared.</div>`;
  });

  $("#btn-new-session").addEventListener("click", async () => {
    const res = await api("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ skill_id: state.activeSkillId, mode: state.mode }),
    });
    state.activeSessionId = res.session.id;
    await loadSessions();
    switchView("chat");
  });

  $("#session-list").addEventListener("click", async (e) => {
    const delBtn = e.target.closest("[data-del]");
    if (delBtn) {
      e.stopPropagation();
      const id = delBtn.dataset.del;
      await api(`/api/sessions/${id}`, { method: "DELETE" });
      if (state.activeSessionId === id) state.activeSessionId = null;
      await loadSessions();
      return;
    }
    const item = e.target.closest(".session-item");
    if (item) {
      await selectSession(item.dataset.id);
      switchView("chat");
    }
  });

  $("#chat-stream").addEventListener("click", (e) => {
    const speakBtn = e.target.closest("[data-speak-text]");
    if (speakBtn) {
      speakTextBrowser(speakBtn.dataset.speakText);
      return;
    }
    const hdBtn = e.target.closest("[data-speak-hd]");
    if (hdBtn) {
      speakTextElevenLabs(hdBtn.dataset.speakHd, hdBtn);
      return;
    }
    const card = e.target.closest("[data-starter]");
    if (card) sendPrompt(card.dataset.starter);
  });

  $$(".quick-btn").forEach((btn) =>
    btn.addEventListener("click", () => sendPrompt(btn.dataset.prompt))
  );

  const chatInput = $("#chat-input");
  chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("#chat-form").requestSubmit();
    }
  });

  $("#chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const val = chatInput.value;
    chatInput.value = "";
    sendPrompt(val);
  });

  $("#chat-file-upload").addEventListener("change", (e) => {
    handleUploadFile(e.target.files[0], true);
    e.target.value = "";
  });

  $("#media-tab-upload").addEventListener("change", (e) => {
    handleUploadFile(e.target.files[0], false);
    e.target.value = "";
  });

  $("#btn-refresh-files").addEventListener("click", loadFiles);
  $("#btn-refresh-workflows").addEventListener("click", loadWorkflows);

  // Workflows run
  $("#workflows-list").addEventListener("click", async (e) => {
    const runBtn = e.target.closest("[data-run-wf]");
    if (!runBtn) return;
    const wfId = runBtn.dataset.runWf;
    const out = $("#workflow-run-output");
    out.classList.remove("hidden");
    out.textContent = "Running automated workflow pipeline...";
    runBtn.disabled = true;
    try {
      const res = await api(`/api/workflows/${wfId}/run`, { method: "POST" });
      out.textContent = `${res.summary}\nDuration: ${res.duration_ms}ms`;
      await loadFiles();
    } catch (err) {
      out.textContent = `Workflow error: ${err.message}`;
    } finally {
      runBtn.disabled = false;
    }
  });

  // Tasks create/toggle/delete
  $("#task-create-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const title = $("#task-title-input").value.trim();
    if (!title) return;
    await api("/api/tasks", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title,
        category: $("#task-cat-input").value,
        priority: $("#task-prio-input").value,
      }),
    });
    $("#task-title-input").value = "";
    await loadTasks();
  });

  $("#tasks-list").addEventListener("click", async (e) => {
    const tog = e.target.closest("[data-toggle-task]");
    if (tog) {
      const nextStatus = tog.dataset.status === "done" ? "todo" : "done";
      await api(`/api/tasks/${tog.dataset.toggleTask}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status: nextStatus }),
      });
      await loadTasks();
      return;
    }
    const del = e.target.closest("[data-del-task]");
    if (del) {
      await api(`/api/tasks/${del.dataset.delTask}`, { method: "DELETE" });
      await loadTasks();
    }
  });

  // Memory create/delete
  $("#memory-create-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const key = $("#mem-key-input").value.trim();
    const value = $("#mem-val-input").value.trim();
    if (!key || !value) return;
    await api("/api/memory", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ key, value, category: "preferences" }),
    });
    $("#mem-key-input").value = "";
    $("#mem-val-input").value = "";
    await loadMemory();
  });

  $("#memory-list").addEventListener("click", async (e) => {
    const del = e.target.closest("[data-del-mem]");
    if (del) {
      await api(`/api/memory/${encodeURIComponent(del.dataset.delMem)}`, { method: "DELETE" });
      await loadMemory();
    }
  });

  // Settings modal
  const openModal = () => $("#settings-modal").classList.remove("hidden");
  const closeModal = () => $("#settings-modal").classList.add("hidden");

  $("#btn-open-settings").addEventListener("click", openModal);
  $("#btn-open-settings-footer").addEventListener("click", openModal);
  $("#btn-close-settings").addEventListener("click", closeModal);
  $("#btn-cancel-settings").addEventListener("click", closeModal);

  $("#btn-lock-session")?.addEventListener("click", async () => {
    try {
      await api("/api/auth/logout", { method: "POST" });
    } catch (_) {}
    state.accessToken = "";
    sessionStorage.removeItem(TOKEN_STORAGE_KEY);
    closeModal();
    showAuthModal("Session locked. Enter FORGEPILOT_ACCESS_TOKEN to unlock.");
  });

  $("#auth-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = $("#access-token-input");
    const candidate = (input?.value || "").trim();
    if (!candidate) return;
    const btn = $("#btn-unlock-submit");
    btn.disabled = true;
    btn.textContent = "Verifying...";
    state.accessToken = candidate;
    try {
      await bootstrapWorkspace();
      sessionStorage.setItem(TOKEN_STORAGE_KEY, candidate);
      if (input) input.value = "";
      $("#auth-status-pill").textContent = "Unlocked";
      $("#auth-status-pill").className = "status-pill ready";
      $("#auth-feedback").textContent = "Unlocked!";
    } catch (err) {
      state.accessToken = "";
      sessionStorage.removeItem(TOKEN_STORAGE_KEY);
      $("#auth-feedback").textContent =
        err?.message && !String(err.message).includes("401")
          ? `Unlock failed: ${err.message}`
          : "Invalid access token. Check FORGEPILOT_ACCESS_TOKEN and try again.";
    } finally {
      btn.disabled = false;
      btn.textContent = "Unlock Studio";
    }
  });

  // v2 Mode toggles & quick action buttons
  $("#toggle-dry-run")?.addEventListener("change", (e) => {
    state.dryRun = Boolean(e.target.checked);
  });
  $("#toggle-plan-mode")?.addEventListener("change", (e) => {
    state.planMode = Boolean(e.target.checked);
  });
  $("#toggle-safety-gate")?.addEventListener("change", (e) => {
    state.enforcePermissions = Boolean(e.target.checked);
  });
  $("#btn-quick-rollback")?.addEventListener("click", () => sendPrompt("/rollback"));
  $("#btn-quick-memory")?.addEventListener("click", () => sendPrompt("/memory"));
  $("#btn-quick-usage")?.addEventListener("click", () => sendPrompt("/usage"));
  $("#btn-connect-mcp")?.addEventListener("click", async () => {
    try {
      const res = await api("/api/mcp/connect", { method: "POST" });
      appendTraceCard(
        "mcp-sync",
        "MCP Server Sync",
        `${res.tools_registered || 0} tools`,
        "ok",
        `Servers configured: ${res.servers_configured || 0}`
      );
      const cfg = await api("/api/config");
      state.tools = cfg.tools || [];
      $("#topbar-tools-badge").textContent = `${state.tools.length} tools active`;
    } catch (err) {
      appendTraceCard("mcp-sync", "MCP Server Sync", "ERR", "err", err.message);
    }
  });

  // Interactive Approval Banner (Plan Mode & Safety Gate)
  $("#btn-approval-dismiss")?.addEventListener("click", hideApprovalBanner);
  $("#btn-approval-accept")?.addEventListener("click", () => {
    const pending = state.pendingApproval;
    hideApprovalBanner();
    if (!pending) return;
    if (pending.kind === "plan") {
      sendPrompt("/approve", { plan_approved: true });
      return;
    }
    const retryText = state.lastPromptText || "/approve";
    if (pending.level === "DANGEROUS") {
      sendPrompt(retryText, { approve_write: true, approve_dangerous: true, enforce_permissions: true });
    } else {
      sendPrompt(retryText, { approve_write: true, enforce_permissions: true });
    }
  });

  $("#settings-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const body = {
      gemini_model: $("#model-gemini").value.trim() || undefined,
      openai_model: $("#model-openai").value.trim() || undefined,
      anthropic_model: $("#model-anthropic").value.trim() || undefined,
      openai_compat_base_url: $("#url-openai-compat")?.value.trim() || undefined,
      openai_compat_model: $("#model-openai-compat")?.value.trim() || undefined,
    };
    const ka = $("#key-anthropic").value.trim();
    const kg = $("#key-gemini").value.trim();
    const ko = $("#key-openai").value.trim();
    const kc = $("#key-openai-compat")?.value.trim() || "";
    const ke = $("#key-elevenlabs").value.trim();
    if (ka) body.anthropic_api_key = ka;
    if (kg) body.gemini_api_key = kg;
    if (ko) body.openai_api_key = ko;
    if (kc) body.openai_compat_api_key = kc;
    if (ke) body.elevenlabs_api_key = ke;

    const res = await api("/api/config/keys", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    state.providers = res.providers;
    renderProviders();
    $("#key-anthropic").value = "";
    $("#key-gemini").value = "";
    $("#key-openai").value = "";
    if ($("#key-openai-compat")) $("#key-openai-compat").value = "";
    $("#key-elevenlabs").value = "";
    $("#settings-feedback").textContent = "Saved! Connected models are active immediately.";
    setTimeout(closeModal, 600);
  });

  // In-Chat Voice Recorder & Voice Cloning Controller (MediaRecorder API)
  const voiceRec = {
    recorder: null,
    stream: null,
    chunks: [],
    blob: null,
    objectUrl: null,
    timerId: null,
    seconds: 0,
    savedPath: "",
  };

  function fmtTimer(sec) {
    const m = String(Math.floor(sec / 60)).padStart(2, "0");
    const s = String(sec % 60).padStart(2, "0");
    return `${m}:${s}`;
  }

  function resetVoiceRecorderUI() {
    if (voiceRec.timerId) clearInterval(voiceRec.timerId);
    voiceRec.timerId = null;
    if (voiceRec.stream) {
      voiceRec.stream.getTracks().forEach((t) => t.stop());
      voiceRec.stream = null;
    }
    if (voiceRec.objectUrl) {
      URL.revokeObjectURL(voiceRec.objectUrl);
      voiceRec.objectUrl = null;
    }
    voiceRec.recorder = null;
    voiceRec.chunks = [];
    voiceRec.blob = null;
    voiceRec.seconds = 0;
    voiceRec.savedPath = "";

    $("#voice-recorder-bar")?.classList.add("hidden");
    $("#btn-rec-voice")?.classList.remove("recording");
    $("#btn-rec-voice")?.setAttribute("aria-pressed", "false");
    $("#voice-rec-audio")?.classList.add("hidden");
    $("#btn-stop-voice-rec")?.classList.remove("hidden");
    $("#btn-save-voice-rec")?.classList.add("hidden");
    $("#btn-clone-voice-rec")?.classList.add("hidden");
    $("#voice-rec-dot")?.classList.remove("stopped");
  }

  async function startVoiceRecording() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || typeof MediaRecorder === "undefined") {
      appendTraceCard(null, "voice_recorder", "ERR", "err", "Browser MediaRecorder API is not available here.");
      return;
    }
    resetVoiceRecorderUI();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      voiceRec.stream = stream;
      const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
        ? "audio/webm;codecs=opus"
        : MediaRecorder.isTypeSupported("audio/webm")
        ? "audio/webm"
        : "";
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      voiceRec.recorder = recorder;
      voiceRec.chunks = [];
      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) voiceRec.chunks.push(ev.data);
      };
      recorder.onstop = () => {
        if (voiceRec.timerId) clearInterval(voiceRec.timerId);
        voiceRec.timerId = null;
        if (voiceRec.stream) {
          voiceRec.stream.getTracks().forEach((t) => t.stop());
          voiceRec.stream = null;
        }
        voiceRec.blob = new Blob(voiceRec.chunks, { type: recorder.mimeType || "audio/webm" });
        voiceRec.objectUrl = URL.createObjectURL(voiceRec.blob);
        const audioEl = $("#voice-rec-audio");
        if (audioEl) {
          audioEl.src = voiceRec.objectUrl;
          audioEl.classList.remove("hidden");
        }
        $("#voice-rec-dot")?.classList.add("stopped");
        $("#voice-rec-status").textContent = "Recorded! Preview & save or clone:";
        $("#btn-stop-voice-rec")?.classList.add("hidden");
        $("#btn-save-voice-rec")?.classList.remove("hidden");
        $("#btn-clone-voice-rec")?.classList.remove("hidden");
        $("#btn-rec-voice")?.classList.remove("recording");
        $("#btn-rec-voice")?.setAttribute("aria-pressed", "false");
      };

      recorder.start(250);
      $("#voice-recorder-bar")?.classList.remove("hidden");
      $("#btn-rec-voice")?.classList.add("recording");
      $("#btn-rec-voice")?.setAttribute("aria-pressed", "true");
      $("#voice-rec-status").textContent = "Recording your voice (speak 20-60s)...";
      $("#voice-rec-timer").textContent = "00:00";
      voiceRec.timerId = setInterval(() => {
        voiceRec.seconds += 1;
        $("#voice-rec-timer").textContent = fmtTimer(voiceRec.seconds);
      }, 1000);
    } catch (err) {
      appendTraceCard(null, "voice_recorder", "ERR", "err", `Microphone permission denied or unavailable: ${err.message}`);
    }
  }

  function detectRecordingExt(mimeType) {
    const m = String(mimeType || "").toLowerCase();
    if (m.includes("mp4") || m.includes("m4a")) return "m4a";
    if (m.includes("ogg") || m.includes("opus")) return "ogg";
    if (m.includes("wav")) return "wav";
    if (m.includes("mpeg") || m.includes("mp3")) return "mp3";
    return "webm";
  }

  async function uploadRecordedVoice() {
    if (voiceRec.savedPath) return voiceRec.savedPath;
    if (!voiceRec.blob) throw new Error("No recorded audio available.");
    const profileName = ($("#voice-profile-name")?.value || "My Voice").trim() || "My Voice";
    const fd = new FormData();
    const fileName =
      voiceRec.blob instanceof File && voiceRec.blob.name
        ? voiceRec.blob.name
        : `voice_sample.${detectRecordingExt(voiceRec.blob.type)}`;
    fd.append("file", voiceRec.blob, fileName);
    const res = await api(`/api/voice/record?profile_name=${encodeURIComponent(profileName)}`, {
      method: "POST",
      body: fd,
    });
    voiceRec.savedPath = res.path;
    appendTraceCard("voice-rec-save", "Voice Sample Saved", "OK", "ok", `${res.profile_name} -> ${res.path}`);
    await Promise.all([loadFiles(), loadMemory()]);
    return res.path;
  }

  $("#voice-sample-file-input")?.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    resetVoiceRecorderUI();
    voiceRec.blob = file;
    voiceRec.objectUrl = URL.createObjectURL(file);
    const audioEl = $("#voice-rec-audio");
    if (audioEl) {
      audioEl.src = voiceRec.objectUrl;
      audioEl.classList.remove("hidden");
    }
    $("#voice-recorder-bar")?.classList.remove("hidden");
    $("#voice-rec-dot")?.classList.add("stopped");
    $("#voice-rec-timer").textContent = `${Math.max(1, Math.round(file.size / 1024))} KB`;
    $("#voice-rec-status").textContent = `Loaded "${file.name}" — click Save Sample or Clone & Activate:`;
    $("#btn-stop-voice-rec")?.classList.add("hidden");
    $("#btn-save-voice-rec")?.classList.remove("hidden");
    $("#btn-clone-voice-rec")?.classList.remove("hidden");
  });

  $("#btn-rec-voice")?.addEventListener("click", () => {
    if (voiceRec.recorder && voiceRec.recorder.state === "recording") {
      voiceRec.recorder.stop();
    } else {
      startVoiceRecording();
    }
  });
  $("#btn-stop-voice-rec")?.addEventListener("click", () => {
    if (voiceRec.recorder && voiceRec.recorder.state === "recording") {
      voiceRec.recorder.stop();
    }
  });
  $("#btn-discard-voice-rec")?.addEventListener("click", resetVoiceRecorderUI);
  $("#btn-save-voice-rec")?.addEventListener("click", async () => {
    try {
      $("#voice-rec-status").textContent = "Converting & saving studio WAV voice sample...";
      const relPath = await uploadRecordedVoice();
      $("#voice-rec-status").textContent = `Saved: ${relPath}`;
    } catch (err) {
      $("#voice-rec-status").textContent = `Save failed: ${err.message}`;
    }
  });
  $("#btn-clone-voice-rec")?.addEventListener("click", async () => {
    try {
      $("#voice-rec-status").textContent = "Uploading, normalizing WAV & activating voice clone...";
      const relPath = await uploadRecordedVoice();
      const voiceName = ($("#voice-profile-name")?.value || "My Voice").trim() || "My Voice";
      const res = await api("/api/voice/clone", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ profile_path: relPath, voice_name: voiceName }),
      });
      $("#voice-rec-status").textContent = res.summary || "Voice profile activated!";
      appendTraceCard("voice-clone", "Voice Clone Profile", res.mode || "OK", "ok", res.summary || "");
    } catch (err) {
      $("#voice-rec-status").textContent = `Clone failed: ${err.message}`;
      appendTraceCard("voice-clone", "Voice Clone Profile", "ERR", "err", err.message);
    }
  });

  // ---------- Visual Reel Timeline & AI Video Studio Controller ----------
  const reelScenes = [
    {
      meme_top: "POV: 3 AM DEADLINE IN CHENNAI",
      meme_sub: "TAMIL DEV MEME",
      stamp: "AYYO... ENNA DA IDHU?!",
      narration: "Macha! Night three A M deadline five mins la irukku, screen full ah red bugs!",
      motion: "panic_zoom",
      image_path: "",
      duration: 4.5,
    },
    {
      meme_top: "AGENT # v2.0 MASS ENTRY",
      meme_sub: "ALL-IN-ONE STUDIO",
      stamp: "SEMMA MASS!",
      narration: "Bayapadadha mapla! Agent Sharp vanthaa coding, voiceover, Reels ellame ready!",
      motion: "confetti",
      image_path: "",
      duration: 4.5,
    },
  ];

  function renderReelScenesList() {
    const list = $("#reel-scenes-list");
    if (!list) return;
    list.innerHTML = reelScenes
      .map(
        (sc, idx) => `
      <div class="scene-card" data-scene-idx="${idx}">
        <div class="scene-card-head">
          <strong>Scene ${idx + 1}</strong>
          <div class="approval-actions">
            <button type="button" class="toolbar-btn" data-scene-ai="${idx}">Gen AI Art</button>
            <button type="button" class="toolbar-btn" data-scene-up="${idx}" ${idx === 0 ? "disabled" : ""}>&uarr;</button>
            <button type="button" class="toolbar-btn" data-scene-down="${idx}" ${idx === reelScenes.length - 1 ? "disabled" : ""}>&darr;</button>
            <button type="button" class="btn-ghost-sm" data-scene-del="${idx}" title="Remove scene">&times;</button>
          </div>
        </div>
        <div class="scene-card-grid">
          <input type="text" class="text-input" data-field="meme_top" data-idx="${idx}" value="${escHtml(sc.meme_top)}" placeholder="Meme Header (e.g. POV: 3 AM CODING)" />
          <input type="text" class="text-input" data-field="stamp" data-idx="${idx}" value="${escHtml(sc.stamp)}" placeholder="Reaction Stamp (e.g. SEMMA MASS!)" />
          <select class="select-compact" data-field="motion" data-idx="${idx}">
            <option value="zoom_in" ${sc.motion === "zoom_in" ? "selected" : ""}>Smooth Zoom</option>
            <option value="panic_zoom" ${sc.motion === "panic_zoom" ? "selected" : ""}>Comic Panic Shake</option>
            <option value="pan" ${sc.motion === "pan" ? "selected" : ""}>Studio Pan</option>
            <option value="confetti" ${sc.motion === "confetti" ? "selected" : ""}>Hero Confetti</option>
          </select>
          <input type="text" class="text-input" data-field="image_path" data-idx="${idx}" value="${escHtml(sc.image_path)}" placeholder="Optional image path (e.g. media/ai_art.png)" />
        </div>
        <textarea class="text-input" rows="2" data-field="narration" data-idx="${idx}" placeholder="Tanglish or English narration & word-pop caption text...">${escHtml(sc.narration)}</textarea>
      </div>`
      )
      .join("");
  }

  renderReelScenesList();

  $("#reel-scenes-list")?.addEventListener("input", (e) => {
    const t = e.target;
    if (!t?.dataset?.field) return;
    const idx = Number(t.dataset.idx);
    if (reelScenes[idx]) reelScenes[idx][t.dataset.field] = t.value;
  });

  $("#reel-scenes-list")?.addEventListener("click", async (e) => {
    const delBtn = e.target.closest("[data-scene-del]");
    if (delBtn && reelScenes.length > 1) {
      reelScenes.splice(Number(delBtn.dataset.sceneDel), 1);
      renderReelScenesList();
      return;
    }
    const upBtn = e.target.closest("[data-scene-up]");
    if (upBtn) {
      const i = Number(upBtn.dataset.sceneUp);
      if (i > 0) {
        [reelScenes[i - 1], reelScenes[i]] = [reelScenes[i], reelScenes[i - 1]];
        renderReelScenesList();
      }
      return;
    }
    const dnBtn = e.target.closest("[data-scene-down]");
    if (dnBtn) {
      const i = Number(dnBtn.dataset.sceneDown);
      if (i < reelScenes.length - 1) {
        [reelScenes[i + 1], reelScenes[i]] = [reelScenes[i], reelScenes[i + 1]];
        renderReelScenesList();
      }
      return;
    }
    const aiBtn = e.target.closest("[data-scene-ai]");
    if (aiBtn) {
      const i = Number(aiBtn.dataset.sceneAi);
      const sc = reelScenes[i];
      if (!sc) return;
      aiBtn.disabled = true;
      aiBtn.textContent = "Generating...";
      try {
        const res = await api("/api/studio/generate-image", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            prompt: `${sc.meme_top}. ${sc.narration}`,
            output_path: `media/scene_art_${Date.now()}.png`,
            aspect_ratio: $("#reel-preset-select")?.value === "youtube_landscape" ? "16:9" : "9:16",
          }),
        });
        sc.image_path = res.output_path;
        renderReelScenesList();
        await loadFiles();
      } catch (err) {
        $("#reel-render-status").textContent = `AI art error: ${err.message}`;
      } finally {
        aiBtn.disabled = false;
      }
    }
  });

  $("#btn-add-scene")?.addEventListener("click", () => {
    if (reelScenes.length >= 10) return;
    reelScenes.push({
      meme_top: `SCENE ${reelScenes.length + 1}`,
      meme_sub: "AGENT # REEL STUDIO",
      stamp: "VERA LEVEL!",
      narration: "",
      motion: "zoom_in",
      image_path: "",
      duration: 4.0,
    });
    renderReelScenesList();
  });

  // ---------- Live Background Jobs & Async Studio Progress ----------
  let jobPollTimer = null;

  function renderStudioJobs(jobs) {
    const box = $("#studio-jobs-list");
    if (!box) return;
    if (!jobs || !jobs.length) {
      box.innerHTML = `<div class="muted">No active background jobs yet. Start a Reel render or AI Video above.</div>`;
      return;
    }
    box.innerHTML = jobs
      .map((j) => {
        const isLive = j.status === "queued" || j.status === "running";
        const pillCls =
          j.status === "completed" ? "ok" : j.status === "failed" || j.status === "cancelled" ? "err" : "running";
        const fillCls = j.status === "failed" || j.status === "cancelled" ? j.status : "";
        const outUrl = j.result?.output_url || j.result?.video_url || "";
        const outPath = j.result?.output_path || j.result?.video_path || "";
        return `
          <div class="job-card" data-job-id="${escHtml(j.job_id)}">
            <div class="job-card-head">
              <div>
                <strong>${escHtml(j.title)}</strong>
                <span class="muted" style="margin-left: 8px; font-size: 12px;">${escHtml(j.stage)} (${j.progress}%)</span>
              </div>
              <div class="approval-actions">
                <span class="trace-pill ${pillCls}">${escHtml(j.status.toUpperCase())}</span>
                ${isLive ? `<button type="button" class="toolbar-btn" data-cancel-job="${escHtml(j.job_id)}">Cancel</button>` : ""}
                ${outPath ? `<button type="button" class="toolbar-btn" data-use-for-pub="${escHtml(outPath)}">Send to Publish</button>` : ""}
              </div>
            </div>
            <div class="job-progress-track">
              <div class="job-progress-fill ${fillCls}" style="width: ${Math.max(4, Number(j.progress || 0))}%;"></div>
            </div>
            ${j.error ? `<div class="muted" style="color: var(--accent-red); font-size: 12px;">${escHtml(j.error)}</div>` : ""}
            ${outUrl && j.status === "completed" ? `<div class="muted" style="font-size: 12px;">Output: <code>${escHtml(outPath)}</code></div>` : ""}
          </div>
        `;
      })
      .join("");
  }

  async function refreshStudioJobs() {
    try {
      const data = await api("/api/jobs");
      renderStudioJobs(data.jobs || []);
      return data.jobs || [];
    } catch (_) {
      return [];
    }
  }

  async function watchJobUntilDone(jobId, onProgress, onComplete) {
    if (jobPollTimer) clearInterval(jobPollTimer);
    const poll = async () => {
      try {
        const res = await api(`/api/jobs/${encodeURIComponent(jobId)}`);
        const job = res.job;
        await refreshStudioJobs();
        if (onProgress && job) onProgress(job);
        if (job && ["completed", "failed", "cancelled"].includes(job.status)) {
          clearInterval(jobPollTimer);
          jobPollTimer = null;
          if (onComplete) await onComplete(job);
        }
      } catch (err) {
        clearInterval(jobPollTimer);
        jobPollTimer = null;
        if (onComplete) await onComplete({ status: "failed", error: err.message });
      }
    };
    await poll();
    if (!jobPollTimer) {
      jobPollTimer = setInterval(poll, 1000);
    }
  }

  $("#btn-refresh-jobs")?.addEventListener("click", refreshStudioJobs);
  $("#studio-jobs-list")?.addEventListener("click", async (e) => {
    const cancelBtn = e.target.closest("[data-cancel-job]");
    if (cancelBtn) {
      await api(`/api/jobs/${encodeURIComponent(cancelBtn.dataset.cancelJob)}/cancel`, { method: "POST" });
      await refreshStudioJobs();
      return;
    }
    const pubBtn = e.target.closest("[data-use-for-pub]");
    if (pubBtn && $("#pub-video-path")) {
      $("#pub-video-path").value = pubBtn.dataset.useForPub;
      $("#pub-status").textContent = `Loaded ${pubBtn.dataset.useForPub} into Publish panel.`;
    }
  });

  $("#btn-render-reel")?.addEventListener("click", async () => {
    const btn = $("#btn-render-reel");
    const status = $("#reel-render-status");
    btn.disabled = true;
    status.textContent = "Submitting background Reel render job...";
    try {
      const submitted = await api("/api/studio/render-reel-async", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scenes: reelScenes,
          output_path: `media/studio_reel_${Date.now()}.mp4`,
          preset: $("#reel-preset-select")?.value || "instagram_reels",
          bg_music_style: $("#reel-beat-select")?.value || "kuthu",
          narrate: Boolean($("#reel-narrate-toggle")?.checked),
        }),
      });
      const jobId = submitted.job?.job_id;
      await watchJobUntilDone(
        jobId,
        (j) => {
          status.textContent = `Job ${j.job_id}: ${j.stage} (${j.progress}%)`;
        },
        async (j) => {
          btn.disabled = false;
          if (j.status === "completed" && j.result) {
            status.textContent = j.result.summary || `Rendered ${j.result.output_path}`;
            const videoEl = $("#reel-preview-video");
            if (videoEl && j.result.output_url) {
              videoEl.src = `${j.result.output_url}&t=${Date.now()}`;
              $("#reel-preview-box")?.classList.remove("hidden");
            }
            if ($("#pub-video-path") && j.result.output_path) {
              $("#pub-video-path").value = j.result.output_path;
            }
            await loadFiles();
          } else {
            status.textContent = `Render ${j.status}: ${j.error || "stopped"}`;
          }
        }
      );
    } catch (err) {
      status.textContent = `Render failed: ${err.message}`;
      btn.disabled = false;
    }
  });

  $("#ai-video-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = $("#btn-gen-ai-video");
    const status = $("#ai-video-status");
    btn.disabled = true;
    status.textContent = "Submitting background AI Video job (Google Flow / Gemini Omni Flash)...";
    try {
      const submitted = await api("/api/studio/generate-video-async", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: $("#ai-video-prompt").value.trim(),
          output_path: `media/ai_video_${Date.now()}.mp4`,
          aspect_ratio: $("#ai-video-aspect").value,
          duration_seconds: Number($("#ai-video-duration").value || 8),
          reference_image_path: $("#ai-video-ref").value.trim() || undefined,
        }),
      });
      const jobId = submitted.job?.job_id;
      await watchJobUntilDone(
        jobId,
        (j) => {
          status.textContent = `Job ${j.job_id}: ${j.stage} (${j.progress}%)`;
        },
        async (j) => {
          btn.disabled = false;
          if (j.status === "completed" && j.result) {
            status.textContent = j.result.summary || `Generated ${j.result.output_path}`;
            const vid = $("#ai-video-preview");
            if (vid && j.result.output_url) {
              vid.src = `${j.result.output_url}&t=${Date.now()}`;
              $("#ai-video-preview-box")?.classList.remove("hidden");
            }
            if ($("#pub-video-path") && j.result.output_path) {
              $("#pub-video-path").value = j.result.output_path;
            }
            await loadFiles();
          } else {
            status.textContent = `AI video ${j.status}: ${j.error || "failed"}`;
          }
        }
      );
    } catch (err) {
      status.textContent = `AI video error: ${err.message}`;
      btn.disabled = false;
    }
  });

  // ---------- One-Click Social Export Kit & Direct Publish ----------
  $("#social-publish-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const status = $("#pub-status");
    const outBox = $("#pub-kit-result");
    status.textContent = "Validating video, extracting thumbnail & preparing export kit...";
    try {
      const res = await api("/api/studio/publish-kit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          video_path: $("#pub-video-path").value.trim(),
          title: $("#pub-title").value.trim(),
          caption: $("#pub-caption").value.trim(),
          platform: $("#pub-platform").value,
          reencode_compliant: Boolean($("#pub-reencode")?.checked),
        }),
      });
      status.textContent = res.summary || "Publish kit ready!";
      outBox.classList.remove("hidden");
      outBox.textContent = JSON.stringify(
        {
          kit_path: res.kit_path,
          guide_path: res.guide_path,
          video_path: res.video_path,
          thumbnail_path: res.thumbnail_path,
          checks: res.checks,
          warnings: res.warnings,
        },
        null,
        2
      );
      await loadFiles();
    } catch (err) {
      status.textContent = `Export kit error: ${err.message}`;
    }
  });

  $("#btn-publish-yt")?.addEventListener("click", async () => {
    const status = $("#pub-status");
    status.textContent = "Uploading Short to YouTube Data API v3...";
    try {
      const res = await api("/api/studio/publish-youtube", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          video_path: $("#pub-video-path").value.trim(),
          title: $("#pub-title").value.trim() || "AGENT # Short",
          description: $("#pub-caption").value.trim(),
          privacy_status: $("#pub-privacy").value || "private",
        }),
      });
      status.textContent = res.summary || `Published: ${res.url}`;
    } catch (err) {
      status.textContent = `YouTube publish: ${err.message}`;
    }
  });

  $("#btn-publish-ig")?.addEventListener("click", async () => {
    const status = $("#pub-status");
    const igUrl = $("#pub-ig-url").value.trim();
    if (!igUrl) {
      status.textContent = "Enter a public HTTPS video URL first for Meta Instagram Graph API publishing.";
      return;
    }
    status.textContent = "Publishing Reel via Instagram Graph API...";
    try {
      const res = await api("/api/studio/publish-instagram", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          video_url: igUrl,
          caption: $("#pub-caption").value.trim(),
          share_to_feed: true,
        }),
      });
      status.textContent = res.summary || `Published media_id=${res.media_id}`;
    } catch (err) {
      status.textContent = `Instagram publish: ${err.message}`;
    }
  });

  // ---------- Canva Graphic Design & Motion Graphics Studio ----------
  $("#design-poster-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const status = $("#des-poster-status");
    const btn = $("#btn-design-poster");
    btn.disabled = true;
    status.textContent = "Designing graphic...";
    try {
      const res = await api("/api/design/poster", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          headline: $("#des-headline").value.trim(),
          subheadline: $("#des-subhead").value.trim(),
          badge: $("#des-badge").value.trim(),
          cta_text: $("#des-cta").value.trim(),
          format: $("#des-format").value,
          template: $("#des-template").value,
          palette: $("#des-palette").value,
          background_image_path: $("#des-bg-img").value.trim() || undefined,
          output_path: `media/designs/poster_${Date.now()}.png`,
        }),
      });
      status.textContent = res.summary || `Saved ${res.output_path}`;
      const img = $("#des-poster-preview");
      if (img && res.output_url) {
        img.src = `${res.output_url}&t=${Date.now()}`;
        $("#des-poster-preview-box")?.classList.remove("hidden");
      }
      await loadFiles();
    } catch (err) {
      status.textContent = `Design failed: ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  });

  $("#design-motion-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const status = $("#des-motion-status");
    const btn = $("#btn-render-motion");
    btn.disabled = true;
    status.textContent = "Animating motion graphic with ease-out curves & SFX...";
    try {
      const res = await api("/api/design/motion-graphic", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          headline: $("#mot-headline").value.trim(),
          subheadline: $("#mot-subhead").value.trim(),
          preset: $("#mot-preset").value,
          aspect_ratio: $("#mot-aspect").value,
          palette: $("#mot-palette").value,
          duration_seconds: Number($("#mot-duration").value || 4),
          output_path: `media/designs/motion_${Date.now()}.mp4`,
        }),
      });
      status.textContent = res.summary || `Rendered ${res.output_path}`;
      const vid = $("#des-motion-preview");
      if (vid && res.output_url) {
        vid.src = `${res.output_url}&t=${Date.now()}`;
        $("#des-motion-preview-box")?.classList.remove("hidden");
      }
      await loadFiles();
    } catch (err) {
      status.textContent = `Motion render failed: ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  });

  $("#design-brand-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const status = $("#des-brand-status");
    status.textContent = "Generating Brand Identity Board & WCAG specs...";
    try {
      const res = await api("/api/design/brand-kit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          brand_name: $("#brand-name-input").value.trim(),
          tagline: $("#brand-tagline-input").value.trim(),
          palette: $("#brand-palette-select").value,
        }),
      });
      status.textContent = res.summary || `Created ${res.board_path}`;
      const img = $("#des-brand-preview");
      if (img && res.output_url) {
        img.src = `${res.output_url}&t=${Date.now()}`;
        $("#des-brand-preview-box")?.classList.remove("hidden");
      }
      await loadFiles();
    } catch (err) {
      status.textContent = `Brand kit failed: ${err.message}`;
    }
  });

  $("#design-carousel-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const status = $("#des-carousel-status");
    status.textContent = "Designing multi-slide carousel deck...";
    try {
      const rawLines = ($("#car-slides-text").value || "")
        .split("\n")
        .map((l) => l.trim())
        .filter(Boolean);
      const slides = rawLines.map((line) => {
        const [headline, ...rest] = line.split("|");
        return { headline: headline.trim(), body: rest.join("|").trim() };
      });
      const res = await api("/api/design/carousel", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: $("#car-title").value.trim(),
          slides: slides.length ? slides : [{ headline: "Slide 1", body: "Key takeaway" }],
          template: $("#car-template").value,
          palette: $("#brand-palette-select")?.value || "editorial_noir",
        }),
      });
      status.textContent = res.summary || `Created ${res.slide_count} slides`;
      const img = $("#des-carousel-preview");
      if (img && res.output_url) {
        img.src = `${res.output_url}&t=${Date.now()}`;
        $("#des-carousel-preview-box")?.classList.remove("hidden");
      }
      await loadFiles();
    } catch (err) {
      status.textContent = `Carousel failed: ${err.message}`;
    }
  });
}

document.addEventListener("DOMContentLoaded", init);
