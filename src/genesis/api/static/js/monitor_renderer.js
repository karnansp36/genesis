/**
 * Project Genesis // AURA - Dedicated Parallel Group & Artifact Monitor Renderer
 */
const seenEventIds = new Set();

export function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function isEntityActive(status) {
  return (
    status === "working" ||
    status === "running" ||
    status === "spawned" ||
    status === "started" ||
    status === "pending"
  );
}

function tagClass(status) {
  if (isEntityActive(status)) return "tag-blue";
  if (status === "completed" || status === "terminated") return "tag-green";
  if (status === "failed") return "tag-purple";
  return "tag-amber";
}

function formatElapsed(startedAt, endedAt) {
  if (!startedAt) return "";
  const end = endedAt || Date.now() / 1000;
  const sec = Math.max(0, Math.round(end - startedAt));
  if (sec < 60) return `${sec}s`;
  return `${Math.floor(sec / 60)}m ${sec % 60}s`;
}

function formatRelativeTime(ts) {
  if (!ts) return "";
  const diff = Math.max(0, Math.round(Date.now() / 1000 - ts));
  if (diff < 3) return "just now";
  if (diff < 60) return `${diff}s ago`;
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  return `${Math.floor(diff / 3600)}h ago`;
}

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function renderConnectionState(state) {
  const dot = document.getElementById("sseDot");
  const label = document.getElementById("sseLabel");
  if (!dot || !label) return;
  if (state === "connected") {
    dot.className = "live-dot";
    label.textContent = "SSE Live";
  } else if (state === "reconnecting") {
    dot.className = "live-dot reconnecting";
    label.textContent = "Reconnecting...";
  } else {
    dot.className = "live-dot reconnecting";
    label.textContent = "Connecting...";
  }
}

export function renderTelemetrySnapshot(data) {
  if (!data) return;
  const summary = data.summary || {};
  const missions = (data.missions || []).slice().reverse();
  const groups = (data.groups || []).slice().reverse();
  const agents = (data.agents || []).slice().reverse();
  const jobs = (data.background_jobs || []).slice().reverse();
  const events = (data.recent_events || []).slice().reverse();

  const activeMissions = summary.active_missions_count || 0;
  const activeGroups = summary.active_groups_count || 0;
  const workingAgents = summary.working_agents_count || 0;
  const runningJobs = summary.running_jobs_count || 0;
  const anyActive = activeMissions + activeGroups + workingAgents + runningJobs > 0;

  // Header equalizer
  const eq = document.getElementById("liveEqualizer");
  if (eq) {
    eq.className = anyActive ? "live-eq active" : "live-eq";
  }

  // KPIs
  setText("kpiMissions", activeMissions);
  setText("kpiMissionsSub", `${missions.length} tracked missions`);
  setText("kpiGroups", activeGroups);
  setText("kpiGroupsSub", `${groups.length} parallel groups`);
  setText("kpiAgents", workingAgents);
  setText("kpiAgentsSub", `${summary.total_tracked_agents || 0} total spawned`);
  setText("kpiJobs", runningJobs);
  setText("kpiJobsSub", `${jobs.length} background jobs`);

  // Pipeline
  renderPipeline({
    missions,
    groups,
    agents,
    jobs,
    activeMissions,
    activeGroups,
    workingAgents,
    runningJobs,
    anyActive,
  });

  // Parallel Groups & Agents
  renderParallelGroups(missions, groups, agents);

  // Background Jobs
  renderJobs(jobs);

  // Live Event Stream
  renderEvents(events);
}

function setText(id, val) {
  const el = document.getElementById(id);
  if (el) el.textContent = String(val);
}

function renderPipeline(ctx) {
  const container = document.getElementById("pipelineTrack");
  const subtitle = document.getElementById("pipelineSub");
  if (!container) return;

  if (subtitle) {
    subtitle.textContent = ctx.anyActive
      ? "Parallel execution in progress"
      : "System standing by";
  }

  const stageClass = (activeCount, totalCount) =>
    activeCount > 0 ? "active" : totalCount > 0 ? "done" : "";

  container.innerHTML = `
    <div class="stage-node ${stageClass(ctx.activeMissions, ctx.missions.length)}">
      <div class="stage-icon">🏢</div>
      <div class="stage-name">Missions</div>
      <div class="stage-stat">${ctx.activeMissions} / ${ctx.missions.length}</div>
    </div>
    <div class="flow-connector ${ctx.activeMissions > 0 || ctx.activeGroups > 0 ? "active" : ""}"></div>
    <div class="stage-node ${stageClass(ctx.activeGroups, ctx.groups.length)}">
      <div class="stage-icon">👥</div>
      <div class="stage-name">Parallel Groups</div>
      <div class="stage-stat">${ctx.activeGroups} / ${ctx.groups.length}</div>
    </div>
    <div class="flow-connector ${ctx.activeGroups > 0 || ctx.workingAgents > 0 ? "active" : ""}"></div>
    <div class="stage-node ${stageClass(ctx.workingAgents, ctx.agents.length)}">
      <div class="stage-icon">🤖</div>
      <div class="stage-name">Agent Workers</div>
      <div class="stage-stat">${ctx.workingAgents} / ${ctx.agents.length}</div>
    </div>
    <div class="flow-connector ${ctx.workingAgents > 0 || ctx.runningJobs > 0 ? "active" : ""}"></div>
    <div class="stage-node ${stageClass(ctx.runningJobs, ctx.jobs.length)}">
      <div class="stage-icon">⚙️</div>
      <div class="stage-name">Background Jobs</div>
      <div class="stage-stat">${ctx.runningJobs} / ${ctx.jobs.length}</div>
    </div>
  `;
}

function renderAgentCard(agent) {
  const active = isEntityActive(agent.status);
  const elapsed = agent.started_at ? formatElapsed(agent.started_at, agent.ended_at) : "";
  return `
    <div class="agent-mini-card ${active ? "active" : ""}">
      <div class="agent-row-top">
        <span class="agent-title">${active ? '<span class="spinner"></span>' : ""}${escapeHtml(agent.title)}</span>
        <div style="display:flex; align-items:center; gap:6px;">
          ${elapsed ? `<span style="font-size:0.68rem; color:var(--text-muted); font-variant-numeric:tabular-nums;">${elapsed}</span>` : ""}
          <span class="tag ${tagClass(agent.status)}">${escapeHtml(agent.status)}</span>
        </div>
      </div>
      ${agent.detail ? `<div class="agent-detail">${escapeHtml(agent.detail)}</div>` : ""}
      ${active ? '<div class="progress-track"><div class="progress-bar"></div></div>' : ""}
    </div>
  `;
}

function renderParallelGroups(missions, groups, agents) {
  const container = document.getElementById("groupsGrid");
  if (!container) return;

  if (groups.length === 0 && agents.length === 0 && missions.length === 0) {
    container.innerHTML = `<div class="empty-note">No parallel agent groups or missions active yet. Start a task or multi-group query in Chat to watch parallel groups spawn live.</div>`;
    return;
  }

  // Map agents to their group_id when present in metadata
  const agentsByGroup = new Map();
  const ungroupedAgents = [];
  agents.forEach((a) => {
    const gid = a.metadata && (a.metadata.group_id || a.metadata.mission_id);
    if (gid) {
      if (!agentsByGroup.has(gid)) agentsByGroup.set(gid, []);
      agentsByGroup.get(gid).push(a);
    } else {
      ungroupedAgents.push(a);
    }
  });

  const cards = [];

  groups.forEach((g) => {
    const active = isEntityActive(g.status);
    const groupAgents = agentsByGroup.get(g.id) || [];
    cards.push(`
      <div class="group-lane ${active ? "active" : ""}">
        <div class="group-lane-head">
          <span class="group-name">${active ? '<span class="spinner"></span>' : ""}${escapeHtml(g.title)}</span>
          <span class="tag ${tagClass(g.status)}">${escapeHtml(g.status)}</span>
        </div>
        ${g.detail ? `<div class="group-detail">${escapeHtml(g.detail)}</div>` : ""}
        ${active ? '<div class="progress-track"><div class="progress-bar"></div></div>' : ""}
        <div style="display:flex; flex-direction:column; gap:6px; margin-top:4px;">
          ${groupAgents.length > 0 ? groupAgents.map(renderAgentCard).join("") : `<div class="group-detail" style="font-style:italic;">Group ID: ${escapeHtml(g.id)}</div>`}
        </div>
      </div>
    `);
  });

  if (ungroupedAgents.length > 0) {
    const anyWorking = ungroupedAgents.some((a) => isEntityActive(a.status));
    cards.push(`
      <div class="group-lane ${anyWorking ? "active" : ""}">
        <div class="group-lane-head">
          <span class="group-name">${anyWorking ? '<span class="spinner"></span>' : ""}🤖 Ephemeral Worker Pool</span>
          <span class="tag ${anyWorking ? "tag-blue" : "tag-green"}">${ungroupedAgents.length} agents</span>
        </div>
        <div class="group-detail">Dynamic task-level agents running outside named groups</div>
        <div style="display:flex; flex-direction:column; gap:6px; margin-top:4px;">
          ${ungroupedAgents.slice(0, 12).map(renderAgentCard).join("")}
        </div>
      </div>
    `);
  }

  container.innerHTML = cards.join("");
}

function renderJobs(jobs) {
  const container = document.getElementById("jobsList");
  if (!container) return;
  if (jobs.length === 0) {
    container.innerHTML = `<div class="empty-note">No background jobs recorded.</div>`;
    return;
  }
  container.innerHTML = jobs.slice(0, 8).map(renderAgentCard).join("");
}

function renderEvents(events) {
  const container = document.getElementById("eventFeed");
  if (!container) return;
  if (events.length === 0) {
    container.innerHTML = `<div class="empty-note">Waiting for live events...</div>`;
    return;
  }
  container.innerHTML = events
    .slice(0, 30)
    .map((ev) => {
      const isNew = ev.event_id && !seenEventIds.has(ev.event_id);
      if (ev.event_id) seenEventIds.add(ev.event_id);
      return `
        <div class="event-item ${isNew ? "is-new" : ""}">
          <span class="tag ${tagClass(ev.status)}">${escapeHtml(ev.event_type)}</span>
          <div style="flex:1; min-width:0;">
            <div style="font-weight:600;">${escapeHtml(ev.title)}</div>
            <div style="color:var(--text-muted); font-size:0.7rem;">${escapeHtml(ev.detail || ev.status)} · ${formatRelativeTime(ev.timestamp)}</div>
          </div>
        </div>
      `;
    })
    .join("");
}

export function renderArtifacts(data) {
  const container = document.getElementById("artifactsList");
  const kpi = document.getElementById("kpiArtifacts");
  if (kpi && data) setText("kpiArtifacts", data.total || 0);
  if (!container || !data) return;

  const list = data.artifacts || [];
  if (list.length === 0) {
    container.innerHTML = `<div class="empty-note">No response artifacts saved in <code>${escapeHtml(data.storage_dir || "data/artifacts")}</code> yet.</div>`;
    return;
  }

  container.innerHTML = list
    .map(
      (art) => `
      <div class="artifact-item" data-url="${escapeHtml(art.url)}" data-name="${escapeHtml(art.filename)}">
        <div style="min-width:0;">
          <div style="font-weight:600; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">📄 ${escapeHtml(art.filename)}</div>
          <div style="font-size:0.7rem; color:var(--text-muted);">${formatBytes(art.size_bytes)} · ${formatRelativeTime(art.modified_at)}</div>
        </div>
        <span class="tag tag-purple">Preview ↗</span>
      </div>
    `
    )
    .join("");

  container.querySelectorAll(".artifact-item").forEach((el) => {
    el.addEventListener("click", () => {
      openArtifactPreview(el.dataset.name, el.dataset.url);
    });
  });
}

async function openArtifactPreview(name, url) {
  const modal = document.getElementById("artifactModal");
  const title = document.getElementById("modalTitle");
  const body = document.getElementById("modalBody");
  const dl = document.getElementById("modalDownload");
  if (!modal || !title || !body) return;

  title.textContent = name || "Artifact Preview";
  if (dl) dl.href = url;
  body.textContent = "Loading artifact...";
  modal.classList.add("open");

  try {
    const res = await fetch(url);
    if (!res.ok) {
      body.textContent = `Failed to load artifact (HTTP ${res.status})`;
      return;
    }
    body.textContent = await res.text();
  } catch (err) {
    body.textContent = `Error loading artifact: ${err}`;
  }
}
