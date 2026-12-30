let activeSource = "upload";
let activeRole = "batter";
let currentJobId = null;
let currentJob = null;
let pollTimer = null;
let activeXhr = null;

// Preserve user's edited pre/post timestamps and checkboxes across refreshes
let pieceStateByEventId = {};
let pieceStopTs = null;

function fmtTime(sec) {
  const s = Math.max(0, Number(sec || 0));
  const hrs = Math.floor(s / 3600);
  const mins = Math.floor((s % 3600) / 60);
  const rem = Math.floor(s % 60);
  return [hrs, mins, rem].map((v) => String(v).padStart(2, "0")).join(":");
}

function getEventLabel(ev) {
  if (ev.label && ev.label.trim()) return ev.label.trim();
  const map = {
    player_entry: ev.category === "bowler" ? "SPELL START" : "OPENING / ENTRY",
    four: "FOUR (4)",
    six: "SIX (6)",
    half_century: "HALF-CENTURY (50)",
    century: "CENTURY (100)",
    runs: ev.runs_delta === 1 ? "SINGLE (1)" : ev.runs_delta === 2 ? "DOUBLE (2)" : ev.runs_delta === 3 ? "TRIPLE (3)" : `+${ev.runs_delta || 0} RUNS`,
    ball_faced: "DOT BALL (0)",
    extras: (ev.event_subtype || "EXTRAS").replace(/_/g, " ").toUpperCase(),
    wicket: "WICKET",
    run_out: "OUT — RUN OUT",
    maiden_over: "MAIDEN OVER",
    milestone: "MILESTONE",
    over_completed: "OVER COMPLETED",
  };
  return map[ev.event_type] || ev.event_type.replace(/_/g, " ").toUpperCase();
}

function eventBadgeClass(ev) {
  if (ev.needs_review) return "warn";
  if (ev.event_type === "player_entry") return "entry";
  if (ev.event_type === "wicket" || ev.event_type === "run_out") return "wicket";
  if (ev.event_type === "half_century" || ev.event_type === "century" || ev.event_type === "milestone" || (ev.milestone_tags && ev.milestone_tags.length)) return "milestone";
  if (ev.event_type === "four" || ev.event_type === "six" || ev.event_type === "maiden_over") return "boundary";
  if (ev.event_type === "extras") return "extra";
  return "runs";
}

function showError(msg) {
  const el = document.getElementById("errorBanner");
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
  } else {
    el.classList.remove("hidden");
    el.textContent = msg;
  }
}

async function fetchHealth() {
  try {
    const res = await fetch("/api/health");
    const h = await res.json();
    const gpuTxt = h.gpu_available ? "GPU" : "CPU";
    document.getElementById("healthPill").textContent =
      `${h.cpu_count} CPUs \u2022 ${h.ram_available_gb}/${h.ram_total_gb} GB RAM free \u2022 OCR: ${h.ocr_backend || "easyocr"} \u2022 ${h.ffmpeg_encoder}`;
  } catch {
    document.getElementById("healthPill").textContent = "Backend unavailable";
  }
}

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".source-box").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activeSource = btn.dataset.source;
    document.getElementById(`source-${activeSource}`).classList.add("active");
  });
});

document.querySelectorAll(".role-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".role-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activeRole = btn.dataset.role;
    document.getElementById("categorySelect").value = activeRole;
    document.getElementById("stopWhenOutWrap").classList.toggle("hidden", activeRole !== "batter");
  });
});

document.getElementById("videoFileInput").addEventListener("change", (e) => {
  const f = e.target.files[0];
  document.getElementById("fileLabel").textContent = f
    ? `${f.name} (${(f.size / (1024 * 1024)).toFixed(1)} MB)`
    : "Choose match video (.mp4, .mkv, .mov, .avi) \u2014 streams directly to disk";
});

document.getElementById("selectAllEventsChk").addEventListener("change", (e) => {
  const checked = e.target.checked;
  document.querySelectorAll(".ev-piece-chk").forEach((chk) => {
    chk.checked = checked;
    const eid = chk.dataset.eventId;
    if (pieceStateByEventId[eid]) pieceStateByEventId[eid].selected = checked;
  });
  updateSelectionSummary();
});

document.getElementById("overFilterSelect").addEventListener("change", () => {
  if (currentJob) renderEvents(currentJob);
});

document.getElementById("labelFilterSelect").addEventListener("change", () => {
  if (currentJob) renderEvents(currentJob);
});

document.getElementById("applyBulkTimingBtn").addEventListener("click", () => {
  if (!currentJob) return;
  const pre = Math.max(0, Number(document.getElementById("bulkPreSec").value || 0));
  const post = Math.max(0, Number(document.getElementById("bulkPostSec").value || 0));
  document.querySelectorAll(".ev-piece-chk").forEach((chk) => {
    const eid = chk.dataset.eventId;
    if (pieceStateByEventId[eid]) {
      pieceStateByEventId[eid].pre = pre;
      pieceStateByEventId[eid].post = post;
    }
  });
  renderEvents(currentJob);
});

document.getElementById("closePiecePreviewBtn").addEventListener("click", () => {
  const wrap = document.getElementById("piecePreviewWrap");
  const vid = document.getElementById("piecePreviewVideo");
  vid.pause();
  pieceStopTs = null;
  wrap.classList.add("hidden");
});

const pieceVideoEl = document.getElementById("piecePreviewVideo");
pieceVideoEl.addEventListener("timeupdate", () => {
  if (pieceStopTs !== null && pieceVideoEl.currentTime >= pieceStopTs) {
    pieceVideoEl.pause();
    pieceStopTs = null;
  }
});

function getPipelineParams() {
  const targetName = document.getElementById("targetPlayerInput").value.trim();
  const role = activeRole;
  return {
    highlight_category: role,
    target_role: role,
    highlight_event_mode: "all_scoring",
    requested_player_name: targetName,
    stop_when_out: role === "batter" ? document.getElementById("stopWhenOutChk").checked : false,
    burn_labels: document.getElementById("burnLabelsChk").checked,
    analyze_only: true, // Always stop & show clips for Pre/Post editing before one-click combine!
    pre_event_sec: Number(document.getElementById("preEventSec").value || 6),
    post_event_sec: Number(document.getElementById("postEventSec").value || 5),
    sample_interval_sec: Number(document.getElementById("sampleIntervalSec").value || 3.5),
    segment_duration_sec: Number(document.getElementById("segmentDurationSec").value || 180),
    max_analysis_workers: Number(document.getElementById("analysisWorkers").value || 0),
    max_clip_workers: Number(document.getElementById("clipWorkers").value || 0),
  };
}

document.getElementById("startBtn").addEventListener("click", async () => {
  showError(null);
  const params = getPipelineParams();
  if (!params.requested_player_name) {
    showError("Please enter the target player's name (e.g. Virat Kohli, Starc, Bumrah).");
    document.getElementById("targetPlayerInput").focus();
    return;
  }

  pieceStateByEventId = {};
  document.getElementById("bulkPreSec").value = String(params.pre_event_sec);
  document.getElementById("bulkPostSec").value = String(params.post_event_sec);

  const startBtn = document.getElementById("startBtn");
  const origLabel = startBtn.textContent;

  try {
    startBtn.disabled = true;
    startBtn.textContent = "Starting...";
    if (activeSource === "upload") {
      const file = document.getElementById("videoFileInput").files[0];
      if (!file) {
        showError("Please select a video file to upload.");
        return;
      }
      await uploadStreaming(file, params);
    } else if (activeSource === "youtube") {
      const url = document.getElementById("youtubeUrl").value.trim();
      if (!url) {
        showError("Please enter a valid YouTube URL.");
        return;
      }
      document.getElementById("statusMessage").textContent = "Submitting YouTube download request...";
      const res = await fetch("/api/jobs/youtube", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url, ...params }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "YouTube submission failed");
      startTrackingJob(data.job_id);
    } else {
      const file_path = document.getElementById("localPath").value.trim();
      if (!file_path) {
        showError("Please enter a local video path.");
        return;
      }
      document.getElementById("statusMessage").textContent = "Submitting local video job...";
      const res = await fetch("/api/jobs/local", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ file_path, ...params }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Local file submission failed");
      startTrackingJob(data.job_id);
    }
  } catch (err) {
    showError(err.message || String(err));
  } finally {
    startBtn.disabled = false;
    startBtn.textContent = origLabel;
  }
});

function uploadStreaming(file, params) {
  return new Promise((resolve, reject) => {
    const qs = new URLSearchParams({
      filename: file.name,
      highlight_category: params.highlight_category,
      target_role: params.target_role,
      highlight_event_mode: params.highlight_event_mode,
      requested_player_name: params.requested_player_name,
      stop_when_out: String(params.stop_when_out),
      burn_labels: String(params.burn_labels),
      analyze_only: String(params.analyze_only),
      pre_event_sec: String(params.pre_event_sec),
      post_event_sec: String(params.post_event_sec),
      sample_interval_sec: String(params.sample_interval_sec),
      segment_duration_sec: String(params.segment_duration_sec),
      max_analysis_workers: String(params.max_analysis_workers),
      max_clip_workers: String(params.max_clip_workers),
    });

    const wrap = document.getElementById("uploadProgressWrap");
    const bar = document.getElementById("uploadBar");
    const pct = document.getElementById("uploadPct");
    wrap.classList.remove("hidden");
    document.getElementById("cancelBtn").classList.remove("hidden");

    const xhr = new XMLHttpRequest();
    activeXhr = xhr;
    xhr.open("POST", `/api/jobs/upload?${qs.toString()}`);
    xhr.upload.onprogress = (evt) => {
      if (evt.lengthComputable) {
        const p = Math.round((evt.loaded / evt.total) * 100);
        bar.style.width = `${p}%`;
        pct.textContent = `${p}%`;
      }
    };
    xhr.onload = () => {
      activeXhr = null;
      if (xhr.status >= 200 && xhr.status < 300) {
        const job = JSON.parse(xhr.responseText);
        bar.style.width = "100%";
        pct.textContent = "100%";
        startTrackingJob(job.job_id);
        resolve(job);
      } else {
        let msg = "Upload failed";
        try { msg = JSON.parse(xhr.responseText).detail || msg; } catch {}
        reject(new Error(msg));
      }
    };
    xhr.onabort = () => {
      activeXhr = null;
      document.getElementById("cancelBtn").classList.add("hidden");
      reject(new Error("Upload cancelled"));
    };
    xhr.onerror = () => {
      activeXhr = null;
      reject(new Error("Network error during upload"));
    };
    xhr.send(file);
  });
}

document.getElementById("cancelBtn").addEventListener("click", async () => {
  const btn = document.getElementById("cancelBtn");
  if (activeXhr) activeXhr.abort();
  if (!currentJobId) return;
  btn.disabled = true;
  btn.textContent = "Cancelling...";
  try {
    await fetch(`/api/jobs/${currentJobId}/cancel`, { method: "POST" });
    await pollJob();
  } finally {
    btn.disabled = false;
    btn.textContent = "Cancel";
  }
});

async function submitGenerate(forceBothMode) {
  if (!currentJobId || !currentJob) return;
  showError(null);

  const btn = forceBothMode ? document.getElementById("regenBtn") : document.getElementById("combineSelectedBtn");
  const origTxt = btn.textContent;
  const selected_event_ids = [];
  const event_overrides = [];
  for (const ev of currentJob.events || []) {
    const st = pieceStateByEventId[ev.event_id];
    if (!st || !st.selected) continue;
    selected_event_ids.push(ev.event_id);
    event_overrides.push({
      event_id: ev.event_id,
      pre_event_sec: Number(st.pre),
      post_event_sec: Number(st.post),
    });
  }
  if (!selected_event_ids.length) {
    showError("Please check at least one clip before combining.");
    return;
  }

  const targetRole = currentJob.target_role || currentJob.highlight_category || activeRole;
  const selected_player_ids = currentJob.target_player_id
    ? [currentJob.target_player_id]
    : (currentJob.selected_player_ids || []);
  const bothFlag = forceBothMode ? document.getElementById("generateBothChk").checked : false;

  btn.disabled = true;
  btn.textContent = "Combining clips...";
  try {
    const res = await fetch(`/api/jobs/${currentJobId}/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        highlight_category: targetRole,
        selected_player_ids,
        selected_event_ids,
        event_overrides,
        include_player_journey: true,
        burn_labels: document.getElementById("burnLabelsChk").checked,
        generate_both_reels: bothFlag,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Failed to combine clips");
    startTrackingJob(currentJobId);
  } catch (err) {
    showError(err.message || String(err));
  } finally {
    btn.disabled = false;
    btn.textContent = origTxt;
  }
}

document.getElementById("regenBtn").addEventListener("click", () => submitGenerate(true));
document.getElementById("combineSelectedBtn").addEventListener("click", () => submitGenerate(false));

function applySelectionPredicate(pred) {
  if (!currentJob) return;
  for (const ev of currentJob.events || []) {
    if (pieceStateByEventId[ev.event_id]) {
      pieceStateByEventId[ev.event_id].selected = Boolean(pred(ev));
    }
  }
  renderEventTypePills(currentJob);
  renderEvents(currentJob);
}

document.getElementById("qsAllBtn").addEventListener("click", () => applySelectionPredicate(() => true));
document.getElementById("qsNoneBtn").addEventListener("click", () => applySelectionPredicate(() => false));
document.getElementById("qsWicketsBtn").addEventListener("click", () =>
  applySelectionPredicate((ev) => ev.event_type === "wicket" || ev.event_type === "run_out")
);
document.getElementById("qsWicketsMaidensBtn").addEventListener("click", () =>
  applySelectionPredicate((ev) => ["wicket", "run_out", "maiden_over", "milestone"].includes(ev.event_type))
);
document.getElementById("qsBoundariesBtn").addEventListener("click", () =>
  applySelectionPredicate((ev) => ["four", "six", "half_century", "century", "milestone"].includes(ev.event_type))
);
document.getElementById("qsVisibleBtn").addEventListener("click", () => {
  if (!currentJob) return;
  const visibleIds = new Set(Array.from(document.querySelectorAll(".ev-piece-chk")).map((c) => c.dataset.eventId));
  applySelectionPredicate((ev) => visibleIds.has(ev.event_id));
});

function renderEventTypePills(job) {
  const wrap = document.getElementById("eventTypePills");
  if (!wrap) return;
  const events = job.events || [];
  if (!events.length) {
    wrap.innerHTML = "";
    return;
  }
  const counts = {};
  const selectedCounts = {};
  for (const ev of events) {
    const key = ev.event_type;
    counts[key] = (counts[key] || 0) + 1;
    if (pieceStateByEventId[ev.event_id]?.selected) {
      selectedCounts[key] = (selectedCounts[key] || 0) + 1;
    }
  }
  const order = [
    "wicket", "run_out", "milestone", "maiden_over",
    "four", "six", "half_century", "century",
    "player_entry", "runs", "extras", "ball_faced", "over_completed",
  ];
  const nice = {
    wicket: "WICKET", run_out: "RUN OUT", milestone: "MILESTONE", maiden_over: "MAIDEN OVER",
    four: "FOUR (4)", six: "SIX (6)", half_century: "50", century: "100",
    player_entry: "ENTRY / SPELL START", runs: "1s / 2s / 3s", extras: "WIDES / EXTRAS",
    ball_faced: "DOT BALLS", over_completed: "OVER END",
  };
  const keys = order.filter((k) => counts[k] > 0).concat(Object.keys(counts).filter((k) => !order.includes(k)));
  wrap.innerHTML = keys
    .map((k) => {
      const sel = selectedCounts[k] || 0;
      const tot = counts[k];
      const checked = sel === tot;
      return `<label class="ev-type-pill ${sel > 0 ? "active" : ""}">
        <input type="checkbox" class="ev-type-pill-chk" data-ev-type="${k}" ${checked ? "checked" : ""} />
        ${nice[k] || k.toUpperCase()} (${sel}/${tot})
      </label>`;
    })
    .join("");

  wrap.querySelectorAll(".ev-type-pill-chk").forEach((chk) => {
    chk.addEventListener("change", () => {
      const t = chk.dataset.evType;
      for (const ev of currentJob.events || []) {
        if (ev.event_type === t && pieceStateByEventId[ev.event_id]) {
          pieceStateByEventId[ev.event_id].selected = chk.checked;
        }
      }
      renderEventTypePills(currentJob);
      renderEvents(currentJob);
    });
  });
}

function startTrackingJob(jobId) {
  if (currentJobId !== jobId) {
    pieceStateByEventId = {};
  }
  currentJobId = jobId;
  if (pollTimer) clearInterval(pollTimer);
  pollJob();
  pollTimer = setInterval(pollJob, 1500);
  loadJobsList();
}

async function pollJob() {
  if (!currentJobId) return;
  try {
    const res = await fetch(`/api/jobs/${currentJobId}`);
    if (!res.ok) return;
    const job = await res.json();
    currentJob = job;
    renderJob(job);
    if (["awaiting_review", "completed", "failed", "cancelled"].includes(job.stage)) {
      clearInterval(pollTimer);
      pollTimer = null;
      loadJobsList();
    }
  } catch {}
}

function renderTargetSummary(job) {
  const el = document.getElementById("targetSummaryBanner");
  if (!job.requested_player_name && !job.target_player_id) {
    el.classList.add("hidden");
    return;
  }
  const role = (job.target_role || job.highlight_category || "batter").toUpperCase();
  const matched = (job.players || []).find((p) => p.player_id === job.target_player_id);
  const name = matched ? matched.canonical_name : (job.requested_player_name || "Player");

  el.classList.remove("hidden", "out", "warn");
  if (job.stop_reason === "player_not_found") {
    el.classList.add("warn");
    const foundNames = (job.players || []).map((p) => p.canonical_name).slice(0, 8).join(", ") || "none";
    el.innerHTML = `<div><strong>${name} (${role})</strong> not found on scoreboard.</div><div class="muted">Detected players: ${foundNames}</div>`;
    return;
  }

  let statusHtml = "";
  if (job.stop_reason && job.stop_reason.startsWith("dismissed_")) {
    el.classList.add("out");
    const dis = (job.dismissal_type || "out").replace(/_/g, " ").toUpperCase();
    const skipped = job.skipped_video_sec > 0 ? ` &bull; Skipped ${fmtTime(job.skipped_video_sec)} of remaining video` : "";
    statusHtml = `<span class="pill wicket">OUT &mdash; ${dis}</span> <span class="muted">Stopped @ ${fmtTime(job.tracking_stopped_ts || 0)}${skipped}</span>`;
  } else if (job.stop_reason === "innings_ended") {
    statusHtml = `<span class="pill entry">INNINGS ENDED</span> <span class="muted">Stopped @ ${fmtTime(job.tracking_stopped_ts || 0)}</span>`;
  } else if (job.stop_reason === "not_out") {
    statusHtml = `<span class="pill boundary">NOT OUT</span>`;
  } else if (role === "BOWLER" && job.active_spell_count > 0) {
    statusHtml = `<span class="pill entry">${job.active_spell_count} OVER(S) TRACKED</span>`;
  } else {
    statusHtml = `<span class="pill">${job.events?.length || 0} CLIP(S)</span>`;
  }

  let statsTxt = "";
  if (matched) {
    if (role === "BOWLER") {
      statsTxt = `${matched.latest_overs} ov &bull; ${matched.latest_runs_conceded} runs &bull; ${matched.latest_wickets} wkt(s)`;
    } else {
      statsTxt = `${matched.latest_runs} (${matched.latest_balls}) &bull; 4s: ${matched.latest_fours} &bull; 6s: ${matched.latest_sixes}`;
    }
  }
  const entryTxt = job.tracking_started_ts != null ? `Entered @ ${fmtTime(job.tracking_started_ts)}` : "";
  el.innerHTML = `
    <div>
      <strong>${name}</strong> <span class="pill entry">${role}</span>
      ${entryTxt ? `<div class="muted" style="margin-top:3px;">${entryTxt}${statsTxt ? ` &bull; ${statsTxt}` : ""}</div>` : ""}
    </div>
    <div>${statusHtml}</div>`;
}

function renderJob(job) {
  const badge = document.getElementById("jobStageBadge");
  badge.textContent = job.stage.replace(/_/g, " ");
  badge.className =
    "stage-badge " +
    (job.stage === "completed"
      ? "completed"
      : job.stage === "awaiting_review"
      ? "review"
      : job.stage === "failed"
      ? "failed"
      : "");

  document.getElementById("statusMessage").textContent = job.progress?.current_message || "";
  document.getElementById("stUpload").textContent = `${job.progress?.upload_progress ?? 0}%`;
  document.getElementById("stScoreboard").textContent = job.progress?.scoreboard_status || "pending";
  document.getElementById("stAnalysis").textContent = `${job.progress?.analysis_progress ?? 0}%`;
  document.getElementById("stPlayers").textContent = job.progress?.player_identification_status || "pending";
  document.getElementById("stEvents").textContent = `${job.progress?.event_detection_progress ?? 0}%`;
  document.getElementById("stClipping").textContent = `${job.progress?.clipping_progress ?? 0}%`;
  document.getElementById("stStitching").textContent = `${job.progress?.stitching_progress ?? 0}%`;
  document.getElementById("stFinal").textContent =
    job.stage === "completed"
      ? "Highlight Ready"
      : job.stage === "awaiting_review"
      ? "Edit & Combine"
      : job.stage;

  renderTargetSummary(job);

  const cancelBtn = document.getElementById("cancelBtn");
  if (["awaiting_review", "completed", "failed", "cancelled"].includes(job.stage)) {
    cancelBtn.classList.add("hidden");
  } else {
    cancelBtn.classList.remove("hidden");
  }

  const regenBtn = document.getElementById("regenBtn");
  const combineSelBtn = document.getElementById("combineSelectedBtn");
  if (["awaiting_review", "completed"].includes(job.stage) && (job.events || []).length > 0) {
    regenBtn.classList.remove("hidden");
    combineSelBtn.classList.remove("hidden");
  } else {
    regenBtn.classList.add("hidden");
    combineSelBtn.classList.add("hidden");
  }

  if (job.error) showError(job.error);

  const roiBox = document.getElementById("roiPreviewBox");
  if (job.detected_roi && job.roi_preview_path) {
    roiBox.classList.remove("hidden");
    const b = job.detected_roi;
    document.getElementById("roiCoords").textContent =
      `${b.position_label} (${b.layout_orientation}) \u2022 ${b.width}x${b.height} @ (${b.x},${b.y})`;
    const imgEl = document.getElementById("roiPreviewImg");
    const targetSrc = `/api/jobs/${job.job_id}/roi-preview`;
    if (imgEl.dataset.jobId !== job.job_id) {
      imgEl.dataset.jobId = job.job_id;
      imgEl.src = `${targetSrc}?t=${Date.now()}`;
    }
  } else {
    roiBox.classList.add("hidden");
  }

  const bmBox = document.getElementById("benchmarkBox");
  if (job.benchmark) {
    const bm = job.benchmark;
    bmBox.classList.remove("hidden");
    bmBox.textContent =
      `Scan stats: ${bm.total_elapsed_sec}s for ${bm.video_duration_sec}s video ` +
      `(${bm.realtime_speedup}x realtime, ${bm.ocr_calls_executed} OCR calls, ${bm.ocr_calls_skipped_by_cache} cached skips).`;
  } else {
    bmBox.classList.add("hidden");
  }

  initEventPieceState(job);
  populateFilters(job);
  renderEventTypePills(job);
  renderEvents(job);
  renderHighlights(job);
}

function initEventPieceState(job) {
  const defPre = Number(document.getElementById("preEventSec").value || 6);
  const defPost = Number(document.getElementById("postEventSec").value || 5);
  const savedIds = job.selected_event_ids && job.selected_event_ids.length > 0 ? new Set(job.selected_event_ids) : null;
  for (const ev of job.events || []) {
    if (!pieceStateByEventId[ev.event_id]) {
      pieceStateByEventId[ev.event_id] = {
        pre: ev.pre_event_sec != null ? ev.pre_event_sec : defPre,
        post: ev.post_event_sec != null ? ev.post_event_sec : defPost,
        selected: savedIds ? savedIds.has(ev.event_id) : true,
      };
    }
  }
}

function populateFilters(job) {
  const overSel = document.getElementById("overFilterSelect");
  const prevOver = overSel.value || "all";
  const overs = new Set();
  const labels = new Set();
  for (const ev of job.events || []) {
    if (ev.over_number != null) overs.add(ev.over_number);
    labels.add(getEventLabel(ev));
  }
  const sortedOvers = Array.from(overs).sort((a, b) => a - b);
  overSel.innerHTML =
    `<option value="all">All Overs (${job.events?.length || 0} clips)</option>` +
    sortedOvers.map((ov) => `<option value="${ov}">Over ${ov}</option>`).join("");
  if (prevOver === "all" || sortedOvers.includes(Number(prevOver))) overSel.value = prevOver;

  const lblSel = document.getElementById("labelFilterSelect");
  const prevLbl = lblSel.value || "all";
  const sortedLbls = Array.from(labels).sort();
  lblSel.innerHTML =
    `<option value="all">All Labels</option>` +
    sortedLbls.map((l) => `<option value="${l}">${l}</option>`).join("");
  if (prevLbl === "all" || sortedLbls.includes(prevLbl)) lblSel.value = prevLbl;
}

function computeClipBounds(ev, pre, post, videoDuration) {
  const anchor = ev.action_anchor_ts != null ? ev.action_anchor_ts : Math.max(0, ev.scoreboard_change_ts - 4);
  const start = Math.max(0, anchor - pre);
  const maxDur = videoDuration > 0 ? videoDuration : anchor + post + 60;
  const end = Math.min(maxDur, Math.max(start + 0.5, anchor + post));
  return { start, end, dur: Math.max(0.5, end - start) };
}

function renderEvents(job) {
  const tbody = document.getElementById("eventsBody");
  const allEvents = job.events || [];
  if (!allEvents.length) {
    tbody.innerHTML = '<tr><td colspan="11" class="muted center">No clips detected yet.</td></tr>';
    updateSelectionSummary();
    return;
  }

  const overVal = document.getElementById("overFilterSelect").value;
  const lblVal = document.getElementById("labelFilterSelect").value;
  const visible = allEvents.filter((ev) => {
    if (overVal !== "all" && String(ev.over_number) !== overVal) return false;
    if (lblVal !== "all" && getEventLabel(ev) !== lblVal) return false;
    return true;
  });

  if (!visible.length) {
    tbody.innerHTML = '<tr><td colspan="11" class="muted center">No clips match the selected filter.</td></tr>';
    updateSelectionSummary();
    return;
  }

  const videoDur = job.video?.duration_sec || 0;
  tbody.innerHTML = visible
    .map((e, idx) => {
      const st = pieceStateByEventId[e.event_id] || {
        pre: e.pre_event_sec ?? 6,
        post: e.post_event_sec ?? 5,
        selected: true,
      };
      const bounds = computeClipBounds(e, st.pre, st.post, videoDur);
      const overTxt = e.over_number != null ? `Ov ${e.over_number}${e.over_ball ? ` (${e.over_ball})` : ""}` : "\u2014";
      const label = getEventLabel(e);
      const cls = eventBadgeClass(e);

      return `
      <tr>
        <td><input type="checkbox" class="ev-piece-chk" data-event-id="${e.event_id}" ${st.selected ? "checked" : ""} /></td>
        <td class="muted">${idx + 1}</td>
        <td><strong>${overTxt}</strong></td>
        <td><span class="pill ${cls}">${label}</span></td>
        <td>${fmtTime(e.scoreboard_change_ts)}</td>
        <td><input type="number" class="timing-input ev-pre-input" data-event-id="${e.event_id}" min="0" max="60" step="0.5" value="${st.pre}" /></td>
        <td><input type="number" class="timing-input ev-post-input" data-event-id="${e.event_id}" min="0" max="60" step="0.5" value="${st.post}" /></td>
        <td class="clip-win-cell" data-event-id="${e.event_id}">${fmtTime(bounds.start)} &ndash; ${fmtTime(bounds.end)} <span class="muted">(${bounds.dur.toFixed(1)}s)</span></td>
        <td>${e.description}${e.review_reason ? ` <span class="muted">(${e.review_reason})</span>` : ""}</td>
        <td>${Math.round((e.confidence || 0) * 100)}%</td>
        <td><button type="button" class="btn-chip preview-piece-btn" data-event-id="${e.event_id}">Play</button></td>
      </tr>`;
    })
    .join("");

  tbody.querySelectorAll(".ev-piece-chk").forEach((chk) => {
    chk.addEventListener("change", () => {
      const eid = chk.dataset.eventId;
      if (pieceStateByEventId[eid]) pieceStateByEventId[eid].selected = chk.checked;
      renderEventTypePills(currentJob);
      updateSelectionSummary();
    });
  });

  tbody.querySelectorAll(".ev-pre-input, .ev-post-input").forEach((inp) => {
    inp.addEventListener("input", () => {
      const eid = inp.dataset.eventId;
      const ev = allEvents.find((item) => item.event_id === eid);
      if (!ev || !pieceStateByEventId[eid]) return;
      const row = inp.closest("tr");
      const pre = Math.max(0, Number(row.querySelector(".ev-pre-input").value || 0));
      const post = Math.max(0, Number(row.querySelector(".ev-post-input").value || 0));
      pieceStateByEventId[eid].pre = pre;
      pieceStateByEventId[eid].post = post;
      const bounds = computeClipBounds(ev, pre, post, videoDur);
      row.querySelector(".clip-win-cell").innerHTML = `${fmtTime(bounds.start)} &ndash; ${fmtTime(bounds.end)} <span class="muted">(${bounds.dur.toFixed(1)}s)</span>`;
      updateSelectionSummary();
    });
  });

  tbody.querySelectorAll(".preview-piece-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const eid = btn.dataset.eventId;
      const ev = allEvents.find((item) => item.event_id === eid);
      const st = pieceStateByEventId[eid];
      if (!ev || !st) return;
      const bounds = computeClipBounds(ev, st.pre, st.post, videoDur);
      previewEventPiece(ev, bounds.start, bounds.end);
    });
  });

  updateSelectionSummary();
}

function previewEventPiece(ev, startTs, endTs) {
  if (!currentJobId) return;
  const wrap = document.getElementById("piecePreviewWrap");
  const vid = document.getElementById("piecePreviewVideo");
  const title = document.getElementById("piecePreviewTitle");
  title.textContent = `Preview: ${getEventLabel(ev)} (${fmtTime(startTs)} \u2013 ${fmtTime(endTs)})`;
  wrap.classList.remove("hidden");

  const srcUrl = `/api/jobs/${currentJobId}/source-video`;
  pieceStopTs = endTs;
  if (!vid.src.endsWith(srcUrl)) {
    vid.src = srcUrl;
    vid.onloadedmetadata = () => {
      vid.currentTime = startTs;
      vid.play().catch(() => {});
      vid.onloadedmetadata = null;
    };
  } else {
    vid.currentTime = startTs;
    vid.play().catch(() => {});
  }
}

function updateSelectionSummary() {
  const el = document.getElementById("selectionSummary");
  if (!currentJob || !(currentJob.events || []).length) {
    el.textContent = "After processing stops, review & edit Pre/Post timing here, then combine with one click.";
    return;
  }
  const videoDur = currentJob.video?.duration_sec || 0;
  let count = 0;
  let totalDur = 0;
  for (const ev of currentJob.events || []) {
    const st = pieceStateByEventId[ev.event_id];
    if (st && st.selected) {
      count += 1;
      totalDur += computeClipBounds(ev, st.pre, st.post, videoDur).dur;
    }
  }
  el.textContent = `Ready to combine: ${count} clip(s) \u2022 Estimated complete highlight duration: ${fmtTime(totalDur)} (${totalDur.toFixed(1)}s)`;
}

function renderHighlights(job) {
  const grid = document.getElementById("highlightsGrid");
  const reels = job.highlights || [];
  if (!reels.length) {
    grid.innerHTML =
      job.stage === "awaiting_review"
        ? '<p class="muted">Clips are ready above! Edit any Pre/Post timing and click <strong>Combine All Clips &amp; Generate Highlight</strong>.</p>'
        : '<p class="muted">No combined highlight video generated yet.</p>';
    return;
  }
  grid.innerHTML = reels
    .map((r) => {
      const isAll = r.reel_kind === "all_events";
      const badgeCls = isAll ? "entry" : "boundary";
      const badgeTxt = isAll ? "ALL EVENTS (incl. 0s, 1s, 2s, wides)" : "HIGHLIGHTS ONLY";
      const cardTitle = r.title || `${r.player_name} \u2014 ${isAll ? "All Events" : "Highlights Only"}`;
      return `
      <div class="reel-card">
        <div><span class="pill ${badgeCls}">${badgeTxt}</span></div>
        <h4>${cardTitle}</h4>
        <div class="muted">${r.clip_count} labeled clip(s) &bull; ${fmtTime(r.total_duration_sec)} (${r.total_duration_sec.toFixed(1)}s)</div>
        <div class="reel-actions">
          <button class="btn secondary" onclick="previewReel('${job.job_id}','${r.reel_id}','${cardTitle.replace(/'/g, "\\'")}')">Watch</button>
          <a class="btn primary" href="/api/jobs/${job.job_id}/highlights/${r.reel_id}/download?download=true">Download MP4</a>
        </div>
      </div>`;
    })
    .join("");
}

window.previewReel = function (jobId, reelId, title) {
  const wrap = document.getElementById("playerPreviewWrap");
  const video = document.getElementById("previewVideo");
  document.getElementById("previewTitle").textContent = `Complete Highlight: ${title}`;
  video.src = `/api/jobs/${jobId}/highlights/${reelId}/download`;
  wrap.classList.remove("hidden");
  video.play().catch(() => {});
};

async function loadJobsList() {
  try {
    const res = await fetch("/api/jobs?limit=15");
    const jobs = await res.json();
    const el = document.getElementById("jobsList");
    if (!jobs.length) {
      el.innerHTML = '<p class="muted">No previous jobs.</p>';
      return;
    }
    el.innerHTML = jobs
      .map(
        (j) => `
        <div class="job-item" onclick="startTrackingJob('${j.job_id}')">
          <div>
            <div><strong>${j.requested_player_name || j.video?.filename || j.source_type}</strong></div>
            <div class="muted">${(j.target_role || j.highlight_category || "").toUpperCase()} &bull; ${j.events?.length || 0} clips</div>
          </div>
          <span class="stage-badge ${j.stage === "completed" ? "completed" : j.stage === "awaiting_review" ? "review" : j.stage === "failed" ? "failed" : ""}">${j.stage.replace(/_/g, " ")}</span>
        </div>`
      )
      .join("");
  } catch {}
}

document.getElementById("refreshJobsBtn").addEventListener("click", loadJobsList);
fetchHealth();
loadJobsList();
