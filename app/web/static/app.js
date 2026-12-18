let activeSource = "upload";
let currentJobId = null;
let pollTimer = null;

function fmtTime(sec) {
  const s = Math.max(0, Number(sec || 0));
  const hrs = Math.floor(s / 3600);
  const mins = Math.floor((s % 3600) / 60);
  const rem = Math.floor(s % 60);
  return [hrs, mins, rem].map((v) => String(v).padStart(2, "0")).join(":");
}

async function fetchHealth() {
  try {
    const res = await fetch("/api/health");
    const h = await res.json();
    const gpuTxt = h.gpu_available ? "GPU" : "CPU";
    document.getElementById("healthPill").textContent =
      `${h.cpu_count} CPUs • ${h.ram_available_gb}/${h.ram_total_gb} GB RAM free • ${gpuTxt} • ${h.ffmpeg_encoder}`;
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

document.getElementById("videoFileInput").addEventListener("change", (e) => {
  const f = e.target.files[0];
  document.getElementById("fileLabel").textContent = f
    ? `${f.name} (${(f.size / (1024 * 1024)).toFixed(1)} MB)`
    : "Choose match video (.mp4, .mkv, .mov, .avi) — streams directly to disk";
});

document.getElementById("selectAllPlayers").addEventListener("change", (e) => {
  document.querySelectorAll(".player-chk").forEach((chk) => {
    chk.checked = e.target.checked;
  });
});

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

function getPipelineParams() {
  return {
    highlight_category: document.getElementById("categorySelect").value,
    highlight_event_mode: document.getElementById("eventModeSelect").value,
    analyze_only: document.getElementById("modeSelect").value === "analyze",
    pre_event_sec: Number(document.getElementById("preEventSec").value || 6),
    post_event_sec: Number(document.getElementById("postEventSec").value || 5),
    sample_interval_sec: Number(document.getElementById("sampleIntervalSec").value || 1.5),
    segment_duration_sec: Number(document.getElementById("segmentDurationSec").value || 120),
  };
}

document.getElementById("startBtn").addEventListener("click", async () => {
  showError(null);
  const params = getPipelineParams();

  try {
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
  }
});

function uploadStreaming(file, params) {
  return new Promise((resolve, reject) => {
    const qs = new URLSearchParams({
      filename: file.name,
      highlight_category: params.highlight_category,
      highlight_event_mode: params.highlight_event_mode,
      analyze_only: String(params.analyze_only),
      pre_event_sec: String(params.pre_event_sec),
      post_event_sec: String(params.post_event_sec),
      sample_interval_sec: String(params.sample_interval_sec),
      segment_duration_sec: String(params.segment_duration_sec),
    });
    const wrap = document.getElementById("uploadProgressWrap");
    const bar = document.getElementById("uploadBar");
    const pct = document.getElementById("uploadPct");
    wrap.classList.remove("hidden");

    const xhr = new XMLHttpRequest();
    xhr.open("POST", `/api/jobs/upload?${qs.toString()}`);
    xhr.upload.onprogress = (evt) => {
      if (evt.lengthComputable) {
        const p = Math.round((evt.loaded / evt.total) * 100);
        bar.style.width = `${p}%`;
        pct.textContent = `${p}%`;
      }
    };
    xhr.onload = () => {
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
    xhr.onerror = () => reject(new Error("Network error during upload"));
    xhr.send(file);
  });
}

document.getElementById("cancelBtn").addEventListener("click", async () => {
  if (!currentJobId) return;
  await fetch(`/api/jobs/${currentJobId}/cancel`, { method: "POST" });
});

document.getElementById("regenBtn").addEventListener("click", async () => {
  if (!currentJobId) return;
  const selected_player_ids = Array.from(document.querySelectorAll(".player-chk:checked")).map((c) => c.value);
  const highlight_category = document.getElementById("categorySelect").value;
  const highlight_event_mode = document.getElementById("eventModeSelect").value;
  const res = await fetch(`/api/jobs/${currentJobId}/generate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ highlight_category, highlight_event_mode, selected_player_ids }),
  });
  if (res.ok) {
    startTrackingJob(currentJobId);
  }
});

function startTrackingJob(jobId) {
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
    renderJob(job);
    if (["completed", "failed", "cancelled"].includes(job.stage)) {
      clearInterval(pollTimer);
      pollTimer = null;
      loadJobsList();
    }
  } catch {}
}

function renderJob(job) {
  const badge = document.getElementById("jobStageBadge");
  badge.textContent = job.stage;
  badge.className = "stage-badge " + (job.stage === "completed" ? "completed" : job.stage === "failed" ? "failed" : "");

  document.getElementById("statusMessage").textContent = job.progress?.current_message || "";
  document.getElementById("stUpload").textContent = `${job.progress?.upload_progress ?? 0}%`;
  document.getElementById("stScoreboard").textContent = job.progress?.scoreboard_status || "pending";
  document.getElementById("stAnalysis").textContent = `${job.progress?.analysis_progress ?? 0}%`;
  document.getElementById("stPlayers").textContent = job.progress?.player_identification_status || "pending";
  document.getElementById("stEvents").textContent = `${job.progress?.event_detection_progress ?? 0}%`;
  document.getElementById("stClipping").textContent = `${job.progress?.clipping_progress ?? 0}%`;
  document.getElementById("stStitching").textContent = `${job.progress?.stitching_progress ?? 0}%`;
  document.getElementById("stFinal").textContent =
    job.stage === "completed" ? `${job.highlights?.length || 0} reel(s)` : job.stage;

  const cancelBtn = document.getElementById("cancelBtn");
  if (["completed", "failed", "cancelled"].includes(job.stage)) {
    cancelBtn.classList.add("hidden");
  } else {
    cancelBtn.classList.remove("hidden");
  }

  if (job.error) showError(job.error);

  const roiBox = document.getElementById("roiPreviewBox");
  if (job.detected_roi && job.roi_preview_path) {
    roiBox.classList.remove("hidden");
    const b = job.detected_roi;
    document.getElementById("roiCoords").textContent =
      `${b.position_label} (${b.layout_orientation}) • ${b.width}x${b.height} @ (${b.x},${b.y})`;
    document.getElementById("roiPreviewImg").src = `/api/jobs/${job.job_id}/roi-preview?t=${Date.now()}`;
  } else {
    roiBox.classList.add("hidden");
  }

  const bmBox = document.getElementById("benchmarkBox");
  if (job.benchmark) {
    const bm = job.benchmark;
    bmBox.classList.remove("hidden");
    bmBox.textContent =
      `Performance: ${bm.total_elapsed_sec}s for ${bm.video_duration_sec}s video ` +
      `(${bm.realtime_speedup}x realtime, ${bm.workers_used} worker(s), ` +
      `${bm.ocr_calls_executed} OCR calls, ${bm.ocr_calls_skipped_by_cache} cached skips). ` +
      `Projected: ${bm.projected_1h_minutes} min / 1h, ${bm.projected_6h_hours} hr / 6h.`;
  } else {
    bmBox.classList.add("hidden");
  }

  renderPlayers(job);
  renderEvents(job);
  renderHighlights(job);
}

function renderPlayers(job) {
  const tbody = document.getElementById("playersBody");
  const regenBtn = document.getElementById("regenBtn");
  const players = job.players || [];
  if (!players.length) {
    tbody.innerHTML = '<tr><td colspan="6" class="muted center">No players detected yet.</td></tr>';
    regenBtn.classList.add("hidden");
    return;
  }
  if (job.stage === "completed") regenBtn.classList.remove("hidden");
  tbody.innerHTML = players
    .map(
      (p) => `
      <tr>
        <td><input type="checkbox" class="player-chk" value="${p.player_id}" checked /></td>
        <td><strong>${p.canonical_name}</strong></td>
        <td><span class="pill">${(p.roles || []).join(", ")}</span></td>
        <td>${p.latest_runs} (${p.latest_balls}) • 4s:${p.latest_fours} 6s:${p.latest_sixes}</td>
        <td>${p.latest_overs}ov • ${p.latest_runs_conceded}r • ${p.latest_wickets}w</td>
        <td>${Math.round((p.confidence || 0) * 100)}%</td>
      </tr>`
    )
    .join("");
}

function renderEvents(job) {
  const tbody = document.getElementById("eventsBody");
  const events = job.events || [];
  if (!events.length) {
    tbody.innerHTML = '<tr><td colspan="6" class="muted center">No events detected yet.</td></tr>';
    return;
  }
  tbody.innerHTML = events
    .map(
      (e) => `
      <tr>
        <td>${fmtTime(e.scoreboard_change_ts)}</td>
        <td>${fmtTime(e.delivery_start_ts)} – ${fmtTime(e.delivery_end_ts)}</td>
        <td><span class="pill ${e.needs_review ? "warn" : "good"}">${e.event_type}</span></td>
        <td>${e.primary_player_name}${e.secondary_player_name ? ` / ${e.secondary_player_name}` : ""}</td>
        <td>${e.description}${e.review_reason ? ` <span class="muted">(${e.review_reason})</span>` : ""}</td>
        <td>${Math.round((e.confidence || 0) * 100)}%</td>
      </tr>`
    )
    .join("");
}

function renderHighlights(job) {
  const grid = document.getElementById("highlightsGrid");
  const reels = job.highlights || [];
  if (!reels.length) {
    grid.innerHTML = '<p class="muted">No highlight reels generated for the current selection.</p>';
    return;
  }
  grid.innerHTML = reels
    .map(
      (r) => `
      <div class="reel-card">
        <h4>${r.player_name}</h4>
        <div class="muted">${r.role.toUpperCase()} Highlights • ${r.clip_count} clip(s) • ${r.total_duration_sec}s</div>
        <div class="reel-actions">
          <button class="btn secondary" onclick="previewReel('${job.job_id}','${r.reel_id}','${r.player_name} (${r.role})')">Preview</button>
          <a class="btn primary" href="/api/jobs/${job.job_id}/highlights/${r.reel_id}/download?download=true">Download</a>
        </div>
      </div>`
    )
    .join("");
}

window.previewReel = function (jobId, reelId, title) {
  const wrap = document.getElementById("playerPreviewWrap");
  const video = document.getElementById("previewVideo");
  document.getElementById("previewTitle").textContent = `Preview: ${title}`;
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
            <div><strong>${j.video?.filename || j.source_type}</strong></div>
            <div class="muted">${j.job_id} • ${j.events?.length || 0} events</div>
          </div>
          <span class="stage-badge ${j.stage === "completed" ? "completed" : j.stage === "failed" ? "failed" : ""}">${j.stage}</span>
        </div>`
      )
      .join("");
  } catch {}
}

document.getElementById("refreshJobsBtn").addEventListener("click", loadJobsList);
fetchHealth();
loadJobsList();
