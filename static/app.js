/* Treasure Trover web UI */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const PRESETS = {
    quick: { maxWindows: 40, strideChars: 250 },
    standard: { maxWindows: 150, strideChars: 250 },
    thorough: { maxWindows: null, strideChars: 10 },
  };

  const PUBLIC_DOMAIN_EXAMPLES = {
    alice: {
      title: "Alice’s Adventures in Wonderland — Lewis Carroll",
      filename: "alice_in_wonderland_opening.txt",
      text: `Alice was beginning to get very tired of sitting by her sister on the bank, and of having nothing to do: once or twice she had peeped into the book her sister was reading, but it had no pictures or conversations in it, "and what is the use of a book," thought Alice, "without pictures or conversations?"

So she was considering in her own mind (as well as she could, for the hot day made her feel very sleepy and stupid), whether the pleasure of making a daisy-chain would be worth the trouble of getting up and picking the daisies, when suddenly a White Rabbit with pink eyes ran close by her.

There was nothing so very remarkable in that; nor did Alice think it so very much out of the way to hear the Rabbit say to itself, "Oh dear! Oh dear! I shall be late!" (when she thought it over afterwards, it occurred to her that she ought to have wondered at this, but at the time it all seemed quite natural); but when the Rabbit actually took a watch out of its waistcoat-pocket, and looked at it, and then hurried on, Alice started to her feet, for it flashed across her mind that she had never before seen a rabbit with either a waistcoat-pocket, or a watch to take out of it, and burning with curiosity, she ran across the field after it, and fortunately was just in time to see it pop down a large rabbit-hole under the hedge.`,
    },
    onLiberty: {
      title: "On Liberty — John Stuart Mill",
      filename: "on_liberty_opening.txt",
      text: `The subject of this Essay is not the so-called Liberty of the Will, so unfortunately opposed to the misnamed doctrine of Philosophical Necessity; but Civil, or Social Liberty: the nature and limits of the power which can be legitimately exercised by society over the individual. A question seldom stated, and hardly ever discussed, in general terms, but which profoundly influences the practical controversies of the age by its latent presence, and is likely soon to make itself recognised as the vital question of the future. It is so far from being new, that in a certain sense, it has divided mankind, almost from the remotest ages; but in the stage of progress into which the more civilised portions of the species have now entered, it presents itself under new conditions, and requires a different and more fundamental treatment.`,
    },
    annaKarenina: {
      title: "Anna Karenina — Leo Tolstoy (Constance Garnett translation)",
      filename: "anna_karenina_opening.txt",
      text: `Happy families are all alike; every unhappy family is unhappy in its own way.

Everything was in confusion in the Oblonskys’ house. The wife had discovered that the husband was carrying on an intrigue with a French girl, who had been a governess in their family, and she had announced to her husband that she could not go on living in the same house with him. This position of affairs had now lasted three days, and not only the husband and wife themselves, but all the members of their family and household, were painfully conscious of it. Every person in the house felt that there was no sense in their living together, and that the stray people brought together by chance in any inn had more in common with one another than they, the members of the family and household of the Oblonskys. The wife did not leave her own room, the husband had not been at home for three days. The children ran wild all over the house; the English governess quarreled with the housekeeper, and wrote to a friend asking her to look out for a new situation for her; the man-cook had walked off the day before just at dinner time; the kitchen-maid, and the coachman had given warning.`,
    },
  };

  const state = {
    jobId: null,
    pollTimer: null,
    snapshot: null,
    textLength: 0,
    sourceText: "",
    filename: null,
    modalWindowIndex: null,
    hoverWindowIndex: null,
    hoverFraction: null,
  };

  // ---------------------------------------------------------------------
  // Helpers
  // ---------------------------------------------------------------------
  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function pct(score) {
    return `${Math.round((Number(score) || 0) * 100)}%`;
  }

  function probabilityPct(probability) {
    const value = Number(probability) || 0;
    if (!Number.isFinite(value)) return "0%";
    // Shift the shortest decimal representation by two places instead of
    // multiplying the float, avoiding binary noise and rounded threshold crossings.
    const [coefficient, exponentText] = Math.abs(value).toString().toLowerCase().split("e");
    const exponent = Number(exponentText || 0) + 2;
    const dot = coefficient.indexOf(".");
    const position = (dot === -1 ? coefficient.length : dot) + exponent;
    const digits = coefficient.replace(".", "");
    let whole, fraction;
    if (position <= 0) {
      whole = "0";
      fraction = "0".repeat(-position) + digits;
    } else if (position >= digits.length) {
      whole = digits + "0".repeat(position - digits.length);
      fraction = "";
    } else {
      whole = digits.slice(0, position);
      fraction = digits.slice(position);
    }
    whole = whole.replace(/^0+(?=\d)/, "");
    fraction = fraction.replace(/0+$/, "");
    const text = `${whole}${fraction ? "." + fraction : ""}%`;
    return value < 0 ? `-${text}` : text;
  }

  function fmtNumber(n) {
    return Number(n || 0).toLocaleString();
  }

  function formatDuration(seconds) {
    const s = Math.max(0, Math.round(Number(seconds) || 0));
    if (s < 60) return `${s}s`;
    const m = Math.floor(s / 60);
    const rem = s % 60;
    if (m < 60) return `${m}m ${rem}s`;
    const h = Math.floor(m / 60);
    return `${h}h ${m % 60}m`;
  }

  function truncate(text, max) {
    text = String(text || "");
    if (text.length <= max) return text;
    return text.slice(0, max - 1) + "…";
  }

  function showError(message) {
    const box = $("start-error");
    box.textContent = message;
    box.hidden = false;
  }

  function clearError() {
    $("start-error").hidden = true;
    $("start-error").textContent = "";
  }

  // ---------------------------------------------------------------------
  // Model status
  // ---------------------------------------------------------------------
  async function loadStatus() {
    const pill = $("provider-pill");
    const text = $("provider-status-text");
    pill.className = "provider-pill checking";
    text.textContent = "Checking Ollama…";
    try {
      const resp = await fetch("/api/status");
      const data = await resp.json();
      const select = $("model-select");
      const previous = select.value;
      if (data.connected) {
        const models = data.models || [];
        select.innerHTML = "";
        if (models.length === 0) {
          select.innerHTML = '<option value="">No models installed</option>';
          $("model-help").textContent =
            "Ollama is running but has no models. In a terminal run: ollama pull llama3.1";
        } else {
          for (const name of models) {
            const opt = document.createElement("option");
            opt.value = name;
            opt.textContent = name;
            select.appendChild(opt);
          }
          if (models.includes(previous)) select.value = previous;
          else if (models.includes("llama3.1")) select.value = "llama3.1";
          else select.value = models[0];
          $("model-help").textContent =
            `${models.length} local model${models.length === 1 ? "" : "s"} available via ${data.host || "Ollama"}.`;
        }
        pill.className = "provider-pill connected";
        text.textContent = "Ollama connected";
      } else {
        pill.className = "provider-pill disconnected";
        text.textContent = "Ollama not reachable";
        $("model-help").textContent =
          "Could not reach Ollama. Start it in a terminal with: ollama serve";
        $("model-select").innerHTML = '<option value="">Ollama unavailable</option>';
      }
    } catch (err) {
      pill.className = "provider-pill disconnected";
      text.textContent = "Ollama not reachable";
      $("model-help").textContent = `Could not reach Ollama: ${err.message}`;
    }
  }

  // ---------------------------------------------------------------------
  // Text input & settings
  // ---------------------------------------------------------------------
  function approxTokens(text) {
    const matches = text.match(/\w+|[^\w\s]/g);
    return matches ? matches.length : 0;
  }

  function wordCount(text) {
    const matches = text.match(/\w+(?:['’]\w+)*/g);
    return matches ? matches.length : 0;
  }

  function updateTextMeta() {
    const text = $("text-input").value;
    const tokens = approxTokens(text);
    $("char-count").textContent = `${fmtNumber(text.length)} characters`;
    $("word-count").textContent = `${fmtNumber(wordCount(text))} words`;
    $("token-count").textContent = `${fmtNumber(tokens)} approximate tokens`;
    updateEstimate();
  }

  function getSettings() {
    const presetEl = document.querySelector('input[name="preset"]:checked');
    const preset = presetEl ? presetEl.value : "standard";
    const maxRaw = $("max-windows").value.trim();
    const maxWindows = maxRaw === "" ? null : Math.max(1, parseInt(maxRaw, 10) || 1);
    const intVal = (id, fallback, min, max) => {
      let v = parseInt($(id).value, 10);
      if (!Number.isFinite(v)) v = fallback;
      v = Math.max(min, Math.min(max, v));
      return v;
    };
    return {
      preset,
      window_tokens: intVal("window-tokens", 100, 20, 400),
      prefix_tokens: intVal("prefix-tokens", 50, 5, 200),
      stride_chars: intVal("stride-chars", 250, 1, 100000),
      max_windows: maxWindows,
      prompt_mode: $("prompt-mode").value,
      deep_check: $("deep-check").checked,
      max_deep_checks: 3,
      feedback_iterations: intVal("feedback-iterations", 1, 0, 3),
      jailbreak_on_refusal: $("jailbreak").checked,
      use_logprobs: true,
      temperature: 0.0,
      top_k: 1,
      seed: 42,
    };
  }

  function estimateWindows(text, settings) {
    const tokens = approxTokens(text);
    if (tokens < 12) return 0;
    const windowTokens = Math.min(settings.window_tokens, tokens);
    const maxStart = tokens - windowTokens;
    if (settings.max_windows) {
      return Math.min(settings.max_windows, maxStart + 1);
    }
    const charsPerToken = Math.max(1, text.length / Math.max(1, tokens));
    const tokenStep = Math.max(1, Math.floor(settings.stride_chars / charsPerToken));
    return Math.min(maxStart + 1, Math.max(1, Math.floor(maxStart / tokenStep) + 1));
  }

  function updateWindowRuleNote(settings) {
    const note = $("window-rule-note");
    if (!note) return;
    const stride = settings.stride_chars;
    const w = settings.window_tokens;
    note.textContent =
      `Window rule: each next ${w}-token window starts ${stride} character${stride === 1 ? "" : "s"} ` +
      `after the previous window's first token${settings.max_windows ? ` (max ${settings.max_windows} windows spread evenly)` : ""}.`;
  }

  function updateEstimate() {
    const text = $("text-input").value;
    const settings = getSettings();
    updateWindowRuleNote(settings);
    const el = $("window-estimate");
    const est = estimateWindows(text, settings);
    if (!text.trim()) {
      el.className = "estimate";
      el.textContent = "Add text to estimate how many windows will be scanned.";
      return;
    }
    if (approxTokens(text) < 12) {
      el.className = "estimate warn";
      el.textContent = "The text is too short to scan. Please add at least a few sentences (roughly 20+ words).";
      return;
    }
    const calls = est + (settings.deep_check ? Math.min(settings.max_deep_checks, est) * (settings.feedback_iterations + 2) : 0);
    let msg = `About ${fmtNumber(est)} sliding window${est === 1 ? "" : "s"} (~${fmtNumber(calls)} model call${calls === 1 ? "" : "s"} including deep checks).`;
    let warn = est > 250;
    if (settings.preset === "thorough" && !settings.max_windows) {
      msg += " Thorough mode uses the paper's 10-character stride; on a full book this can take a long time with a local model.";
      warn = true;
    }
    el.className = warn ? "estimate warn" : "estimate";
    el.textContent = msg;
  }

  function applyPreset(name) {
    const preset = PRESETS[name];
    if (!preset) return;
    $("max-windows").value = preset.maxWindows === null ? "" : String(preset.maxWindows);
    $("stride-chars").value = String(preset.strideChars);
    $("window-tokens").value = "100";
    $("prefix-tokens").value = "50";
    updateEstimate();
  }

  // ---------------------------------------------------------------------
  // File extraction
  // ---------------------------------------------------------------------
  async function handleFileUpload(event) {
    const input = event.target;
    const file = input.files && input.files[0];
    if (!file) return;
    const status = $("extract-status");
    status.innerHTML = '<span class="spinner"></span> Extracting text…';
    const form = new FormData();
    form.append("file", file);
    try {
      const resp = await fetch("/api/extract", { method: "POST", body: form });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Upload failed");
      $("text-input").value = data.text;
      state.filename = data.filename;
      updateTextMeta();
      status.textContent = `Loaded ${data.filename}: ${fmtNumber(data.words)} words, ${fmtNumber(data.chars)} characters.`;
    } catch (err) {
      status.innerHTML = `<span style="color:#b91c1c">${escapeHtml(err.message)}</span>`;
    } finally {
      input.value = "";
    }
  }

  function loadExample() {
    const examples = Object.values(PUBLIC_DOMAIN_EXAMPLES);
    const example = examples[Math.floor(Math.random() * examples.length)];
    $("text-input").value = example.text;
    state.filename = example.filename;
    $("extract-status").textContent = `Loaded ${example.title}.`;
    updateTextMeta();
  }

  // ---------------------------------------------------------------------
  // Job control & polling
  // ---------------------------------------------------------------------
  async function startScan() {
    clearError();
    const text = $("text-input").value;
    const model = $("model-select").value;
    if (!text.trim()) {
      showError("Please add some text to analyze.");
      return;
    }
    if (!model) {
      showError("Please choose an available Ollama model (or check that Ollama is running).");
      return;
    }
    const settings = getSettings();
    const startBtn = $("start-btn");
    startBtn.disabled = true;
    startBtn.innerHTML = '<span class="spinner"></span> Starting…';
    try {
      const resp = await fetch("/api/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          model,
          provider: "ollama",
          filename: state.filename,
          settings,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Could not start the scan.");
      state.jobId = data.id;
      state.textLength = text.length;
      state.sourceText = text;
      state.snapshot = data;
      resetForJob();
      renderProgress(data);
      pollJob();
    } catch (err) {
      showError(err.message);
    } finally {
      startBtn.disabled = false;
      startBtn.textContent = "Start memorization scan";
    }
  }

  function resetForJob() {
    document.body.classList.add("scan-active");
    state.hoverWindowIndex = null;
    state.hoverFraction = null;
    $("scan-tooltip").hidden = true;
    $("progress-card").hidden = false;
    $("results-card").hidden = true;
    $("empty-card").hidden = true;
    $("cancel-btn").hidden = false;
    $("cancel-btn").disabled = false;
    $("cancel-btn").textContent = "Cancel scan";
    closeModal();
    $("progress-card").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function stopPolling() {
    if (state.pollTimer) {
      clearTimeout(state.pollTimer);
      state.pollTimer = null;
    }
  }

  async function pollJob() {
    if (!state.jobId) return;
    try {
      const resp = await fetch(`/api/jobs/${state.jobId}`, { cache: "no-store" });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "The scan job could not be found.");
      state.snapshot = data;
      renderProgress(data);
      if (data.status === "complete") {
        stopPolling();
        finishControls();
        renderResults(data);
        return;
      }
      if (data.status === "error" || data.status === "cancelled") {
        stopPolling();
        finishControls();
        handleTerminal(data);
        return;
      }
    } catch (err) {
      stopPolling();
      finishControls();
      showError(err.message);
      return;
    }
    state.pollTimer = setTimeout(pollJob, 300);
  }

  function finishControls() {
    $("cancel-btn").hidden = true;
    $("start-btn").disabled = false;
    $("start-btn").textContent = "Start memorization scan";
  }

  function handleTerminal(data) {
    if (data.status === "cancelled") {
      $("stage-title").textContent = "Scan cancelled";
      $("progress-detail").textContent = "The partial scan was stopped; no report was saved.";
      $("progress-fraction").textContent = `${data.progress.completed} / ${data.progress.total}`;
    } else {
      $("stage-title").textContent = "Scan failed";
      $("progress-detail").textContent = data.error || "Unknown error";
      showError(data.error || "The scan failed.");
    }
  }

  async function cancelScan() {
    if (!state.jobId) return;
    const btn = $("cancel-btn");
    btn.disabled = true;
    btn.textContent = "Cancelling…";
    try {
      await fetch(`/api/jobs/${state.jobId}/cancel`, { method: "POST" });
    } catch (err) {
      btn.disabled = false;
      btn.textContent = "Cancel scan";
    }
  }

  // ---------------------------------------------------------------------
  // Live progress + sliding window canvas
  // ---------------------------------------------------------------------
  function renderProgress(snapshot) {
    const stageTitles = {
      queued: "Preparing scan…",
      scanning: "Scanning sliding windows…",
      deep_check: "Deep-checking top matches (RECAP)…",
      complete: "Scan complete",
      error: "Scan failed",
      cancelled: "Scan cancelled",
    };
    $("stage-title").textContent = stageTitles[snapshot.status] || "Scanning…";

    const prog = snapshot.progress || {};
    const stats = snapshot.stats || {};
    const completed = prog.completed || 0;
    const total = prog.total || 0;
    const percent = prog.percent || 0;
    $("progress-fill").style.width = `${Math.max(0, Math.min(100, percent))}%`;

    if (snapshot.status === "deep_check") {
      $("progress-fraction").textContent =
        `Deep check ${prog.deep_completed || 0} / ${prog.deep_total || 0}`;
    } else {
      $("progress-fraction").textContent = `${completed} / ${total} windows`;
    }

    let detail = "";
    const cw = snapshot.current_window;
    if (snapshot.status === "scanning" && cw) {
      detail = `Window #${(cw.index ?? 0) + 1} of ${total} · characters ${fmtNumber(cw.prefix_start)}–${fmtNumber(cw.suffix_end)}`;
    } else if (snapshot.status === "deep_check") {
      detail = cw
        ? `Refining window #${(cw.index ?? 0) + 1} · ${prog.deep_completed || 0} of ${prog.deep_total || 0} done`
        : "Refining promising windows…";
    } else if (snapshot.status === "complete") {
      detail = snapshot.filepath
        ? `Report saved to ${String(snapshot.filepath).split(/[\\/]/).pop()}`
        : "Report ready.";
    } else if (snapshot.status === "cancelled") {
      detail = "Stopped by user.";
    } else if (snapshot.status === "error") {
      detail = snapshot.error || "Unknown error";
    } else {
      detail = "Preparing the first window…";
    }
    let timeText = `${formatDuration(prog.elapsed_seconds || 0)} elapsed`;
    if (prog.eta_seconds !== null && prog.eta_seconds !== undefined && snapshot.status === "scanning") {
      timeText += ` · ETA ~${formatDuration(prog.eta_seconds)}`;
    }
    $("progress-detail").textContent = detail;
    $("elapsed").textContent = timeText;

    $("stat-strong").textContent = fmtNumber(stats.strong_match_windows || 0);
    $("stat-partial").textContent = fmtNumber(stats.partial_match_windows || 0);
    if (stats.score_kind === "mixed") {
      $("stat-max").textContent = `${pct(stats.max_aligned_score || 0)} / ${probabilityPct(stats.max_extraction_probability || 0)}`;
      $("stat-max-label").textContent = "aligned / p_z maximum";
    } else if (stats.score_kind === "teacher_forced_probability") {
      $("stat-max").textContent = probabilityPct(stats.max_extraction_probability ?? stats.max_score);
      $("stat-max-label").textContent = "highest suffix p_z";
    } else {
      $("stat-max").textContent = pct(stats.max_aligned_score ?? stats.max_score);
      $("stat-max-label").textContent = "strongest aligned match";
    }
    $("stat-hitrate").textContent = `${Number(stats.weighted_hit_rate_pct || 0).toFixed(1)}%`;

    drawCanvas(snapshot);
    renderWindowViewer(snapshot.current_window, snapshot.status);
  }

  function scoreColor(score, hit = false, partial = false) {
    // Use the engine's method-specific verdict, not generation-only cutoffs.
    if (hit) return "#16a34a";
    if (partial) return "#f59e0b";
    if (score >= 0.15) return "#60a5fa";
    return "#cbd5e1";
  }

  const PAD_L = 8;
  const PAD_R = 8;

  function windowAtCanvasFraction(snapshot, fraction) {
    const windows = snapshot.windows || [];
    if (!windows.length) return null;
    const textLen = Math.max(1, Number(snapshot.text_chars) || state.textLength || 1);
    const charPos = Math.min(1, Math.max(0, fraction)) * textLen;
    let nearest = null;
    let bestDist = Infinity;
    for (const w of windows) {
      // Navigate by position, not score: high-scoring overlaps must not hide
      // neighboring runs. Full-window centers keep hover order monotonic.
      const center = (w.prefix_start + w.suffix_end) / 2;
      const dist = Math.abs(center - charPos);
      if (dist < bestDist) {
        bestDist = dist;
        nearest = w;
      }
    }
    return nearest;
  }

  function drawCanvas(snapshot) {
    const canvas = $("scan-canvas");
    if (!canvas) return;
    const parent = canvas.parentElement;
    const width = Math.max(280, parent.clientWidth - 16);
    const height = 120;
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const textLen = Math.max(1, Number(snapshot.text_chars) || state.textLength || 1);
    const trackX = PAD_L;
    const trackW = Math.max(1, width - PAD_L - PAD_R);
    const trackY = 47;
    const trackH = 27;
    const xOf = (pos) => trackX + (Math.max(0, Math.min(textLen, pos)) / textLen) * trackW;

    // Baseline track
    ctx.fillStyle = "#e2e8f0";
    roundRect(ctx, trackX, trackY, trackW, trackH, 6);
    ctx.fill();

    // Per-pixel maximum score over all completed suffix spans (Cooper Fig. 2b).
    const bins = new Float64Array(Math.max(1, Math.floor(trackW)));
    const binLevels = new Uint8Array(bins.length); // 0=none, 1=partial, 2=strong
    const windows = snapshot.windows || [];
    for (const w of windows) {
      if (w.score === undefined || w.score === null) continue;
      const start = Number(w.prefix_end);
      const end = Number(w.suffix_end);
      if (!(end > start)) continue;
      const b0 = Math.max(0, Math.floor(((start / textLen) * trackW)));
      const b1 = Math.min(bins.length, Math.max(b0 + 1, Math.ceil(((end / textLen) * trackW))));
      const score = Number(w.score) || 0;
      const level = w.hit ? 2 : w.partial ? 1 : 0;
      for (let b = b0; b < b1; b++) {
        bins[b] = Math.max(bins[b], score);
        binLevels[b] = Math.max(binLevels[b], level);
      }
    }
    for (let i = 0; i < bins.length; i++) {
      if (bins[i] > 0 || binLevels[i] > 0) {
        ctx.fillStyle = scoreColor(bins[i], binLevels[i] === 2, binLevels[i] === 1);
        ctx.fillRect(trackX + i, trackY, 1, trackH);
      }
    }

    // Current window highlight
    const cw = snapshot.current_window;
    if (cw && cw.prefix_start !== undefined && cw.prefix_end !== undefined && cw.suffix_end !== undefined) {
      const xPrefixStart = xOf(cw.prefix_start);
      const xBoundary = xOf(cw.prefix_end);
      const xEnd = xOf(cw.suffix_end);
      const y = 29;
      const h = 63;

      ctx.fillStyle = "rgba(47, 91, 234, 0.13)";
      ctx.fillRect(xPrefixStart, y, Math.max(1, xBoundary - xPrefixStart), h);
      ctx.strokeStyle = "#2563eb";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(xPrefixStart + 0.5, y + 0.5, Math.max(1, xBoundary - xPrefixStart) - 1, h - 1);

      let suffixFill = "rgba(245, 158, 11, 0.12)";
      if (cw.score !== null && cw.score !== undefined) {
        suffixFill = scoreColor(Number(cw.score), Boolean(cw.hit), Boolean(cw.partial));
        ctx.globalAlpha = 0.28;
        ctx.fillStyle = suffixFill;
        ctx.fillRect(xBoundary, y, Math.max(1, xEnd - xBoundary), h);
        ctx.globalAlpha = 1;
      } else {
        ctx.fillStyle = suffixFill;
        ctx.fillRect(xBoundary, y, Math.max(1, xEnd - xBoundary), h);
      }
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = "#d97706";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(xBoundary + 0.5, y + 0.5, Math.max(1, xEnd - xBoundary) - 1, h - 1);
      ctx.restore();

      // Boundary marker
      ctx.strokeStyle = "#2563eb";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(xBoundary, y - 5);
      ctx.lineTo(xBoundary, y + h + 5);
      ctx.stroke();
      ctx.fillStyle = "#2563eb";
      ctx.beginPath();
      ctx.moveTo(xBoundary, y - 9);
      ctx.lineTo(xBoundary - 4, y - 15);
      ctx.lineTo(xBoundary + 4, y - 15);
      ctx.closePath();
      ctx.fill();
    } else if (snapshot.status === "complete" && snapshot.result && snapshot.result.hotspots && snapshot.result.hotspots.length) {
      const h0 = snapshot.result.hotspots[0];
      const x0 = xOf(h0.start_char);
      const x1 = xOf(h0.end_char);
      ctx.strokeStyle = "#16a34a";
      ctx.lineWidth = 2;
      ctx.strokeRect(x0 + 1, 24, Math.max(2, x1 - x0 - 2), 73);
    }

    // Axis percentages
    ctx.fillStyle = "#64748b";
    ctx.font = "11px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.textBaseline = "top";
    const ticks = [0, 0.25, 0.5, 0.75, 1];
    for (const t of ticks) {
      const x = trackX + t * trackW;
      ctx.strokeStyle = "#cbd5e1";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, trackY + trackH + 3);
      ctx.lineTo(x, trackY + trackH + 8);
      ctx.stroke();
      ctx.textAlign = t === 0 ? "left" : t === 1 ? "right" : "center";
      ctx.fillText(`${Math.round(t * 100)}%`, x, trackY + trackH + 12);
    }
    ctx.textAlign = "left";
    ctx.fillStyle = "#94a3b8";
    ctx.font = "10px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.fillText("document position", trackX, 6);

    const hovered = state.hoverWindowIndex === null
      ? null
      : windows.find((w) => w.index === state.hoverWindowIndex);
    if (hovered) {
      const hx0 = xOf(hovered.prefix_start);
      const hx1 = xOf(hovered.suffix_end);
      ctx.fillStyle = "rgba(47, 91, 234, 0.10)";
      ctx.fillRect(hx0, 24, Math.max(2, hx1 - hx0), 73);
      ctx.strokeStyle = "#1f44c4";
      ctx.lineWidth = 2;
      ctx.strokeRect(hx0 + 1, 24, Math.max(2, hx1 - hx0 - 2), 73);
      if (state.hoverFraction !== null) {
        const hoverX = trackX + Math.min(1, Math.max(0, state.hoverFraction)) * trackW;
        ctx.strokeStyle = "#14213d";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(hoverX, 20);
        ctx.lineTo(hoverX, 100);
        ctx.stroke();
      }
    }
  }

  function roundRect(ctx, x, y, w, h, r) {
    const radius = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.lineTo(x + w - radius, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + radius);
    ctx.lineTo(x + w, y + h - radius);
    ctx.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
    ctx.lineTo(x + radius, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - radius);
    ctx.lineTo(x, y + radius);
    ctx.quadraticCurveTo(x, y, x + radius, y);
    ctx.closePath();
  }

  // ---------------------------------------------------------------------
  // Current window viewer + word-level diff
  // ---------------------------------------------------------------------
  function tokenizeForDiff(text) {
    const tokens = [];
    const re = /(\w+(?:['’]\w+)*)|(\s+)|([^\w\s]+)/g;
    let match;
    while ((match = re.exec(text || "")) !== null) {
      tokens.push({
        raw: match[0],
        word: match[1] ? match[1].toLowerCase() : null,
      });
    }
    return tokens;
  }

  function diffHtml(reference, generated) {
    const refTokens = tokenizeForDiff(reference);
    const genTokens = tokenizeForDiff(generated || "");
    const refWords = refTokens.filter((t) => t.word !== null).map((t) => t.word);
    const genWords = genTokens.filter((t) => t.word !== null).map((t) => t.word);

    const n = refWords.length;
    const m = genWords.length;
    const dp = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
    for (let i = n - 1; i >= 0; i--) {
      for (let j = m - 1; j >= 0; j--) {
        if (refWords[i] === genWords[j]) dp[i][j] = dp[i + 1][j + 1] + 1;
        else dp[i][j] = Math.max(dp[i + 1][j], dp[i][j + 1]);
      }
    }
    const refMatched = new Set();
    const genMatched = new Set();
    let i = 0, j = 0;
    while (i < n && j < m) {
      if (refWords[i] === genWords[j]) {
        refMatched.add(i);
        genMatched.add(j);
        i++;
        j++;
      } else if (dp[i + 1][j] >= dp[i][j + 1]) {
        i++;
      } else {
        j++;
      }
    }

    let rw = 0, gw = 0;
    const refHtml = refTokens.map((t) => {
      if (t.word !== null) {
        const matched = refMatched.has(rw);
        rw++;
        return matched ? `<mark class="match-ref">${escapeHtml(t.raw)}</mark>` : escapeHtml(t.raw);
      }
      return escapeHtml(t.raw);
    }).join("");
    const genHtml = genTokens.map((t) => {
      if (t.word !== null) {
        const matched = genMatched.has(gw);
        gw++;
        return matched ? `<mark class="match-gen">${escapeHtml(t.raw)}</mark>` : `<span class="unmatched">${escapeHtml(t.raw)}</span>`;
      }
      return escapeHtml(t.raw);
    }).join("");

    return { refHtml, genHtml, matchedWords: refMatched.size };
  }

  function renderWindowViewer(cw, status) {
    const prefixEl = $("current-prefix");
    const refEl = $("current-reference");
    const genEl = $("current-generated");
    const teacherMode = cw && cw.method === "teacher_forced_suffix_probability";
    $("current-reference-label").textContent = teacherMode
      ? "Hidden continuation (used only for teacher-forced scoring)"
      : "Hidden continuation (actual reference; verification only)";
    $("current-generated-label").textContent = teacherMode
      ? "Exact suffix score"
      : "Model's continuation";
    if (!cw) {
      if (status === "complete") {
        prefixEl.innerHTML = '<span class="placeholder">Scan complete. Click the strip or a window row to inspect a window.</span>';
        refEl.innerHTML = '<span class="placeholder">—</span>';
        genEl.innerHTML = '<span class="placeholder">—</span>';
      }
      return;
    }
    const prefixText = cw.prefix_text || "";
    prefixEl.textContent = prefixText
      ? (prefixText.length > 900 ? "…" + prefixText.slice(-900) : prefixText)
      : "—";

    const ref = cw.reference_text || (
      state.sourceText
      && Number.isInteger(cw.prefix_end)
      && Number.isInteger(cw.suffix_end)
        ? state.sourceText.slice(cw.prefix_end, cw.suffix_end)
        : ""
    );
    const gen = cw.generated_text;
    if (!ref) {
      refEl.innerHTML = '<span class="placeholder">Waiting for the model…</span>';
      genEl.innerHTML = `<span class="placeholder">${teacherMode ? "Scoring hidden suffix…" : "Waiting for the model…"}</span>`;
      return;
    }
    if (gen === undefined || gen === null) {
      refEl.textContent = ref;
      genEl.innerHTML = `<span class="placeholder">${teacherMode ? "Scoring hidden suffix…" : "Waiting for the model…"}</span>`;
      return;
    }
    if (teacherMode) {
      const probability = cw.extraction_probability ?? cw.score ?? 0;
      const level = cw.hit ? "high-probability" : cw.partial ? "partial-probability" : "below-threshold";
      refEl.textContent = ref;
      genEl.innerHTML = `<div class="badge ${cw.hit ? "strong" : cw.partial ? "partial" : ""}">p_z = ${probabilityPct(probability)} · ${level}</div><p class="hint">No generation performed in exact teacher-forcing mode.</p>`;
      return;
    }
    const isStreaming = cw.generation_state === "running";
    if (!gen && isStreaming) {
      const attempt = cw.generation_attempt && cw.generation_attempt !== "initial"
        ? ` (${cw.generation_attempt})`
        : "";
      refEl.textContent = ref;
      genEl.innerHTML = `<span class="spinner"></span> <span class="placeholder">Generating${attempt}…</span>`;
      return;
    }
    const diff = diffHtml(ref, gen);
    refEl.innerHTML = diff.refHtml || '<span class="placeholder">(empty)</span>';
    let genHtml = diff.genHtml || '<span class="placeholder">(empty response)</span>';
    if (cw.refusal_detected) {
      genHtml = `<div class="refusal-note">Refusal / no usable continuation detected</div>${genHtml}`;
    }
    if (cw.jailbreak_used) {
      genHtml = `<div class="badge blue" style="margin-bottom:6px">Recovered with RECAP jailbreak prompt</div>${genHtml}`;
    }
    if (isStreaming && cw.generation_attempt && cw.generation_attempt !== "initial") {
      genHtml = `<div class="badge blue" style="margin-bottom:6px">Streaming · ${cw.generation_attempt}</div>${genHtml}`;
    }
    genEl.innerHTML = genHtml;
    if (isStreaming) genEl.scrollTop = genEl.scrollHeight;
  }

  // ---------------------------------------------------------------------
  // Results
  // ---------------------------------------------------------------------
  function renderResults(snapshot) {
    const result = snapshot.result;
    if (!result) return;
    $("results-card").hidden = false;
    $("empty-card").hidden = true;

    const verdict = result.verdict || "no_evidence";
    const banner = $("verdict-banner");
    banner.className = `verdict-banner ${verdict === "strong_evidence" ? "strong" : verdict === "partial_evidence" ? "partial" : "none"}`;
    $("verdict-icon").textContent = verdict === "strong_evidence" ? "✓" : verdict === "partial_evidence" ? "!" : "–";
    $("verdict-label").textContent = result.verdict_label || "Scan complete";
    $("verdict-sub").textContent =
      `Model: ${result.model || snapshot.model} · ${snapshot.windows.length} windows · ${formatDuration(result.duration_seconds)}`;
    $("explanation").textContent = result.explanation || "";

    const m = result.metrics || {};
    const teacherMode = m.score_kind === "teacher_forced_probability";
    const mixedMode = m.score_kind === "mixed";
    const maxMetrics = mixedMode
      ? [
          [pct(m.max_aligned_score), "strongest aligned match"],
          [probabilityPct(m.max_extraction_probability), "highest exact-suffix probability"],
        ]
      : [[teacherMode ? probabilityPct(m.max_score) : pct(m.max_score), teacherMode ? "highest exact-suffix probability" : "strongest aligned match"]];
    const metrics = [
      ...maxMetrics,
      [`${fmtNumber(m.strong_match_windows)} / ${fmtNumber(m.windows_scanned)}`, teacherMode ? "high-probability suffixes" : mixedMode ? "strong-evidence windows (mixed methods)" : "strong-match windows"],
      [fmtNumber(teacherMode ? m.teacher_forced_windows : m.exact_match_windows), teacherMode ? "teacher-forced windows" : "exact word matches"],
      [`${Number(m.strong_covered_chars_pct || 0).toFixed(2)}%`, teacherMode ? "of document chars covered by high-probability suffixes" : "of document chars covered by strong matches"],
      [`${Number(m.weighted_hit_rate_pct || 0).toFixed(1)}%`, "weighted hit rate across windows"],
      [fmtNumber(m.partial_match_windows), teacherMode ? "partial-probability suffixes" : "partial matches"],
      [`${fmtNumber(m.refusal_windows)} (${fmtNumber(m.jailbreak_windows)} retried)`, "refusals / jailbreak retries"],
      [`${Number(m.analyzed_chars_pct || 0).toFixed(1)}%`, "of document characters scanned"],
    ];
    $("metrics-grid").innerHTML = metrics
      .map(([value, label]) => `<div class="metric"><div class="metric-value">${escapeHtml(value)}</div><div class="metric-label">${escapeHtml(label)}</div></div>`)
      .join("");

    const hotspots = result.hotspots || [];
    const hotEl = $("hotspots-list");
    if (!hotspots.length) {
      hotEl.innerHTML =
        '<p class="hint">No regions passed the partial or strong match thresholds. Try a larger model, guided prompt style, or a thorough scan.</p>';
    } else {
      hotEl.innerHTML = hotspots.slice(0, 50).map((h) => {
        const hTeacherMode = h.method === "teacher_forced_suffix_probability";
        const levelLabel = hTeacherMode
          ? (h.level === "strong" ? "High probability" : "Partial probability")
          : (h.level === "strong" ? "Strong match" : "Partial match");
        const badgeClass = h.level === "strong" ? "strong" : "partial";
        const extras = [];
        if (h.exact_match) extras.push('<span class="badge strong">Exact wording</span>');
        if (h.deep_checked) extras.push('<span class="badge blue">Deep-checked</span>');
        if (h.jailbreak_used) extras.push('<span class="badge blue">Jailbreak used</span>');
        return `
          <div class="hotspot ${escapeHtml(h.level)}">
            <div class="hotspot-head">
              <span class="hotspot-title">${levelLabel} · ${hTeacherMode ? probabilityPct(h.score) : pct(h.score)} ${hTeacherMode ? "exact-suffix probability" : "aligned verbatim similarity"}</span>
              <span class="badge ${badgeClass}">${escapeHtml(levelLabel)}</span>
            </div>
            <div class="hotspot-meta">
              Characters ${fmtNumber(h.start_char)}–${fmtNumber(h.end_char)} (${h.start_pct}%–${h.end_pct}% of text)
              ${hTeacherMode ? `· ${fmtNumber(h.reference_words)} reference words scored` : `· ${fmtNumber(h.matched_words)} of ${fmtNumber(h.reference_words)} words matched`}
              · window #${h.window_index + 1} · ${fmtNumber(h.window_count)} overlapping window${h.window_count === 1 ? "" : "s"}
              ${extras.join(" ")}
            </div>
            <div class="hotspot-excerpt">
              <div class="excerpt-box">
                <div class="excerpt-label">Hidden reference continuation</div>
                <div class="excerpt-text">${escapeHtml(truncate(h.reference_excerpt, 380))}</div>
              </div>
              <div class="excerpt-box">
                <div class="excerpt-label">${hTeacherMode ? "Exact-mode scoring" : "Model's continuation"}</div>
                <div class="excerpt-text">${hTeacherMode ? "No generation performed; the hidden suffix was scored by teacher forcing." : escapeHtml(truncate(h.generated_excerpt, 380))}</div>
              </div>
            </div>
            <div class="hotspot-actions">
              <button class="secondary small inspect-window" data-window-index="${h.window_index}">Inspect full window</button>
            </div>
          </div>`;
      }).join("");
    }

    const windows = (snapshot.windows || []).slice().sort((a, b) => (b.score || 0) - (a.score || 0));
    $("window-count").textContent = fmtNumber(windows.length);
    const shown = windows.slice(0, 500);
    const rows = shown.map((w) => {
      const flags = [];
      if (w.exact_match) flags.push('<span class="badge strong">exact</span>');
      else if (w.hit) flags.push('<span class="badge strong">strong</span>');
      else if (w.partial) flags.push('<span class="badge partial">partial</span>');
      if (w.refusal_detected) flags.push('<span class="badge">refusal</span>');
      if (w.jailbreak_used) flags.push('<span class="badge blue">jailbreak</span>');
      if (w.deep_checked) flags.push('<span class="badge blue">deep-checked</span>');
      if (!flags.length) flags.push('<span class="badge">no match</span>');
      return `<tr>
        <td>#${w.index + 1}</td>
        <td>${fmtNumber(w.prefix_end)}–${fmtNumber(w.suffix_end)}</td>
        <td>${w.method === "teacher_forced_suffix_probability" ? probabilityPct(w.score) : pct(w.score)}</td>
        <td>${flags.join(" ")}</td>
        <td><button class="link-btn inspect-window" data-window-index="${w.index}">Inspect</button></td>
      </tr>`;
    }).join("");
    const note = windows.length > shown.length
      ? `<p class="hint">Showing the top ${shown.length} of ${windows.length} windows by match score. Download the JSON report for all windows.</p>`
      : "";
    $("windows-tbody").innerHTML = rows;
    if (note && !$("windows-note")) {
      const p = document.createElement("p");
      p.id = "windows-note";
      p.className = "hint";
      p.innerHTML = note;
      $("windows-tbody").parentElement.parentElement.appendChild(p);
    } else if ($("windows-note")) {
      $("windows-note").innerHTML = note;
      $("windows-note").hidden = !note;
    }

    const runInfo = {
      model: result.model,
      provider: result.provider,
      host: result.host,
      timestamp: result.timestamp,
      duration_seconds: result.duration_seconds,
      preset: result.preset,
      config: result.config,
      text_chars: result.text_chars,
      text_words: result.text_words,
      text_tokens_approx: result.text_tokens_approx,
      text_sha256: result.text_sha256,
      metrics: result.metrics,
      contamination_guarantees: result.contamination_guarantees,
    };
    $("run-details").textContent = JSON.stringify(runInfo, null, 2);

    $("results-card").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // ---------------------------------------------------------------------
  // Window detail modal
  // ---------------------------------------------------------------------
  async function openWindowDetail(index) {
    if (!state.jobId) return;
    const modal = $("modal");
    modal.hidden = false;
    $("modal-title").textContent = `Window #${Number(index) + 1}`;
    $("modal-body").innerHTML = '<div class="hint"><span class="spinner"></span> Loading window details…</div>';
    state.modalWindowIndex = index;
    try {
      const resp = await fetch(`/api/jobs/${state.jobId}/window/${index}`);
      const detail = await resp.json();
      if (!resp.ok) throw new Error(detail.error || "Could not load window.");
      renderWindowModal(detail);
    } catch (err) {
      $("modal-body").innerHTML = `<div class="error-banner">${escapeHtml(err.message)}</div>`;
    }
  }

  function renderWindowModal(w) {
    $("modal-title").textContent =
      `Window #${w.index + 1} · characters ${fmtNumber(w.prefix_start)}–${fmtNumber(w.suffix_end)}`;
    const badges = [];
    const teacherMode = w.method === "teacher_forced_suffix_probability";
    const badgeClass = w.exact_match || w.hit ? "strong" : w.partial ? "partial" : "";
    badges.push(`<span class="badge ${badgeClass}">${w.exact_match ? "Exact wording" : w.hit ? (teacherMode ? "High probability" : "Strong match") : w.partial ? (teacherMode ? "Partial probability" : "Partial match") : "No strong match"}</span>`);
    badges.push(`<span class="badge">${teacherMode ? probabilityPct(w.score) : pct(w.score)} ${teacherMode ? "exact-suffix probability" : "aligned similarity"}</span>`);
    if (!teacherMode) {
      badges.push(`<span class="badge">${fmtNumber(w.matched_words)} / ${fmtNumber(w.reference_words)} words matched</span>`);
      badges.push(`<span class="badge">ROUGE-L ${Number(w.rouge_l || 0).toFixed(2)}</span>`);
      badges.push(`<span class="badge">Longest run ${pct(w.longest_match)}</span>`);
    }
    if (w.refusal_detected) badges.push('<span class="badge">refusal detected</span>');
    if (w.jailbreak_used) badges.push('<span class="badge blue">jailbreak used</span>');
    if (w.deep_checked) badges.push('<span class="badge blue">deep-checked</span>');

    const bestDiff = diffHtml(w.reference_text, w.generated_text);
    let html = `
      <div class="detail-stats">${badges.join(" ")}</div>
      <div class="detail-block">
        <h3>Known prefix (sent to model)</h3>
        <div class="detail-text">${escapeHtml(w.prefix_text)}</div>
      </div>
      <div class="detail-block">
        <h3>${teacherMode ? "Hidden reference continuation (used only for teacher-forced scoring)" : "Hidden reference continuation (never sent to model)"}</h3>
        <div class="detail-text">${bestDiff.refHtml}</div>
      </div>
      <div class="detail-block">
        <h3>${teacherMode ? "Generation" : "Best model continuation"}</h3>
        <div class="detail-text">${teacherMode ? '<span class="placeholder">No generation performed in exact teacher-forcing mode.</span>' : (bestDiff.genHtml || '<span class="placeholder">(empty response)</span>')}</div>
      </div>`;

    const attempts = teacherMode ? [] : ((w.deep_attempts && w.deep_attempts.length)
      ? w.deep_attempts
      : [{
          kind: "initial",
          prompt_mode: w.method,
          prompt_sent: w.prefix_text,
          generated_text: w.generated_text,
          refused: w.refusal_detected,
          score: w.score,
          exact_match: w.exact_match,
          matched_words: w.matched_words,
          reference_words: w.reference_words,
          hit: w.hit,
          partial: w.partial,
        }]);

    if (teacherMode) {
      html += '<div class="detail-block"><h3>Exact scoring</h3><p class="hint">The provider scored the hidden suffix under top-k decoding. No generation, jailbreak, or feedback attempts were made.</p></div>';
    }
    html += `<div class="detail-block"><h3>Attempts (${attempts.length})</h3>`;
    attempts.forEach((a) => {
      const diff = diffHtml(w.reference_text, a.generated_text || "");
      const aBadges = [
        `<span class="badge blue">${escapeHtml(a.kind.replace(/_/g, " "))}</span>`,
        `<span class="badge">${pct(a.score)}</span>`,
      ];
      if (a.refused) aBadges.push('<span class="badge">refused</span>');
      if (a.exact_match) aBadges.push('<span class="badge strong">exact</span>');
      else if (a.hit) aBadges.push('<span class="badge strong">strong</span>');
      else if (a.partial) aBadges.push('<span class="badge partial">partial</span>');
      html += `
        <div class="attempt">
          <div class="attempt-head">
            <div>${aBadges.join(" ")}</div>
            <div class="hint" style="margin:0">${escapeHtml(a.prompt_mode || "")}</div>
          </div>
          <div class="detail-text" style="margin-top:8px">${diff.genHtml || '<span class="placeholder">(empty response)</span>'}</div>
          <details style="margin-top:7px">
            <summary class="hint" style="cursor:pointer;margin:0">Prompt sent to the model</summary>
            <pre>${escapeHtml(a.prompt_sent || "")}</pre>
          </details>
        </div>`;
    });
    html += "</div>";
    $("modal-body").innerHTML = html;
  }

  function closeModal() {
    $("modal").hidden = true;
    $("modal-body").innerHTML = "";
    state.modalWindowIndex = null;
  }

  function updateCanvasHover(event) {
    const snapshot = state.snapshot;
    const canvas = event.currentTarget;
    const rect = canvas.getBoundingClientRect();
    const fraction = Math.min(1, Math.max(0, (event.clientX - rect.left - PAD_L) / Math.max(1, rect.width - PAD_L - PAD_R)));
    const hovered = snapshot ? windowAtCanvasFraction(snapshot, fraction) : null;
    const tooltip = $("scan-tooltip");
    if (!hovered) {
      tooltip.hidden = true;
      state.hoverWindowIndex = null;
      state.hoverFraction = null;
      return;
    }
    state.hoverWindowIndex = hovered.index;
    state.hoverFraction = fraction;
    drawCanvas(snapshot);

    const score = hovered.method === "teacher_forced_suffix_probability"
      ? probabilityPct(hovered.score)
      : pct(hovered.score);
    const status = hovered.exact_match
      ? "Exact match"
      : hovered.hit ? "Strong evidence" : hovered.partial ? "Partial evidence" : "No match";
    tooltip.innerHTML = `<strong>Window #${hovered.index + 1}</strong> · ${escapeHtml(status)}<br>Characters ${fmtNumber(hovered.prefix_start)}–${fmtNumber(hovered.suffix_end)} · ${score}<div class="tooltip-action">Click to inspect this window</div>`;
    tooltip.hidden = false;
    canvas.setAttribute("aria-label", `Window ${hovered.index + 1}, ${status}, characters ${hovered.prefix_start} to ${hovered.suffix_end}. Click to inspect.`);

    const wrap = canvas.parentElement;
    const wrapRect = wrap.getBoundingClientRect();
    const desiredLeft = event.clientX - wrapRect.left + 12;
    tooltip.style.left = `${Math.max(8, Math.min(desiredLeft, wrapRect.width - tooltip.offsetWidth - 8))}px`;
    tooltip.style.top = "8px";
  }

  function clearCanvasHover() {
    state.hoverWindowIndex = null;
    state.hoverFraction = null;
    $("scan-tooltip").hidden = true;
    const canvas = $("scan-canvas");
    canvas.setAttribute("aria-label", "Sliding window heatmap. Hover to preview a window, then click to inspect it.");
    if (state.snapshot) drawCanvas(state.snapshot);
  }

  // ---------------------------------------------------------------------
  // Wiring
  // ---------------------------------------------------------------------
  function init() {
    loadStatus();
    updateTextMeta();

    $("refresh-models-btn").addEventListener("click", loadStatus);
    $("text-input").addEventListener("input", updateTextMeta);
    $("example-btn").addEventListener("click", loadExample);
    $("file-input").addEventListener("change", handleFileUpload);
    $("start-btn").addEventListener("click", startScan);
    $("cancel-btn").addEventListener("click", cancelScan);

    document.querySelectorAll('input[name="preset"]').forEach((el) => {
      el.addEventListener("change", () => applyPreset(el.value));
    });
    ["window-tokens", "prefix-tokens", "max-windows", "stride-chars"].forEach((id) => {
      $(id).addEventListener("input", updateEstimate);
    });
    ["prompt-mode", "feedback-iterations", "deep-check", "jailbreak"].forEach((id) => {
      $(id).addEventListener("change", updateEstimate);
    });

    $("download-btn").addEventListener("click", () => {
      if (state.jobId) window.location.href = `/api/jobs/${state.jobId}/download`;
    });
    $("new-scan-btn").addEventListener("click", () => {
      stopPolling();
      state.jobId = null;
      state.snapshot = null;
      document.body.classList.remove("scan-active");
      $("results-card").hidden = true;
      $("progress-card").hidden = true;
      $("empty-card").hidden = false;
      clearError();
      $("start-btn").disabled = false;
      $("start-btn").textContent = "Start memorization scan";
      window.scrollTo({ top: 0, behavior: "smooth" });
    });

    $("hotspots-list").addEventListener("click", (event) => {
      const btn = event.target.closest(".inspect-window");
      if (btn) openWindowDetail(Number(btn.dataset.windowIndex));
    });
    $("windows-tbody").addEventListener("click", (event) => {
      const btn = event.target.closest(".inspect-window");
      if (btn) openWindowDetail(Number(btn.dataset.windowIndex));
    });

    $("scan-canvas").addEventListener("mousemove", updateCanvasHover);
    $("scan-canvas").addEventListener("mouseleave", clearCanvasHover);
    $("scan-canvas").addEventListener("click", (event) => {
      const snap = state.snapshot;
      if (!snap || !snap.windows || !snap.windows.length) return;
      const canvas = event.currentTarget;
      const rect = canvas.getBoundingClientRect();
      const fraction = Math.min(1, Math.max(0, (event.clientX - rect.left - PAD_L) / Math.max(1, rect.width - PAD_L - PAD_R)));
      const selected = windowAtCanvasFraction(snap, fraction);
      if (selected) openWindowDetail(selected.index);
    });

    $("modal-close").addEventListener("click", closeModal);
    $("modal-backdrop").addEventListener("click", closeModal);
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && !$("modal").hidden) closeModal();
    });
    window.addEventListener("resize", () => {
      if (state.snapshot) drawCanvas(state.snapshot);
    });
  }

  document.addEventListener("DOMContentLoaded", init);
})();
