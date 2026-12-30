/* ==========================================================================
   Music DOMAIN AI (Music_CoTMix) — Interactive Frontend Controller
   Offline-capable · Dark/Light Studio · Bilingual VI/EN · Real Audio DSP UI
   ========================================================================== */

(function () {
  "use strict";

  const GENRES = [
    "blues", "classical", "country", "disco", "hiphop",
    "jazz", "metal", "pop", "reggae", "rock"
  ];
  const ALLOWED_EXTS = [".wav", ".mp3", ".ogg", ".flac", ".m4a", ".webm", ".aac", ".opus", ".wma"];
  const MAX_FILE_BYTES = 15 * 1024 * 1024;
  const HISTORY_KEY = "cotmix_music_history_v2";

  // Application State
  const state = {
    lang: localStorage.getItem("cotmix_lang") || "vi",
    theme: localStorage.getItem("cotmix_theme") || "dark",
    xaiEnabled: localStorage.getItem("cotmix_xai_enabled") !== "false",
    activeTab: "predict",
    mode: "upload", // 'upload' | 'record'
    uploadedFile: null,
    recordedFile: null,
    loadedPresetGenre: null,
    audioObjectUrl: null,
    isPlaying: false,
    isRecording: false,
    isPredicting: false,
    showAllProbs: false,
    lastPrediction: null,
    waveformPeaks: null,
    waveformProgress: 0,

    // Recorder
    audioCtx: null,
    micStream: null,
    mediaSource: null,
    processor: null,
    analyser: null,
    vuRafId: null,
    pcmChunks: [],
    recordTimer: null,
    recordSeconds: 0,

    // Cross-Environment Lab
    labProfile: "cafe",
    labSnr: 8,
    labRunning: false,
    lastLabResult: null,
    labCleanUrl: null,
    labNoisyUrl: null,

    // Telemetry
    autoRefreshTimer: null,
    apiOnline: null,
    lastPingMs: null
  };

  // DOM Shortcuts
  const $ = (id) => document.getElementById(id);
  const audioPlayer = $("global-audio-player");

  // --------------------------------------------------------------------------
  // Localization & Theme Helpers
  // --------------------------------------------------------------------------
  function t(key, vars) {
    const dict = (window.COTMIX_I18N && window.COTMIX_I18N[state.lang]) || window.COTMIX_I18N.vi;
    let str = dict[key] || key;
    if (vars) {
      Object.keys(vars).forEach((k) => {
        str = str.replace(new RegExp(`\\{${k}\\}`, "g"), String(vars[k]));
      });
    }
    return str;
  }

  function applyTheme(theme) {
    state.theme = theme === "light" ? "light" : "dark";
    localStorage.setItem("cotmix_theme", state.theme);
    const root = document.documentElement;
    if (state.theme === "dark") {
      root.classList.add("dark");
      $("theme-icon-moon").classList.remove("hidden");
      $("theme-icon-sun").classList.add("hidden");
      $("theme-label").textContent = t("themeDark");
    } else {
      root.classList.remove("dark");
      $("theme-icon-moon").classList.add("hidden");
      $("theme-icon-sun").classList.remove("hidden");
      $("theme-label").textContent = t("themeLight");
    }
    drawWaveform(state.waveformPeaks, state.waveformProgress);
    if (!state.isRecording) {
      drawIdleVu();
    }
  }

  window.toggleTheme = function () {
    applyTheme(state.theme === "dark" ? "light" : "dark");
  };

  function applyXaiToggle(enabled) {
    state.xaiEnabled = Boolean(enabled);
    localStorage.setItem("cotmix_xai_enabled", String(state.xaiEnabled));
    const cb = $("xai-toggle-checkbox");
    if (cb) cb.checked = state.xaiEnabled;
    const xaiCard = $("xai-panel-card");
    if (xaiCard) {
      const hasXaiData = Boolean(
        state.lastPrediction &&
        (state.lastPrediction.spectrogram_preview || state.lastPrediction.explainability?.decision?.bands?.length)
      );
      xaiCard.classList.toggle("hidden", !state.xaiEnabled || !hasXaiData);
    }
    if (state.lastPrediction) {
      renderDecision(state.lastPrediction);
    }
  }

  window.toggleXaiMode = function (enabled) {
    applyXaiToggle(enabled);
  };

  function updateHeaderForTab(tabId) {
    const map = {
      predict: ["headerPredictTitle", "headerPredictSub"],
      domain: ["headerDomainTitle", "headerDomainSub"],
      history: ["headerHistoryTitle", "headerHistorySub"],
      settings: ["headerSettingsTitle", "headerSettingsSub"]
    };
    const pair = map[tabId] || map.predict;
    $("topbar-title").textContent = t(pair[0]);
    $("topbar-subtitle").textContent = t(pair[1]);
  }

  window.setLanguage = function (lang) {
    state.lang = lang === "en" ? "en" : "vi";
    localStorage.setItem("cotmix_lang", state.lang);
    document.documentElement.lang = state.lang;

    $("lang-btn-vi").classList.toggle("active", state.lang === "vi");
    $("lang-btn-en").classList.toggle("active", state.lang === "en");

    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const key = el.getAttribute("data-i18n");
      if (key) el.textContent = t(key);
    });
    document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
      const key = el.getAttribute("data-i18n-placeholder");
      if (key) el.setAttribute("placeholder", t(key));
    });

    $("theme-label").textContent = state.theme === "dark" ? t("themeDark") : t("themeLight");
    if (state.apiOnline === true) {
      $("api-status-text").textContent = `${t("apiOnline")} • ${state.lastPingMs} ms`;
    } else if (state.apiOnline === false) {
      $("api-status-text").textContent = t("apiOffline");
    }
    updateHeaderForTab(state.activeTab);
    populateLabSourceSelect();
    populateHistoryGenreFilter();

    if (state.lastPrediction) {
      renderPredictionResult(state.lastPrediction);
    }
    if (state.lastLabResult) {
      renderLabComparison(state.lastLabResult);
    }
    renderAllHistoryViews();
  };

  // --------------------------------------------------------------------------
  // Navigation & Responsive Sidebar
  // --------------------------------------------------------------------------
  window.toggleMobileSidebar = function (open) {
    const sidebar = $("app-sidebar");
    const backdrop = $("sidebar-backdrop");
    if (open) {
      sidebar.classList.add("open");
      backdrop.classList.remove("hidden");
    } else {
      sidebar.classList.remove("open");
      backdrop.classList.add("hidden");
    }
  };

  window.switchTab = function (tabId) {
    state.activeTab = tabId;
    document.querySelectorAll(".tab-pane").forEach((el) => el.classList.add("hidden"));
    const pane = $("tab-" + tabId);
    if (pane) pane.classList.remove("hidden");

    ["predict", "domain", "history", "settings"].forEach((id) => {
      const btn = $("nav-" + id);
      if (btn) btn.classList.toggle("active", id === tabId);
    });

    updateHeaderForTab(tabId);
    toggleMobileSidebar(false);

    if (tabId === "domain") {
      populateLabSourceSelect();
    } else if (tabId === "history") {
      renderAllHistoryViews();
    } else if (tabId === "settings") {
      fetchTelemetry(false);
    }
  };

  // --------------------------------------------------------------------------
  // Toast Notifications
  // --------------------------------------------------------------------------
  function showToast(message, type, duration) {
    const kind = type || "info";
    const ttl = duration === undefined ? 4500 : duration;
    const container = $("toast-container");
    if (!container) return;

    const item = document.createElement("div");
    item.className = `toast-item ${kind}`;
    item.innerHTML = `
      <div style="flex:1;">${escapeHtml(message)}</div>
      <button type="button" style="border:none;background:transparent;color:var(--text-muted);font-size:16px;line-height:1;padding:0;" aria-label="Close">&times;</button>
    `;
    item.querySelector("button").onclick = () => item.remove();
    container.replaceChildren(item);

    if (ttl > 0) {
      setTimeout(() => {
        item.style.opacity = "0";
        item.style.transition = "opacity 220ms ease";
        setTimeout(() => item.remove(), 230);
      }, ttl);
    }
  }

  // --------------------------------------------------------------------------
  // Presets & Input Management
  // --------------------------------------------------------------------------
  function capitalize(s) {
    return s ? s.charAt(0).toUpperCase() + s.slice(1) : "";
  }

  function renderPresetButtons() {
    const grid = $("presets-grid");
    if (!grid) return;
    grid.innerHTML = "";
    GENRES.forEach((g) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.id = `preset-btn-${g}`;
      btn.className = "preset-chip";
      btn.textContent = capitalize(g);
      btn.onclick = () => pickPreset(g);
      grid.appendChild(btn);
    });
  }

  function updatePresetActiveUI() {
    GENRES.forEach((g) => {
      const btn = $(`preset-btn-${g}`);
      if (btn) btn.classList.toggle("active", state.loadedPresetGenre === g && !state.uploadedFile);
    });
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(2) + " MB";
  }

  function formatTime(sec) {
    const s = Math.max(0, Math.floor(sec || 0));
    const m = Math.floor(s / 60);
    const r = String(s % 60).padStart(2, "0");
    return `${m}:${r}`;
  }

  let sourceVersion = 0;
  let predictionController;
  let labVersion = 0;
  function clearLab() {
    labVersion++;
    state.lastLabResult = null;
    for (const id of ["lab-clean-audio", "lab-noisy-audio"]) $(id).pause();
    $("lab-results-wrap").classList.add("hidden");
    $("lab-empty-box").classList.remove("hidden");
  }
  function changeSource() {
    sourceVersion++;
    predictionController?.abort();
    state.lastPrediction = null;
    state.waveformPeaks = null;
    $("result-card").classList.remove("complete", "running");
    $("status-pill-badge").className = "badge";
    $("status-pill-badge").textContent = t("statusWaiting");
    $("xai-panel-card").classList.add("hidden");
    $("segments").replaceChildren();
    drawWaveform(null, 0);
    clearLab();
  }
  window.setMode = function (mode) {
    if (state.isRecording) window.toggleRecordState();
    changeSource();
    state.mode = mode === "record" ? "record" : "upload";
    $("mode-upload-btn").classList.toggle("active", state.mode === "upload");
    $("mode-record-btn").classList.toggle("active", state.mode === "record");
    $("upload-panel").classList.toggle("hidden", state.mode !== "upload");
    $("record-panel").classList.toggle("hidden", state.mode !== "record");

    if (state.mode === "upload") {
      if (state.uploadedFile) {
        loadAudioFromBlob(state.uploadedFile, state.uploadedFile.name);
      } else if (state.loadedPresetGenre) {
        loadAudioFromUrl("/samples/" + state.loadedPresetGenre, state.loadedPresetGenre + "_demo.wav");
      } else {
        resetAudioPlayer();
      }
    } else {
      if (state.recordedFile) {
        loadAudioFromBlob(state.recordedFile, state.recordedFile.name);
      } else {
        resetAudioPlayer();
      }
      drawIdleVu();
    }
  };

  window.triggerFileInput = function () {
    $("real-file-input").click();
  };

  window.clearSelectedAudio = function (ev) {
    if (ev) ev.stopPropagation();
    state.uploadedFile = null;
    state.loadedPresetGenre = null;
    changeSource();
    $("real-file-input").value = "";
    $("selected-file-pill").classList.add("hidden");
    $("drop-title").textContent = t("dropTitle");
    updatePresetActiveUI();
    resetAudioPlayer();
  };

  function handleUploadedFile(file) {
    if (!file) return;
    const lower = (file.name || "").toLowerCase();
    if (!ALLOWED_EXTS.some((ext) => lower.endsWith(ext))) {
      showToast(t("toastBadFormat"), "error");
      return;
    }
    if (file.size > MAX_FILE_BYTES) {
      showToast(t("toastFileTooBig"), "error");
      return;
    }
    state.uploadedFile = file;
    state.loadedPresetGenre = null;
    updatePresetActiveUI();

    $("selected-file-name").textContent = file.name;
    $("selected-file-size").textContent = formatBytes(file.size);
    $("selected-file-pill").classList.remove("hidden");
    $("drop-title").textContent = t("dropSelectedPrefix") + file.name;

    setMode("upload");
    populateLabSourceSelect();
  }

  window.pickPreset = function (genre) {
    state.uploadedFile = null;
    state.loadedPresetGenre = genre;
    $("real-file-input").value = "";
    $("selected-file-pill").classList.add("hidden");
    $("drop-title").textContent = t("dropPresetPrefix") + capitalize(genre);
    updatePresetActiveUI();
    setMode("upload");
  };

  // --------------------------------------------------------------------------
  // Real Waveform Audio Player
  // --------------------------------------------------------------------------
  function revokePlayerUrl() {
    if (state.audioObjectUrl) {
      URL.revokeObjectURL(state.audioObjectUrl);
      state.audioObjectUrl = null;
    }
  }

  function resetAudioPlayer() {
    audioPlayer.pause();
    audioPlayer.removeAttribute("src");
    audioPlayer.load();
    revokePlayerUrl();
    state.isPlaying = false;
    state.waveformPeaks = null;
    state.waveformProgress = 0;
    $("main-play-svg").innerHTML = '<path d="M8 5v14l11-7z"/>';
    $("player-time-display").textContent = "0:00 / 0:00";
    $("player-source-tag").textContent = "--";
    drawWaveform(null, 0);
  }

  function loadAudioFromBlob(blob, label) {
    revokePlayerUrl();
    const url = URL.createObjectURL(blob);
    state.audioObjectUrl = url;
    attachAudioUrl(url, label);
    const version = sourceVersion;
    blob.arrayBuffer().then((buf) => decodeWaveformBuffer(buf, version)).catch(() => {});
  }

  function loadAudioFromUrl(url, label) {
    revokePlayerUrl();
    attachAudioUrl(url, label);
    const version = sourceVersion;
    fetch(url)
      .then((res) => res.arrayBuffer())
      .then((buf) => decodeWaveformBuffer(buf, version))
      .catch(() => {});
  }

  function attachAudioUrl(url, label) {
    changeSource();
    audioPlayer.pause();
    state.isPlaying = false;
    $("main-play-svg").innerHTML = '<path d="M8 5v14l11-7z"/>';
    audioPlayer.src = url;
    $("player-source-tag").textContent = label || "audio";
    state.waveformProgress = 0;
  }

  async function decodeWaveformBuffer(arrayBuffer, version) {
    if (version !== sourceVersion) return;
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) {
      state.waveformPeaks = null;
      drawWaveform(state.waveformPeaks, state.waveformProgress);
      return;
    }
    let ctx = null;
    try {
      ctx = new AudioCtx();
      const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
      if (version !== sourceVersion) return;
      const ch = decoded.getChannelData(0);
      const bars = 96;
      const step = Math.max(1, Math.floor(ch.length / bars));
      const peaks = new Float32Array(bars);
      let maxPeak = 0.01;
      for (let i = 0; i < bars; i++) {
        let sumSq = 0;
        const start = i * step;
        const end = Math.min(ch.length, start + step);
        for (let j = start; j < end; j++) {
          const v = ch[j];
          sumSq += v * v;
        }
        const rms = Math.sqrt(sumSq / Math.max(1, end - start));
        peaks[i] = rms;
        if (rms > maxPeak) maxPeak = rms;
      }
      for (let i = 0; i < bars; i++) {
        peaks[i] = Math.max(0.08, peaks[i] / maxPeak);
      }
      state.waveformPeaks = peaks;
    } catch (_e) {
      if (version !== sourceVersion) return;
      state.waveformPeaks = null;
    } finally {
      if (ctx) ctx.close().catch(() => {});
    }
    drawWaveform(state.waveformPeaks, state.waveformProgress);
  }

  function drawWaveform(peaks, progress) {
    const canvas = $("waveform-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const styles = getComputedStyle(document.documentElement);
    const bg = styles.getPropertyValue("--canvas-bg").trim() || "#091021";
    const idleColor = styles.getPropertyValue("--wave-idle").trim() || "#334a73";
    const activeColor = styles.getPropertyValue("--wave-active").trim() || "#3b82f6";
    const cursorColor = styles.getPropertyValue("--wave-cursor").trim() || "#22d3ee";

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    canvas.setAttribute("aria-valuenow", String(Math.round(progress * 100)));
    if (audioPlayer.duration && state.lastPrediction?.windows) {
      for (const win of state.lastPrediction.windows) {
        if (win.start_s == null) continue;
        const scale = w / audioPlayer.duration;
        ctx.fillStyle = cursorColor;
        ctx.globalAlpha = 0.16;
        ctx.fillRect(win.start_s * scale, 0, (win.end_s - win.start_s) * scale, h);
        ctx.globalAlpha = 1;
      }
    }

    const bars = peaks ? peaks.length : 84;
    const barGap = 2;
    const barW = Math.max(2, (w - (bars + 1) * barGap) / bars);
    const midY = h / 2;
    const activeLimit = Math.floor((progress || 0) * bars);

    for (let i = 0; i < bars; i++) {
      const amp = peaks ? peaks[i] : 0.12;
      const barH = Math.max(4, amp * (h - 10));
      const x = barGap + i * (barW + barGap);
      const y = midY - barH / 2;
      ctx.fillStyle = peaks && i <= activeLimit && progress > 0 ? activeColor : idleColor;
      ctx.fillRect(x, y, barW, barH);
    }

    if (peaks && progress > 0) {
      const cx = Math.min(w - 2, Math.max(1, progress * w));
      ctx.fillStyle = cursorColor;
      ctx.fillRect(cx, 2, 2, h - 4);
    }
  }

  window.togglePlay = function () {
    if (!audioPlayer.src) {
      showToast(t("toastNoAudioPlay"), "warning");
      return;
    }
    if (state.isPlaying) {
      audioPlayer.pause();
      state.isPlaying = false;
      $("main-play-svg").innerHTML = '<path d="M8 5v14l11-7z"/>';
    } else {
      audioPlayer.play().catch(() => {});
      state.isPlaying = true;
      $("main-play-svg").innerHTML = '<path d="M6 19h4V5H6v14zm8-14v14h4V5h-4z"/>';
    }
  };

  // --------------------------------------------------------------------------
  // Live Microphone PCM Recorder + Live VU Meter
  // --------------------------------------------------------------------------
  function drawIdleVu() {
    const canvas = $("mic-vu-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const styles = getComputedStyle(document.documentElement);
    ctx.fillStyle = styles.getPropertyValue("--canvas-bg").trim() || "#091021";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = styles.getPropertyValue("--wave-idle").trim() || "#334a73";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(0, canvas.height / 2);
    ctx.lineTo(canvas.width, canvas.height / 2);
    ctx.stroke();
  }

  function startVuLoop() {
    const canvas = $("mic-vu-canvas");
    if (!canvas || !state.analyser) return;
    const ctx = canvas.getContext("2d");
    const data = new Uint8Array(state.analyser.fftSize);

    function frame() {
      if (!state.isRecording || !state.analyser) return;
      state.analyser.getByteTimeDomainData(data);
      const styles = getComputedStyle(document.documentElement);
      ctx.fillStyle = styles.getPropertyValue("--canvas-bg").trim() || "#091021";
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      ctx.lineWidth = 2;
      ctx.strokeStyle = "#f43f5e";
      ctx.beginPath();
      const sliceW = canvas.width / data.length;
      let x = 0;
      for (let i = 0; i < data.length; i++) {
        const v = data[i] / 128.0;
        const y = (v * canvas.height) / 2;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
        x += sliceW;
      }
      ctx.stroke();
      state.vuRafId = requestAnimationFrame(frame);
    }
    state.vuRafId = requestAnimationFrame(frame);
  }

  window.toggleRecordState = async function () {
    const btn = $("record-action-btn");
    const btnText = $("record-btn-text");
    const timerEl = $("record-timer");
    const statusEl = $("record-status-label");
    const ring = $("mic-pulse-ring");

    if (!state.isRecording) {
      try {
        state.micStream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: false,
            noiseSuppression: false,
            autoGainControl: false,
            channelCount: 1
          }
        });
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        state.audioCtx = new AudioCtx();
        state.mediaSource = state.audioCtx.createMediaStreamSource(state.micStream);
        state.analyser = state.audioCtx.createAnalyser();
        state.analyser.fftSize = 512;
        state.processor = state.audioCtx.createScriptProcessor(4096, 1, 1);
        state.pcmChunks = [];
        state.recordSeconds = 0;

        state.processor.onaudioprocess = (ev) => {
          if (!state.isRecording) return;
          state.pcmChunks.push(new Float32Array(ev.inputBuffer.getChannelData(0)));
        };

        const mute = state.audioCtx.createGain();
        mute.gain.value = 0;
        state.mediaSource.connect(state.analyser);
        state.analyser.connect(state.processor);
        state.processor.connect(mute);
        mute.connect(state.audioCtx.destination);

        changeSource();
        state.recordedFile = null;
        resetAudioPlayer();
        state.isRecording = true;
        statusEl.textContent = t("recordActive");
        btnText.textContent = t("recordStop");
        btn.classList.add("recording");
        ring.classList.add("recording");
        timerEl.textContent = "00:00 / 00:15";
        startVuLoop();

        state.recordTimer = setInterval(() => {
          state.recordSeconds += 1;
          const s = String(state.recordSeconds).padStart(2, "0");
          timerEl.textContent = `00:${s} / 00:15`;
          if (state.recordSeconds >= 15) {
            window.toggleRecordState();
          }
        }, 1000);
      } catch (err) {
        showToast(t("toastMicDenied") + err.message, "error");
      }
    } else {
      state.isRecording = false;
      clearInterval(state.recordTimer);
      if (state.vuRafId) cancelAnimationFrame(state.vuRafId);
      ring.classList.remove("recording");
      btn.classList.remove("recording");

      if (state.micStream) state.micStream.getTracks().forEach((tr) => tr.stop());
      if (state.processor) state.processor.disconnect();
      if (state.analyser) state.analyser.disconnect();
      if (state.mediaSource) state.mediaSource.disconnect();

      let totalLen = 0;
      for (let i = 0; i < state.pcmChunks.length; i++) totalLen += state.pcmChunks[i].length;
      const merged = new Float32Array(totalLen);
      let off = 0;
      for (let i = 0; i < state.pcmChunks.length; i++) {
        merged.set(state.pcmChunks[i], off);
        off += state.pcmChunks[i].length;
      }

      const inRate = state.audioCtx ? state.audioCtx.sampleRate : 44100;
      if (state.audioCtx) state.audioCtx.close().catch(() => {});
      state.audioCtx = null;

      const pcm16k = downsamplePCM(merged, inRate, 16000);
      let maxAmp = 0;
      for (let i = 0; i < pcm16k.length; i++) {
        const a = Math.abs(pcm16k[i]);
        if (a > maxAmp) maxAmp = a;
      }
      if (maxAmp > 0.001) {
        const scale = 0.9 / maxAmp;
        for (let i = 0; i < pcm16k.length; i++) {
          pcm16k[i] = Math.max(-1, Math.min(1, pcm16k[i] * scale));
        }
      }

      const wavBlob = encodeWAV16Bit(pcm16k, 16000);
      state.recordedFile = new File([wavBlob], "live_mic_record.wav", { type: "audio/wav" });
      loadAudioFromBlob(state.recordedFile, "live_mic_record.wav");
      populateLabSourceSelect();

      statusEl.textContent = t("recordDone", { s: state.recordSeconds });
      btnText.textContent = t("recordRetry");
      drawIdleVu();
      showToast(t("toastRecordSuccess", { s: state.recordSeconds }), "success");
    }
  };

  function downsamplePCM(buffer, fromRate, toRate) {
    if (fromRate === toRate) return buffer;
    const ratio = fromRate / toRate;
    const outLen = Math.round(buffer.length / ratio);
    const out = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const idx = i * ratio;
      const lo = Math.floor(idx);
      const hi = Math.min(buffer.length - 1, lo + 1);
      const frac = idx - lo;
      out[i] = buffer[lo] * (1 - frac) + buffer[hi] * frac;
    }
    return out;
  }

  function encodeWAV16Bit(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    const writeStr = (offset, s) => {
      for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
    };
    writeStr(0, "RIFF");
    view.setUint32(4, 36 + samples.length * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, samples.length * 2, true);
    let ptr = 44;
    for (let i = 0; i < samples.length; i++, ptr += 2) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(ptr, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return new Blob([buffer], { type: "audio/wav" });
  }

  // --------------------------------------------------------------------------
  // Log-Mel Spectrogram Canvas Renderer (Magma-inspired perceptual colormap)
  // --------------------------------------------------------------------------
  const MAGMA_STOPS = [
    [0, 11, 12, 42],
    [70, 59, 28, 113],
    [140, 156, 43, 111],
    [205, 236, 104, 57],
    [255, 252, 244, 156]
  ];

  function magmaRGB(val) {
    const v = Math.max(0, Math.min(255, val));
    for (let i = 0; i < MAGMA_STOPS.length - 1; i++) {
      const a = MAGMA_STOPS[i];
      const b = MAGMA_STOPS[i + 1];
      if (v >= a[0] && v <= b[0]) {
        const f = (v - a[0]) / Math.max(1, b[0] - a[0]);
        return [
          Math.round(a[1] + (b[1] - a[1]) * f),
          Math.round(a[2] + (b[2] - a[2]) * f),
          Math.round(a[3] + (b[3] - a[3]) * f)
        ];
      }
    }
    return [252, 244, 156];
  }

  function drawSpectrogramPlaceholder(canvas) {
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = "#080d1d";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    ctx.lineWidth = 1;
    for (let x = 0; x < w; x += Math.floor(w / 8)) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
    for (let y = 0; y < h; y += Math.floor(h / 4)) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }
    ctx.fillStyle = "#64748b";
    ctx.font = "600 12px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Log-Mel Spectrogram [128 × 256] — Waiting for inference", w / 2, h / 2 + 4);
  }

  function drawSpectrogram(canvas, specPreview) {
    if (!canvas) return;
    if (!specPreview || !specPreview.values || !specPreview.bins || !specPreview.frames) {
      drawSpectrogramPlaceholder(canvas);
      return;
    }
    const bins = specPreview.bins;
    const frames = specPreview.frames;
    const values = specPreview.values;

    // Render onto offscreen canvas matching exact bin×frame dimensions, then smooth-scale
    const off = document.createElement("canvas");
    off.width = frames;
    off.height = bins;
    const octx = off.getContext("2d");
    const img = octx.createImageData(frames, bins);

    for (let b = 0; b < bins; b++) {
      // Flip vertically so low frequencies (bin 0) sit at the bottom
      const row = bins - 1 - b;
      for (let f = 0; f < frames; f++) {
        const val = values[b * frames + f] || 0;
        const [r, g, bl] = magmaRGB(val);
        const idx = (row * frames + f) * 4;
        img.data[idx] = r;
        img.data[idx + 1] = g;
        img.data[idx + 2] = bl;
        img.data[idx + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);

    const ctx = canvas.getContext("2d");
    ctx.imageSmoothingEnabled = true;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
  }

  // --------------------------------------------------------------------------
  // Primary Inference Execution & Result Rendering
  // --------------------------------------------------------------------------
  function gateBadgeInfo(status) {
    if (status === "OK") {
      return { cls: "badge badge-ok", label: t("gateOkLabel"), advice: t("gateOkAdvice"), color: "#10b981" };
    }
    if (status === "UNCERTAIN") {
      return { cls: "badge badge-warn", label: t("gateUncertainLabel"), advice: t("gateUncertainAdvice"), color: "#f59e0b" };
    }
    return { cls: "badge badge-danger", label: t("gateFallbackLabel"), advice: t("gateFallbackAdvice"), color: "#f43f5e" };
  }

  async function* predictionEvents(res) {
    if (!res.headers.get("content-type")?.includes("application/x-ndjson")) {
      yield await res.json();
      return;
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let pending = "";
    try {
      while (true) {
        const {value, done} = await reader.read();
        pending += decoder.decode(value, {stream: !done});
        const lines = pending.split("\n");
        pending = lines.pop();
        for (const line of lines) if (line.trim()) yield JSON.parse(line);
        if (done) break;
      }
      if (pending.trim()) yield JSON.parse(pending);
    } finally {
      reader.releaseLock();
    }
  }

  async function loadExplanation(events, data, signal, historyId) {
    try {
      const {value} = await events.next();
      if (signal.aborted || state.lastPrediction !== data) return;
      if (value?.stage !== "xai") throw new Error("Missing XAI");
      Object.assign(data, value);
    } catch {
      if (signal.aborted || state.lastPrediction !== data) return;
      data.stage = "xai_error";
    } finally {
      await events.return();
    }
    if (signal.aborted || state.lastPrediction !== data) return;
    renderDecision(data);
    renderFeatures(data);
    if (data.stage === "xai") {
      const list = getHistory();
      const item = list.find(record => record.id === historyId);
      if (item) {
        item.explainability = data.explainability;
        localStorage.setItem(HISTORY_KEY, JSON.stringify(list));
      }
    }
  }

  window.executePrediction = async function () {
    if (state.isPredicting) return;

    let fileToSend = null;
    let presetGenre = null;
    if (state.mode === "record") {
      if (!state.recordedFile) {
        showToast(t("toastNoAudioPredict"), "warning");
        return;
      }
      fileToSend = state.recordedFile;
    } else if (state.uploadedFile) {
      fileToSend = state.uploadedFile;
    } else if (state.loadedPresetGenre) {
      presetGenre = state.loadedPresetGenre;
    } else {
      showToast(t("toastNoAudioPredict"), "warning");
      return;
    }

    const btn = $("run-predict-btn");
    const btnText = $("predict-btn-text");
    const spinner = $("predict-spinner");
    const icon = $("predict-btn-icon");
    const statusPill = $("status-pill-badge");

    const version = sourceVersion;
    predictionController?.abort();
    predictionController = new AbortController();
    const {signal} = predictionController;
    $("result-card").classList.add("running");
    state.isPredicting = true;
    btn.disabled = true;
    btnText.textContent = t(state.xaiEnabled ? "predictLoading" : "predictLoadingFast");
    spinner.classList.remove("hidden");
    icon.classList.add("hidden");
    statusPill.className = "badge badge-brand";
    statusPill.textContent = t("statusRunning");

    const maxRetries = 2;
    let lastError = null;
    const query = state.xaiEnabled ? "stream_xai=true" : "include_spectrogram=false&stream_xai=false";

    try {
      for (let attempt = 0; attempt <= maxRetries; attempt++) {
        if (version !== sourceVersion) return;
        try {
          let res;
          if (fileToSend) {
            const fd = new FormData();
            fd.append("file", fileToSend);
            res = await fetch(`/predict?${query}`, { method: "POST", signal, body: fd });
          } else {
            res = await fetch(`/sample-predict/${presetGenre}?${query}`, { method: "POST", signal });
          }

          if ((res.status === 502 || res.status === 503 || res.status === 504) && attempt < maxRetries) {
            btnText.textContent = t("predictRetry", { i: attempt + 1, n: maxRetries });
            await new Promise((r) => setTimeout(r, 2000));
            continue;
          }
          if (!res.ok) {
            const errJson = await res.json().catch(() => ({}));
            throw new Error(errJson.detail || "HTTP " + res.status);
          }

          const events = predictionEvents(res);
          const {value: data} = await events.next();
          if (version !== sourceVersion) return;
          if (data.error) throw new Error(data.error);

          state.lastPrediction = data;
          renderPredictionResult(data);
          const historyId = saveHistoryRecord(data);
          if (data.stage === "prediction") {
            void loadExplanation(events, data, signal, historyId);
          } else {
            await events.return();
          }

          const confPct = ((data.confidence || 0) * 100).toFixed(1);
          showToast(
            t("toastPredictSuccess", { genre: data.predicted_genre, conf: confPct, status: data.status }),
            data.status === "OK" ? "success" : "warning"
          );
          lastError = null;
          break;
        } catch (err) {
          lastError = err;
          if (attempt < maxRetries && String(err.message).includes("Failed to fetch")) {
            btnText.textContent = t("predictRetry", { i: attempt + 1, n: maxRetries });
            await new Promise((r) => setTimeout(r, 2000));
            continue;
          }
          break;
        }
      }

      if (lastError && version === sourceVersion) {
        statusPill.className = "badge badge-danger";
        statusPill.textContent = t("statusError");
        showToast(lastError.message, "error", 6500);
      }
    } finally {
      state.isPredicting = false;
      $("result-card").classList.remove("running");
      btn.disabled = false;
      btnText.textContent = t("predictBtn");
      spinner.classList.add("hidden");
      icon.classList.remove("hidden");
    }
  };

  function setGateRange(low, high) {
    const box = $("gate-meter").parentElement;
    box.style.setProperty("--low", low + "%");
    box.style.setProperty("--high", high + "%");
    $("gate-label-unc").textContent = low + "%";
    $("gate-label-ok").textContent = high + "%";
    $("gate-meter").title = t("gateRange", {low, high});
  }

  function renderSound(data, d, a, b, point) {
    const sound = d.sound;
    const win = data.windows?.[sound?.window];
    const panel = $("sound-evidence");
    panel.classList.toggle("hidden", !win);
    if (!win) return;
    const v = sound.values;
    const tone = t(v.brightness < 1200 ? "soundDark" : v.brightness > 1880 ? "soundBright" : "soundBalanced");
    const dynamics = t(v.dynamics < 7.3 ? "soundEven" : v.dynamics > 13.6 ? "soundDynamic" : "soundModerate");
    const number = x => x.toLocaleString(state.lang === "vi" ? "vi-VN" : "en-US");
    const bass = number(v.bass);
    const start = formatTime(win.start_s), end = formatTime(win.end_s);
    $("sound-title").textContent = t("soundTitle",{a,b});
    const play = $("sound-play");
    play.hidden = win.start_s == null;
    play.textContent = t("soundPlay",{start});
    play.onclick = () => $("segments").children[sound.window]?.click();
    const cards = $("sound-cards");
    cards.replaceChildren();
    function addCard(name, value, note) {
      const item = document.createElement("article");
      const heading = document.createElement("span");
      const headline = document.createElement("strong");
      const text = document.createElement("p");
      heading.textContent = t(name);
      headline.textContent = value;
      text.textContent = note;
      item.append(heading,headline,text);
      cards.append(item);
    }
    addCard("soundRhythm", v.bpm ? t("soundBpm",{bpm:v.bpm}) : t("soundNoTempo"),
      t(!v.bpm ? "soundUnsure" : v.pulse >= .45 ? "soundSteady" : "soundLoose"));
    addCard("soundTone",tone,t("soundBass",{bass}));
    addCard("soundEnergy",dynamics,t("soundRange",{db:number(v.dynamics)}));
    const attrs = {pulse:"soundPulseAttr", brightness:"soundToneAttr", bass:"soundBassAttr", dynamics:"soundRangeAttr"};
    const match = label => Object.keys(attrs).find(k => (k !== "pulse" || v.bpm) &&
      sound.comparisons[k]?.closer === label.toLowerCase());
    const support = match(a), alternative = match(b);
    const reference = support ? t("soundMatch",{feature:t(attrs[support]),a,b}) :
      alternative ? t("soundReference",{feature:t(attrs[alternative]),label:b}) : t("soundNoMatch");
    $("sound-reference").textContent = reference;
    const tests = $("sound-tests");
    tests.replaceChildren();
    const lines = Object.entries(sound.tests).map(([key, test]) => {
      const other = capitalize(test.predicted_genre);
      const flip = other !== a;
      const change = t(key === "tone" ? "soundColor" : "soundAccents");
      const message = t(flip ? "soundFlip" : Math.abs(test.drop)<.005 ? "soundStable" :
        test.drop>0 ? "soundDrop" : "soundRise", {a,other,change,amount:point(test.drop)});
      const p = document.createElement("p");
      p.textContent = message;
      tests.append(p);
      return {message, score:(flip ? 2 : 0) + test.drop};
    });
    const rhythm = t(v.bpm ? "soundBpmShort" : "soundNoBpmShort",{bpm:v.bpm});
    const best = lines.sort((x,y) => y.score-x.score)[0];
    $("decision-rank").textContent = win.start_s == null ? reference :
      t("soundIntro",{start,end,rhythm,tone,bass});
    const reasons = [];
    if (support || best.score < .005) reasons.push(reference);
    if (best.score >= .005 || !support) reasons.push(best.message);
    if (data.status !== "OK") {
      reasons.push(t(new Set(data.windows.map(w=>w.genre)).size > 1 ? "soundMixed" : "soundWeak"));
    }
    $("decision-signal").textContent = reasons.join(" ");
  }


  function renderDecision(data) {
    $("sound-evidence").classList.add("hidden");
    const second = data.top_predictions?.[1];
    const d = data.explainability?.decision ?? (second && {
      runner_up: second.genre, gap: data.confidence - second.confidence, window_gaps: []
    });
    const bands = d?.bands || [];
    $("decision-summary").classList.toggle("hidden", !d);
    $("band-evidence").classList.toggle("hidden", !bands.length);
    $("decision-summary").querySelector("a").classList.toggle("hidden", !bands.length);
    $("band-results").replaceChildren();
    $("decision-signal").textContent = "";
    if (!d) return;
    const a = data.predicted_genre, b = capitalize(d.runner_up);
    const point = x => (Math.abs(x)*100).toLocaleString(state.lang === "vi" ? "vi-VN" : "en-US",
      {minimumFractionDigits: 1, maximumFractionDigits: 1});
    const windows = data.windows || [];
    const n = windows.length;
    const wins = windows.filter(w => w.genre.toLowerCase() === a.toLowerCase()).length;
    const count = d.window_gaps.filter(g => g > 0).length;
    const method = t(data.aggregation === "logits" ? "whyLogits" : "whyProbs");
    $("decision-title").textContent = t("whyTitle", {a});
    const rank = t(d.gap < .0005 ? "whyTie" : "whyRank", {a,b,gap:point(d.gap)});
    const strongest = windows[d.window_gaps.indexOf(Math.max(...d.window_gaps))];
    const parts = [rank];
    if (n > 1) {
      parts.push(t("whyVote",{a,wins,n}));
      if (count && strongest?.start_s != null) {
        parts.push(t("whyCompare",{a,b,count,n,method,
          start:formatTime(strongest.start_s), end:formatTime(strongest.end_s)}));
      }
    }
    $("decision-rank").textContent = parts.join(" ");
    if (!bands.length) {
      $("decision-signal").textContent = t(
        !state.xaiEnabled ? "whyDisabled" : data.stage === "prediction" ? "whyLoading" : "whyUnavailable"
      );
      return;
    }
    const hz = band => band.low_hz + "–" + band.high_hz + " Hz";
    const best = bands.reduce((x,y) => x.gap_drop >= y.gap_drop ? x : y);
    const changed = best.predicted_genre !== a.toLowerCase();
    $("decision-signal").textContent = t(best.gap_drop < .0005 ? "whyNone" : changed ? "whyChange" : "whyDrop",
      {a, hz:hz(best), label:capitalize(best.predicted_genre), delta:point(best.gap_drop)});
    renderSound(data,d,a,b,point);
    $("band-title").textContent = t("bandTitle", {a,b});
    for (const band of bands) {
      const card = document.createElement("article");
      const title = document.createElement("strong");
      const amount = document.createElement("b");
      const result = document.createElement("p");
      const drop = band.gap_drop;
      card.classList.toggle("support", drop >= .0005);
      title.textContent = hz(band);
      amount.textContent = t(Math.abs(drop) < .0005 ? "bandSame" : drop > 0 ? "bandDown" : "bandUp",
        {delta:point(drop)});
      result.textContent = t("bandResult", {label:capitalize(band.predicted_genre)});
      card.append(title,amount,result);
      $("band-results").append(card);
    }
  }

  function renderPredictionResult(data) {
    $("result-card").classList.add("complete");
    $("xai-panel-card").classList.toggle("hidden", !state.xaiEnabled);
    $("model-badge").textContent = data.model_version;
    const segments = $("segments");
    segments.replaceChildren();
    for (const win of data.windows || []) {
      const button = document.createElement("button");
      button.type = "button";
      button.disabled = win.start_s == null;
      const time = document.createElement("small");
      time.textContent = button.disabled ? "—" : formatTime(win.start_s) + " – " + formatTime(win.end_s);
      button.append(time, capitalize(win.genre) + " · " + Math.round(win.confidence * 100) + "%");
      button.onclick = () => {
        audioPlayer.currentTime = win.start_s;
        if (audioPlayer.paused) togglePlay();
      };
      segments.append(button);
    }
    drawWaveform(state.waveformPeaks, state.waveformProgress);
    const genre = data.predicted_genre || "--";
    const conf = Number(data.confidence || 0);
    const confPct = (conf * 100).toFixed(1);
    const gate = gateBadgeInfo(data.status || "FALLBACK");

    $("result-genre-title").textContent = genre;
    $("result-sublabel").textContent =
      state.lang === "vi"
        ? data.genre_sublabel || `Nhạc ${genre}`
        : `${genre} • Top predicted music genre`;
    $("result-conf-value").textContent = `${confPct}%`;
    $("result-conf-value").style.color = gate.color;

    const statusPill = $("status-pill-badge");
    statusPill.className = gate.cls;
    statusPill.textContent = data.status || "--";

    $("gate-status-badge").className = gate.cls;
    $("gate-status-badge").textContent = gate.label;
    $("gate-bar-fill").style.width = `${Math.min(100, Math.max(0, conf * 100))}%`;
    $("gate-bar-fill").style.color = gate.color;
    if (data.thresholds) {
      setGateRange(+((data.thresholds.low*100).toFixed(2)), +((data.thresholds.high*100).toFixed(2)));
    }
    $("gate-meter").setAttribute("aria-valuenow", confPct);
    $("gate-meter").setAttribute("aria-valuetext", confPct + "% · " + gate.label + ". " + $("gate-meter").title);
    renderDecision(data);
    $("gate-advice").textContent = gate.advice;

    $("domain-dot").className = "status-dot online";
    $("domain-text").textContent = data.backbone?.split(" (")[0] || t("cotmixAdapted");
    $("result-latency").textContent = `${data.latency_ms || 0} ms • ${(data.device || "cpu").toUpperCase()}`;

    // Probabilities (Top 3 vs All 10)
    $("probability-placeholder").classList.add("hidden");
    $("probability-list").classList.remove("hidden");
    const toggleBtn = $("toggle-all-probs-btn");
    toggleBtn.classList.remove("hidden");
    toggleBtn.textContent = state.showAllProbs ? t("showTop3") : t("showAll10");

    const list = state.showAllProbs
      ? data.all_predictions || data.top_predictions || []
      : data.top_predictions || [];
    renderProbBars($("probability-list"), list);

    renderFeatures(data);
  }

  function renderFeatures(data) {
    $("spec-meta-badge").textContent = data.stage === "prediction" ? t("whyLoading") : "—";
    drawSpectrogram($("main-spec-canvas"), data.spectrogram_preview);
    if (data.spectrogram_preview) {
      $("spec-meta-badge").textContent = `${data.spectrogram_preview.duration_s}s • ${(data.spectrogram_preview.sr / 1000).toFixed(0)} kHz`;
    }

    const xai = data.explainability || {};
    const features = xai.features || [];
    const byName = {};
    features.forEach((f) => { byName[f.name] = f.value; });

    const setXai = (valId, barId, v) => {
      const num = Number(v || 0);
      $(valId).textContent = `${Math.round(num * 100)}%`;
      $(barId).style.width = `${Math.min(100, Math.round(num * 100))}%`;
    };
    setXai("xai-val-mfcc", "xai-bar-mfcc", byName["MFCC"]);
    setXai("xai-val-delta", "xai-bar-delta", byName["Delta MFCC"]);
    setXai("xai-val-chroma", "xai-bar-chroma", byName["Chroma"]);

    const centroid = Number(xai.spectral_centroid_hz || 0);
    $("xai-centroid-hz").textContent = centroid ? `${centroid.toFixed(1)} Hz` : "-- Hz";
    const cTag = $("xai-centroid-tag");
    if (centroid > 0 && centroid < 1400) {
      cTag.className = "badge badge-brand";
      cTag.textContent = t("centroidWarm");
    } else if (centroid >= 1400 && centroid < 2600) {
      cTag.className = "badge badge-ok";
      cTag.textContent = t("centroidBalanced");
    } else if (centroid >= 2600) {
      cTag.className = "badge badge-warn";
      cTag.textContent = t("centroidBright");
    } else {
      cTag.className = "badge";
      cTag.textContent = "--";
    }
  }

  function renderProbBars(container, items) {
    if (!container) return;
    container.innerHTML = "";
    items.forEach((item, idx) => {
      const pct = ((item.confidence || 0) * 100).toFixed(1);
      const row = document.createElement("div");
      row.innerHTML = `
        <div class="prob-row-top">
          <span style="font-weight:${idx === 0 ? 700 : 500};color:${idx === 0 ? "var(--text-primary)" : "var(--text-secondary)"}">${item.genre}</span>
          <span class="mono" style="font-weight:${idx === 0 ? 700 : 500};color:${idx === 0 ? "var(--brand-primary)" : "var(--text-muted)"}">${pct}%</span>
        </div>
        <div class="prob-track">
          <div class="prob-fill ${idx === 0 ? "rank-0" : ""}" style="width:${pct}%;opacity:${idx === 0 ? 1 : Math.max(0.32, 0.8 - idx * 0.08)}"></div>
        </div>
      `;
      container.appendChild(row);
    });
  }

  window.toggleAllProbabilities = function () {
    state.showAllProbs = !state.showAllProbs;
    if (state.lastPrediction) {
      renderPredictionResult(state.lastPrediction);
    }
  };

  // --------------------------------------------------------------------------
  // Tab 2: Cross-Environment Acoustic Lab (Real Clean vs. Noisy Simulation)
  // --------------------------------------------------------------------------
  function populateLabSourceSelect() {
    const sel = $("lab-source-select");
    if (!sel) return;
    const prev = sel.value;
    sel.innerHTML = "";

    const activeFile = state.mode === "record" ? state.recordedFile : state.uploadedFile;
    if (activeFile) {
      const opt = document.createElement("option");
      opt.value = "__active_file__";
      opt.textContent = `${t("labUseCurrentUpload")} (${activeFile.name})`;
      sel.appendChild(opt);
    }

    GENRES.forEach((g) => {
      const opt = document.createElement("option");
      opt.value = g;
      opt.textContent = `${capitalize(g)} · ${g}_demo.wav`;
      sel.appendChild(opt);
    });

    if (prev && Array.from(sel.options).some((o) => o.value === prev)) {
      sel.value = prev;
    } else if (!activeFile) {
      sel.value = state.loadedPresetGenre || "jazz";
    }
  }

  window.selectLabProfile = function (profile) {
    state.labProfile = profile;
    ["clean", "phone", "cafe", "street", "reverb"].forEach((p) => {
      const el = $(`profile-btn-${p}`);
      if (el) el.classList.toggle("active", p === profile);
    });
    const defaults = { clean: 20, phone: 14, cafe: 8, street: 5, reverb: 12 };
    if (defaults[profile] !== undefined) {
      setSnrValue(defaults[profile]);
    }
    $("lab-snr-slider").disabled = profile === "clean";
  };

  window.updateSnrDisplay = function (val) {
    clearLab();
    state.labSnr = Number(val);
    $("lab-snr-display").textContent = `${state.labSnr} dB`;
  };

  window.setSnrValue = function (val) {
    $("lab-snr-slider").value = String(val);
    updateSnrDisplay(val);
  };

  function b64ToWavUrl(b64) {
    const raw = atob(b64);
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    return URL.createObjectURL(new Blob([bytes], { type: "audio/wav" }));
  }

  window.runDomainSimulation = async function () {
    if (state.labRunning) return;
    const version = labVersion;
    const selVal = $("lab-source-select").value;
    const btn = $("run-lab-btn");
    const btnText = $("lab-btn-text");
    const spinner = $("lab-spinner");

    state.labRunning = true;
    btn.disabled = true;
    btnText.textContent = t("labRunningBtn");
    spinner.classList.remove("hidden");

    try {
      const fd = new FormData();
      fd.append("profile", state.labProfile);
      fd.append("snr_db", String(state.labSnr));
      fd.append("seed", "42");

      if (selVal === "__active_file__") {
        const activeFile = state.mode === "record" ? state.recordedFile : state.uploadedFile;
        if (!activeFile) throw new Error(t("toastNoAudioPredict"));
        fd.append("file", activeFile);
      } else {
        fd.append("genre", selVal || "jazz");
      }

      const res = await fetch("/api/simulate-domain", { method: "POST", body: fd });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || "HTTP " + res.status);
      }
      const data = await res.json();
      if (version !== labVersion) return;
      state.lastLabResult = data;
      renderLabComparison(data);
      showToast(
        t("toastSimSuccess", {
          clean: data.clean.predicted_genre,
          noisy: data.noisy.predicted_genre
        }),
        data.comparison.genre_preserved ? "success" : "warning"
      );
    } catch (err) {
      if (version === labVersion) showToast(err.message, "error");
    } finally {
      state.labRunning = false;
      btn.disabled = false;
      btnText.textContent = t("labRunBtn");
      spinner.classList.add("hidden");
    }
  };

  function renderLabComparison(data) {
    $("lab-empty-box").classList.add("hidden");
    $("lab-results-wrap").classList.remove("hidden");

    const cmp = data.comparison || {};
    const banner = $("lab-verdict-banner");
    banner.classList.toggle("shifted", !cmp.genre_preserved);
    $("lab-verdict-title").textContent = cmp.genre_preserved ? t("verdictPreserved") : t("verdictShifted");
    const deltaPct = (Number(cmp.confidence_delta || 0) * 100).toFixed(1);
    const deltaSign = Number(cmp.confidence_delta || 0) >= 0 ? "+" : "";
    $("lab-verdict-sub").textContent =
      `${data.source_name} • Clean: ${cmp.clean_genre} → Noisy (${cmp.profile}): ${cmp.noisy_genre} (Δ ${deltaSign}${deltaPct}%)`;

    const badges = $("lab-verdict-badges");
    badges.innerHTML = `
      <span class="badge badge-brand mono">SNR ${cmp.snr_db} dB</span>
      <span class="badge mono">RT60 ${cmp.rt60_s}s</span>
      <span class="badge mono">Mic ${cmp.mic_filter ? "Bandpass" : "Full-band"}</span>
    `;

    // Audio A/B Players
    if (state.labCleanUrl) URL.revokeObjectURL(state.labCleanUrl);
    if (state.labNoisyUrl) URL.revokeObjectURL(state.labNoisyUrl);
    state.labCleanUrl = b64ToWavUrl(data.clean_audio_b64);
    state.labNoisyUrl = b64ToWavUrl(data.noisy_audio_b64);
    $("lab-clean-audio").src = state.labCleanUrl;
    $("lab-noisy-audio").src = state.labNoisyUrl;

    // Clean column
    const cGate = gateBadgeInfo(data.clean.status);
    $("lab-clean-gate").className = cGate.cls;
    $("lab-clean-gate").textContent = data.clean.status;
    $("lab-clean-genre").textContent = data.clean.predicted_genre;
    $("lab-clean-conf").textContent = `${((data.clean.confidence || 0) * 100).toFixed(1)}%`;
    drawSpectrogram($("lab-clean-spec"), data.clean.spectrogram_preview);
    renderProbBars($("lab-clean-probs"), data.clean.top_predictions || []);

    // Noisy column
    const nGate = gateBadgeInfo(data.noisy.status);
    $("lab-noisy-gate").className = nGate.cls;
    $("lab-noisy-gate").textContent = data.noisy.status;
    $("lab-noisy-genre").textContent = data.noisy.predicted_genre;
    $("lab-noisy-conf").textContent = `${((data.noisy.confidence || 0) * 100).toFixed(1)}%`;
    drawSpectrogram($("lab-noisy-spec"), data.noisy.spectrogram_preview);
    renderProbBars($("lab-noisy-probs"), data.noisy.top_predictions || []);
  }

  // --------------------------------------------------------------------------
  // Tab 3: History Storage, KPIs, Filtering, Modal & Export (CSV / JSON)
  // --------------------------------------------------------------------------
  function getHistory() {
    try {
      return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
    } catch (_e) {
      return [];
    }
  }

  function saveHistoryRecord(data) {
    const now = new Date();
    const fallbackName =
      state.mode === "record"
        ? "live_mic_record.wav"
        : state.uploadedFile
          ? state.uploadedFile.name
          : `${state.loadedPresetGenre || "audio"}_demo.wav`;

    const record = {
      id: Date.now(),
      isoTime: now.toISOString(),
      time: now.toLocaleTimeString(state.lang === "vi" ? "vi-VN" : "en-US"),
      filename: data.filename || fallbackName,
      genre: data.predicted_genre || "--",
      status: data.status || "FALLBACK",
      confidence: Number(data.confidence || 0),
      runnerUp:
        data.top_predictions && data.top_predictions[1]
          ? `${data.top_predictions[1].genre} (${(data.top_predictions[1].confidence * 100).toFixed(1)}%)`
          : "--",
      latencyMs: Number(data.latency_ms || 0),
      allPredictions: data.all_predictions || data.top_predictions || [],
      explainability: data.explainability || null
    };

    const list = getHistory();
    list.unshift(record);
    localStorage.setItem(HISTORY_KEY, JSON.stringify(list.slice(0, 100)));
    renderAllHistoryViews();
    return record.id;
  }

  function populateHistoryGenreFilter() {
    const sel = $("history-genre-filter");
    if (!sel) return;
    const prev = sel.value;
    sel.innerHTML = `<option value="">${t("filterAllGenres")}</option>`;
    GENRES.forEach((g) => {
      const opt = document.createElement("option");
      opt.value = capitalize(g);
      opt.textContent = capitalize(g);
      sel.appendChild(opt);
    });
    sel.value = prev;
  }

  function statusBadgeHtml(status) {
    const cls = status === "OK" ? "badge-ok" : status === "UNCERTAIN" ? "badge-warn" : "badge-danger";
    return `<span class="badge ${cls}">${status}</span>`;
  }

  window.renderAllHistoryViews = function () {
    const all = getHistory();
    $("nav-history-count").textContent = String(all.length);

    // KPI Cards
    $("kpi-total").textContent = String(all.length);
    if (all.length > 0) {
      const avgConf = all.reduce((s, r) => s + (r.confidence || 0), 0) / all.length;
      const avgLat = all.reduce((s, r) => s + (r.latencyMs || 0), 0) / all.length;
      const okCnt = all.filter((r) => r.status === "OK").length;
      $("kpi-avg-conf").textContent = `${(avgConf * 100).toFixed(1)}%`;
      $("kpi-avg-lat").textContent = `${avgLat.toFixed(1)} ms`;
      $("kpi-ok-rate").textContent = `${((okCnt / all.length) * 100).toFixed(0)}%`;
    } else {
      $("kpi-avg-conf").textContent = "--%";
      $("kpi-avg-lat").textContent = "-- ms";
      $("kpi-ok-rate").textContent = "--%";
    }

    // Recent 5 table on Tab 1
    const recentBody = $("recent-history-tbody");
    if (recentBody) {
      if (all.length === 0) {
        recentBody.innerHTML = `<tr><td colspan="6" style="text-align:center;padding:18px;color:var(--text-muted);">${t("historyEmpty")}</td></tr>`;
      } else {
        recentBody.innerHTML = "";
        all.slice(0, 5).forEach((item) => {
          const tr = document.createElement("tr");
          tr.className = "clickable-row";
          tr.onclick = () => openHistoryModal(item.id);
          tr.innerHTML = `
            <td class="mono">${item.time}</td>
            <td style="color:var(--text-primary);font-weight:600;">${escapeHtml(item.filename)}</td>
            <td><span class="badge badge-brand">${escapeHtml(item.genre)}</span></td>
            <td>${statusBadgeHtml(item.status)}</td>
            <td class="mono" style="font-weight:700;">${(item.confidence * 100).toFixed(1)}%</td>
            <td class="mono">${item.latencyMs} ms</td>
          `;
          recentBody.appendChild(tr);
        });
      }
    }

    // Full filtered table on Tab 3
    const fullBody = $("full-history-tbody");
    if (!fullBody) return;
    const q = ($("history-search")?.value || "").trim().toLowerCase();
    const gFilter = $("history-genre-filter")?.value || "";
    const sFilter = $("history-status-filter")?.value || "";

    const filtered = all.filter((item) => {
      if (q && !String(item.filename).toLowerCase().includes(q)) return false;
      if (gFilter && item.genre !== gFilter) return false;
      if (sFilter && item.status !== sFilter) return false;
      return true;
    });

    if (filtered.length === 0) {
      fullBody.innerHTML = `<tr><td colspan="8" style="text-align:center;padding:24px;color:var(--text-muted);">${t("historyEmpty")}</td></tr>`;
      return;
    }

    fullBody.innerHTML = "";
    filtered.forEach((item) => {
      const tr = document.createElement("tr");
      tr.className = "clickable-row";
      tr.onclick = () => openHistoryModal(item.id);
      tr.innerHTML = `
        <td class="mono">${item.time}</td>
        <td style="color:var(--text-primary);font-weight:600;">${escapeHtml(item.filename)}</td>
        <td><span class="badge badge-brand">${escapeHtml(item.genre)}</span></td>
        <td>${statusBadgeHtml(item.status)}</td>
        <td class="mono" style="font-weight:700;">${(item.confidence * 100).toFixed(1)}%</td>
        <td style="font-size:12px;">${escapeHtml(item.runnerUp)}</td>
        <td class="mono">${item.latencyMs} ms</td>
        <td><button type="button" class="btn-secondary" style="padding:4px 10px;font-size:11px;">${t("inspectBtn")}</button></td>
      `;
      fullBody.appendChild(tr);
    });
  };

  function openHistoryModal(recordId) {
    const item = getHistory().find((r) => r.id === recordId);
    if (!item) return;
    const body = $("history-modal-body");
    const xai = item.explainability;
    const xaiHtml = xai && xai.features
      ? `<div class="grid-3">${xai.features.map((f) => `
          <div class="xai-feature-card">
            <div style="font-size:11px;color:var(--text-muted);font-weight:700;">${escapeHtml(f.name)}</div>
            <div class="mono" style="font-size:18px;font-weight:800;margin-top:4px;">${Math.round((f.value || 0) * 100)}%</div>
          </div>`).join("")}</div>
          <div class="centroid-row">
            <span>${t("centroidLabel")}</span>
            <strong class="mono">${xai.spectral_centroid_hz || "--"} Hz</strong>
          </div>`
      : "";

    body.innerHTML = `
      <div class="spec-kv-list">
        <div class="spec-kv"><span>${t("colFile")}</span><strong>${escapeHtml(item.filename)}</strong></div>
        <div class="spec-kv"><span>${t("colTime")}</span><strong class="mono">${item.time}</strong></div>
        <div class="spec-kv"><span>${t("colGenre")}</span><strong>${escapeHtml(item.genre)} (${(item.confidence * 100).toFixed(1)}%)</strong></div>
        <div class="spec-kv"><span>${t("colGate")}</span>${statusBadgeHtml(item.status)}</div>
        <div class="spec-kv"><span>${t("colLatency")}</span><strong class="mono">${item.latencyMs} ms</strong></div>
      </div>
      ${xaiHtml}
      <div id="modal-probs-wrap" class="prob-list"></div>
    `;
    renderProbBars($("modal-probs-wrap"), item.allPredictions || []);
    $("history-modal").classList.remove("hidden");
  }

  window.closeHistoryModal = function () {
    $("history-modal").classList.add("hidden");
  };

  window.toggleClearConfirm = function (show) {
    $("clear-history-btn").classList.toggle("hidden", show);
    $("clear-confirm-box").classList.toggle("hidden", !show);
  };

  window.confirmClearHistory = function () {
    localStorage.removeItem(HISTORY_KEY);
    toggleClearConfirm(false);
    renderAllHistoryViews();
    showToast(t("toastHistoryCleared"), "info");
  };

  window.exportHistory = function (fmt) {
    const list = getHistory();
    if (!list.length) {
      showToast(t("historyEmpty"), "warning");
      return;
    }
    let content;
    let mime;
    let ext;
    if (fmt === "csv") {
      const header = ["Time", "Filename", "Genre", "DecisionGate", "Confidence", "RunnerUp", "LatencyMs"];
      const rows = list.map((r) => [
        r.isoTime,
        `"${String(r.filename).replace(/"/g, '""')}"`,
        r.genre,
        r.status,
        (r.confidence * 100).toFixed(2) + "%",
        `"${String(r.runnerUp).replace(/"/g, '""')}"`,
        r.latencyMs
      ]);
      content = "\uFEFF" + [header.join(","), ...rows.map((r) => r.join(","))].join("\n");
      mime = "text/csv;charset=utf-8";
      ext = "csv";
    } else {
      content = JSON.stringify(list, null, 2);
      mime = "application/json;charset=utf-8";
      ext = "json";
    }
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `music_cotmix_history.${ext}`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    showToast(t("toastExportDone", { fmt: ext.toUpperCase() }), "success");
  };

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // --------------------------------------------------------------------------
  // Tab 4: Live System Specs & Telemetry
  // --------------------------------------------------------------------------
  window.fetchTelemetry = async function (notify) {
    const dot = $("api-status-dot");
    const statusText = $("api-status-text");
    try {
      const t0 = performance.now();
      const [hRes, sRes] = await Promise.all([fetch("/health"), fetch("/api/system-info")]);
      const pingMs = (performance.now() - t0).toFixed(1);
      if (!hRes.ok) throw new Error("Health check failed");

      const health = await hRes.json();
      const sys = sRes.ok ? await sRes.json() : health;

      state.apiOnline = true;
      state.lastPingMs = pingMs;
      dot.className = "status-dot online";
      statusText.textContent = `${t("apiOnline")} • ${pingMs} ms`;

      const ram = Number(sys.ram_usage_mb || health.ram_usage_mb || 0);
      const budget = Number(sys.ram_budget_mb);
      const ramPct = budget ? Math.min(100, (ram / budget) * 100) : 0;

      $("sidebar-model-tag").textContent = (sys.backbone || "audiocnn").toUpperCase() + " ONNX";
      $("sidebar-ram-tag").textContent = `${ram.toFixed(1)} MB`;

      $("telemetry-ram-val").textContent = budget
        ? `${ram.toFixed(1)} MiB / ${budget.toFixed(0)} MiB (${ramPct.toFixed(0)}%)`
        : `${ram.toFixed(1)} MiB · Local`;
      $("telemetry-ram-bar").style.width = `${ramPct}%`;
      $("sys-ping").textContent = `${pingMs} ms`;
      $("sys-model-version").textContent = sys.model_version || "--";
      $("sys-backbone").textContent = `${(sys.backbone || "--").toUpperCase()} (ONNX Runtime CPU)`;
      $("sys-onnx-size").textContent = sys.onnx_size_mb ? `${sys.onnx_size_mb} MB` : "--";
      $("sys-input-shape").textContent = Array.isArray(sys.input_shape) ? `[${sys.input_shape.join(", ")}]` : "--";
      $("sys-device").textContent = String(sys.device || "cpu").toUpperCase();
      $("sys-pred-count").textContent = String(sys.total_predictions ?? 0);

      const up = Number(sys.uptime_s || 0);
      const mins = Math.floor(up / 60);
      const secs = Math.floor(up % 60);
      $("sys-uptime").textContent = mins > 0 ? `${mins}m ${secs}s` : `${secs}s`;

      if (sys.frontend) {
        const fe = sys.frontend;
        $("sys-frontend").textContent =
          `${fe.sample_rate / 1000} kHz • n_fft=${fe.n_fft} • hop=${fe.hop_length} • ${fe.n_mels} Mels`;
      }

      if (sys.parity) {
        const diff = Number(sys.parity.max_abs_diff || 0).toExponential(2);
        const thr = Number(sys.parity.threshold || 1e-4).toExponential(0);
        $("sys-parity").textContent = `max_diff = ${diff} < ${thr}`;
        $("sys-parity-badge").className = sys.parity.passed ? "badge badge-ok" : "badge badge-danger";
        $("sys-parity-badge").textContent = sys.parity.passed ? `Parity ${t("parityPassed")}` : "Parity Check";
      }

      if (sys.confidence_threshold) {
        const okPct = Math.round(sys.confidence_threshold * 100);
        const uncPct = Math.round((sys.uncertain_threshold || 0.45) * 100);
        $("sys-thresh-ok").textContent = `${okPct}%`;
        $("sys-thresh-unc").textContent = `${uncPct}%–${okPct}%`;
        if ($("sys-thresh-fb")) $("sys-thresh-fb").textContent = `${uncPct}%`;
        if (!state.lastPrediction?.thresholds) setGateRange(uncPct, okPct);
      }

      if (notify) showToast(t("toastTelemetryUpdated"), "success", 2500);
    } catch (_err) {
      state.apiOnline = false;
      dot.className = "status-dot offline";
      statusText.textContent = t("apiOffline");
    }
  };

  window.toggleAutoTelemetry = function (enabled) {
    if (state.autoRefreshTimer) {
      clearInterval(state.autoRefreshTimer);
      state.autoRefreshTimer = null;
    }
    if (enabled) {
      state.autoRefreshTimer = setInterval(() => fetchTelemetry(false), 10000);
    }
  };

  // --------------------------------------------------------------------------
  // Initialization & Event Listeners
  // --------------------------------------------------------------------------
  function init() {
    $("xai-panel-card").classList.add("hidden");
    $("compare-current").onclick = () => {
      switchTab("domain");
      populateLabSourceSelect();
      $("lab-source-select").value = state.mode === "record" || state.uploadedFile
        ? "__active_file__" : state.loadedPresetGenre;
      clearLab();
      $("run-lab-btn").focus();
    };
    $("lab-source-select").addEventListener("change", clearLab);
    $("waveform-canvas").addEventListener("keydown", e => {
      if (!audioPlayer.duration || !["ArrowLeft", "ArrowRight"].includes(e.key)) return;
      e.preventDefault();
      audioPlayer.currentTime = Math.max(0, Math.min(audioPlayer.duration,
        audioPlayer.currentTime + (e.key === "ArrowLeft" ? -5 : 5)));
    });
    renderPresetButtons();
    applyTheme(state.theme);
    setLanguage(state.lang);
    applyXaiToggle(state.xaiEnabled);
    drawWaveform(null, 0);
    drawIdleVu();
    drawSpectrogramPlaceholder($("main-spec-canvas"));
    populateLabSourceSelect();
    populateHistoryGenreFilter();
    renderAllHistoryViews();
    fetchTelemetry(false);

    // File input & Drag-and-Drop
    const fileInput = $("real-file-input");
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files[0]) handleUploadedFile(fileInput.files[0]);
    });

    const dz = $("drop-zone");
    dz.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        triggerFileInput();
      }
    });
    dz.addEventListener("dragover", (e) => {
      e.preventDefault();
      dz.classList.add("dragover");
    });
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        handleUploadedFile(e.dataTransfer.files[0]);
      }
    });

    // Waveform click-to-seek
    $("waveform-canvas").addEventListener("click", (e) => {
      if (!audioPlayer.duration) return;
      const rect = e.currentTarget.getBoundingClientRect();
      const pct = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      audioPlayer.currentTime = pct * audioPlayer.duration;
      state.waveformProgress = pct;
      drawWaveform(state.waveformPeaks, pct);
    });

    // HTML5 Audio events
    audioPlayer.addEventListener("loadedmetadata", () => {
      $("player-time-display").textContent = `0:00 / ${formatTime(audioPlayer.duration)}`;
    });
    audioPlayer.addEventListener("timeupdate", () => {
      const dur = audioPlayer.duration || 0;
      const cur = audioPlayer.currentTime || 0;
      $("player-time-display").textContent = `${formatTime(cur)} / ${formatTime(dur)}`;
      state.waveformProgress = dur > 0 ? cur / dur : 0;
      drawWaveform(state.waveformPeaks, state.waveformProgress);
    });
    audioPlayer.addEventListener("ended", () => {
      state.isPlaying = false;
      state.waveformProgress = 0;
      $("main-play-svg").innerHTML = '<path d="M8 5v14l11-7z"/>';
      drawWaveform(state.waveformPeaks, 0);
    });

    // Close modal on Escape
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeHistoryModal();
        toggleMobileSidebar(false);
      }
    });
  }

  window.addEventListener("DOMContentLoaded", init);
})();
