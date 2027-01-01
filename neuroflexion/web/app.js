/* NeuroFlexion console.
 *
 * Draws what the running system reports over a WebSocket: 14 EEG traces at any
 * filter stage, the sensorimotor map, the FC5 spectrum, the deviation trace and
 * the decoder trace. It also shows the instructions during guided sessions.
 *
 * Keys   Esc open the hand · Space start a guided session · 1-4 filter stage
 *        + / - gain · P freeze the display · L event log · T light / dark
 */
(() => {
  "use strict";

  const FS = 256;
  const SPAN_S = 10;               // trace window
  const STRIP_S = 24;              // deviation / decoder window
  const N = FS * SPAN_S;
  const CH = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"];
  const POS = {
    AF3: [-0.27, 0.80], AF4: [0.27, 0.80], F7: [-0.71, 0.59], F8: [0.71, 0.59],
    F3: [-0.39, 0.53], F4: [0.39, 0.53], FC5: [-0.65, 0.27], FC6: [0.65, 0.27],
    T7: [-0.92, 0.0], T8: [0.92, 0.0], P7: [-0.75, -0.53], P8: [0.75, -0.53],
    O1: [-0.29, -0.89], O2: [0.29, -0.89],
  };
  const STAGES = {
    raw: { title: "Raw", sub: "As received · electrode offset removed for display", gain: 60 },
    bandpass: { title: "Band-pass", sub: "4th-order Butterworth · 1–40 Hz · causal SOS", gain: 30 },
    notch: { title: "Notch", sub: "1–40 Hz · 60 Hz IIR notch, Q 30", gain: 30 },
    car: { title: "Common average reference", sub: "1–40 Hz Butterworth · 60 Hz notch · CAR", gain: 30 },
  };

  // ------------------------------------------------------------ state ---
  const buf = {};
  for (const s of Object.keys(STAGES)) buf[s] = CH.map(() => new Float32Array(N));
  const dcMean = new Float64Array(14);
  let dcInit = false;
  let head = 0;                    // absolute sample index of the newest sample
  let headAt = performance.now();  // when it arrived
  let stage = "car";
  let gainMul = 1;
  const markers = [];              // {sample, kind, label}
  const hops = [];                 // {sample, p, above, run, state}
  const mons = [];                 // {sample, dev}
  let devCrit = 4.2;
  let psd = null;
  let erd = new Array(14).fill(0);
  let status = null;
  let paused = false;              // freeze the display; the system keeps running underneath
  let theme = matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  document.documentElement.dataset.theme = theme;

  const $ = (id) => document.getElementById(id);
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  let C = {};
  const readColors = () => {
    C = { ink: css("--ink"), ink2: css("--ink-2"), ink3: css("--ink-3"), hair: css("--hair"), hair2: css("--hair-2"),
          trace: css("--trace"), accent: css("--accent"), warm: css("--warm"), card: css("--card"), card2: css("--card-2") };
  };
  readColors();

  // ----------------------------------------------------------- socket ---
  let ws;
  function connect() {
    ws = new WebSocket(`ws://${location.hostname || "localhost"}:${(+location.port || 8765) + 1}`);  // server keeps ws = http + 1
    ws.onmessage = (e) => handle(JSON.parse(e.data));
    ws.onclose = () => { setPill("pill-eeg", false); $("eeg-meta").textContent = "Console stopped"; setTimeout(connect, 1000); };
  }
  connect();

  function handle(m) {
    if (paused && m.type !== "session") return;  // the frozen instant stays on screen
    switch (m.type) {
      case "samples": return onSamples(m);
      case "hop": return onHop(m);
      case "monitor": return onMonitor(m);
      case "psd": psd = m; return;
      case "event": return onEvent(m);
      case "glove": return onGlove(m);
      case "status": return onStatus(m);
      case "metrics": return onMetrics(m);
      case "session": return onSession(m);
    }
  }

  function onSamples(m) {
    const k = m.raw[0].length;
    if (!dcInit) { for (let c = 0; c < 14; c++) dcMean[c] = m.raw[c][0]; dcInit = true; }
    for (const s of Object.keys(STAGES)) {
      const src = m[s];
      for (let c = 0; c < 14; c++) {
        const b = buf[s][c], row = src[c];
        for (let i = 0; i < k; i++) b[(m.sample + i) % N] = row[i];
      }
    }
    for (let c = 0; c < 14; c++) {
      const row = m.raw[c];
      for (let i = 0; i < k; i++) dcMean[c] += (row[i] - dcMean[c]) * 0.002;
    }
    head = m.sample + k;
    headAt = performance.now();
  }

  function onHop(m) {
    hops.push({ sample: m.sample, p: m.p_flex, above: m.above, run: m.run, pred: m.pred, state: m.state,
                bad: m.quality !== "ok" });
    while (hops.length && hops[0].sample < head - STRIP_S * FS * 1.2) hops.shift();
    if (m.p_flex == null) {
      $("p-now").textContent = { artifact: `Artifact ${m.peak_uv.toFixed(0)} µV`, weak: "Weak signal" }[m.quality] || "Settling";
      setState(m.state);
      return;
    }
    $("p-now").textContent = `P(flex) ${m.p_flex.toFixed(2)}`;
    $("lat-pre").textContent = fmtMs(m.lat.preprocess);
    $("lat-inf").textContent = fmtMs(m.lat.inference);
    let s = m.state;
    if (s === "rest" && m.pred === 1 && m.above) s = "intent";
    setState(s);
  }

  function onMonitor(m) {
    mons.push({ sample: m.sample, dev: m.dev });
    while (mons.length && mons[0].sample < head - STRIP_S * FS * 1.2) mons.shift();
    devCrit = m.dev_crit;
    erd = m.erd_pct;
    $("dev-now").textContent = `D ${m.dev.toFixed(2)}`;
    const v = erd[3];
    $("fc5-erd").textContent = `FC5 ${v > 0 ? "+" : ""}${v.toFixed(0)} %`;
  }

  function onEvent(m) {
    if (m.kind === "cue") {
      const name = m.label === "flex" ? "Close" : "Rest";
      markers.push({ sample: m.sample, kind: m.label === "flex" ? "intent" : "cue", label: name });
      logLine(`instruction · ${name.toLowerCase()}`, m.sample);
    } else if (m.kind === "decision") {
      const sc = m.score || {};
      const s = sc.latency_ms != null ? (sc.latency_ms / 1000).toFixed(2) : null;
      markers.push({ sample: m.sample, kind: "decision", label: s ? `Grasp +${s} s` : "Grasp" });
      if (s) $("lat-det").textContent = `${s} s`;
      logLine(`grasp decoded${sc.kind ? ` · ${sc.kind}` : ""}`, m.sample);
    } else if (m.kind === "command") {
      logLine(m.cmd === "F" ? "→ F  close hand" : "→ 0  open hand", m.sample);
      if (m.cmd === "0") setState("rest");
    } else if (m.kind === "signal_lost") {
      dcInit = false;
      $("p-now").textContent = "No signal";
      setState("rest");
      logLine(`signal lost · ${m.why}`, m.sample);
      toast("Signal lost. Hand opened.");
    } else if (m.kind === "end") {
      toast("End of recording");
    }
    while (markers.length && markers[0].sample < head - STRIP_S * FS * 1.3) markers.shift();
  }

  function onGlove(m) {
    if (m.rtt_ms != null) $("lat-rtt").textContent = fmtMs(m.rtt_ms);
    setValves(m.valves);
    setGlove(m.state);
    if (m.text !== "ACK:HEARTBEAT" && m.text !== "hand") logLine(`← ${m.text}`, m.sample);
  }

  function setGlove(state) {
    $("glove-meta").textContent = { connected: "Connected", connecting: "Connecting…", off: "Not connected" }[state] || "Searching…";
    setPill("pill-glove", state !== "off", state !== "connected");
  }

  function onStatus(m) {
    status = m;
    setPill("pill-eeg", true, !m.connected);
    $("eeg-name").textContent = m.source === "live" ? "EPOC X" : "Recording";
    $("eeg-meta").textContent = m.connected ? `${m.source} · ${m.fs} Hz` : "Searching…";
    setGlove(m.glove.state);
    setValves(m.glove.valves);
    $("dec-sub").textContent = `${m.model.name} · 3 s window · 0.5 s hop · τ ${m.model.tau} · N ${m.model.votes}`;
    $("metrics").hidden = m.source === "live" && m.mode !== "test";
  }

  // ------------------------------------------------- guided sessions ---
  const CUES = {
    ready: ["Get ready", ""], flex: ["Close", "Imagine closing your hand. Keep it still."],
    rest: ["Rest", "Let your mind settle. Keep still."], relax: ["Relax", "Blink and move now if you need to."],
    break: ["Break", "Stretch. The next block starts on its own."],
    open: ["Eyes open", "Look at this screen and relax."],
    closed: ["Eyes closed", "Keep them closed until you hear a tone."],
    imagine: ["Close", "Eyes open. Imagine closing your hand, again and again."],
  };
  const TITLES = { check: "Signal check", record: "Training session", test: "Live test" };
  let audio, lastStep = null;
  function tone(hz) {
    if (!audio) return;
    const o = audio.createOscillator(), g = audio.createGain();
    o.frequency.value = hz;
    g.gain.setValueAtTime(0.12, audio.currentTime);
    g.gain.exponentialRampToValueAtTime(0.001, audio.currentTime + 0.35);
    o.connect(g).connect(audio.destination);
    o.start(); o.stop(audio.currentTime + 0.36);
  }
  function onSession(m) {
    const box = $("cue"), bar = $("cue-bar");
    box.hidden = false;
    // In the live test the decoder, hand and deviation trace stay visible around the instruction.
    box.classList.toggle("live", m.mode === "test" && m.state !== "done");
    box.dataset.step = m.step || m.state;
    $("cue-result").hidden = m.state !== "done";
    bar.parentElement.style.visibility = m.state === "running" ? "visible" : "hidden";
    const count = m.mode === "check" ? "" : m.mode === "test" ? ` · ${m.trial} of ${m.total}` : ` · block ${m.block}, trial ${m.trial} of ${m.total}`;
    $("cue-sub").textContent = TITLES[m.mode] + (m.state === "running" ? count : "");
    if (m.state === "waiting") {
      $("cue-text").textContent = "Press Space to start";
      $("cue-foot").textContent = { check: "One minute. You will open and close your eyes, imagine a grasp, then relax.",
        record: `${m.total} trials. When you see Close, imagine closing your hand without moving it.`,
        test: `${m.total} trials, half Close and half Rest. ${status && status.glove.state === "off" ? "The glove is off." : "The glove is live."}` }[m.mode];
    } else if (m.state === "settling") {
      $("cue-text").textContent = "Settling";
      $("cue-foot").textContent = "Sit still while the signal steadies.";
    } else if (m.state === "running") {
      [$("cue-text").textContent, $("cue-foot").textContent] = CUES[m.step];
      bar.getAnimations().forEach((a) => a.cancel());
      bar.animate([{ transform: "scaleX(1)" }, { transform: "scaleX(0)" }], { duration: m.seconds * 1000, fill: "forwards" });
      if (m.mode === "check" && lastStep === "closed") tone(880);
    } else {
      showResult(m);
    }
    lastStep = m.step;
  }
  function showResult(m) {
    const r = m.result || {}, rows = [];
    $("cue-foot").textContent = r.recording ? `Saved to ${r.recording}` : "";
    if (r.aborted) {
      $("cue-text").textContent = "Stopped";
    } else if (m.mode === "check") {
      $("cue-text").textContent = r.passed ? "Signal is good" : "Adjust the headset";
      rows.push(["Alpha, closed / open", `${r.alpha_ratio.toFixed(2)}×`], ["Typical level", `${r.level_uv.toFixed(1)} µV`],
                ["Weak sensors", r.weak_channels.length ? r.weak_channels.join(" ") : "None"],
                ["FC5, imagery vs relax", `${r.mu_beta_change_pct.FC5 > 0 ? "+" : ""}${r.mu_beta_change_pct.FC5} %`]);
    } else if (m.mode === "test" && r.accuracy != null) {
      $("cue-text").textContent = `${r.grasps_detected + r.rests_kept} of ${r.trials} correct`;
      rows.push(["Grasps detected", `${r.grasps_detected} of ${r.grasps}`], ["Rests kept open", `${r.rests_kept} of ${r.rests}`],
                ["95 % interval", `${(r.ci95[0] * 100).toFixed(0)}–${(r.ci95[1] * 100).toFixed(0)} %`],
                ["Onset → decode", r.latency_s != null ? `${r.latency_s.toFixed(2)} s` : "—"]);
    } else {
      $("cue-text").textContent = "Done";
      if (r.trials) rows.push(["Trials recorded", `${r.trials}`]);
    }
    $("cue-result").replaceChildren(...rows.map(([name, value]) => {
      const d = document.createElement("div"), dt = document.createElement("dt"), dd = document.createElement("dd");
      dt.textContent = name; dd.textContent = value; d.append(dt, dd);
      return d;
    }));
  }

  function onMetrics(m) {
    if (m.fa_per_min != null) $("m-fa").textContent = m.fa_per_min.toFixed(2);
    if (m.accuracy == null) return;
    $("m-acc").textContent = `${m.grasps_detected + m.rests_kept} / ${m.trials}`;
    $("m-kappa").textContent = m.kappa.toFixed(2);
    $("m-itr").textContent = `${m.itr.toFixed(1)}`;
  }

  // --------------------------------------------------------------- ui ---
  const fmtMs = (v) => (v == null ? "—" : v < 10 ? `${v.toFixed(1)} ms` : `${v.toFixed(0)} ms`);
  function setPill(id, on, warn) {
    const el = $(id);
    el.classList.toggle("on", !!on && !warn);
    el.classList.toggle("warn", !!on && !!warn);
  }
  let shownState = "rest";
  function setState(s) {
    if (s === shownState) return;
    shownState = s;
    const el = $("state");
    el.dataset.state = s;
    $("state-text").textContent = { rest: "Rest", intent: "Intent", flex: "Flex" }[s];
  }
  function setValves(v) {
    if (!v) return;
    let any = false;
    document.querySelectorAll(".finger").forEach((g) => {
      const on = !!v[g.dataset.f];
      any = any || on;
      g.classList.toggle("on", on);
    });
    $("hand").classList.toggle("closed", any);
  }
  function logLine(text, sample) {
    const li = document.createElement("li");
    const t = document.createElement("b");
    t.textContent = `${(sample / FS).toFixed(2).padStart(8, " ")} s`;
    li.append(t, `  ${text}`);
    const ol = $("log");
    ol.prepend(li);
    while (ol.children.length > 200) ol.lastChild.remove();
  }
  let toastTimer;
  function toast(text) {
    const t = $("toast");
    t.textContent = text;
    t.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => t.classList.remove("show"), 1400);
  }

  // segmented control with a sliding thumb
  const seg = document.querySelector(".segmented");
  const thumb = seg.querySelector(".thumb");
  function placeThumb(btn, animate) {
    thumb.style.transition = animate ? "transform 380ms var(--spring), width 380ms var(--spring)" : "none";
    thumb.style.width = `${btn.offsetWidth}px`;
    thumb.style.transform = `translateX(${btn.offsetLeft - 2}px)`;
  }
  function selectStage(s, animate = true) {
    stage = s;
    seg.querySelectorAll("button").forEach((b) => {
      const on = b.dataset.stage === s;
      b.setAttribute("aria-selected", on);
      if (on) placeThumb(b, animate);
    });
    $("stage-title").textContent = STAGES[s].title;
    $("stage-sub").textContent = STAGES[s].sub;
    updateScale();
  }
  seg.addEventListener("pointerdown", (e) => {
    const b = e.target.closest("button");
    if (b) selectStage(b.dataset.stage);
  });
  const updateScale = () => { $("scale-label").textContent = `±${Math.round(STAGES[stage].gain * gainMul)} µV`; };

  const send = (type) => { if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type })); };
  const GAINS = [0.25, 0.5, 1, 2, 4];
  const KEYS = {
    Escape() { send("release"); toast("Hand open"); },
    " "() { audio = audio || new AudioContext(); send("start"); },
    1() { selectStage("raw"); }, 2() { selectStage("bandpass"); }, 3() { selectStage("notch"); }, 4() { selectStage("car"); },
    "+"() { gainMul = GAINS[Math.max(0, GAINS.indexOf(gainMul) - 1)]; updateScale(); },
    "-"() { gainMul = GAINS[Math.min(GAINS.length - 1, GAINS.indexOf(gainMul) + 1)]; updateScale(); },
    p() { paused = !paused; toast(paused ? "Display frozen" : "Live"); },
    l() { $("drawer").classList.toggle("open"); },
    t() { theme = theme === "dark" ? "light" : "dark"; document.documentElement.dataset.theme = theme; readColors(); },
  };
  KEYS["="] = KEYS["+"];
  document.addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
    const act = KEYS[e.key] || KEYS[e.key.toLowerCase()];
    if (act) { e.preventDefault(); act(); }
  });

  // ---------------------------------------------------------- canvases ---
  const canv = {};
  function fit(id) {
    const el = $(id);
    const dpr = window.devicePixelRatio || 1;
    const r = el.getBoundingClientRect();
    el.width = Math.max(1, Math.round(r.width * dpr));
    el.height = Math.max(1, Math.round(r.height * dpr));
    const ctx = el.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    canv[id] = { el, ctx, w: r.width, h: r.height };
  }
  const fitAll = () => { ["eeg", "head", "psd", "dev", "dec"].forEach(fit); headCache = null; };
  window.addEventListener("resize", fitAll);

  // estimated "now" in samples — smooths 32 Hz frames into 60/120 Hz motion
  const playhead = () => head - 24 + Math.min(48, ((performance.now() - headAt) / 1000) * FS);

  function drawTraces() {
    const { ctx, w, h } = canv.eeg;
    ctx.clearRect(0, 0, w, h);
    const left = 44, right = stage === "raw" ? 70 : 12, top = 6, bottom = 22;
    const pw = w - left - right, ph = h - top - bottom;
    const row = ph / 14;
    const ph0 = playhead();
    const t0 = ph0 - N;
    const gain = STAGES[stage].gain * gainMul;
    // grid: 1 s ticks
    ctx.strokeStyle = C.hair; ctx.lineWidth = 1;
    ctx.fillStyle = C.ink3; ctx.font = "10.5px -apple-system, system-ui"; ctx.textAlign = "center";
    for (let s = Math.max(0, Math.ceil(t0 / FS) * FS); s <= ph0; s += FS) {
      const x = left + ((s - t0) / N) * pw;
      ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top + ph); ctx.stroke();
      ctx.fillText(`${(s / FS).toFixed(0)} s`, x, h - 6);
    }
    // markers
    for (const m of markers) {
      if (m.sample < t0 || m.sample > ph0) continue;
      const x = left + ((m.sample - t0) / N) * pw;
      ctx.strokeStyle = m.kind === "decision" ? C.ink : m.kind === "intent" ? C.accent : C.ink3;
      ctx.lineWidth = m.kind === "decision" ? 1.5 : 1;
      ctx.setLineDash(m.kind === "cue" ? [3, 4] : []);
      ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top + ph); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = ctx.strokeStyle;
      ctx.font = "600 10.5px -apple-system, system-ui";
      const nearEdge = x > left + pw - 130;
      ctx.textAlign = nearEdge ? "right" : "left";
      ctx.fillText(m.label, x + (nearEdge ? -5 : 5), top + 11 + (m.kind === "decision" ? 14 : 0));
      if (m.kind === "intent") {  // instruction interval
        const x2 = left + ((m.sample + 4 * FS - t0) / N) * pw;
        ctx.fillStyle = C.accent; ctx.globalAlpha = 0.06;
        ctx.fillRect(x, top, Math.min(x2, left + pw) - x, ph);
        ctx.globalAlpha = 1;
      }
    }
    // traces
    const b = buf[stage];
    const step = Math.max(1, Math.floor(N / pw / 1.5));
    ctx.lineWidth = 1;
    ctx.lineJoin = "round";
    for (let c = 0; c < 14; c++) {
      const y0 = top + row * (c + 0.5);
      const off = stage === "raw" ? dcMean[c] : 0;
      ctx.fillStyle = c === 3 || c === 10 ? C.ink : C.ink2;
      ctx.font = `${c === 3 || c === 10 ? 600 : 500} 11px -apple-system, system-ui`;
      ctx.textAlign = "left";
      ctx.fillText(CH[c], 8, y0 + 4);
      if (stage === "raw") {
        ctx.fillStyle = C.ink3; ctx.textAlign = "right"; ctx.font = "10.5px -apple-system, system-ui";
        ctx.fillText(`${dcMean[c].toFixed(0)} µV`, w - 6, y0 + 4);
      }
      ctx.strokeStyle = C.trace;
      ctx.beginPath();
      let first = true;
      const start = Math.max(Math.floor(t0), head - N + 1);
      const end = Math.min(Math.floor(ph0), head - 1);
      for (let s = start; s <= end; s += step) {
        const v = b[c][((s % N) + N) % N] - off;
        const x = left + ((s - t0) / N) * pw;
        let y = y0 - (v / gain) * (row * 0.5);
        y = Math.max(y0 - row * 0.95, Math.min(y0 + row * 0.95, y));
        if (first) { ctx.moveTo(x, y); first = false; } else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
  }

  // sensorimotor map: Gaussian-kernel interpolation on a small grid,
  // drawn through an offscreen canvas and clipped to the head disc
  const G = 72;
  let kernel = null, headCache = null;
  function buildKernel() {
    kernel = new Float32Array(G * G * 14);
    const xy = CH.map((c) => POS[c]);
    for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) {
      const x = (i / (G - 1)) * 2.1 - 1.05, y = 1.05 - (j / (G - 1)) * 2.1;
      let sum = 0;
      for (let c = 0; c < 14; c++) {
        const d2 = (x - xy[c][0]) ** 2 + (y - xy[c][1]) ** 2;
        const wgt = Math.exp(-d2 / (2 * 0.055)) + 1e-4;
        kernel[(j * G + i) * 14 + c] = wgt; sum += wgt;
      }
      for (let c = 0; c < 14; c++) kernel[(j * G + i) * 14 + c] /= sum;
    }
  }
  const off = document.createElement("canvas"); off.width = off.height = G;
  const offCtx = off.getContext("2d");
  const smooth = new Float32Array(14);
  function hexRgb(hx) {
    const m = hx.replace("#", "");
    const v = parseInt(m.length === 3 ? m.split("").map((q) => q + q).join("") : m, 16);
    return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
  }
  function drawHead() {
    if (!kernel) buildKernel();
    const { ctx, w, h } = canv.head;
    ctx.clearRect(0, 0, w, h);
    for (let c = 0; c < 14; c++) smooth[c] += ((erd[c] || 0) - smooth[c]) * 0.06;
    const img = offCtx.createImageData(G, G);
    const neg = hexRgb(C.accent), pos = hexRgb(C.warm), base = hexRgb(C.card2);
    for (let p = 0; p < G * G; p++) {
      let v = 0;
      for (let c = 0; c < 14; c++) v += kernel[p * 14 + c] * smooth[c];
      const t = Math.max(-1, Math.min(1, v / 40));
      const tgt = t < 0 ? neg : pos, a = Math.abs(t) ** 0.8;
      img.data[p * 4] = base[0] + (tgt[0] - base[0]) * a;
      img.data[p * 4 + 1] = base[1] + (tgt[1] - base[1]) * a;
      img.data[p * 4 + 2] = base[2] + (tgt[2] - base[2]) * a;
      img.data[p * 4 + 3] = 255;
    }
    offCtx.putImageData(img, 0, 0);
    const R = Math.min(w, h) * 0.40, cx = w / 2, cy = h / 2 + 4;
    ctx.save();
    ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.clip();
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
    ctx.drawImage(off, cx - R * 1.05, cy - R * 1.05, R * 2.1, R * 2.1);
    ctx.restore();
    ctx.strokeStyle = C.ink3; ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(cx - R * 0.09, cy - R * 0.995); ctx.lineTo(cx, cy - R * 1.1); ctx.lineTo(cx + R * 0.09, cy - R * 0.995); ctx.stroke();
    const cq = status ? status.contact : null;
    ctx.font = "500 9.5px -apple-system, system-ui"; ctx.textAlign = "center";
    CH.forEach((name, c) => {
      const x = cx + POS[name][0] * R, y = cy - POS[name][1] * R;
      const q = cq && cq[c] != null ? cq[c] : 100;
      ctx.beginPath(); ctx.arc(x, y, 5.5, 0, Math.PI * 2);
      ctx.fillStyle = C.card; ctx.fill();
      ctx.lineWidth = 1.4;
      ctx.strokeStyle = q >= 85 ? C.ink : q >= 70 ? C.warm : "#ff453a";
      ctx.stroke();
      ctx.fillStyle = name === "FC5" || name === "FC6" ? C.ink : C.ink2;
      ctx.fillText(name, x, y - 9);
    });
    // C3 / C4 reference ticks (not on EPOC X)
    ctx.fillStyle = C.ink3;
    for (const [nm, xx] of [["C3", -0.46], ["C4", 0.46]]) {
      ctx.beginPath(); ctx.arc(cx + xx * R, cy, 1.6, 0, Math.PI * 2); ctx.fill();
      ctx.fillText(nm, cx + xx * R, cy + 12);
    }
  }

  function drawPsd() {
    const { ctx, w, h } = canv.psd;
    ctx.clearRect(0, 0, w, h);
    const l = 34, r = 8, t = 6, b = 20, pw = w - l - r, ph = h - t - b;
    const X = (f) => l + ((f - 1) / 39) * pw;
    const lo = -1.6, hi = 1.6;
    const Y = (p) => t + ph - ((Math.log10(Math.max(p, 1e-3)) - lo) / (hi - lo)) * ph;
    for (const [a, z, name] of [[8, 13, "μ"], [13, 30, "β"]]) {
      ctx.fillStyle = C.ink; ctx.globalAlpha = name === "μ" ? 0.06 : 0.035;
      ctx.fillRect(X(a), t, X(z) - X(a), ph); ctx.globalAlpha = 1;
      ctx.fillStyle = C.ink3; ctx.font = "500 10.5px -apple-system, system-ui"; ctx.textAlign = "center";
      ctx.fillText(name, (X(a) + X(z)) / 2, t + 11);
    }
    ctx.strokeStyle = C.hair; ctx.fillStyle = C.ink3; ctx.font = "10px -apple-system, system-ui";
    for (const f of [1, 10, 20, 30, 40]) { ctx.textAlign = "center"; ctx.fillText(f === 40 ? "40 Hz" : `${f}`, Math.min(X(f), w - 16), h - 5); }
    for (const e of [-1, 0, 1]) {
      ctx.beginPath(); ctx.moveTo(l, Y(10 ** e)); ctx.lineTo(l + pw, Y(10 ** e)); ctx.stroke();
      ctx.textAlign = "right"; ctx.fillText(`10${e === 0 ? "⁰" : e > 0 ? "¹" : "⁻¹"}`, l - 5, Y(10 ** e) + 3);
    }
    if (!psd) return;
    const line = (arr, dash, col, lw) => {
      ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.setLineDash(dash);
      ctx.beginPath(); arr.forEach((p, i) => (i ? ctx.lineTo(X(psd.f[i]), Y(p)) : ctx.moveTo(X(psd.f[i]), Y(p))));
      ctx.stroke(); ctx.setLineDash([]);
    };
    // fill the gap where current power sits below baseline (desynchronisation)
    ctx.fillStyle = C.accent; ctx.globalAlpha = 0.22; ctx.beginPath();
    psd.f.forEach((f, i) => (i ? ctx.lineTo(X(f), Y(Math.min(psd.p[i], psd.base[i]))) : ctx.moveTo(X(f), Y(Math.min(psd.p[i], psd.base[i])))));
    for (let i = psd.f.length - 1; i >= 0; i--) ctx.lineTo(X(psd.f[i]), Y(psd.base[i]));
    ctx.fill(); ctx.globalAlpha = 1;
    line(psd.base, [3, 3], C.ink3, 1.2);
    line(psd.p, [], C.ink, 1.6);
    ctx.fillStyle = C.ink3; ctx.textAlign = "left"; ctx.fillText("µV²/Hz", 2, t + 8);
  }

  function strip(id, series, yMax, opts) {
    const { ctx, w, h } = canv[id];
    ctx.clearRect(0, 0, w, h);
    const l = 34, r = 10, t = 6, b = 18, pw = w - l - r, ph = h - t - b;
    const ph0 = playhead(), t0 = ph0 - STRIP_S * FS;
    const X = (s) => l + ((s - t0) / (STRIP_S * FS)) * pw;
    const Y = (v) => t + ph - (Math.min(v, yMax) / yMax) * ph;
    ctx.strokeStyle = C.hair; ctx.fillStyle = C.ink3; ctx.font = "10px -apple-system, system-ui";
    for (let s = Math.max(0, Math.ceil(t0 / (2 * FS)) * 2 * FS); s <= ph0; s += 2 * FS) {
      ctx.textAlign = "center"; ctx.fillText(`${(s / FS).toFixed(0)}`, X(s), h - 4);
    }
    opts.ticks.forEach((v) => {
      ctx.beginPath(); ctx.moveTo(l, Y(v)); ctx.lineTo(l + pw, Y(v)); ctx.stroke();
      ctx.textAlign = "right"; ctx.fillText(opts.fmt(v), l - 6, Y(v) + 3);
    });
    for (const m of markers) {
      if (m.sample < t0 || m.sample > ph0 || m.kind === "cue") continue;
      ctx.strokeStyle = m.kind === "decision" ? C.ink : C.accent; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(X(m.sample), t); ctx.lineTo(X(m.sample), t + ph); ctx.stroke();
    }
    ctx.save();
    ctx.beginPath(); ctx.rect(l - 1, 0, pw + 5, h); ctx.clip();      // nothing spills over the axis labels
    opts.draw(ctx, X, Y, t0, ph0, l, pw, t, ph);
    ctx.restore();
  }

  function drawDev() {
    strip("dev", mons, 12, {
      ticks: [0, 4, 8, 12], fmt: (v) => `${v}`,
      draw(ctx, X, Y, t0, ph0, l, pw) {
        ctx.strokeStyle = C.ink2; ctx.setLineDash([4, 4]); ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(l, Y(devCrit)); ctx.lineTo(l + pw, Y(devCrit)); ctx.stroke(); ctx.setLineDash([]);
        ctx.fillStyle = C.ink2; ctx.textAlign = "left"; ctx.font = "500 10px -apple-system, system-ui";
        ctx.fillText("χ²₆ 99.7 %", l + 4, Y(devCrit) - 4);
        const pts = mons.filter((m) => m.sample >= t0 - FS && m.sample <= ph0 + 64);
        if (pts.length < 2) return;
        // area above the critical value
        ctx.save();
        ctx.beginPath(); ctx.rect(l, 0, pw, Y(devCrit)); ctx.clip();
        ctx.fillStyle = C.accent; ctx.globalAlpha = 0.35; ctx.beginPath();
        ctx.moveTo(X(pts[0].sample), Y(0));
        pts.forEach((m) => ctx.lineTo(X(m.sample), Y(m.dev)));
        ctx.lineTo(X(pts[pts.length - 1].sample), Y(0)); ctx.fill();
        ctx.restore();
        ctx.strokeStyle = C.ink; ctx.lineWidth = 1.5; ctx.lineJoin = "round";
        ctx.beginPath();
        pts.forEach((m, i) => (i && m.sample - pts[i - 1].sample < FS ? ctx.lineTo(X(m.sample), Y(m.dev))
                                                                     : ctx.moveTo(X(m.sample), Y(m.dev))));
        ctx.stroke();
      },
    });
  }

  function drawDec() {
    const tau = status ? status.model.tau : 0.65;
    strip("dec", hops, 1, {
      ticks: [0, 0.5, 1], fmt: (v) => v.toFixed(1),
      draw(ctx, X, Y, t0, ph0, l, pw, t, ph) {
        // FLEX state band
        let startS = null;
        const pts = hops.filter((m) => m.sample >= t0 - FS && m.sample <= ph0 + 64);
        ctx.fillStyle = C.ink; ctx.globalAlpha = 0.07;
        pts.forEach((m) => {
          if (m.state === "flex" && startS === null) startS = m.sample;
          if (m.state !== "flex" && startS !== null) { ctx.fillRect(X(startS), t, X(m.sample) - X(startS), ph); startS = null; }
        });
        if (startS !== null) ctx.fillRect(X(startS), t, X(ph0) - X(startS), ph);
        ctx.globalAlpha = 1;
        ctx.strokeStyle = C.ink2; ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.moveTo(l, Y(tau)); ctx.lineTo(l + pw, Y(tau)); ctx.stroke(); ctx.setLineDash([]);
        ctx.fillStyle = C.ink2; ctx.textAlign = "left"; ctx.font = "500 10px -apple-system, system-ui";
        ctx.fillText(`τ ${tau.toFixed(2)}`, l + 4, Y(tau) - 4);
        ctx.strokeStyle = C.ink3; ctx.lineWidth = 1;
        ctx.beginPath();
        let pen = false;
        pts.forEach((m, i) => {
          if (m.p == null || (i && m.sample - pts[i - 1].sample > FS)) pen = false;
          if (m.p == null) return;
          if (pen) ctx.lineTo(X(m.sample), Y(m.p)); else { ctx.moveTo(X(m.sample), Y(m.p)); pen = true; }
        });
        ctx.stroke();
        pts.forEach((m) => {
          if (m.p == null) {  // refused by the signal-quality gate
            if (!m.bad) return;
            const x = X(m.sample), y = Y(0.5);
            ctx.strokeStyle = C.warm; ctx.lineWidth = 1.2;
            ctx.beginPath(); ctx.moveTo(x - 3, y - 3); ctx.lineTo(x + 3, y + 3); ctx.moveTo(x + 3, y - 3); ctx.lineTo(x - 3, y + 3); ctx.stroke();
            return;
          }
          const hit = m.pred === 1 && m.above;
          ctx.beginPath(); ctx.arc(X(m.sample), Y(m.p), hit ? 3.6 : 2.4, 0, Math.PI * 2);
          ctx.fillStyle = hit ? C.ink : C.card; ctx.fill();
          ctx.strokeStyle = hit ? C.ink : C.ink3; ctx.lineWidth = 1.2; ctx.stroke();
          if (hit && m.run >= 1) {  // debounce count above the dot
            ctx.fillStyle = C.ink2; ctx.textAlign = "center"; ctx.font = "600 9px -apple-system, system-ui";
            ctx.fillText(`${m.run}`, X(m.sample), Y(m.p) - 7);
          }
        });
      },
    });
  }

  function frame() {
    if (paused) { requestAnimationFrame(frame); return; }
    drawTraces();
    drawHead();
    drawPsd();
    drawDev();
    drawDec();
    requestAnimationFrame(frame);
  }

  requestAnimationFrame(() => {
    fitAll();
    selectStage("car", false);
    frame();
  });
})();
