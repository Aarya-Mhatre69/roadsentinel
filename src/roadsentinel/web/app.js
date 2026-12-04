// The workspace. All text goes through textContent, so data is never parsed as HTML.
const HEADERS = { "X-RoadSentinel": "1" };
const TYPES = { motorcycle: "Two-wheeler", bicycle: "Bicycle", car: "Car", auto_rickshaw: "Auto-rickshaw",
  bus: "Bus", truck: "Truck" };
const STATUS = {
  confirmed: ["Confirmed", "ok"], unsure: ["Unsure", "warn"], unreadable: ["Unreadable", "mute"],
  not_found: ["No plate found", "mute"], no_reader: ["Not read", "mute"],
};

function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === null || value === undefined || value === false) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "class") node.className = value;
    else node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

const $ = (id) => document.getElementById(id);
const clock = (s) => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;
const percent = (v) => `${Math.round(v * 100)}%`;
const typeName = (t) => TYPES[t] || t;
const plateStatus = (v) => v.plate?.status || "no_reader";

let state = { videos: [], ready: false, plates_ready: false };
let selected = new URLSearchParams(location.search).get("video"); // null means "new analysis"
let shown = "";
let timer = null;

function banner(message) {
  $("banner").hidden = !message;
  $("banner").textContent = message || "";
}

function select(id) {
  selected = id;
  history.replaceState(null, "", id ? `/app?video=${id}` : "/app");
  renderRail();
  render();
}

function jobText(job) {
  if (job.state === "queued") return "Waiting";
  if (job.state === "failed") return "Failed";
  if (job.state === "done") return "Done";
  return job.plates_read ? "Reading plates" : "Finding vehicles";
}

function renderRail() {
  $("videos").replaceChildren(...(state.videos.length ? state.videos.map((job) =>
    h("button", { type: "button", class: "video-item", "aria-current": String(job.id === selected),
      onclick: () => select(job.id) },
    h("span", { class: "name" }, job.name),
    h("span", { class: `dot ${job.state}` }, jobText(job))))
    : [h("p", { class: "rail-empty" }, "Nothing analysed yet.")]));
}

async function refresh() {
  clearTimeout(timer);
  try {
    const response = await fetch("/api/videos");
    if (!response.ok) throw new Error(response.statusText);
    state = await response.json();
    if (selected && !state.videos.some((v) => v.id === selected)) selected = null;
    renderRail();
    await render();
  } catch {
    banner("Cannot reach the local server. Start it with: python run.py");
  }
  const busy = state.videos.some((v) => v.state === "queued" || v.state === "running");
  timer = setTimeout(refresh, busy ? 1000 : 8000);
}

// ---------- new analysis ----------
function uploadView() {
  const file = h("input", { type: "file", id: "file", accept: ".mp4,.webm,.mov,.avi,.mkv,.ogg,.ogv,video/*", class: "sr" });
  const chosen = h("p", { class: "chosen" }, "MP4, MOV, WebM, AVI or MKV, up to 500 MB");
  const submit = h("button", { type: "submit", class: "primary", disabled: true }, "Analyse video");
  const drop = h("label", { class: "drop", for: "file" },
    h("span", { class: "drop-icon", "aria-hidden": "true" }, "↑"),
    h("strong", {}, "Drop a road video here"), h("span", { class: "or" }, "or click to choose"), chosen);
  const sync = () => {
    const picked = file.files[0];
    chosen.textContent = picked ? `${picked.name} (${(picked.size / 1e6).toFixed(1)} MB)` : chosen.textContent;
    submit.disabled = !(picked && state.ready);
  };
  file.addEventListener("change", sync);
  for (const name of ["dragenter", "dragover"]) {
    drop.addEventListener(name, (e) => { e.preventDefault(); drop.classList.add("over"); });
  }
  for (const name of ["dragleave", "drop"]) {
    drop.addEventListener(name, (e) => { e.preventDefault(); drop.classList.remove("over"); });
  }
  drop.addEventListener("drop", (e) => {
    if (e.dataTransfer.files.length) { file.files = e.dataTransfer.files; sync(); }
  });

  const form = h("form", { class: "upload-card", onsubmit: async (event) => {
    event.preventDefault();
    banner("");
    const body = new FormData();
    body.append("file", file.files[0]);
    body.append("stride", "0");
    submit.disabled = true;
    submit.textContent = "Uploading…";
    try {
      const response = await fetch("/api/videos", { method: "POST", headers: HEADERS, body });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "The upload was not accepted.");
      select(data.id);
      refresh();
    } catch (error) {
      banner(`Upload failed: ${error.message}. Check that your disk has free space.`);
      submit.disabled = false;
      submit.textContent = "Analyse video";
    }
  } }, file, drop, submit);

  return [
    h("header", { class: "head" }, h("div", {}, h("h1", {}, "New analysis"),
      h("p", {}, "Upload a clip and get one record for each vehicle, with its plate when it can be read."))),
    state.ready ? null : h("div", { class: "notice bad" }, state.unavailable || "No vehicle model is installed."),
    state.plates_ready ? null : h("div", { class: "notice warn" }, h("strong", {}, "Plate reading is off. "),
      state.plates_unavailable || ""),
    form,
    h("ol", { class: "how" },
      h("li", {}, h("b", {}, "1"), h("strong", {}, "Vehicles are found and followed"), h("span", {}, "People are ignored.")),
      h("li", {}, h("b", {}, "2"), h("strong", {}, "Plates are read across frames"), h("span", {}, "Readings vote on each character.")),
      h("li", {}, h("b", {}, "3"), h("strong", {}, "You check the vehicle list"), h("span", {}, "Open any record or export CSV."))),
    h("p", { class: "tip" }, "For the best chance of a reading: hold the camera still, film in good light, and make sure plates look sharp and large in the original video. On this kind of laptop, analysis is many times slower than the video."),
  ];
}

// ---------- progress ----------
function progressView(job) {
  const reading = Boolean(job.plates_read);
  const share = reading ? job.plates_read[0] / Math.max(1, job.plates_read[1])
    : job.reported_frames ? Math.min(0.99, job.progress_frame / job.reported_frames) : 0;
  const bar = h("i");
  bar.style.width = percent(share);
  const step = (label, done, active) => h("li", { class: done ? "done" : active ? "active" : "" }, label);
  return [
    head(job, []),
    job.state === "failed"
      ? h("div", { class: "notice bad" }, h("strong", {}, "Analysis failed. "), job.error || "")
      : h("section", { class: "progress-card" },
        h("p", { class: "big" }, job.state === "queued" ? "Waiting to start" : percent(share)),
        h("p", {}, reading ? `Reading plates: vehicle ${job.plates_read[0]} of ${job.plates_read[1]}`
          : `Finding vehicles: frame ${job.progress_frame} of about ${job.reported_frames || "?"}`),
        h("div", { class: "bar", role: "progressbar", "aria-valuemin": "0", "aria-valuemax": "100",
          "aria-valuenow": String(Math.round(share * 100)) }, bar),
        h("ol", { class: "stages" }, step("Upload", true), step("Find vehicles", reading, !reading),
          state.plates_ready ? step("Read plates", false, reading) : null, step("Vehicle list", false)),
        h("p", { class: "muted" }, "Keep the server window open. You can leave this page and come back.")),
  ];
}

async function remove(job) {
  if (!confirm(`Delete "${job.name}" and its results from this computer? This cannot be undone.`)) return;
  const response = await fetch(`/api/videos/${job.id}`, { method: "DELETE", headers: HEADERS });
  if (!response.ok) return banner("Could not delete that video.");
  shown = "";
  select(null);
  refresh();
}

function head(job, actions, meta) {
  return h("header", { class: "head" },
    h("div", { class: "title" }, h("h1", {}, job.name), meta ? h("p", {}, meta) : null),
    h("div", { class: "head-actions" }, actions,
      h("button", { type: "button", class: "ghost danger", onclick: () => remove(job) },
        job.state === "queued" || job.state === "running" ? "Cancel" : "Delete")));
}

// ---------- results ----------
function plateGraphic(plate, large) {
  if (!plate?.text) return h("span", { class: `plate none${large ? " large" : ""}` }, "not read");
  // In an unsure reading, weak characters must not look like an answer.
  const characters = [...plate.text].map((c, i) =>
    h("span", { class: plate.positions[i] < 0.7 ? "weak" : "" },
      plate.status === "unsure" && plate.positions[i] < 0.7 ? "?" : c));
  return h("span", { class: `plate ${plate.status}${large ? " large" : ""}` }, characters);
}

const chip = (status) => h("span", { class: `chip ${STATUS[status][1]}` }, STATUS[status][0]);

function player(job, result) {
  const video = h("video", { src: `/api/videos/${job.id}/file`, controls: true, muted: true, playsinline: true, preload: "auto" });
  const canvas = h("canvas", { width: result.width, height: result.height, "aria-hidden": "true" });
  const stage = h("div", { class: "stage" }, video, canvas);
  const context = canvas.getContext("2d");
  const reach = result.nominal_fps ? (result.stride + 0.5) / result.nominal_fps : 0.15;
  let focus = null;

  function draw() {
    context.clearRect(0, 0, canvas.width, canvas.height);
    const now = video.currentTime;
    let low = 0, high = result.timeline.length - 1, found = null;
    while (low <= high) {
      const middle = (low + high) >> 1;
      if (result.timeline[middle].t <= now + 0.001) { found = result.timeline[middle]; low = middle + 1; }
      else high = middle - 1;
    }
    if (!found || now - found.t > reach) return;
    const unit = Math.max(result.width, result.height) / 900;
    context.font = `700 ${14 * unit}px Bahnschrift, sans-serif`;
    for (const [id, x1, y1, x2, y2] of found.boxes) {
      const on = id === focus;
      context.lineWidth = (on ? 4 : 1.8) * unit;
      context.strokeStyle = on ? "#ffd60a" : "#7f8cff";
      context.strokeRect(x1, y1, x2 - x1, y2 - y1);
      context.fillStyle = on ? "#ffd60a" : "#1013a8";
      context.fillRect(x1, Math.max(0, y1 - 19 * unit), context.measureText(id).width + 10 * unit, 19 * unit);
      context.fillStyle = on ? "#111" : "#fff";
      context.fillText(id, x1 + 5 * unit, Math.max(14 * unit, y1 - 5 * unit));
    }
  }
  function loop() { draw(); if (!video.paused && !video.ended && video.isConnected) requestAnimationFrame(loop); }
  video.addEventListener("play", loop);
  for (const name of ["seeked", "loadeddata", "pause"]) video.addEventListener(name, draw);
  const unplayable = () => stage.replaceWith(h("div", { class: "no-video" },
    "This browser cannot show this video format. The vehicle records and pictures still work."));
  video.addEventListener("error", unplayable);
  video.addEventListener("loadedmetadata", () => { if (!video.videoWidth) unplayable(); });
  return {
    node: stage,
    highlight(id) { focus = id; draw(); },
    seek(time) { video.pause(); video.currentTime = time; stage.scrollIntoView({ block: "nearest", behavior: "smooth" }); },
  };
}

function detail(job, vehicle, video, result) {
  const plate = vehicle.plate;
  const status = plateStatus(vehicle);
  const image = (name) => `/api/videos/${job.id}/images/${name}`;
  const fact = (k, v) => [h("dt", {}, k), h("dd", {}, v)];
  const reasons = plate ? plate.reasons : ["Plate reading was off when this video was analysed."];
  return [
    h("div", { class: "detail-head" }, h("div", {}, h("h2", {}, `Vehicle ${vehicle.id}`), h("p", {}, typeName(vehicle.type))), chip(status)),
    h("a", { class: "snapshot", href: image(vehicle.snapshot), target: "_blank", rel: "noopener" },
      h("img", { src: image(vehicle.snapshot), alt: `Best picture of vehicle ${vehicle.id}` })),
    h("div", { class: "plate-box" }, plateGraphic(plate, true),
      plate?.text ? h("p", {}, `${status === "confirmed" ? "Voted" : "Best guess, not confirmed"} from ${plate.frames_counted} frame${plate.frames_counted === 1 ? "" : "s"}. Score ${percent(plate.confidence)}, not calibrated.`) : null),
    plate?.text ? h("div", { class: "positions", "aria-label": "Confidence for each character" },
      [...plate.text].map((c, i) => {
        const fill = h("i");
        fill.style.height = percent(plate.positions[i]);
        return h("div", { class: plate.positions[i] < 0.7 ? "weak" : "", title: `Character ${i + 1}: ${percent(plate.positions[i])}` },
          h("span", { class: "meter" }, fill), h("b", {}, c), h("small", {}, Math.round(plate.positions[i] * 100)));
      })) : null,
    reasons.length ? h("ul", { class: "reasons" }, reasons.map((r) => h("li", {}, r))) : null,
    plate?.reads?.length ? [h("h3", {}, "What each picture read"),
      h("div", { class: "reads" }, plate.reads.map((read) => h("button", { type: "button", title: "Show this moment in the video",
        onclick: () => { video.seek(read.time); } },
      h("img", { src: image(read.image), alt: `Plate crop read as ${read.text}` }),
      h("b", {}, read.text),
      h("small", {}, `${read.time.toFixed(1)} s · ${read.width} px · ${percent(read.confidence)}${read.counted ? "" : " · not counted"}`))))] : null,
    h("h3", {}, "Description"),
    h("dl", { class: "facts" },
      fact("Type", `${typeName(vehicle.type)} (${percent(vehicle.type_agreement)} of detection weight)`),
      fact("In view", `${clock(vehicle.first_time)} to ${clock(vehicle.last_time)}`),
      fact("Movement in picture", vehicle.movement),
      fact("Largest size", `${vehicle.largest_size[0]} × ${vehicle.largest_size[1]} px of ${result.width} × ${result.height}`),
      fact("Frames seen", String(vehicle.sightings)),
      fact("Widest plate", plate ? (plate.widest ? `${plate.widest} px` : "none found") : "not checked")),
    vehicle.notes.map((n) => h("p", { class: "notice warn" }, n)),
    h("button", { type: "button", class: "primary wide", onclick: () => { video.highlight(vehicle.id); video.seek(vehicle.snapshot_time); } }, "Show in video"),
  ];
}

function resultsView(job, result) {
  const video = player(job, result);
  const counts = result.counts;
  let filter = "all", type = "all", query = "", active = null;
  const list = h("div", { class: "rows" });
  const panel = h("aside", { class: "detail", "aria-label": "Vehicle details" });

  const open = (vehicle) => {
    active = vehicle.id;
    video.highlight(vehicle.id);
    panel.replaceChildren(...detail(job, vehicle, video, result).flat(Infinity).filter(Boolean));
    panel.scrollTop = 0;
    for (const row of list.children) row.setAttribute("aria-current", String(row.dataset.id === active));
  };

  function matches(v) {
    const status = plateStatus(v);
    return (filter === "all" || (filter === "other" ? !["confirmed", "unsure"].includes(status) : status === filter))
      && (type === "all" || v.type === type)
      && (!query || `${v.id} ${v.plate?.text || ""}`.toLowerCase().includes(query));
  }

  function draw() {
    const rank = { confirmed: 0, unsure: 1, unreadable: 2, not_found: 3, no_reader: 4 };
    const area = (v) => v.largest_size[0] * v.largest_size[1];
    const items = result.vehicles.filter(matches)
      .sort((a, b) => rank[plateStatus(a)] - rank[plateStatus(b)] || area(b) - area(a));
    list.replaceChildren(...items.map((v) => h("button", { type: "button", class: "row", "data-id": v.id,
      "aria-current": String(v.id === active), onclick: () => open(v) },
    h("img", { src: `/api/videos/${job.id}/images/${v.snapshot}`, alt: "", loading: "lazy" }),
    h("span", { class: "who" }, h("b", {}, v.id), h("small", {}, typeName(v.type))),
    plateGraphic(v.plate),
    h("span", { class: "when" }, h("span", {}, `${clock(v.first_time)}–${clock(v.last_time)}`), h("small", {}, v.movement)),
    chip(plateStatus(v)))));
    if (!items.length) list.replaceChildren(h("p", { class: "empty" }, result.vehicles.length
      ? "No vehicle matches these filters." : "No vehicle stayed in view long enough to be listed."));
    return items;
  }

  const stat = (label, value, note, key, hot) => h("button", { type: "button", class: `stat${hot ? " hot" : ""}`,
    "aria-pressed": String(filter === key), onclick: (e) => {
      filter = key;
      for (const s of e.currentTarget.parentNode.children) s.setAttribute("aria-pressed", String(s === e.currentTarget));
      draw();
    } }, h("span", {}, label), h("strong", {}, String(value)), h("small", {}, note));
  const unread = counts.plates.unreadable + counts.plates.not_found + counts.plates.no_reader;
  const stats = h("div", { class: "stats" },
    stat("Vehicles listed", counts.vehicles, `${counts.brief_sightings} brief sightings left out`, "all", true),
    stat("Plates confirmed", counts.plates.confirmed, "Enough frames agreed", "confirmed"),
    stat("Unsure", counts.plates.unsure, "A guess to check", "unsure"),
    stat("Not read", unread, result.plate_models ? "Too small, hidden or not found" : "Plate reading was off", "other"));

  const types = h("div", { class: "types", role: "group", "aria-label": "Vehicle type" },
    [["all", "All types", counts.vehicles], ...Object.entries(counts.by_type).map(([k, n]) => [k, typeName(k), n])]
      .map(([key, label, n]) => h("button", { type: "button", "aria-pressed": String(key === type), onclick: (e) => {
        type = key;
        for (const b of e.currentTarget.parentNode.children) b.setAttribute("aria-pressed", String(b === e.currentTarget));
        draw();
      } }, label, h("em", {}, String(n)))));
  const search = h("input", { type: "search", placeholder: "Search plate or vehicle number", "aria-label": "Search" });
  search.addEventListener("input", () => { query = search.value.trim().toLowerCase(); draw(); });

  const meta = `${result.frames_processed} frames checked in ${Math.round(result.seconds_taken)} s · ${result.width} × ${result.height}`;
  const nodes = [
    head(job, h("a", { class: "ghost", href: `/api/videos/${job.id}/vehicles.csv` }, "Export CSV"), meta),
    result.plate_models ? null : h("div", { class: "notice warn" }, h("strong", {}, "Plates were not read. "),
      "Plate models were not installed when this video was analysed."),
    stats,
    h("div", { class: "workspace" },
      h("div", { class: "left" },
        h("section", { class: "panel video-panel" }, video.node),
        h("section", { class: "panel" },
          h("div", { class: "list-head" }, h("h2", {}, "Vehicles"), search), types, list,
          h("p", { class: "muted" }, "One vehicle can appear twice if tracking breaks and its plate is not confirmed. These numbers are not a verified traffic count.")),
        h("details", { class: "panel run" }, h("summary", {}, "Run details"),
          h("dl", { class: "facts" },
            [["Vehicle model", result.detector], ["Plate models", result.plate_models ? result.plate_models.map((m) => m.name).join(", ") : "none"],
              ["Frames", `every ${result.stride === 1 ? "frame" : `${result.stride} frames`}`], ["Video fingerprint", `${job.sha256.slice(0, 16)}… (SHA-256)`]]
              .map(([k, v]) => [h("dt", {}, k), h("dd", {}, v)])))),
      panel),
  ];
  const first = draw()[0];
  if (first) open(first);
  else panel.replaceChildren(h("p", { class: "empty" }, "Choose a vehicle to see its details."));
  return nodes;
}

async function render() {
  const job = state.videos.find((v) => v.id === selected);
  const key = !job ? `new:${state.ready}:${state.plates_ready}`
    : `${job.id}:${job.state}${job.state === "running" ? `:${job.progress_frame}:${job.plates_read}` : ""}`;
  if (key === shown) return;
  const show = (nodes) => $("view").replaceChildren(...nodes.flat(Infinity).filter(Boolean));
  if (!job) { shown = key; return show(uploadView()); }
  if (job.state !== "done") { shown = key; return show(progressView(job)); }
  const response = await fetch(`/api/videos/${job.id}/result`);
  if (selected !== job.id) return;
  shown = key;
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    return show([head(job, []), h("div", { class: "notice warn" }, body.detail || "The result could not be loaded.")]);
  }
  show(resultsView(job, await response.json()));
}

$("new").addEventListener("click", () => { banner(""); shown = ""; select(null); });
refresh();
