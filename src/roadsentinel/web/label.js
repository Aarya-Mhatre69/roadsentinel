// Label a plate test set by eye. No model reading is ever shown here.
const HEADERS = { "X-RoadSentinel": "1", "Content-Type": "application/json" };
const $ = (id) => document.getElementById(id);
let data = null, index = 0;

async function api(path, options) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail || `request failed (${response.status})`);
  return body;
}

function banner(text) { $("banner").textContent = text; $("banner").hidden = !text; }

async function start() {
  const { sets } = await api("/api/testsets");
  if (!sets.length) {
    banner("No test set yet. Make one with: python -m roadsentinel.plate_testset prepare --name NAME --result CLIP=RESULT_FOLDER");
    return;
  }
  $("set").innerHTML = sets.map((s) => `<option>${s}</option>`).join("");
  const wanted = new URLSearchParams(location.search).get("set");
  if (sets.includes(wanted)) $("set").value = wanted;
  await open($("set").value);
}

async function open(name) {
  data = await api(`/api/testsets/${encodeURIComponent(name)}`);
  index = firstUnlabelled(0);
  $("card").hidden = false;
  show();
}

function firstUnlabelled(from) {
  const n = data.items.length;
  for (let k = 0; k < n; k++) {
    const i = (from + k) % n;
    if (!data.labels[data.items[i].id]) return i;
  }
  return Math.min(from, n - 1);
}

function show() {
  const item = data.items[index];
  const label = data.labels[item.id];
  $("item").textContent = `Vehicle ${index + 1} of ${data.items.length}`;
  $("state").className = "state " + (label ? label.status : "");
  $("state").textContent = label ? (label.status === "read" ? label.plate : "CAN'T READ") : "NOT LABELLED";
  $("crops").innerHTML = "";
  for (const crop of item.crops) {
    const figure = document.createElement("figure");
    const img = document.createElement("img");
    img.src = `/api/testsets/${encodeURIComponent(data.name)}/crops/${encodeURIComponent(crop)}`;
    img.alt = "Plate picture";
    img.addEventListener("click", () => figure.classList.toggle("big"));
    figure.append(img);
    $("crops").append(figure);
  }
  $("plate").value = label && label.status === "read" ? label.plate : "";
  $("note").textContent = "";
  const done = Object.keys(data.labels).length;
  $("count").textContent = `${done} of ${data.items.length} labelled`;
  $("bar").style.width = `${(100 * done) / data.items.length}%`;
  $("grid").innerHTML = "";
  data.items.forEach((it, i) => {
    const b = document.createElement("button");
    const l = data.labels[it.id];
    b.type = "button";
    b.textContent = i + 1;
    b.className = [l ? l.status : "", i === index ? "current" : ""].join(" ");
    b.title = l ? (l.status === "read" ? l.plate : "can't read") : "not labelled";
    b.addEventListener("click", () => { index = i; show(); });
    $("grid").append(b);
  });
  $("plate").focus();
}

async function save(status) {
  const item = data.items[index];
  const plate = $("plate").value.replace(/[\s-]/g, "").toUpperCase();
  try {
    const label = await api(`/api/testsets/${encodeURIComponent(data.name)}/labels/${item.id}`, {
      method: "PUT", headers: HEADERS, body: JSON.stringify({ status, plate }),
    });
    if (status === "clear") delete data.labels[item.id]; else data.labels[item.id] = label;
    if (status !== "clear") index = firstUnlabelled(index + 1);
    show();
  } catch (error) {
    $("note").textContent = error.message;
  }
}

$("form").addEventListener("submit", (e) => { e.preventDefault(); save("read"); });
$("unreadable").addEventListener("click", () => save("unreadable"));
$("clear").addEventListener("click", () => save("clear"));
$("prev").addEventListener("click", () => { index = Math.max(0, index - 1); show(); });
$("next").addEventListener("click", () => { index = firstUnlabelled(index + 1); show(); });
$("set").addEventListener("change", () => open($("set").value));
document.addEventListener("keydown", (e) => {
  if (e.ctrlKey && e.key.toLowerCase() === "u") { e.preventDefault(); save("unreadable"); }
});
start().catch((error) => banner(error.message));
