"use strict";
// The server renders every page (all values escaped there); this script only refreshes the live parts of the queue
// page by fetching the page again, shows chart tooltips, runs the job actions, and loads the log (textContent only).

const ROOT = document.body.dataset.root || "./";
const REFRESH_MS = 10000;
const SOON_MS = 3000;  // the first look again while a machine is being asked ([data-soon])

// Puts fresh content into a live part, without taking away what the viewer is doing there: a part that did not change is left
// alone, one with selected text waits for the next time, and the link or table that had the focus, and how far a table was
// scrolled sideways, are kept.
function swap(part, next) {
  if (next.innerHTML === part.innerHTML) return;
  if (part.querySelector("form[data-part-time][data-typed]")) return; // a limit half typed is not wiped
  const chosen = window.getSelection();
  if (chosen && !chosen.isCollapsed && chosen.containsNode(part, true)) return;
  const name = (e) => e.getAttribute("href") || e.getAttribute("aria-label") || (e.tagName === "SUMMARY" ? e.parentElement.dataset.key : null);
  const focused = part.contains(document.activeElement) ? name(document.activeElement) : null;
  const scrolled = [...part.querySelectorAll(".table-wrap")].map((t) => t.scrollLeft);
  part.replaceChildren(...next.childNodes);
  part.querySelectorAll(".table-wrap").forEach((t, i) => { t.scrollLeft = scrolled[i] || 0; });
  if (focused) [...part.querySelectorAll("a[href], [tabindex][aria-label], summary")].find((e) => name(e) === focused)?.focus({ preventScroll: true });
}

async function refreshLive() {
  const note = document.getElementById("live-note");
  try {
    const reply = await fetch(location.href, { headers: { Accept: "text/html" }, cache: "no-store" });
    if (!reply.ok) throw new Error(String(reply.status));
    const fresh = new DOMParser().parseFromString(await reply.text(), "text/html");
    // new code was installed: only the live parts are swapped below, so the page's own stylesheet would stay the old one
    const sheet = 'link[rel="stylesheet"]';
    if (fresh.querySelector(sheet)?.getAttribute("href") !== document.querySelector(sheet)?.getAttribute("href")) {
      location.reload();
      return;
    }
    // a list the viewer opened (details with data-key) stays open across the swap
    const open = new Set([...document.querySelectorAll("details[data-key][open]")].map((d) => d.dataset.key));
    for (const d of fresh.querySelectorAll("details[data-key]")) d.open = open.has(d.dataset.key);  // before the swap, so an opened row alone is no change
    for (const part of document.querySelectorAll("[data-live]")) {
      const next = fresh.querySelector('[data-live="' + part.dataset.live + '"]');
      if (next) swap(part, next);
    }
    if (note) note.textContent = "Updated " + new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false }) + ", every 10 s";
  } catch (_) {
    if (note) note.textContent = "Could not refresh; retrying in 10 s";
  }
}

function tooltips() {
  let tip = null;
  document.addEventListener("mouseover", (event) => {
    const target = event.target.closest && event.target.closest("[data-tip]");
    if (!target) return;
    const [project, when, value] = target.dataset.tip.split("|");
    tip = tip || Object.assign(document.createElement("div"), { className: "tip", role: "tooltip" });
    const head = document.createElement("b");
    head.textContent = project;
    tip.replaceChildren(head, document.createTextNode(when + ": " + value));
    document.body.append(tip);
  });
  document.addEventListener("mousemove", (event) => {
    if (!tip || !tip.isConnected) return;
    tip.style.left = Math.min(event.clientX + 14, window.innerWidth - tip.offsetWidth - 8) + "px";
    tip.style.top = event.clientY + 14 + "px";
  });
  document.addEventListener("mouseout", (event) => {
    if (tip && event.target.closest && event.target.closest("[data-tip]")) tip.remove();
  });
}

async function loadLog(form) {
  const params = new URLSearchParams();
  const text = form.querySelector("[name=text]").value;
  if (text) params.set("text", text);
  if (form.querySelector("[name=errors]").checked) params.set("errors", "1");
  const out = document.getElementById("log-output");
  try {
    const reply = await fetch(ROOT + "api/job/" + form.dataset.job + "/log?" + params, { headers: { Accept: "application/json" } });
    const body = reply.ok ? (await reply.json()).log : "Could not load the log (HTTP " + reply.status + ").";
    out.textContent = body || "The log is empty" + (text || params.has("errors") ? " for this filter." : " so far.");
    out.scrollTop = out.scrollHeight;
  } catch (_) {
    out.textContent = "Could not load the log.";
  }
}

async function post(job, action, payload) {
  return postJson(ROOT + "api/job/" + job + "/" + action, payload);
}

async function postJson(url, payload) {
  const reply = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify(payload),
  });
  try {
    return await reply.json();
  } catch (_) {
    return { ok: false, output: "unexpected reply (HTTP " + reply.status + ")" };
  }
}

// What ends a pause, as the dialog says it now; null while the choice made is not filled in.
function pauseEnd() {
  const chosen = document.querySelector("#confirm-until input[name=until]:checked");
  const work = document.getElementById("until-done").value.trim();
  const minutes = Number(document.getElementById("until-minutes").value);
  const reason = document.getElementById("until-reason").value.trim();
  if (chosen && chosen.value === "done" && work) return { until_done: work };
  if (chosen && chosen.value === "time" && Number.isInteger(minutes) && minutes > 0) return { until_minutes: minutes };
  if (chosen && chosen.value === "open" && reason) return { open_ended: true, reason: reason };
  return null;
}

function confirmInPage(title, detail, needsLoseProgress, needsEnd = false) {
  const dialog = document.getElementById("confirm");
  document.getElementById("confirm-title").textContent = title;
  document.getElementById("confirm-detail").textContent = detail;
  const box = document.getElementById("confirm-lose");
  const label = document.getElementById("confirm-lose-label");
  box.checked = false;
  label.hidden = !needsLoseProgress;
  const accept = document.getElementById("confirm-yes");
  const until = document.getElementById("confirm-until");
  until.hidden = !needsEnd;
  const judge = () => { accept.disabled = (needsLoseProgress && !box.checked) || (needsEnd && !pauseEnd()); };
  box.onchange = judge;
  until.oninput = (event) => {  // filling a field in chooses its line
    const line = event.target.closest("label").querySelector("input[type=radio]");
    line.checked = true;
    judge();
  };
  judge();
  return new Promise((resolve) => {
    dialog.onclose = () => resolve(dialog.returnValue === "yes" ? { lose: box.checked, end: needsEnd ? pauseEnd() : {} } : null);
    dialog.returnValue = "";
    dialog.showModal();
    document.getElementById("confirm-no").focus();
  });
}

async function act(button) {
  const job = button.dataset.job;
  const action = button.dataset.action;
  const result = document.getElementById("action-result");
  let payload = {};
  if (action === "pause") {
    const preview = await (await fetch(ROOT + "api/job/" + job + "/pause-preview")).json();
    const answer = await confirmInPage("Pause job " + job + "?", preview.output, button.dataset.steady === "1", true);
    if (!answer) return;
    payload = { lose_progress: answer.lose, ...answer.end };
  } else if (action === "kill") {
    if (!(await confirmInPage("Cancel job " + job + "?", "Slurm stops it now. A cancelled job cannot be resumed.", false))) return;
  }
  for (const b of document.querySelectorAll("button[data-action]")) b.disabled = true;
  const done = await post(job, action, payload);
  result.className = "notice " + (done.ok ? "ok" : "err");
  result.textContent = (done.ok ? "Done: " : "Failed: ") + (done.output || done.error || action);
  if (done.ok) setTimeout(() => location.reload(), 1500);
  else for (const b of document.querySelectorAll("button[data-action]")) b.disabled = false;
}

// The admin card for part-time machines: each control leaves one request for the agent, which applies it.
async function partTime(node, action, payload) {
  const result = document.getElementById("part-time-result");
  const done = await postJson(ROOT + "api/part-time/" + encodeURIComponent(node) + "/" + action, payload);
  result.className = "notice " + (done.ok ? "ok" : "err");
  result.textContent = (done.ok ? "Done: " : "Failed: ") + (done.output || done.error || action);
  if (done.ok) setTimeout(() => location.reload(), 3000);
}

function partTimeForm(form) {
  const payload = {};
  for (const input of form.querySelectorAll("input[name]")) {
    if (input.type === "number") {
      if (input.value !== "") payload[input.name] = Number(input.value);
      else if (input.name === "jobs_memory_gb") payload[input.name] = null;
    } else {
      payload[input.name] = input.value || null;
    }
  }
  partTime(form.dataset.node, form.dataset.partTime, payload);
}

// Delegated: the controls sit in a live part, which is replaced while the page is open.
function partTimeControls() {
  document.addEventListener("submit", (event) => {
    const form = event.target.closest("form[data-part-time]");
    if (form === null) return;
    event.preventDefault();
    delete form.dataset.typed;
    partTimeForm(form);
  });
  document.addEventListener("input", (event) => {
    const form = event.target.closest("form[data-part-time]");
    if (form !== null) form.dataset.typed = "1";
  });
  document.addEventListener("change", (event) => {
    const box = event.target.closest("input[data-part-time=switch]");
    if (box !== null) partTime(box.dataset.node, box.checked ? "accept" : "close", {});
  });
  document.addEventListener("click", async (event) => {
    const button = event.target.closest("button[data-part-time=give_back]");
    if (button === null) return;
    const jobs = Number(button.dataset.jobs);
    const detail = "This closes " + button.dataset.title + " and sends back " + jobs + " running job" + (jobs === 1 ? "" : "s")
      + " to the queue; each starts again from its checkpoint elsewhere.";
    if (await confirmInPage("Give " + button.dataset.title + " back?", detail, false)) partTime(button.dataset.node, "give_back", {});
  });
}

// The admins' maintenance banner (D43): each button leaves one request for the site's restart slot, which decides.
async function maintenance(action) {
  const result = document.getElementById("maintenance-result");
  const done = await postJson(ROOT + "api/maintenance/" + action, {});
  result.className = "notice " + (done.ok ? "ok" : "err");
  result.textContent = (done.ok ? "" : "Failed: ") + (done.output || done.error || action);
}

function maintenanceControls() {
  for (const button of document.querySelectorAll("button[data-maintenance]")) {
    button.addEventListener("click", async () => {
      const action = button.dataset.maintenance;
      if (action === "restart_now" && !(await confirmInPage("Restart the machine now?", button.dataset.detail, false))) return;
      maintenance(action);
    });
  }
}

// A wide window has room for the kinds of machine at each service; a link to one machine opens its row.
function openRows() {
  // on a phone what was pressed at the bottom edge opens below the screen
  document.addEventListener("click", (event) => {
    const line = event.target.closest?.("summary");
    if (!line || window.matchMedia("(min-width: 1150px)").matches) return;
    setTimeout(() => {
      const top = line.getBoundingClientRect().top;
      if (line.parentElement.open && top > window.innerHeight * 0.6) line.scrollIntoView({ block: "center" });
    }, 0);
  });
  if (window.matchMedia("(min-width: 641px)").matches) for (const d of document.querySelectorAll("details[data-wide]")) d.open = true;
  const show = () => {
    const wanted = document.getElementById(decodeURIComponent(location.hash.slice(1)));
    for (let d = wanted?.closest("details"); d; d = d.parentElement.closest("details")) d.open = true;
    if (wanted?.matches("details")) wanted.scrollIntoView({ block: "center" });
  };
  show();
  window.addEventListener("hashchange", show);
  // the browser's back button finds the page as it was left
  const kept = ".page details[data-key]";
  const rows = document.querySelectorAll(kept).length ? "open:" + location.pathname + location.search : null;
  if (rows === null) return;
  const [way] = performance.getEntriesByType("navigation");
  const left = JSON.parse(sessionStorage.getItem(rows) || "null");
  if (left && way?.type === "back_forward") {
    for (const d of document.querySelectorAll(kept)) d.open = left.open.includes(d.dataset.key);
    window.scrollTo(0, left.top);
  }
  window.addEventListener("pagehide", () => sessionStorage.setItem(rows, JSON.stringify({
    open: [...document.querySelectorAll(kept)].filter((d) => d.open).map((d) => d.dataset.key), top: window.scrollY })));
}

// A job opened from History leads back there, its filters kept.
function wayBack() {
  const link = document.querySelector("a.back");
  if (!link || !document.referrer) return;
  const from = new URL(document.referrer);
  if (from.origin === location.origin && from.pathname.endsWith("/history")) {
    Object.assign(link, { href: from.href, textContent: "← History" });
    link.addEventListener("click", (event) => {  // as the browser's own Back: what was open is open again, at the same height
      if (history.length <= 1 || event.ctrlKey || event.metaKey || event.shiftKey) return;
      event.preventDefault();
      history.back();
    });
  }
}

function copying() {
  document.addEventListener("click", async (event) => {
    const button = event.target.closest("button[data-copy]");
    if (button === null) return;
    try {
      await navigator.clipboard.writeText(button.dataset.copy);
      button.textContent = "Copied";
    } catch (_) {
      button.textContent = "Select it to copy";
    }
  });
}

// "Show fewer" takes the rows above it away: the line it leaves comes back into sight.
function showFewer() {
  document.addEventListener("click", (event) => {
    const line = event.target.closest(".more-jobs > summary");
    if (line?.parentElement.open) requestAnimationFrame(() => requestAnimationFrame(() => line.scrollIntoView({ block: "center" })));
  });
}

document.addEventListener("DOMContentLoaded", () => {
  showFewer();
  openRows();
  wayBack();
  copying();
  partTimeControls();
  maintenanceControls();
  if (document.querySelector("[data-live]")) setInterval(refreshLive, REFRESH_MS);
  if (document.querySelector("[data-soon]")) setTimeout(refreshLive, SOON_MS);
  if (document.querySelector("[data-tip]")) tooltips();
  const log = document.getElementById("log-viewer");
  if (log) {
    log.addEventListener("change", () => loadLog(log));
    log.addEventListener("submit", (event) => { event.preventDefault(); loadLog(log); });
    loadLog(log);
  }
  for (const button of document.querySelectorAll("button[data-action]")) {
    button.addEventListener("click", () => act(button));
  }
});
