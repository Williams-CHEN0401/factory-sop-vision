"use strict";

const TABS = [["sop", "1　標準流程"], ["videos", "2　影片與標記"], ["train", "3　訓練"], ["check", "4　檢查作業"], ["capture", "現場取樣（NX Witness）"], ["daily", "每日取樣（骨架訓練）"]];
const SKELETON = [[0, 1], [0, 2], [1, 3], [2, 4], [5, 6], [5, 7], [7, 9], [6, 8], [8, 10], [5, 11], [6, 12], [11, 12],
  [11, 13], [13, 15], [12, 14], [14, 16], [9, 17], [10, 18], [15, 19], [16, 20]];
const UNKNOWN = "?";
const VERDICTS = {
  pass: ["✓", "符合標準流程"],
  review: ["！", "有地方需要人工確認"],
  fail: ["✕", "和標準流程不符"],
};

const $ = (selector) => document.querySelector(selector);
let projectId = "";
let state = null; // 目前作業的資料，由伺服器提供
let tab = "sop";
let openVideo = ""; // 正在標記或檢查的影片
let cleanup = () => {}; // 離開畫面時停止播放、移除鍵盤事件
let timer = 0;
let unsaved = false; // 標準流程有還沒儲存的修改
let refreshPage = null; // 背景工作有進度時，只更新需要變動的部分

// ---- 小工具 ----

function h(tag, props = {}, ...children) {
  const element = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith("on")) element.addEventListener(key.slice(2), value);
    else if (key === "class") element.className = value;
    else if (key === "style") Object.assign(element.style, value);
    else if (key in element && typeof value !== "string") element[key] = value;
    else element.setAttribute(key, value === true ? "" : value);
  }
  element.append(...children.flat().filter((child) => child !== null && child !== undefined && child !== false));
  return element;
}

async function api(method, path, body) {
  let response;
  try {
    response = await fetch(path, {
      method,
      headers: { "X-Requested-With": "behavior", ...(body ? { "Content-Type": "application/json" } : {}) },
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw new Error("連不到系統，請確認執行視窗還開著");
  }
  const content = await response.json();
  if (!response.ok) throw Object.assign(new Error(content.error), { status: response.status });
  return content;
}

const videoPath = (id, rest = "") => `/api/projects/${projectId}/videos/${id}${rest}`;

function notify(text) {
  const box = $("#notice");
  box.textContent = text;
  box.classList.add("show");
  clearTimeout(notify.timer);
  notify.timer = setTimeout(() => box.classList.remove("show"), 4500);
}

/** 執行使用者要求的動作，失敗時把原因顯示出來。 */
async function attempt(action) {
  try {
    return await action();
  } catch (error) {
    notify(error.message);
    return undefined;
  }
}

function ask({ title, text, field, value = "", confirm = "確定", danger = false }) {
  return new Promise((resolve) => {
    const dialog = $("#dialog");
    const input = field && h("input", { type: "text", value, maxlength: "60", "aria-label": field });
    let answer = null;
    dialog.replaceChildren(h("form", {
      onsubmit: (event) => {
        event.preventDefault();
        answer = input ? input.value : true;
        dialog.close();
      },
    },
    h("h2", {}, title), text && h("p", {}, text), input,
    h("div", { class: "actions" },
      h("button", { type: "button", onclick: () => dialog.close() }, "取消"),
      h("button", { type: "submit", class: danger ? "danger" : "primary" }, confirm))));
    dialog.onclose = () => resolve(answer);
    dialog.showModal();
  });
}

function clock(seconds) {
  const whole = Math.max(0, seconds);
  return `${Math.floor(whole / 60)}:${String(Math.floor(whole % 60)).padStart(2, "0")}`;
}
const exact = (seconds) => `${clock(seconds)}.${Math.floor((seconds % 1) * 10)}`;
const percent = (value) => `${Math.round(value * 100)}%`;
const stepName = (id) => state.steps.find((step) => step.id === id)?.name ?? "（已刪除的步驟）";

// ---- 載入與切換 ----

async function loadProjects(selected) {
  const projects = await api("GET", "/api/projects");
  $("#project").replaceChildren(...projects.map((item) => h("option", { value: item.id }, item.name)));
  $("#project").disabled = !projects.length;
  projectId = projects.some((item) => item.id === selected) ? selected : projects[0]?.id ?? "";
  $("#project").value = projectId;
  if (projectId) sessionStorage.setItem("project", projectId);
  await reload();
  render();
}

async function reload() {
  state = projectId ? await api("GET", `/api/projects/${projectId}`) : null;
  clearTimeout(timer);
  const busy = state && (state.videos.some((video) => ["queued", "processing"].includes(video.status))
    || ["queued", "running"].includes(state.training?.status) || state.incoming);
  if (busy) timer = setTimeout(poll, 1500);
}

async function poll() {
  const before = projectId;
  try {
    await reload();
  } catch {
    timer = setTimeout(poll, 5000);
    return;
  }
  if (before === projectId && refreshPage) refreshPage();
}

async function mayLeave() {
  if (!unsaved) return true;
  return ask({ title: "修改還沒儲存", text: "離開後，這次的修改會消失。", confirm: "不儲存，直接離開", danger: true });
}

async function go(name, video = "") {
  if (!await mayLeave()) return;
  tab = name;
  openVideo = video;
  render();
  window.scrollTo(0, 0);
}

function render() {
  cleanup();
  cleanup = () => {};
  unsaved = false;
  refreshPage = null;
  // 每日取樣是給骨架模型用的，不屬於任何作業，所以沒有作業時也能用。
  $("#tabs").replaceChildren(...TABS.filter(([key]) => state || key === "daily").map(([key, label]) =>
    h("button", { type: "button", role: "tab", "aria-selected": String(key === tab), onclick: () => go(key) }, label)));
  const main = $("#main");
  if (tab === "daily") {
    dailyPage(main);
    return;
  }
  if (!state) {
    main.replaceChildren(h("section", { class: "panel empty" },
      h("h2", {}, "先建立一個作業"),
      h("p", { class: "muted" }, "一個作業對應一套標準流程，例如「監視器安裝」。之後客戶工廠的流程另外建立一個，影片和模型不會混在一起。"),
      h("button", { type: "button", class: "primary", onclick: newProject }, "新增作業")));
    return;
  }
  const video = state.videos.find((item) => item.id === openVideo);
  if (tab === "sop") sopPage(main);
  else if (tab === "train") trainPage(main);
  else if (tab === "capture") capturePage(main);
  else if (tab === "videos") video ? labelPage(main, video) : videosPage(main);
  else video ? resultPage(main, video) : checkPage(main);
}

async function newProject() {
  if (!await mayLeave()) return;
  const name = await ask({ title: "新增作業", field: "作業名稱", confirm: "建立" });
  if (name === null) return;
  await attempt(async () => {
    const created = await api("POST", "/api/projects", { name });
    tab = "sop";
    openVideo = "";
    await loadProjects(created.id);
  });
}

// ---- 1 標準流程 ----

function newStep(values = {}) {
  const id = `s${Array.from(crypto.getRandomValues(new Uint8Array(7)), (byte) => (byte % 36).toString(36)).join("")}`;
  return { id, name: "", kind: "step", min_seconds: null, max_seconds: null, swap_group: "", optional: false, ...values };
}

/** 從 Excel、Word 或純文字貼上。欄位順序：名稱、最短秒、最長秒、對調代號、可省略。 */
function parsePasted(text) {
  const rows = text.split(/\r?\n/).map((line) => line.split("\t").map((cell) => cell.trim())).filter((cells) => cells.some(Boolean));
  if (rows.length && rows[0].some((cell) => /^(步驟|步驟名稱|名稱|項次|序號|編號|工序|作業內容|作業步驟|No\.?)$/i.test(cell))) rows.shift();
  const seconds = (cell) => (/^\d+(\.\d+)?/.test(cell ?? "") ? parseFloat(cell) : null);
  return rows.map((cells) => {
    if (/^\d+$/.test(cells[0]) && cells[1]) cells.shift();
    const name = cells[0].replace(/^\s*(?:步驟\s*)?[（(]?(?:\d+|[一二三四五六七八九十]+)\s*[.、)）:：．]\s*/, "");
    return name && newStep({
      name: name.slice(0, 60), min_seconds: seconds(cells[1]), max_seconds: seconds(cells[2]),
      swap_group: (cells[3] ?? "").slice(0, 10), optional: /^(是|v|y|✓|可)/i.test(cells[4] ?? ""),
    });
  }).filter(Boolean);
}

function sopPage(main) {
  let steps = state.steps.map((step) => ({ ...step }));
  const body = h("tbody");
  const saveButton = h("button", { type: "button", class: "primary", disabled: true, onclick: save }, "儲存");
  const changed = () => { saveButton.disabled = false; unsaved = true; };

  function draw() {
    let number = 0;
    body.replaceChildren(...steps.map((step, index) => {
      const abnormal = step.kind === "abnormal";
      const field = (key, props) => h("input", {
        type: "text", value: step[key] === null ? "" : String(step[key]), disabled: abnormal && key !== "name",
        oninput: (event) => { step[key] = event.target.value; changed(); }, ...props,
      });
      const move = (offset, label, icon) => h("button", {
        type: "button", class: "plain", "aria-label": label, disabled: !steps[index + offset],
        onclick: () => { steps.splice(index + offset, 0, ...steps.splice(index, 1)); draw(); changed(); },
      }, icon);
      return h("tr", {},
        h("td", { class: "num muted" }, abnormal ? "" : String(++number)),
        h("td", {}, field("name", { maxlength: "60", "aria-label": "步驟名稱" })),
        h("td", {}, h("select", {
          "aria-label": "種類",
          onchange: (event) => { step.kind = event.target.value; draw(); changed(); },
        }, h("option", { value: "step", selected: !abnormal }, "流程步驟"), h("option", { value: "abnormal", selected: abnormal }, "異常動作"))),
        h("td", {}, field("min_seconds", { class: "seconds", inputmode: "decimal", "aria-label": "最短秒數" })),
        h("td", {}, field("max_seconds", { class: "seconds", inputmode: "decimal", "aria-label": "最長秒數" })),
        h("td", {}, field("swap_group", { class: "group", maxlength: "10", "aria-label": "可對調代號" })),
        h("td", {}, h("input", {
          type: "checkbox", checked: step.optional, disabled: abnormal, "aria-label": "可省略",
          onchange: (event) => { step.optional = event.target.checked; changed(); },
        })),
        h("td", { class: "actions" }, move(-1, "上移", "↑"), move(1, "下移", "↓"),
          h("button", { type: "button", class: "plain danger", onclick: () => { steps.splice(index, 1); draw(); changed(); } }, "刪除")));
    }));
    if (!steps.length) body.append(h("tr", {}, h("td", { colspan: "8", class: "muted" }, "還沒有步驟。可以逐一新增，或從 Excel、Word 整批貼上。")));
  }

  async function save() {
    await attempt(async () => {
      await api("PUT", `/api/projects/${projectId}/steps`, { steps });
      await reload();
      steps = state.steps.map((step) => ({ ...step }));
      draw();
      saveButton.disabled = true;
      unsaved = false;
      notify("標準流程已儲存");
    });
  }

  const pasted = h("textarea", { "aria-label": "貼上標準流程", placeholder: "剝除外被\t5\t20\n整理線序\t10\t40\n壓接水晶頭\t5\t30" });
  draw();
  main.replaceChildren(
    h("div", { class: "head" },
      h("div", {}, h("h2", {}, "標準流程"), h("p", { class: "muted" }, "依正確順序排列。每個步驟要在畫面上看得出差別；看不出差別的動作請合併成同一步。")),
      h("div", { class: "actions" },
        h("button", { type: "button", onclick: () => { steps.push(newStep()); draw(); changed(); body.querySelector("tr:last-child input").focus(); } }, "新增步驟"),
        saveButton)),
    h("section", { class: "panel scroll" }, h("table", { class: "sop" },
      h("thead", {}, h("tr", {}, ...["", "步驟名稱", "種類", "最短秒", "最長秒", "可對調", "可省略", ""].map((text) => h("th", {}, text)))), body)),
    h("div", { class: "note muted small" },
      h("p", {}, "可對調：相鄰的步驟填相同代號（例如都填 A），先做哪一個都算對。"),
      h("p", {}, "異常動作：流程以外、出現就要提醒的動作，例如徒手拔線。影片裡要有這種動作的示範，系統才學得會。")),
    h("details", { class: "panel" },
      h("summary", {}, "從 Excel 或 Word 整批貼上"),
      h("p", { class: "muted small" }, "一行一個步驟。從 Excel 複製時，欄位依序是：步驟名稱、最短秒、最長秒、可對調代號、可省略。只有名稱也可以。"),
      pasted,
      h("div", { class: "actions" }, h("button", {
        type: "button",
        onclick: () => {
          const added = parsePasted(pasted.value);
          if (!added.length) return notify("沒有讀到任何步驟");
          steps.push(...added);
          pasted.value = "";
          draw();
          changed();
          return notify(`已加入 ${added.length} 個步驟，確認後請按儲存`);
        },
      }, "加到流程最後"))));
}

// ---- 2 影片清單 ----

function videoStatus(video) {
  if (video.status === "error") return h("span", { class: "tag bad", "data-icon": "✕" }, video.error);
  const labels = video.done ? h("span", { class: "tag good", "data-icon": "✓" }, `標記完成（${video.labels} 段）`)
    : h("span", { class: "muted" }, video.labels ? `標記到一半（${video.labels} 段）` : "尚未標記");
  if (video.status === "ready") return labels;
  const work = video.progress === undefined ? "等待處理" : `處理中 ${percent(video.progress)}`;
  return [labels, h("div", { class: "muted small num" }, work)];
}

function videosPage(main) {
  const person = h("input", { type: "text", maxlength: "20", placeholder: "例如 op1", "aria-label": "作業員代號" });
  const picker = h("input", { type: "file", multiple: true, accept: "video/*,.mkv,.avi,.ts,.mts,.m2ts,.asf", hidden: true, onchange: () => { upload([...picker.files]); picker.value = ""; } });
  const uploading = h("div", { class: "wide", hidden: true });
  const body = h("tbody");

  function send(file) {
    return new Promise((resolve, reject) => {
      const request = new XMLHttpRequest();
      const query = new URLSearchParams({ name: file.name, person: person.value.trim() });
      request.open("POST", `/api/projects/${projectId}/videos?${query}`);
      request.setRequestHeader("X-Requested-With", "behavior");
      request.upload.onprogress = (event) => uploading.replaceChildren(`上傳中：${file.name}`, h("progress", { value: event.loaded, max: event.total }));
      request.onload = () => (request.status === 200 ? resolve() : reject(new Error(`${file.name}：${JSON.parse(request.responseText).error}`)));
      request.onerror = () => reject(new Error(`${file.name}：上傳中斷`));
      request.send(file);
    });
  }

  async function upload(files) {
    uploading.hidden = false;
    for (const file of files) await attempt(() => send(file));
    uploading.hidden = true;
    await attempt(reload);
    if (tab === "videos" && !openVideo) draw();
  }

  async function remove(video) {
    const text = `影片、標記和分析結果都會永久刪除，不能復原。${video.done ? "已訓練好的模型不受影響，但下次訓練就不會用到它。" : ""}`;
    if (!await ask({ title: `刪除「${video.title}」？`, text, confirm: "永久刪除", danger: true })) return;
    await attempt(async () => { await api("DELETE", videoPath(video.id)); await reload(); draw(); });
  }

  async function rename(video) {
    const value = await ask({ title: "作業員代號", text: "用代號區分不同的人，不要填姓名或工號。", field: "作業員代號", value: video.person, confirm: "儲存" });
    if (value === null) return;
    await attempt(async () => { await api("PUT", videoPath(video.id), { person: value }); await reload(); draw(); });
  }

  function draw() {
    body.replaceChildren(...state.videos.map((video) => h("tr", {},
      h("td", {}, video.title, video.note && h("div", { class: "small" }, h("span", { class: "tag", "data-icon": "！" }, video.note))),
      h("td", {}, h("button", { type: "button", class: "plain", onclick: () => rename(video) }, video.person || "填寫")),
      h("td", { class: "num" }, video.duration ? clock(video.duration) : ""),
      h("td", {}, videoStatus(video)),
      h("td", { class: "actions" },
        video.playable && h("button", { type: "button", onclick: () => go("videos", video.id) }, "標記步驟"),
        video.status === "error" && h("button", { type: "button", onclick: () => attempt(async () => { await api("POST", videoPath(video.id, "/retry"), {}); await reload(); draw(); }) }, "再試一次"),
        h("button", { type: "button", class: "plain danger", disabled: video.status === "processing", onclick: () => remove(video) }, "刪除")))));
    if (!state.videos.length) body.append(h("tr", {}, h("td", { colspan: "5", class: "muted" }, "還沒有影片。")));
    if (state.incoming) body.append(h("tr", {}, h("td", { colspan: "5", class: "muted" }, `還有 ${state.incoming} 段現場取樣正在下載，完成後會出現在這裡。`)));
  }

  const drop = h("section", {
    class: "drop panel",
    ondragover: (event) => { event.preventDefault(); drop.classList.add("over"); },
    ondragleave: () => drop.classList.remove("over"),
    ondrop: (event) => { event.preventDefault(); drop.classList.remove("over"); upload([...event.dataTransfer.files]); },
  },
  h("div", {}, h("h3", {}, "把影片拖到這裡"), h("p", { class: "muted small" }, "一段影片拍一次完整作業，從第一步到最後一步。可以一次選多段。")),
  h("div", { class: "actions" }, h("label", { class: "small" }, "這批影片的作業員代號（選填）"), person,
    h("button", { type: "button", class: "primary", onclick: () => picker.click() }, "選擇影片"), picker,
    h("button", { type: "button", onclick: () => go("capture") }, "從 NX Witness 取樣")));

  draw();
  refreshPage = draw;
  main.replaceChildren(
    h("div", { class: "head" }, h("div", {}, h("h2", {}, "影片與標記"), h("p", { class: "muted" }, "匯入後會自動擷取骨架和影像特徵。標記好每個步驟的起訖時間，才能拿來訓練。"))),
    drop, uploading,
    h("section", { class: "panel scroll" }, h("table", {},
      h("thead", {}, h("tr", {}, ...["影片", "作業員", "長度", "狀態", ""].map((text) => h("th", {}, text)))), body)));
}

// ---- 播放器與時間軸 ----

function createPlayer(video, onTime) {
  const player = h("video", { src: videoPath(video.id, "/media"), controls: true, preload: "auto", muted: true, playsinline: true });
  const canvas = h("canvas");
  const frame = h("div", { class: "frame" }, player, canvas);
  let skeleton = null;
  let visible = true;
  let request = 0;

  player.addEventListener("loadedmetadata", () => {
    const ratio = player.videoWidth / player.videoHeight || 16 / 9;
    frame.style.width = `min(100%, calc(48vh * ${ratio}))`;
    frame.style.aspectRatio = String(ratio);
    canvas.width = player.videoWidth;
    canvas.height = player.videoHeight;
    paint();
  });
  player.addEventListener("error", () => notify("影片無法播放"));
  if (video.status === "ready") api("GET", videoPath(video.id, "/skeleton")).then((data) => { skeleton = data; paint(); }).catch(() => {});

  function paint() {
    const context = canvas.getContext("2d");
    context.clearRect(0, 0, canvas.width, canvas.height);
    if (!skeleton || !visible || !skeleton.times.length) return;
    let low = 0;
    let high = skeleton.times.length - 1;
    while (low < high) {
      const middle = (low + high + 1) >> 1;
      if (skeleton.times[middle] <= player.currentTime + 0.01) low = middle;
      else high = middle - 1;
    }
    const points = skeleton.points[low];
    const seen = (index) => points[index] && points[index][2] >= 0.3;
    const at = (index) => [points[index][0] * canvas.width, points[index][1] * canvas.height];
    const unit = Math.max(canvas.height / 360, 1);
    context.lineWidth = 2.5 * unit;
    context.strokeStyle = "#ffd23f";
    context.fillStyle = "#ffffff";
    for (const [from, to] of SKELETON) {
      if (!seen(from) || !seen(to)) continue;
      context.beginPath();
      context.moveTo(...at(from));
      context.lineTo(...at(to));
      context.stroke();
    }
    for (let index = 0; index < points.length; index += 1) {
      if (!seen(index)) continue;
      context.beginPath();
      context.arc(...at(index), 3 * unit, 0, Math.PI * 2);
      context.fill();
    }
  }

  function tick() {
    paint();
    onTime(player.currentTime);
    request = player.paused ? 0 : requestAnimationFrame(tick);
  }
  for (const name of ["play", "seeked", "timeupdate"]) player.addEventListener(name, () => { if (!request) tick(); });

  const speed = h("select", { "aria-label": "播放速度", onchange: () => { player.playbackRate = Number(speed.value); } },
    ...[0.5, 1, 1.5, 2, 4].map((rate) => h("option", { value: String(rate), selected: rate === 1 }, `${rate} 倍速`)));
  const toggle = h("label", {}, h("input", { type: "checkbox", checked: true, onchange: (event) => { visible = event.target.checked; paint(); } }), " 顯示骨架");
  return {
    element: h("div", { class: "stage" }, frame),
    controls: [speed, toggle],
    get time() { return player.currentTime; },
    seek(time) { player.currentTime = Math.max(0, Math.min(time, player.duration || time)); },
    toggle() { if (player.paused) player.play(); else player.pause(); },
    pause() { player.pause(); },
    stop() { cancelAnimationFrame(request); player.pause(); player.removeAttribute("src"); player.load(); },
  };
}

/** 一列一個步驟的時間軸。rows：[代號, 名稱]；segments：{start, end, step, look, tip}。 */
function createTimeline(rows, duration, { onSeek, onSelect, onResize }) {
  const total = Math.max(duration, 1);
  const line = h("div", { class: "head-line" });
  const lane = h("div", { class: "lane" }, line);
  const tracks = new Map();
  const cells = rows.flatMap(([id, name]) => {
    const track = h("div", { class: "track", onclick: (event) => onSeek(timeAt(event)) });
    tracks.set(id, track);
    return [h("div", { class: "name", title: name }, name), track];
  });
  const axis = h("div", { class: "axis" });
  const element = h("div", { class: "gantt" }, ...cells, h("div"), axis, lane);
  const fit = () => {
    lane.style.width = `${axis.offsetWidth}px`;
    const most = Math.max(axis.offsetWidth / 60, 1); // 每個刻度至少留 60px，文字才不會重疊
    const gap = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800, 3600].find((value) => total / value <= most) ?? 7200;
    const ticks = Array.from({ length: Math.floor(total / gap) + 1 }, (_, index) => index * gap);
    axis.replaceChildren(...ticks.map((time) => h("span", { style: { left: `${time / total * 100}%` } }, clock(time))));
  };
  const observer = new ResizeObserver(fit);
  observer.observe(axis);

  function timeAt(event) {
    const box = axis.getBoundingClientRect();
    return Math.min(Math.max((event.clientX - box.left) / box.width, 0), 1) * total;
  }

  function handle(index, side) {
    return h("i", {
      class: side,
      onclick: (event) => event.stopPropagation(),
      onpointerdown: (event) => {
        event.preventDefault();
        event.stopPropagation();
        const move = (next) => onResize(index, side, timeAt(next), false);
        const up = (next) => {
          window.removeEventListener("pointermove", move);
          onResize(index, side, timeAt(next), true);
        };
        window.addEventListener("pointermove", move);
        window.addEventListener("pointerup", up, { once: true });
      },
    });
  }

  return {
    element,
    draw(segments, selected = -1) {
      for (const track of tracks.values()) track.replaceChildren();
      segments.forEach((segment, index) => {
        const text = `${segment.tip ?? ""}${exact(segment.start)}～${exact(segment.end)}（${(segment.end - segment.start).toFixed(1)} 秒）`;
        tracks.get(segment.step)?.append(h("button", {
          type: "button",
          class: `bar ${segment.look ?? ""} ${index === selected ? "selected" : ""}`,
          title: text, "aria-label": text,
          style: { left: `${segment.start / total * 100}%`, width: `${(segment.end - segment.start) / total * 100}%` },
          onclick: (event) => { event.stopPropagation(); onSelect(index, timeAt(event)); },
        }, ...(onResize && index === selected ? [handle(index, "from"), handle(index, "to")] : [])));
      });
    },
    move(time) { line.style.left = `${Math.min(time / total, 1) * 100}%`; },
    stop() { observer.disconnect(); },
  };
}

// ---- 2 標記步驟 ----

/** 放進一段標記，並把原本重疊的部分切掉。 */
function place(segments, added) {
  const kept = segments.flatMap((segment) => {
    if (segment.end <= added.start || segment.start >= added.end) return [segment];
    const pieces = [{ ...segment, end: added.start }, { ...segment, start: added.end }];
    return pieces.filter((piece) => piece.end - piece.start > 0.1);
  });
  return [...kept, added].sort((a, b) => a.start - b.start);
}

function labelPage(main, video) {
  let segments = [];
  let done = false;
  let current = null; // 正在標記、還沒結束的步驟：{ step, start }
  let selected = -1;
  let pending = 0;
  let saving = Promise.resolve();

  const rows = state.steps.map((step) => [step.id, step.name]);
  const player = createPlayer(video, onTime);
  const timeline = createTimeline(rows, video.duration, {
    onSeek: (time) => player.seek(time),
    onSelect: (index) => { selected = index; player.seek(segments[index]?.start ?? player.time); draw(); },
    onResize: (index, side, time, finished) => {
      const segment = segments[index];
      const low = side === "from" ? segments[index - 1]?.end ?? 0 : segment.start + 0.2;
      const high = side === "from" ? segment.end - 0.2 : segments[index + 1]?.start ?? video.duration;
      const value = Math.round(Math.min(Math.max(time, low), high) * 10) / 10;
      segments[index] = { ...segment, [side === "from" ? "start" : "end"]: value };
      player.seek(value);
      draw();
      if (finished) save();
    },
  });
  const saved = h("span", { class: "muted small", role: "status" });
  const keys = h("div", { class: "keys" });
  const editor = h("div", { class: "edit" });
  const finish = h("input", { type: "checkbox", onchange: () => { done = finish.checked; close(); save(); } });

  function onTime(time) {
    timeline.move(time);
    if (current) drawTimeline();
    if (current && time >= video.duration - 0.05) { close(); save(); }
  }

  function drawTimeline() {
    const open = current && player.time > current.start ? [{ ...current, end: player.time, look: "open" }] : [];
    timeline.draw([...segments, ...open], selected);
  }

  function draw() {
    drawTimeline();
    keys.replaceChildren(
      ...state.steps.map((step, index) => h("button", {
        type: "button", "aria-pressed": String(current?.step === step.id), onclick: () => begin(step.id),
      }, h("kbd", {}, index < 9 ? String(index + 1) : "·"), step.name)),
      h("button", { type: "button", disabled: !current, onclick: () => { close(); draw(); save(); } }, h("kbd", {}, "0"), "結束目前步驟"));
    const segment = segments[selected];
    if (!segment) {
      editor.replaceChildren(h("p", { class: "muted small" }, "點時間軸上的色塊，可以修改起訖時間、換步驟或刪除。"));
      return;
    }
    const change = (values) => {
      const next = { ...segment, ...values };
      if (next.end - next.start < 0.2) return notify("結束時間要晚於開始時間");
      const rest = segments.filter((_, index) => index !== selected);
      segments = place(rest, next);
      selected = segments.indexOf(next);
      draw();
      return save();
    };
    const time = (key, label) => h("div", { class: "row" }, h("span", {}, label),
      h("input", { type: "number", step: "0.1", min: "0", value: segment[key].toFixed(1), "aria-label": `${label}秒數`, onchange: (event) => change({ [key]: Number(event.target.value) }) }), "秒",
      h("button", { type: "button", onclick: () => change({ [key]: Math.round(player.time * 10) / 10 }) }, "設為目前時間"));
    editor.replaceChildren(
      h("select", { "aria-label": "步驟", onchange: (event) => change({ step: event.target.value }) },
        ...state.steps.map((step) => h("option", { value: step.id, selected: step.id === segment.step }, step.name))),
      time("start", "開始"), time("end", "結束"),
      h("div", {}, h("button", {
        type: "button", class: "danger",
        onclick: () => { segments.splice(selected, 1); selected = -1; draw(); save(); },
      }, "刪除這一段")));
  }

  /** 目前時間是這個步驟的開始，同時也是前一個步驟的結束。 */
  function begin(step) {
    close();
    current = { step, start: Math.round(player.time * 10) / 10 };
    selected = -1;
    draw();
    save();
  }

  function close() {
    if (!current) return;
    const end = Math.round(Math.min(player.time, video.duration) * 10) / 10;
    if (end - current.start >= 0.2) segments = place(segments, { ...current, end });
    current = null;
  }

  function save() {
    clearTimeout(pending);
    saved.textContent = "儲存中…";
    pending = setTimeout(flush, 300);
  }

  function flush() {
    clearTimeout(pending);
    pending = 0;
    const content = { segments: segments.map(({ start, end, step }) => ({ start, end, step })), done };
    saving = saving.then(() => api("PUT", videoPath(video.id, "/labels"), content)).then(
      () => { saved.textContent = "已自動儲存"; },
      (error) => { saved.textContent = "沒有存到"; finish.checked = done = false; notify(error.message); });
    return saving;
  }

  async function suggest() {
    if (segments.length && !await ask({ title: "用模型重新標記？", text: "目前的標記會被模型的結果取代。", confirm: "取代" })) return;
    await attempt(async () => {
      segments = (await api("POST", videoPath(video.id, "/suggest"), {})).segments;
      current = null;
      selected = -1;
      draw();
      save();
      notify("已填入模型的判斷，請逐段確認後再勾選標記完成");
    });
  }

  function onKey(event) {
    if (event.target.closest("input:not([type=checkbox]), select, textarea, dialog") || event.ctrlKey || event.altKey || event.metaKey) return;
    const step = /^[1-9]$/.test(event.key) && state.steps[Number(event.key) - 1];
    if (step) begin(step.id);
    else if (event.key === "0") { close(); draw(); save(); }
    else if (event.key === " ") player.toggle();
    else if (event.key === "ArrowLeft") player.seek(player.time - (event.shiftKey ? 0.2 : 2));
    else if (event.key === "ArrowRight") player.seek(player.time + (event.shiftKey ? 0.2 : 2));
    else return;
    event.preventDefault();
  }
  document.addEventListener("keydown", onKey, true);
  cleanup = () => {
    document.removeEventListener("keydown", onKey, true);
    if (current) { close(); flush(); } else if (pending) flush();
    saving.then(() => reload()).then(() => refreshPage?.()).catch(() => {});
    player.stop();
    timeline.stop();
  };

  main.replaceChildren(
    h("div", { class: "head" },
      h("div", {}, h("button", { type: "button", class: "plain", onclick: () => go("videos") }, "← 回影片清單"), h("h2", {}, video.title)),
      h("div", { class: "actions" }, saved,
        state.report && video.status === "ready" && h("button", { type: "button", onclick: suggest }, "用模型先標一遍"),
        h("label", {}, finish, " 標記完成，可用來訓練"))),
    state.steps.length ? h("div", { class: "work" },
      h("div", {}, player.element, h("div", { class: "controls" }, ...player.controls,
        h("span", { class: "muted small" }, "空白鍵播放／暫停，←→ 移動 2 秒，加 Shift 移動 0.2 秒")),
      h("section", { class: "panel" }, timeline.element)),
      h("aside", { class: "keys" },
        h("section", { class: "panel edit" }, h("h3", {}, "步驟開始時按一下"), h("p", { class: "muted small" }, "按下一個步驟時，前一個會自動結束。等待、走動等不屬於任何步驟的時間，按 0 讓它空著。"), keys),
        h("section", { class: "panel" }, editor)))
      : h("section", { class: "panel empty" }, h("p", {}, "要先建立標準流程，才能標記步驟。"), h("button", { type: "button", class: "primary", onclick: () => go("sop") }, "建立標準流程")));
  attempt(async () => {
    const labels = await api("GET", videoPath(video.id, "/labels"));
    segments = labels.segments;
    finish.checked = done = labels.done;
    draw();
  });
}

// ---- 3 訓練 ----

function trainPage(main) {
  function draw() {
    const { readiness, report, training } = state;
    const running = ["queued", "running"].includes(training?.status);
    const evaluation = report?.evaluation;
    const missing = state.steps.filter((step) => !readiness.counts[step.id]);
    main.replaceChildren(
      h("div", { class: "head" },
        h("div", {}, h("h2", {}, "訓練"), h("p", { class: "muted" }, "用標記完成的影片訓練。換成客戶的影片時，在新的作業裡重複同樣的流程即可。")),
        h("div", { class: "actions" }, running
          ? h("span", { class: "actions" }, training.status === "queued" ? "等待前面的工作完成" : "訓練中", h("progress", { value: training.progress, max: 1 }), h("span", { class: "num" }, percent(training.progress)))
          : h("button", { type: "button", class: "primary", disabled: Boolean(readiness.blocking), onclick: start }, report ? "重新訓練" : "開始訓練"))),
      h("section", { class: "panel edit" },
        h("h3", {}, "訓練資料"),
        readiness.blocking ? h("p", {}, readiness.blocking) : h("p", {}, `${readiness.videos} 段標記完成的影片`,
          report && readiness.new_videos ? `，其中 ${readiness.new_videos} 段是上次訓練後新增的` : ""),
        missing.length > 0 && readiness.videos > 0 && h("p", { class: "muted" }, `這些步驟還沒有任何影片示範，模型認不出來：${missing.map((step) => step.name).join("、")}`),
        h("p", { class: "muted small" }, "建議起點：每個步驟至少出現在 5 段影片，由 2 位以上的人示範。另外錄幾段故意做錯順序的影片，留著不訓練，用來測試系統抓不抓得到。"),
        training?.status === "error" && h("p", { class: "tag bad", "data-icon": "✕" }, training.error)),
      ...(report ? [h("section", { class: "panel edit" },
        h("h3", {}, "目前的模型"),
        evaluation ? [
          h("div", { class: "stats" },
            h("div", {}, h("strong", { class: "num" }, `${evaluation.found} / ${evaluation.total}`), h("span", { class: "muted small" }, "正確找到的步驟片段")),
            h("div", {}, h("strong", { class: "num" }, String(evaluation.extra)), h("span", { class: "muted small" }, "多報的片段")),
            h("div", {}, h("strong", {}, state.architectures[report.architecture]), h("span", { class: "muted small" },
              `採用的模型（F1：${Object.entries(report.scores).map(([name, score]) => `${state.architectures[name]} ${percent(score)}`).join("、")}）`))),
          h("p", { class: "muted small" }, report.by_person && report.groups > 1
            ? "成績是輪流留下部分作業員的影片不訓練、只拿來考試得到的，代表換成沒看過的人時的表現。"
            : "成績是輪流留一部分影片不訓練、只拿來考試得到的。影片由同一個人示範時，換人之後通常會變差。"),
          h("div", { class: "scroll" }, h("table", {},
            h("thead", {}, h("tr", {}, h("th", {}, "步驟"), h("th", { class: "right" }, "示範次數"), h("th", { class: "right" }, "找到"), h("th", { class: "right" }, "多報"), h("th", {}, "常被認成"))),
            h("tbody", {}, ...evaluation.steps.map((row) => h("tr", {},
              h("td", {}, stepName(row.step)), h("td", { class: "right num" }, String(row.total)), h("td", { class: "right num" }, String(row.found)),
              h("td", { class: "right num" }, String(row.extra)),
              h("td", { class: "muted" }, row.confused.map((id) => (id === "" ? "沒有步驟" : id === UNKNOWN ? "無法判定" : stepName(id))).join("、"))))))),
        ] : h("p", {}, "所有影片都屬於同一位作業員代號，沒有辦法另外留影片考試，所以沒有成績。"))] : []));
  }
  async function start() {
    await attempt(async () => { await api("POST", `/api/projects/${projectId}/train`, {}); await reload(); draw(); });
  }
  draw();
  refreshPage = draw;
}

// ---- 4 檢查作業 ----

function checkPage(main) {
  function draw() {
    const ready = state.videos.filter((video) => video.status === "ready");
    main.replaceChildren(
      h("div", { class: "head" }, h("div", {}, h("h2", {}, "檢查作業"), h("p", { class: "muted" }, "讓模型看影片，找出漏做、順序錯誤、時間異常和異常動作。"))),
      !state.report ? h("section", { class: "panel empty" }, h("p", {}, "還沒有可用的模型。先標記影片並完成訓練。"), h("button", { type: "button", class: "primary", onclick: () => go("train") }, "前往訓練"))
        : h("section", { class: "panel scroll" }, h("table", {},
          h("thead", {}, h("tr", {}, ...["影片", "作業員", "長度", "", ""].map((text) => h("th", {}, text)))),
          h("tbody", {}, ...ready.map((video) => h("tr", {},
            h("td", {}, video.title), h("td", {}, video.person), h("td", { class: "num" }, clock(video.duration)),
            h("td", { class: "muted small" }, state.report.trained_on.includes(video.id) ? "訓練用過，結果會偏好" : ""),
            h("td", {}, h("button", { type: "button", onclick: () => go("check", video.id) }, "檢查")))),
          !ready.length && h("tr", {}, h("td", { colspan: "5", class: "muted" }, "沒有可以檢查的影片。請到「影片與標記」匯入。"))))));
  }
  draw();
  refreshPage = draw;
}

function resultPage(main, video) {
  const head = h("div", { class: "head" }, h("div", {}, h("button", { type: "button", class: "plain", onclick: () => go("check") }, "← 回影片清單"), h("h2", {}, video.title)));
  main.replaceChildren(head, h("p", { class: "muted" }, "分析中…"));
  let closed = false;
  cleanup = () => { closed = true; };
  attempt(() => api("GET", videoPath(video.id, "/result"))).then((result) => {
    if (closed) return;
    if (!result) { go("check"); return; }
    show(result);
  });

  function show(result) {
    const unknown = result.segments.some((segment) => segment.step === UNKNOWN);
    const rows = [...state.steps.map((step) => [step.id, step.name]), ...(unknown ? [[UNKNOWN, "無法判定"]] : [])];
    const looks = result.segments.map((segment) => {
      const levels = result.findings.filter((item) => item.step === segment.step && item.start !== null && item.start < segment.end && item.end > segment.start).map((item) => item.level);
      const look = segment.step === UNKNOWN ? "unknown" : levels.includes("fail") ? "fail" : levels.includes("review") ? "review" : "";
      return { ...segment, look, tip: `${segment.step === UNKNOWN ? "無法判定" : stepName(segment.step)}　` };
    }).filter((segment) => segment.step !== "");
    const player = createPlayer(video, (time) => timeline.move(time));
    const timeline = createTimeline(rows, video.duration, { onSeek: player.seek, onSelect: (_, time) => player.seek(time) });
    cleanup = () => { player.stop(); timeline.stop(); };

    const legend = h("div", { class: "legend" },
      h("span", {}, h("b", { class: "bar" }), "正常"),
      h("span", {}, h("b", { class: "bar fail" }), "✕ 不符"),
      h("span", {}, h("b", { class: "bar review" }), "！要確認"),
      unknown && h("span", {}, h("b", { class: "bar unknown" }), "無法判定"));

    const [icon, text] = VERDICTS[result.verdict];
    const findings = result.findings.map((item) => {
      const fail = item.level === "fail";
      return h("li", { class: item.level }, h("button", { type: "button", disabled: item.start === null, onclick: () => player.seek(item.start) },
        h("span", { class: "icon", "aria-label": fail ? "不符" : "要確認" }, fail ? "✕" : "！"),
        h("span", {}, item.text),
        h("span", { class: "num muted" }, item.start === null ? "" : clock(item.start))));
    });
    const summary = h("section", { class: "panel edit" },
      h("p", { class: `verdict ${result.verdict}` }, h("span", { "aria-hidden": "true" }, icon), text),
      findings.length > 0 && h("ul", { class: "findings" }, findings));

    const table = h("table", {},
      h("thead", {}, h("tr", {}, h("th", {}, "時間"), h("th", {}, "步驟"), h("th", { class: "right" }, "把握"))),
      h("tbody", {}, looks.map((segment) => h("tr", {},
        h("td", { class: "num" }, `${clock(segment.start)}～${clock(segment.end)}`),
        h("td", {}, segment.tip.trim()),
        h("td", { class: "right num" }, percent(segment.confidence))))));

    main.replaceChildren(head, h("div", { class: "work" },
      h("div", {}, player.element, h("div", { class: "controls" }, player.controls),
        h("section", { class: "panel" }, timeline.element, legend)),
      h("aside", { class: "keys" }, summary,
        result.used_for_training && h("p", { class: "muted small" }, "這段影片訓練時用過，結果會比實際情況好，不能當作準確率的依據。"),
        result.untrained.length > 0 && h("p", { class: "muted small" }, `模型還沒學過這些步驟，會被當成漏做：${result.untrained.join("、")}`),
        h("details", { class: "panel" }, h("summary", {}, "模型看到的每一段"), table))));
    timeline.draw(looks);
  }
}

// ---- 現場取樣 ----

const SAMPLE_STATUS = { waiting: "等 NX 存好錄影", downloading: "下載中", done: "已匯入", error: "失敗" };

function capturePage(main) {
  nxPage(main, "/api/capture", samplingView, {
    text: "連上後可以看現場鏡頭的即時骨架，並把 NX 錄下的作業過程直接匯入成訓練影片。",
    password: "密碼不會存檔，重新啟動系統後要再輸入一次。",
  });
}

function dailyPage(main) {
  nxPage(main, "/api/daily", dailyView, {
    text: "連上後，系統每天會自動從錄影取出幾段短片，抽圖並標好關節點，供你修正後訓練骨架模型。",
    sources: Object.keys(SOURCES),
    password: "每天執行時沒有人可以輸入密碼，所以密碼會用 Windows 內建的加密存在這台電腦，只有你的 Windows 帳號能解開。",
  });
}

const SOURCES = {
  nx: {
    name: "NX Witness", address: "例如 192.168.1.10",
    needs: "需要 NX Witness 6.1 以上。請用 NX 的本機帳號，只要能看即時影像和錄影就夠，不需要管理員權限。",
  },
  synology: {
    name: "Synology Surveillance Station", address: "例如 192.168.1.20，埠不是 5001 時加上 :埠號",
    needs: "請填 DSM 的 https 位址，並用一個能觀看和下載錄影的專用帳號，不需要管理員權限。啟用兩步驟驗證的帳號無法每天自動登入。",
  },
};

/** 沒連上或要更換錄影來源時顯示登入表單，連上後顯示 connectedView，並持續更新。 */
function nxPage(main, path, connectedView, words) {
  let connected = null; // 目前顯示的是登入表單（false）還是連上後的畫面（true）
  let changing = false; // 已連線，但使用者正在更換錄影來源
  let view = null;
  let timer = 0;
  let turn = 0; // 只採用最後一次查詢的結果

  async function refresh() {
    clearTimeout(timer);
    const mine = ++turn;
    try {
      const info = await api("GET", path);
      if (mine !== turn) return;
      if (!info.connected) changing = false;
      if ((info.connected && !changing) !== connected) {
        view?.close();
        connected = info.connected && !changing;
        view = connected ? connectedView(main, info, act, switchSource) : loginView(main, info, act, path, words, changing ? switchSource : null);
      }
      view.update(info);
    } catch (error) {
      if (mine !== turn) return;
      notify(error.message);
    }
    timer = setTimeout(refresh, 1000);
  }

  /** 送出要求後立刻更新畫面。 */
  async function act(method, path, body) {
    const result = await attempt(() => api(method, path, body));
    await refresh();
    return result !== undefined;
  }

  /** 開始或結束更換錄影來源。新的來源登入成功前，原本的連線和設定都不變。 */
  function switchSource(start) {
    changing = start;
    return refresh();
  }

  cleanup = () => { turn += 1; clearTimeout(timer); view?.close(); };
  main.replaceChildren(h("p", { class: "muted" }, "讀取中…"));
  refresh();
}

/** switchSource 只在更換錄影來源時傳入，用來取消或結束更換。 */
function loginView(main, info, act, path, words, switchSource = null) {
  const field = (label, props) => {
    const input = h("input", { type: "text", required: true, autocomplete: "off", ...props });
    return [input, h("label", { class: "field" }, h("span", {}, label), input)];
  };
  const [server, serverRow] = field("伺服器位址", { value: info.server });
  const [username, userRow] = field("帳號", { value: info.username });
  const [password, passwordRow] = field("密碼", { type: "password" });
  const button = h("button", { type: "submit", class: "primary" }, "連線");
  const title = h("h2");
  const needs = h("p");
  const source = h("select", { onchange: () => {
    const saved = source.value === info.source; // 換一套系統時，不要留著另一套的位址和帳號
    [server.value, username.value, password.value] = [saved ? info.server : "", saved ? info.username : "", ""];
    describe();
  } }, ...(words.sources ?? ["nx"]).map((key) => h("option", { value: key, selected: key === info.source }, SOURCES[key].name)));

  function describe() {
    const chosen = SOURCES[source.value];
    title.textContent = switchSource ? "更換錄影來源" : words.sources ? "連接錄影系統" : `連接 ${chosen.name}`;
    server.placeholder = chosen.address;
    needs.textContent = chosen.needs;
  }

  async function login(trust) {
    try {
      await api("POST", `${path}/login`, { source: source.value, server: server.value, username: username.value, password: password.value, trust });
    } catch (error) {
      if (error.status !== 409) throw error;
      const answer = await ask({
        title: `${SOURCES[source.value].name} 的憑證和上次不同`,
        text: "伺服器重裝或更換憑證後會這樣。如果沒有這回事，可能連到了別台電腦，請先取消並詢問管理人員。",
        confirm: "確定是同一台，繼續連線", danger: true,
      });
      return answer ? login(true) : false;
    }
    return true;
  }

  describe();
  main.replaceChildren(
    h("div", { class: "head" }, h("div", {}, title,
      h("p", { class: "muted" }, switchSource
        ? `目前使用 ${SOURCES[info.source].name}。新的來源連線成功後才會取代它；換成另一套系統時，鏡頭要重新選，每日取樣也會先停用。`
        : words.text))),
    h("form", {
      class: "panel login",
      onsubmit: async (event) => {
        event.preventDefault();
        button.disabled = true;
        button.textContent = "連線中…";
        const done = await attempt(() => login(false));
        button.disabled = false;
        button.textContent = "連線";
        if (done && switchSource) await switchSource(false);
        else await act("GET", path);
      },
    }, words.sources && h("label", { class: "field" }, h("span", {}, "錄影來源"), source), serverRow, userRow, passwordRow,
    h("div", { class: "actions" }, button, switchSource && h("button", { type: "button", onclick: () => switchSource(false) }, "取消"))),
    h("div", { class: "note muted small" },
      needs,
      h("p", {}, words.password)));
  (info.server && info.username ? password : server).focus();
  return { update() {}, close() {} };
}

function samplingView(main, info, act) {
  let shown = null; // 目前顯示哪一次觀看，換鏡頭後要重新載入影像
  let latest = info;
  let finished = info.samples.filter((sample) => sample.status === "done").length;
  const placeholder = h("p", {}, "選擇鏡頭後，這裡會顯示即時骨架");
  const picture = h("img", { alt: "現場鏡頭的即時骨架", hidden: true });
  const status = h("p", { class: "muted num", role: "status" });
  const camera = h("select", { "aria-label": "鏡頭", onchange: watch });
  const low = h("input", { type: "checkbox", onchange: () => { if (watching()) watch(); } });
  const toggle = h("button", { type: "button", onclick: () => (watching() ? act("DELETE", "/api/capture/live") : watch()) });
  const parts = h("tbody");
  const person = h("input", { type: "text", maxlength: "20", placeholder: "例如 op1" });
  const note = h("input", { type: "text", maxlength: "30", placeholder: "例如 故意漏一步" });
  const pressButton = h("button", { type: "button", class: "primary big", onclick: press });
  const cancel = h("button", { type: "button", class: "plain danger", onclick: () => act("DELETE", "/api/capture/open") }, "取消這次取樣");
  const rows = h("tbody");
  let pressing = false;

  function watching() {
    return Boolean(latest.live) && !latest.live.closed;
  }

  function watch() {
    if (camera.value) act("POST", "/api/capture/live", { camera: camera.value, low_quality: low.checked });
  }

  async function press() {
    pressing = true;
    pressButton.disabled = true;
    if (latest.open) {
      await act("POST", "/api/capture/open/finish", {});
      await attempt(reload); // 開始追蹤下載進度，影片清單才會自動更新
    } else {
      await act("POST", `/api/projects/${projectId}/samples`, { person: person.value, note: note.value });
    }
    pressing = false;
    drawSampling();
  }

  function drawSampling() {
    const { live, open } = latest;
    pressButton.textContent = open ? `作業結束　${clock(open.seconds)}` : "作業開始";
    pressButton.disabled = pressing || (!open && !(watching() && live.started));
    toggle.textContent = watching() ? "停止觀看" : "開始觀看";
    toggle.disabled = !watching() && !camera.value;
    cancel.hidden = !open;
    for (const input of [person, note, camera, low]) input.disabled = Boolean(open);
  }

  function describe(live) {
    if (!live) return "";
    if (live.error) return live.error;
    if (live.closed) return "已停止觀看";
    if (!live.started) return live.waiting < 15 ? "正在連線…" : "還沒收到畫面。請確認這支鏡頭在 NX 用戶端看得到。";
    if (live.waiting > 5) return "影像中斷，正在重新連線。一直沒恢復時，請登出 NX 再登入一次。";
    return `每秒分析 ${live.fps} 張，畫面中有 ${live.people} 人`;
  }

  function grade(visible) {
    if (visible >= 0.8) return h("span", { class: "tag good", "data-icon": "✓" }, "清楚");
    if (visible >= 0.5) return h("span", { class: "tag", "data-icon": "！" }, "時有時無");
    return h("span", { class: "tag bad", "data-icon": "✕" }, "看不清楚");
  }

  main.replaceChildren(
    h("div", { class: "head" },
      h("div", {}, h("h2", {}, "現場取樣"), h("p", { class: "muted" }, `已連上 ${info.site || info.server}（NX ${info.version}），帳號 ${info.username}`)),
      h("button", { type: "button", onclick: () => act("POST", "/api/capture/logout", {}) }, "登出 NX")),
    h("div", { class: "work" },
      h("div", {},
        h("div", { class: "stage live" }, placeholder, picture),
        h("div", { class: "controls" }, camera, h("label", {}, low, " 用低畫質觀看"), toggle, status)),
      h("aside", { class: "keys" },
        h("section", { class: "panel edit" },
          h("h3", {}, "取樣"),
          h("label", { class: "field" }, h("span", {}, "作業員代號（選填）"), person),
          h("label", { class: "field" }, h("span", {}, "備註（選填）"), note),
          pressButton, cancel,
          h("p", { class: "muted small" }, "作業員動手前按開始，做完最後一步後按結束。前後會多留幾秒，不用按得很準。")),
        h("section", { class: "panel" },
          h("h3", {}, "鏡頭看得清楚嗎"),
          h("table", {}, parts),
          h("p", { class: "muted small" }, "統計最近 60 張畫面中看起來最高的那個人。看不清楚時，試著調整鏡頭角度或移開遮擋。")))),
    h("section", { class: "panel scroll" }, h("table", {},
      h("thead", {}, h("tr", {}, ...["這次的取樣", "作業員", "長度", "狀態", ""].map((text) => h("th", {}, text)))), rows)));

  return {
    update(next) {
      latest = next;
      const { live } = next;
      const active = watching();
      const choice = document.activeElement === camera ? camera.value : live?.camera ?? camera.value;
      const options = next.cameras.map((item) => {
        const label = item.recording ? "錄影中" : item.online ? "沒有錄影，不能取樣" : "離線";
        return h("option", { value: item.id, disabled: !item.online }, `${item.name}（${label}）`);
      });
      if (options.map((option) => option.textContent).join() !== [...camera.options].slice(1).map((option) => option.textContent).join()) {
        camera.replaceChildren(h("option", { value: "" }, next.cameras.length ? "選擇鏡頭" : "這個帳號看不到任何鏡頭"), ...options);
      }
      camera.value = choice;

      const key = active && live.started ? live.id : null;
      if (key !== shown) {
        shown = key;
        if (key) picture.setAttribute("src", `/api/capture/live/video?${key}`);
        else picture.removeAttribute("src");
      }
      picture.hidden = !key;
      placeholder.hidden = Boolean(key);
      placeholder.textContent = active ? "正在連線…" : "選擇鏡頭後，這裡會顯示即時骨架";
      status.textContent = describe(live);
      parts.replaceChildren(...(active && live.parts.length ? live.parts.map((part) => h("tr", {},
        h("td", {}, part.name), h("td", {}, grade(part.visible)), h("td", { class: "right num" }, percent(part.visible))))
        : [h("tr", {}, h("td", { class: "muted" }, active && live.started ? "畫面中還沒有人" : "觀看鏡頭後才會統計"))]));
      drawSampling();

      const samples = next.samples.filter((sample) => sample.project === projectId);
      rows.replaceChildren(...samples.map((sample) => h("tr", {},
        h("td", {}, sample.title),
        h("td", {}, sample.person),
        h("td", { class: "num" }, clock(sample.seconds)),
        h("td", {}, sample.status === "done" ? h("span", { class: "tag good", "data-icon": "✓" }, SAMPLE_STATUS.done)
          : sample.status === "error" ? h("span", { class: "tag bad", "data-icon": "✕" }, sample.message) : SAMPLE_STATUS[sample.status],
        sample.status === "done" && sample.message && h("div", { class: "small" }, h("span", { class: "tag", "data-icon": "！" }, sample.message))),
        h("td", { class: "actions" },
          sample.status === "error" && h("button", { type: "button", onclick: async () => { await act("POST", `/api/capture/samples/${sample.id}/retry`, {}); await attempt(reload); } }, "再試一次"),
          sample.status === "done" && h("button", { type: "button", onclick: () => go("videos") }, "到影片清單")))));
      if (!samples.length) rows.append(h("tr", {}, h("td", { colspan: "5", class: "muted" }, "還沒有取樣。結束一次取樣後，會自動下載 NX 的原始錄影並匯入這個作業。")));
      const done = next.samples.filter((sample) => sample.status === "done").length;
      if (done !== finished) attempt(reload);
      finished = done;
    },
    close() { picture.removeAttribute("src"); },
  };
}

// ---- 每日取樣 ----

const WEEKDAYS = ["一", "二", "三", "四", "五", "六", "日"];

function dateText(seconds) {
  const time = new Date(seconds * 1000);
  return `${time.getMonth() + 1}/${time.getDate()}（${WEEKDAYS[(time.getDay() + 6) % 7]}）`;
}
function timeText(seconds, withSeconds = false) {
  const time = new Date(seconds * 1000);
  return [time.getHours(), time.getMinutes(), ...(withSeconds ? [time.getSeconds()] : [])].map((part) => String(part).padStart(2, "0")).join(":");
}

const sizeText = (bytes) => (bytes < 1e9 ? `${Math.round(bytes / 1e6)} MB` : bytes < 1e12 ? `${(bytes / 1e9).toFixed(1)} GB` : `${(bytes / 1e12).toFixed(1)} TB`);

function dailyView(main, info, act, switchSource) {
  let latest = info;
  let opened = ""; // 正在查看哪一次的結果
  let drawn = ""; // 目前畫面上的內容
  const { settings } = info;
  const change = () => { unsaved = true; };
  const input = (props) => h("input", { oninput: change, ...props });
  const time = (key) => input({ type: "time", required: true, value: settings[key], oninput: () => { change(); drawTotal(); } });
  const number = (key, min, max) => input({ type: "number", required: true, min: String(min), max: String(max), value: String(settings[key]), oninput: () => { change(); drawTotal(); } });
  const [runAt, start, end] = [time("run_at"), time("start"), time("end")];
  const [perDay, minutes, fps, target] = [number("per_day", 1, 20), number("minutes", 1, 30), number("fps", 1, 30), number("target", 1, 5000)];
  const weekdays = WEEKDAYS.map((name, day) => input({ type: "checkbox", checked: settings.weekdays.includes(day), "aria-label": `星期${name}` }));
  const cameras = settings.cameras.map((camera) => ({
    camera,
    use: input({ type: "checkbox", checked: camera.use, "aria-label": `使用 ${camera.name}`, oninput: () => { change(); drawTotal(); } }),
    person: input({ type: "text", maxlength: "20", value: camera.person, placeholder: "選填，例如 op1", "aria-label": `${camera.name} 的作業員代號` }),
  }));
  const total = h("p", { class: "muted num" });
  const whichDay = h("p", { class: "num" }, h("span", { class: "tag", "data-icon": "！" }, "執行時當天的時段還沒結束，所以會取前一天的錄影"));
  const status = h("p", { role: "status" });
  const progress = h("div", { class: "wide", hidden: true });
  const saveButton = h("button", { type: "submit", class: "primary" });
  const stopButton = h("button", { type: "button", onclick: () => save(false) }, "停用");
  const tryButton = h("button", { type: "button", onclick: tryNow }, "立即試跑一次");
  const rows = h("tbody");
  const disk = h("p", { class: "muted small num" });
  const result = h("div", { class: "daily-result" });

  function drawTotal() {
    whichDay.hidden = end.value <= start.value || runAt.value >= end.value;
    const used = cameras.filter((row) => row.use.checked).length;
    if (!used) {
      total.textContent = "還沒選鏡頭";
      return;
    }
    const [from, to] = [start, end].map((box) => box.valueAsNumber / 60000);
    const fits = used * Math.floor((to > from ? to - from : to - from + 1440) / minutes.value); // 時段裡放得下幾段
    const count = Math.min(perDay.value, fits);
    const share = count % used ? `${Math.floor(count / used)}～${Math.ceil(count / used)}` : count / used;
    total.textContent = `每天最多 ${count} 段短片（每支鏡頭 ${share} 段），共至少 ${target.value} 張圖片${fits < perDay.value ? `。取樣時段只放得下 ${fits} 段` : ""}`;
  }

  async function save(enabled) {
    const saved = await act("PUT", "/api/daily", {
      enabled, run_at: runAt.value, start: start.value, end: end.value,
      weekdays: weekdays.flatMap((box, day) => (box.checked ? [day] : [])),
      per_day: perDay.valueAsNumber, minutes: minutes.valueAsNumber, fps: fps.valueAsNumber, target: target.valueAsNumber,
      cameras: cameras.map((row) => ({ id: row.camera.id, use: row.use.checked, person: row.person.value.trim() })),
    });
    if (saved) unsaved = false;
    return saved;
  }

  async function tryNow() {
    tryButton.disabled = true;
    if (await save(latest.settings.enabled)) await act("POST", "/api/daily/runs", {});
    drawStatus();
  }

  async function forget() {
    const text = "每日取樣會停用，之後要重新輸入密碼才能再啟用。已經取得的樣本會保留。";
    if (await ask({ title: "清除保存的密碼？", text, confirm: "清除並停用", danger: true })) {
      unsaved = false;
      await act("DELETE", "/api/daily/login");
    }
  }

  async function changeSource() {
    if (!await mayLeave()) return;
    unsaved = false;
    await switchSource(true);
  }

  function drawStatus() {
    const { enabled } = latest.settings;
    const busy = latest.runs.some((run) => ["queued", "running"].includes(run.status));
    status.replaceChildren(enabled
      ? h("span", { class: "tag good", "data-icon": "✓" }, latest.next ? `已啟用，下次是 ${dateText(latest.next)} ${timeText(latest.next)}` : "已啟用")
      : h("span", { class: "tag", "data-icon": "－" }, "尚未啟用"));
    saveButton.textContent = enabled ? "儲存設定" : "儲存並啟用";
    stopButton.hidden = !enabled;
    tryButton.disabled = busy;
    progress.hidden = !busy;
    if (busy) {
      progress.replaceChildren(h("p", { class: "num" }, latest.progress.text ?? "排隊中，等前面的工作完成"),
        h("progress", { value: latest.progress.value ?? 0, max: 1, "aria-label": "取樣進度" }));
    }
  }

  function runStatus(run) {
    if (run.status === "queued") return "排隊中";
    if (run.status === "running") return "取樣中";
    if (run.status === "error") {
      return [h("span", { class: "tag bad", "data-icon": "✕" }, run.message), run.next_try > 0 && h("div", { class: "muted small num" }, `${timeText(run.next_try)} 自動重試`)];
    }
    return [h("span", { class: "tag good", "data-icon": "✓" }, "完成"), run.message && h("div", { class: "small" }, h("span", { class: "tag", "data-icon": "！" }, run.message))];
  }

  function drawRuns() {
    disk.textContent = latest.free === null
      ? `找不到存放位置 ${latest.folder}，請確認磁碟有接上。`
      : `短片存在 ${latest.folder}，磁碟剩 ${sizeText(latest.free)}。短片不會自動刪除，剩不到 10 GB 時會停止取樣。`;
    rows.replaceChildren(...latest.runs.map((run) => h("tr", {},
      h("td", { class: "num" }, dateText(run.start), run.manual && h("span", { class: "muted small" }, "　試跑")),
      h("td", { class: "num" }, `${timeText(run.start)}–${timeText(run.end)}`),
      h("td", { class: "right num" }, String(run.clips)),
      h("td", { class: "right num" }, String(run.images)),
      h("td", { class: "right num" }, String(run.people)),
      h("td", { class: "right num" }, sizeText(run.bytes ?? 0)),
      h("td", {}, runStatus(run)),
      h("td", { class: "actions" },
        run.status === "error" && h("button", { type: "button", onclick: () => act("POST", `/api/daily/runs/${run.name}/retry`, {}) }, "再試一次"),
        ["done", "error"].includes(run.status) && run.images > 0
          && h("button", { type: "button", "aria-pressed": String(run.name === opened), onclick: () => show(run.name, true) }, "查看樣本")))));
    if (!latest.runs.length) rows.append(h("tr", {}, h("td", { colspan: "8", class: "muted" }, "還沒有取樣。選好鏡頭後，可以先按「立即試跑一次」，每支鏡頭只取一段，看看結果。")));
  }

  async function show(name, scroll) {
    const run = await attempt(() => api("GET", `/api/daily/runs/${name}`));
    if (!run) return;
    opened = name;
    drawRuns();
    const file = (folder, filename) => `/api/daily/runs/${name}/${folder}/${filename}`;
    result.replaceChildren(
      h("div", { class: "head" }, h("div", {}, h("h2", {}, `${dateText(run.start)}的樣本`),
        h("p", { class: "muted" }, "白點是模型有把握的關節，橘圈要由人確認或拖到正確的位置。手掌和腳尖一定是橘圈，因為官方模型沒有這 4 點。"))),
      h("div", { class: "work" },
        h("div", { class: "clips" }, ...run.clips.map((clip) => h("section", { class: "panel" },
          h("div", { class: "head" }, h("h3", { class: "num" }, `${clip.camera}　${timeText(clip.start, true)}　長 ${clock(clip.seconds)}　${clip.count} 張圖片`),
            clip.playable ? h("a", { href: file("clips", clip.file), target: "_blank", rel: "noopener" }, "播放短片") : null),
          clip.playable ? null : h("p", { class: "muted small path" }, `這支鏡頭是 H.265 格式，網頁不能播放。請用 VLC 等播放器開啟 ${run.folder}\\clips\\${clip.file}`),
          h("div", { class: "shots" }, ...clip.images.map((image) => h("a", { href: file("preview", `${image.stem}.jpg`), target: "_blank", rel: "noopener" },
            h("img", { src: file("preview", `${image.stem}.jpg`), loading: "lazy", alt: `${clock(image.seconds)} 的骨架預標` }),
            h("span", { class: "muted small num" }, `${clock(image.seconds)}，${image.people} 人`))))))),
        h("aside", { class: "keys" },
          h("section", { class: "panel" }, h("h3", {}, "模型有把握的比例"),
            h("table", {}, h("tbody", {}, ...run.parts.map((part) => h("tr", {}, h("td", {}, part.name), h("td", { class: "right num" }, percent(part.sure)))))),
            h("p", { class: "muted small" }, "這是模型自己的信心，不是準確率。比例低的部位最需要人工修正。")),
          h("section", { class: "panel edit" }, h("h3", {}, "接下來"),
            run.fix
              ? [h("p", { class: "small" }, "圖片已由大模型標註，可以直接訓練。另外挑出最多 50 張放在下面的資料夾，請在 CVAT 修正，用來驗收訓練結果。步驟見 README 的「訓練骨架模型」。"),
                h("p", { class: "muted small path" }, run.fix)]
              : [h("p", { class: "small" }, "試跑的圖片只供查看。啟用後，每天會自動整理出訓練資料和要人工修正的圖片。"),
                h("p", { class: "muted small path" }, run.folder)]))));
    if (scroll) result.scrollIntoView({ block: "start" });
  }

  const field = (label, ...inputs) => h("label", { class: "field" }, h("span", {}, label), ...inputs);
  drawTotal();
  main.replaceChildren(
    h("div", { class: "head" },
      h("div", {}, h("h2", {}, "每日取樣"), h("p", { class: "muted" }, `從 ${settings.site || info.server} 的錄影自動取出短片和圖片，用來訓練骨架模型。`),
        h("p", {}, "錄影來源：", h("strong", {}, SOURCES[info.source].name), h("span", { class: "muted" }, `　帳號 ${info.username}`))),
      h("div", { class: "actions" },
        h("button", { type: "button", onclick: changeSource }, "更換錄影來源"),
        h("button", { type: "button", onclick: forget }, "清除密碼"))),
    h("form", {
      class: "work daily-form",
      onsubmit: async (event) => {
        event.preventDefault();
        const enabled = latest.settings.enabled;
        if (await save(true)) notify(enabled ? "設定已儲存" : "每日取樣已啟用");
      },
    },
    h("section", { class: "panel scroll" }, h("h3", {}, "要取樣的鏡頭"), h("table", {},
      h("thead", {}, h("tr", {}, ...["使用", "鏡頭", "代號", "作業員代號"].map((text) => h("th", {}, text)))),
      h("tbody", {}, ...cameras.map((row) => h("tr", {}, h("td", {}, row.use), h("td", {}, row.camera.name), h("td", { class: "num" }, row.camera.code), h("td", {}, row.person))),
        !cameras.length && h("tr", {}, h("td", { colspan: "4", class: "muted" }, "這個帳號看不到任何鏡頭")))),
    h("p", { class: "muted small" }, "作業員代號用來分開訓練和驗證資料。這支鏡頭固定是同一個人時才填；會換人就留空，系統改用鏡頭代號。")),
    h("section", { class: "panel daily-settings" },
      h("div", { class: "fields" }, field("每天幾點執行", runAt), field("取樣時段從", start), field("到", end)),
      h("fieldset", {}, h("legend", {}, "星期"), ...weekdays.map((box, day) => h("label", {}, box, WEEKDAYS[day]))),
      h("div", { class: "fields pairs" }, field("每天最多幾段", perDay), field("每段幾分鐘", minutes), field("每秒取樣幾張", fps), field("每天至少幾張圖片", target)),
      total, whichDay,
      h("div", { class: "actions" }, saveButton, stopButton, tryButton),
      status, progress,
      h("p", { class: "muted small" }, `系統要開著才會執行。執行時間到了卻沒開，下次啟動時會補做最近 ${info.catch_up_days} 天。`))),
    h("section", { class: "panel scroll" }, h("table", {},
      h("thead", {}, h("tr", {}, ...["取樣日期", "時段", "短片", "圖片", "人", "短片容量", "狀態", ""].map((text, index) => h("th", { class: index > 1 && index < 6 ? "right" : null }, text)))), rows), disk),
    result);

  return {
    update(next) {
      const before = latest.runs.find((run) => ["queued", "running"].includes(run.status))?.name;
      latest = next;
      const now = JSON.stringify([next.runs, next.next, next.progress, next.settings.enabled]);
      if (now === drawn) return; // 沒有變動就不重畫，否則按鈕會在按下時被換掉
      drawn = now;
      drawStatus();
      drawRuns();
      const finished = before && next.runs.find((run) => run.name === before);
      if (finished?.status === "done" && finished.images) show(before, false);
    },
    close() {},
  };
}

// ---- 啟動 ----

$("#new-project").addEventListener("click", newProject);
$("#project").addEventListener("change", async (event) => {
  const chosen = event.target.value;
  if (!await mayLeave()) { event.target.value = projectId; return; }
  openVideo = "";
  attempt(() => loadProjects(chosen));
});
window.addEventListener("beforeunload", (event) => { if (unsaved) event.preventDefault(); });
attempt(() => loadProjects(sessionStorage.getItem("project")));
