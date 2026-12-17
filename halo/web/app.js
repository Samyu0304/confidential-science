import {
  pearsonP,
  parse,
  interpret,
  paired,
  execute,
  programs,
  methods,
} from "./analysis.js";

const $ = (s) => document.querySelector(s);
const esc = (s) =>
  String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
const short = (s) => (s.length > 36 ? s.slice(0, 34) + "…" : s);
const fmt = (x) =>
  Number(x.toPrecision(4)).toLocaleString("en-US", {
    maximumSignificantDigits: 4,
  });
const symbols = {
  panel: "M4 4h16v16H4zM10 4v16",
  plus: "M12 5v14M5 12h14",
  close: "M6 6l12 12M18 6 6 18",
  file: "M5 3h10l4 4v14H5zM14 3v5h5M8 12h8M8 16h8",
  upload: "M5 15v5h14v-5M12 15V3M7 8l5-5 5 5",
  user: "M5 20a7 6 0 0 1 14 0M12 4a4 4 0 1 0 .01 0",
  gear: "M12 9a3 3 0 1 0 .01 0M9 4l1-2h4l1 2 3 1 2 3-1 3v2l1 3-2 3-3 1-1 2h-4l-1-2-3-1-2-3 1-3v-2L4 8l2-3z",
  book: "M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14",
  shield: "M12 2l8 3v6q0 7-8 11-8-4-8-11V5zM8 12l3 3 5-6",
  download: "M5 16v4h14v-4M12 3v12M7 10l5 5 5-5",
  up: "M12 20V4M5 11l7-7 7 7",
  sliders:
    "M3 7h4m4 0h10M3 17h10m4 0h4M7 7a2 2 0 1 0 4 0 2 2 0 1 0-4 0M13 17a2 2 0 1 0 4 0 2 2 0 1 0-4 0",
  chat: "M20 11a8 8 0 0 1-11 8l-6 2 2-6a8 8 0 1 1 15-4z",
  copy: "M9 9h11v12H9zM5 16H3V3h11v2",
  down: "M6 9l6 6 6-6",
  chart: "M3 4v16h18M7 15l5-6 4 3 5-7",
  code: "M7 7l-5 5 5 5M17 7l5 5-5 5M14 4l-4 16",
};
const icon = (k) =>
  '<svg aria-hidden="true" class="ico" viewBox="0 0 24 24"><path d="' +
  symbols[k] +
  '"/></svg>';
document
  .querySelectorAll("[data-icon]")
  .forEach((e) => e.insertAdjacentHTML("afterbegin", icon(e.dataset.icon)));
const btn = (a, label, cls = "", id = "") =>
  '<button class="' +
  cls +
  '" data-action="' +
  a +
  '" data-id="' +
  id +
  '">' +
  label +
  "</button>";
let cfg = { requests: {} },
  sessions = [],
  files = [],
  active,
  cloud = false,
  busy = false,
  timer,
  pending;
const log = [];
const modal = $("#modal");
function show(title, body) {
  $("#dialog-title").textContent = title;
  $("#content").innerHTML = body;
  if (!modal.open) modal.showModal();
  modal.scrollTop = 0;
}
function notify(msg) {
  if (modal.open) {
    let e = $("#content .error");
    if (!e) {
      e = document.createElement("p");
      e.className = "error";
      $("#content").append(e);
    }
    e.textContent = msg;
    e.scrollIntoView({ block: "nearest" });
    return;
  }
  clearTimeout(timer);
  $("#notice").textContent = msg;
  $("#notice").hidden = false;
  timer = setTimeout(() => ($("#notice").hidden = true), 5000);
}
function download(name, text, type = "text/plain") {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}
function create(file, title = "New analysis") {
  if (active && !active.file && !active.runs.length)
    sessions = sessions.filter((s) => s !== active);
  active = { file, title, runs: [] };
  sessions.unshift(active);
  $("#question").value = "";
  render();
}
function addFile(text, name) {
  const data = parse(text);
  const file = { ...data, name, text };
  files.push(file);
  create(file, name.replace(/\.[^.]+$/, ""));
}
function delimit(values) {
  let min = values.reduce((a, b) => Math.min(a, b)),
    max = values.reduce((a, b) => Math.max(a, b));
  const gap = (max - min) * 0.09 || Math.abs(min) * 0.1 || 1;
  return [min - gap, max + gap];
}
function chart(run) {
  const { x, y, method, result, a, b } = run;
  const narrow = innerWidth < 650,
    W = narrow ? 350 : 700,
    H = narrow ? 230 : 258,
    L = 50,
    R = W - 15,
    T = 19,
    B = H - 48;
  const hist = method === "summary" || method === "change";
  let X = x,
    Y = y,
    counts = [],
    xlabel = a,
    ylabel = b;
  if (hist) {
    const vals = y ? y.map((v, i) => v - x[i]) : x;
    xlabel = y ? "Paired difference" : a;
    ylabel = "Count";
    const [mn, mx] = delimit(vals),
      n = Math.min(20, Math.ceil(Math.sqrt(x.length)));
    counts = Array(n).fill(0);
    vals.forEach(
      (v) =>
        counts[
          Math.min(n - 1, Math.max(0, Math.floor((n * (v - mn)) / (mx - mn))))
        ]++,
    );
    X = [mn, mx];
    Y = [0, ...counts];
  }
  const [x0, x1] = hist ? X : delimit(X),
    [y0, y1] = hist ? [0, Math.max(...counts)] : delimit(Y);
  const px = (v) => L + ((v - x0) / (x1 - x0)) * (R - L),
    py = (v) => B - ((v - y0) / (y1 - y0)) * (B - T);
  const line = (x, y, u, v, c, w = 1) =>
    '<line x1="' +
    x +
    '" y1="' +
    y +
    '" x2="' +
    u +
    '" y2="' +
    v +
    '" stroke="' +
    c +
    '" stroke-width="' +
    w +
    '"/>';
  const label = (x, y, t, anchor = "middle") =>
    '<text x="' +
    x +
    '" y="' +
    y +
    '" text-anchor="' +
    anchor +
    '">' +
    esc(t) +
    "</text>";
  function ticks(min, max, n) {
    const base = 10 ** Math.floor(Math.log10((max - min) / n)),
      step = base * [1, 2, 2.5, 5, 10].find((v) => v * base >= (max - min) / n);
    return Array.from(
      { length: n + 2 },
      (_, i) => (Math.ceil(min / step) + i) * step,
    ).filter((v) => v <= max);
  }
  const tick = (v) =>
    String(+v.toPrecision(3)).length > 6
      ? v.toExponential(1)
      : String(+v.toPrecision(3));
  let svg =
    '<svg xmlns="http://www.w3.org/2000/svg" class="chart" viewBox="0 0 ' +
    W +
    " " +
    H +
    '" role="img" aria-label="' +
    esc(hist ? "Distribution of " + xlabel : a + " versus " + b) +
    '">';
  for (const v of ticks(y0, y1, 5)) {
    if (hist && !Number.isInteger(v)) continue;
    svg +=
      line(L, py(v), R, py(v), "#e4ebe7") +
      label(L - 9, py(v) + 4, tick(v), "end");
  }
  for (const v of ticks(x0, x1, narrow ? 4 : 8))
    svg += label(px(v), B + 17, tick(v));
  svg += line(L, B, R, B, "#c0cfc7") + label((L + R) / 2, H - 5, short(xlabel));
  svg +=
    '<text transform="translate(12 ' +
    (B + T) / 2 +
    ') rotate(-90)" text-anchor="middle">' +
    esc(short(ylabel)) +
    "</text>";
  if (hist) {
    counts.forEach((n, i) => {
      const width = (R - L) / counts.length;
      svg +=
        '<rect x="' +
        (L + i * width + 1) +
        '" y="' +
        py(n) +
        '" width="' +
        (width - 2) +
        '" height="' +
        (B - py(n)) +
        '" fill="#368b77"><title>' +
        n +
        " rows</title></rect>";
    });
  } else {
    if (method !== "spearman") {
      const fit =
        method === "regression" ? result : execute("regression", x, y);
      const at = (t) => py(fit.slope * t + fit.intercept);
      svg +=
        '<svg x="' +
        L +
        '" y="' +
        T +
        '" width="' +
        (R - L) +
        '" height="' +
        (B - T) +
        '" overflow="hidden">' +
        line(0, at(x0) - T, R - L, at(x1) - T, "#cc7848", 2) +
        "</svg>";
    }
    for (let i = 0; i < x.length; i += Math.ceil(x.length / 1000))
      svg +=
        '<circle cx="' +
        px(x[i]) +
        '" cy="' +
        py(y[i]) +
        '" r="' +
        (x.length > 200 ? 2 : narrow ? 3.7 : 4.7) +
        '" stroke="white" stroke-width="1" fill="#157966" opacity=".82"><title>' +
        fmt(x[i]) +
        ", " +
        fmt(y[i]) +
        "</title></circle>";
  }
  return svg + "</svg>";
}
function describe({ a, b, result: r, method, x }) {
  const n = x.length;
  if (method === "summary")
    return (
      a +
      " averaged " +
      fmt(r.mean) +
      " across " +
      n +
      " rows. The median was " +
      fmt(r.median) +
      ", with values from " +
      fmt(r.min) +
      " to " +
      fmt(r.max) +
      " and a sample standard deviation of " +
      fmt(r.sd) +
      "."
    );
  if (method === "change")
    return (
      "Across " +
      n +
      " pairs, the mean change from " +
      a +
      " to " +
      b +
      " was " +
      fmt(r.mean) +
      " (sample SD " +
      fmt(r.sd) +
      "). Each row counts as one pair."
    );
  if (method === "regression")
    return (
      "A one-unit increase in " +
      a +
      " corresponds to a fitted change of " +
      fmt(r.slope) +
      " in " +
      b +
      ". The intercept is " +
      fmt(r.intercept) +
      " (" +
      n +
      " rows)."
    );
  const v = r.r ?? r.rho;
  return (
    "Across " +
    n +
    " observations, " +
    a +
    " and " +
    b +
    " showed " +
    (v === 0 ? "no" : v > 0 ? "a positive" : "a negative") +
    " " +
    (method === "pearson" ? "linear" : "rank") +
    " correlation (" +
    (method === "pearson" ? "r" : "ρ") +
    " = " +
    fmt(v) +
    (r.twoSidedP == null
      ? ""
      : r.twoSidedP < 0.001
        ? ", p < 0.001"
        : ", p = " + fmt(r.twoSidedP)) +
    "). This association alone cannot establish causation."
  );
}
function turn(run, i) {
  const plot = run.method !== "summary" && run.method !== "change";
  const caption =
    run.method === "spearman"
      ? "Raw observations"
      : plot
        ? "Least-squares fit"
        : "Rows per interval";
  return (
    '<article class="turn"><div class="bubble">' +
    esc(run.question) +
    '</div><div class="author"><img src="/mark.svg" alt="">HALO<small>' +
    esc(
      run.provider
        ? run.provider + " program · Local execution"
        : "Local analysis",
    ) +
    '</small></div><p class="answer">' +
    esc(run.answer) +
    "</p>" +
    '<div class="card"><div class="cardhead"><div>' +
    methods[run.method] +
    "<small>" +
    esc(run.file) +
    (run.sample ? " · Synthetic" : "") +
    " · " +
    run.x.length +
    " complete rows" +
    (run.excluded ? " · " + run.excluded + " excluded" : "") +
    '</small></div><span class="badge">' +
    icon("shield") +
    'Data on device</span></div><div class="graph">' +
    chart(run) +
    "</div>" +
    '<div class="cardfooter"><span>' +
    caption +
    (plot && run.x.length > 1000 ? " · sampled points" : "") +
    "</span>" +
    btn("inspect", icon("code") + "Method &amp; code", "", i) +
    "</div></div>" +
    '<div class="actions">' +
    btn("copy", icon("copy") + "Copy", "", i) +
    btn("save", icon("download") + "Chart", "", i) +
    btn("again", icon("sliders") + "Adjust", "", i) +
    "</div></article>"
  );
}
function welcome() {
  return (
    '<div class="start"><img src="/mark.svg" alt=""><h1>What would you like to explore?</h1>' +
    (active.file
      ? "<p>" +
        esc(active.file.name) +
        " · " +
        active.file.rows.length +
        " rows</p>" +
        btn(
          "build",
          icon("chart") + "Choose a method and columns",
          "suggestion",
        ) +
        btn("data", icon("file") + "Inspect the first rows", "suggestion")
      : "<p>Start with a local CSV or TSV. Your rows stay in this tab.</p>" +
        btn("import", icon("upload") + "Choose a dataset", "primary") +
        " " +
        btn("example", "Try the example")) +
    "</div>"
  );
}
function render(scroll = true) {
  const file = active.file;
  $("#question").placeholder = cfg.planner
    ? "Ask your local model about these columns…"
    : "Ask about your data…";
  $("#history").innerHTML = sessions
    .map((s, i) =>
      btn(
        "select",
        icon("chat") + "<span>" + esc(s.title) + "</span>",
        s === active ? "active" : "",
        i,
      ),
    )
    .join("");
  $("#files").innerHTML = files
    .map((f, i) =>
      btn(
        "file",
        icon("file") + "<span>" + esc(f.name) + "</span>",
        f === file ? "active" : "",
        i,
      ),
    )
    .join("");
  $("#title").innerHTML =
    "<span>" + esc(active.title) + "</span>" + icon("down");
  $("#dataset").innerHTML =
    icon("file") + "<span>" + esc(file?.name || "Select dataset") + "</span>";
  $("#mode").textContent = cloud ? "Review before sending" : "Local only";
  $("#feed").innerHTML = active.runs.length
    ? active.runs.map(turn).join("")
    : welcome();
  $("#foot").textContent =
    (cloud ? "Review required before cloud use" : "Local mode") +
    " · " +
    (log.length
      ? log.length + " cloud request(s) this session"
      : "No cloud requests") +
    " · Clears on reload";
  if (scroll)
    $("#scroll").scrollTo({
      top: active.runs.length > 1 ? $("#scroll").scrollHeight : 0,
      behavior: "instant",
    });
}
function run(plan, question, code, provider) {
  const file = active.file,
    { x, y, excluded } = paired(file, plan);
  const result = execute(plan.method, x, y, code);
  if (plan.method === "pearson")
    result.twoSidedP = pearsonP(result.r, x.length);
  const a = file.columns[plan.x].name,
    b = y ? file.columns[plan.y].name : null;
  const entry = {
    sample: !!file.sample,
    ...plan,
    x,
    y,
    excluded,
    result,
    a,
    b,
    plan,
    question,
    code: code || programs[plan.method],
    provider,
    file: file.name,
  };
  entry.answer = describe(entry);
  if (!active.runs.length && active.title !== "Sunlight and growth")
    active.title = short(question);
  active.runs.push(entry);
  $("#question").value = "";
  $("#question").rows = 1;
  render();
}
function request(plan, question) {
  paired(active.file, plan);
  pending = { plan, question };
  if (!cloud) {
    run(plan, question);
    modal.close();
    return;
  }
  const cols = active.file.columns;
  const binding =
    esc(cols[plan.x].name) +
    (plan.method === "summary" ? "" : " and " + esc(cols[plan.y].name));
  show(
    "Review cloud request",
    "<h3>" +
      methods[plan.method] +
      " · " +
      binding +
      "</h3><p>Only this fixed request body goes to " +
      esc(cfg.provider) +
      ". It reveals the method. The provider also receives normal network and account metadata. API charges may apply.</p><pre>" +
      esc(JSON.stringify(cfg.requests[plan.method], null, 2)) +
      '</pre><div class="row">' +
      btn("offline", "Run locally instead") +
      btn("confirm", "Send once", "primary") +
      "</div>",
  );
}
async function generate() {
  const { plan, question } = pending;
  const item = {
    method: plan.method,
    status: "Requested",
    time: new Date().toLocaleTimeString(),
  };
  log.push(item);
  busy = true;
  show(
    "Generating a program",
    "<p>Waiting for " +
      esc(cfg.provider) +
      "… HALO checks the returned formula against synthetic examples before running it locally.</p>",
  );
  try {
    const res = await fetch("/program/" + plan.method, {
      method: "POST",
      headers: { "X-Halo-Token": cfg.token },
    });
    if (!res.ok)
      throw new Error(
        "No usable provider response. Check your key, model and network.",
      );
    const code = await res.json();
    run(plan, question, code, cfg.provider);
    item.status = "Verified";
    modal.close();
  } catch (e) {
    item.status = "Failed";
    show(
      "Cloud run stopped",
      "<p>" +
        esc(e.message) +
        "</p><p>No additional request was sent.</p>" +
        btn("offline", "Run locally instead", "primary"),
    );
  } finally {
    busy = false;
    render(false);
  }
}
function builder(plan, typed = "", suggested = false) {
  if (!active.file) return chooseFile();
  const cols = active.file.columns;
  const options = cols
    .map(
      (c, i) =>
        '<option value="' +
        i +
        '">' +
        esc(c.name) +
        " (" +
        c.count +
        ")</option>",
    )
    .join("");
  show(
    "Choose an analysis",
    (suggested
      ? "<p>Your local model suggested this plan. Check the method and column order before continuing.</p>"
      : typed
        ? "<p>I couldn’t confidently match that question. Select the calculation and check the columns below.</p>"
        : "") +
      '<label for="method">Method</label><select id="method">' +
      Object.entries(methods)
        .map(([k, v]) => '<option value="' + k + '">' + v + "</option>")
        .join("") +
      "</select>" +
      '<label for="x">First column (x)</label><select id="x">' +
      options +
      '</select><div id="second"><label for="y">Second column (y)</label><select id="y">' +
      options +
      '</select></div><p id="hint"></p><div class="row">' +
      btn("apply", cloud ? "Review request" : "Run analysis", "primary") +
      "</div>",
  );
  $("#method").value =
    plan?.method || (cols.length === 1 ? "summary" : "pearson");
  $("#x").value = plan?.x ?? 0;
  $("#y").value = plan?.y ?? 1;
  function hint() {
    const method = $("#method").value;
    $("#second").hidden = method === "summary";
    $("#hint").textContent =
      {
        pearson: "Measure the linear association between x and y.",
        spearman: "Compare ranks, using average ranks for ties.",
        change:
          "Subtract x from y in each row. Use matched observations with the same units.",
        summary: "Compute mean, median, range and sample standard deviation.",
        regression: "Fit a straight line predicting y from x.",
      }[method] + " Incomplete rows are excluded.";
  }
  $("#method").onchange = hint;
  hint();
}
function offerPlanner(question) {
  pending = { question };
  show(
    "Interpret on this computer",
    '<p>Send this question and the numeric column names to your local GGUF model at 127.0.0.1? No rows are included. You can review the suggestion before running it.</p><div class="row">' +
      btn("build", "Choose manually") +
      btn("suggest", "Ask local model", "primary") +
      "</div>",
  );
}
async function suggest() {
  busy = true;
  show(
    "Planning locally",
    "<p>Choosing a method and matching column names…</p>",
  );
  try {
    const body = JSON.stringify({
      question: pending.question,
      columns: active.file.columns.map((c) => c.name),
    });
    const res = await fetch("/suggest", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Halo-Token": cfg.token,
      },
      body,
    });
    const plan = await res.json();
    if (res.ok && Object.hasOwn(methods, plan.method)) builder(plan, "", true);
    else builder(null, pending.question);
  } catch {
    builder(null, pending.question);
  } finally {
    busy = false;
  }
}
function chooseFile() {
  show(
    "Choose a local dataset",
    "<p>CSV or TSV, up to 5 MB. Use a header row and at least two observations. The file stays in this tab.</p>" +
      files
        .map((f, i) => btn("file", icon("file") + esc(f.name), "suggestion", i))
        .join("") +
      '<div class="row">' +
      btn("example", "Use example") +
      btn("import", "Choose file", "primary") +
      "</div>",
  );
}
function preview() {
  const d = active.file;
  if (!d) return chooseFile();
  const cells = (row, tag) =>
    "<tr>" +
    row.map((c) => "<" + tag + ">" + esc(c) + "</" + tag + ">").join("") +
    "</tr>";
  show(
    d.name,
    "<p>" +
      d.rows.length +
      " rows · " +
      d.columns.length +
      ' numeric columns · First 8 rows</p><div class="table"><table><thead>' +
      cells(d.headers, "th") +
      "</thead><tbody>" +
      d.rows
        .slice(0, 8)
        .map((r) => cells(r, "td"))
        .join("") +
      '</tbody></table></div><div class="row">' +
      btn("choose", "Switch file") +
      btn("build", "Analyse", "primary") +
      "</div>",
  );
}
function dataReport(r) {
  return [
    r.question,
    r.answer,
    "File: " + r.file + (r.sample ? " (synthetic)" : ""),
    "Method: " + methods[r.method],
    "x: " + r.a,
    ...(r.b ? ["y: " + r.b] : []),
    "Rows used: " + r.x.length + "; excluded: " + r.excluded,
    JSON.stringify(r.result),
    "Program: " + (r.provider || "built in"),
    JSON.stringify(r.code),
  ].join("\n");
}
function sidebar(open) {
  $("#shell").className = open ? "expanded" : "collapsed";
}
async function example() {
  let file = files.find((f) => f.sample);
  if (!file) {
    addFile(
      window.HALO_SAMPLE ?? (await (await fetch("/light.csv")).text()),
      "greenhouse.csv",
    );
    file = active.file;
    file.sample = true;
  } else create(file);
  active.title = "Sunlight and growth";
  run(
    { method: "pearson", x: 1, y: 2 },
    "How strongly is sunlight correlated with plant growth?",
  );
}
async function act(action, id, target) {
  const r = active.runs[id];
  if (action !== "menu" && innerWidth <= 820) sidebar(false);
  switch (action) {
    case "research":
      if (cfg.research) {
        location.hash = "";
        location.reload();
        return;
      }
      return show(
        "Run the research agent",
        "<p>On Apple silicon, start Docker Desktop, install uv and run</p><pre>uv run --no-project --python 3.12 --with mlx-lm==0.32.2 python -m halo --mlx</pre><p>For an existing local model server on Mac or Linux run</p><pre>docker build -t halo-analysis:1 halo/sandbox\npython3 -m halo --local-model MODEL_ID --local-port 8080</pre><p>Use your local model ID and port. See guides/agent.md for setup.</p>",
      );
    case "menu":
      return sidebar(
        innerWidth <= 820
          ? !$("#shell").classList.contains("expanded")
          : $("#shell").classList.contains("collapsed"),
      );
    case "close":
      return modal.close();
    case "new": {
      const file = active.file;
      create(file);
      $("#question").focus();
      return;
    }
    case "example":
      modal.close();
      return example();
    case "import":
      return $("#upload").click();
    case "choose":
      return chooseFile();
    case "data":
      return preview();
    case "select":
      active = sessions[id];
      $("#question").value = "";
      return render();
    case "file":
      modal.close();
      if (active.file !== files[id]) create(files[id]);
      return preview();
    case "build":
      return builder(active.runs.at(-1)?.plan);
    case "again":
      return builder(r.plan);
    case "apply": {
      const method = $("#method").value,
        x = $("#x").selectedIndex,
        y = $("#y").selectedIndex;
      const names = active.file.columns;
      return request(
        { method, x, y },
        methods[method] +
          " for " +
          names[x].name +
          (method === "summary" ? "" : " and " + (names[y]?.name || "")),
      );
    }
    case "suggest":
      return suggest();
    case "confirm":
      return generate();
    case "offline":
      run(pending.plan, pending.question);
      return modal.close();
    case "copy":
      await navigator.clipboard.writeText(r.answer);
      return notify("Copied answer");
    case "save": {
      const plot = target
        .closest(".turn")
        .querySelector("svg.chart")
        .cloneNode(true);
      const [, , width, height] = plot.getAttribute("viewBox").split(" ");
      plot.setAttribute("width", width);
      plot.setAttribute("height", height);
      plot.querySelectorAll("text").forEach((e) => {
        e.setAttribute("font-family", "sans-serif");
        e.setAttribute("font-size", "12");
        e.setAttribute("fill", "#314d43");
      });
      return download(
        "halo-chart.svg",
        new XMLSerializer().serializeToString(plot),
        "image/svg+xml",
      );
    }
    case "export":
      if (!active.runs.length)
        return notify("Run an analysis before exporting.");
      return download(
        "halo-report.txt",
        active.title + "\n\n" + active.runs.map(dataReport).join("\n\n---\n\n"),
      );
    case "inspect":
      return show(
        "Method & code",
        "<p>" +
          esc(methods[r.method]) +
          " · " +
          r.x.length +
          " complete rows · " +
          r.excluded +
          " excluded</p><p>x = " +
          esc(r.a) +
          (r.b ? "<br>y = " + esc(r.b) : "") +
          "</p><pre>" +
          esc(JSON.stringify(r.result, null, 2)) +
          "</pre><h3>" +
          (r.provider ? "Verified cloud" : "Built-in") +
          " formula</h3><pre>" +
          esc(JSON.stringify(r.code, null, 2)) +
          "</pre><p>Sample statistics use n − 1. No adjustment for other variables is made.</p>" +
          (r.method === "pearson"
            ? "<p>The two-sided p-value is calculated locally for at least three independent pairs, assuming bivariate normality and zero population correlation under the null. No multiple-testing correction is applied.</p>"
            : ""),
      );
    case "manage":
      return show(
        "Conversation",
        '<label for="rename">Name</label><input type="text" id="rename" maxlength="70" value="' +
          esc(active.title) +
          '"><div class="row">' +
          btn("delete", "Delete conversation", "danger") +
          btn("rename", "Save", "primary") +
          "</div><p>Deleting a conversation leaves the file available in this tab.</p>",
      );
    case "rename":
      active.title = $("#rename").value.trim() || active.title;
      modal.close();
      return render(false);
    case "delete":
      if (!confirm("Delete this conversation from the session?")) return;
      sessions = sessions.filter((x) => x !== active);
      modal.close();
      if (!sessions.length) return create(null);
      active = sessions[0];
      return render();
    case "audit":
      return show(
        "Privacy log",
        "<p>Data rows and results are processed in this tab. If enabled, the local model can see the question and numeric column names after approval. Only approved generic programming requests can leave this workspace.</p>" +
          (log.length
            ? log
                .map(
                  (item) =>
                    "<h3>" +
                    esc(item.time) +
                    " · " +
                    item.status +
                    "</h3><pre>" +
                    esc(JSON.stringify(cfg.requests[item.method], null, 2)) +
                    "</pre>",
                )
                .join("")
            : "<p>No cloud requests this session.</p>") +
          "<p>This log records attempts by HALO, not other browser or system traffic. Closing or reloading clears the session. Exported files and clipboard copies remain.</p>" +
          btn("settings", "Workspace settings"),
      );
    case "settings":
      return show(
        "Personal workspace",
        "<h3>Program source</h3><p>Built-in programs run offline. Cloud mode asks a provider for a generic formula after you review the request. The method can still reveal research intent.</p>" +
          btn(
            "local",
            (cloud ? "" : "✓ ") + "Built-in · Local only",
            "suggestion",
          ) +
          (cfg.provider
            ? btn(
                "cloud",
                (cloud ? "✓ " : "") + esc(cfg.provider + " · " + cfg.model),
                "suggestion",
              )
            : "<p>Cloud mode is disabled. To enable it, start HALO with a provider key and model as described in the README.</p>") +
          "<h3>Session</h3><p>Nothing is saved automatically. Export reports before reloading.</p>" +
          btn("clear", "Clear workspace", "danger"),
      );
    case "cloud":
    case "local":
      cloud = action === "cloud";
      modal.close();
      render(false);
      return notify(
        cloud ? "Review required for each cloud request" : "Local only",
      );
    case "clear":
      return show(
        "Clear this session?",
        "<p>Remove all files, conversations and log entries from this tab?</p>" +
          btn("reset", "Clear session", "danger"),
      );
    case "reset":
      files = [];
      sessions = [];
      log.length = 0;
      pending = null;
      $("#content").replaceChildren();
      cloud = false;
      modal.close();
      return create(null);
    case "help":
      return show(
        "Quick guide",
        "<p>Start with the synthetic greenhouse data or add a local CSV or TSV. The question box recognises five methods and column names. Use Analysis to choose columns explicitly.</p><pre>Correlate sunlight and growth\nPredict growth from sunlight\nSpearman correlation of water and growth\nSummarise growth\nPaired change from before to after</pre><p>For paired change, name the earlier measurement first. Use compatible units. A follow-up such as “Try Spearman” reuses the last pair.</p><p>The opening analysis uses synthetic data and runs locally. Click the filename to inspect your rows. Use the download icon to save the active conversation.</p>" +
          btn("example", "Load example") +
          btn("settings", "Settings"),
      );
  }
}
if (!window.HALO_SAMPLE) {
  try {
    cfg = await (await fetch("/config")).json();
  } catch {
    notify("Could not load workspace settings. Restart HALO and reload.");
  }
}
if (cfg.research && location.hash !== "#quick") {
  const { workspace } = await import("./research.js");
  await workspace({
    $,
    esc,
    short,
    btn,
    icon,
    cfg,
    modal,
    show,
    notify,
    download,
    sidebar,
  });
} else {
  if (!window.HALO_SAMPLE) {
    $("#new").insertAdjacentHTML(
      "afterend",
      btn("research", icon("code") + "Research agent"),
    );
  }
  modal.addEventListener("close", () => {
    if (!modal.open) {
      pending = null;
      $("#content").replaceChildren();
    }
  });
  document.addEventListener("click", (e) => {
    const b = e.target.closest("[data-action]");
    if (b && !busy)
      act(b.dataset.action, +b.dataset.id, b).catch((err) =>
        notify(err.message),
      );
  });
  modal.addEventListener("cancel", (e) => {
    if (busy) e.preventDefault();
  });
  $("#upload").onchange = async (e) => {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    try {
      if (file.size > 5_000_000)
        throw new Error("Choose a file smaller than 5 MB.");
      const raw = await file.arrayBuffer();
      addFile(new TextDecoder("utf-8", { fatal: true }).decode(raw), file.name);
      preview();
    } catch (e) {
      notify(e.message);
    }
  };
  $("#ask").onsubmit = (e) => {
    e.preventDefault();
    if (busy) return;
    const question = $("#question").value.trim();
    if (!active.file) return chooseFile();
    if (cfg.planner && question) return offerPlanner(question);
    const plan = interpret(
      question,
      active.file.columns,
      active.runs.at(-1)?.plan,
    );
    if (!plan) return builder(active.runs.at(-1)?.plan, question);
    try {
      request(plan, question);
    } catch (e) {
      notify(e.message);
    }
  };
  $("#question").onkeydown = (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      $("#ask").requestSubmit();
    }
  };
  $("#question").oninput = (e) =>
    (e.target.rows = Math.min(4, e.target.value.split("\n").length));
  matchMedia("(max-width:649px)").addEventListener("change", () =>
    render(false),
  );
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && innerWidth <= 820) sidebar(false);
  });
  try {
    await example();
  } catch (e) {
    create(null);
    notify(e.message);
  }
}
