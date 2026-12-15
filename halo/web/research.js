// Server-backed conversations. Never feed model output to an HTML/Markdown interpreter.
export async function workspace({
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
}) {
  const phases = {
    starting: "Preparing the workspace",
    inspect: "Inspecting files locally",
    generalize: "Preparing a generic coding request",
    code: "Writing the analysis module",
    test: "Running synthetic checks",
    execute: "Analysing your files locally",
    report: "Writing the report",
  };
  const examples = [
    "Fit a linear model of growth using sunlight and water. Report the adjusted sunlight slope and its 95% confidence interval. Plot the relationship.",
    "Which observations have the most influence on the relationship between water and growth? Compare the estimates with and without them.",
  ];
  const hints = {
    starting: "Preparing a temporary workspace on this computer.",
    inspect: "Checking the columns, file structure and missing values.",
    generalize: "Separating the coding request from the details of your task.",
    code: "Generating a reusable Python function and synthetic test cases.",
    test: "Running the generated tests without access to your attachments.",
    execute: "Running Python on read-only copies of your files.",
    report: "Summarising the computed output and checking the figure status.",
  };
  let sessions = [],
    current,
    running,
    cloud = !!cfg.provider,
    audit = [];
  const q = $("#question"),
    upload = $("#upload");
  q.maxLength = 10000;
  upload.multiple = true;
  upload.accept = ".csv,.tsv,.parquet,.mtx,.h5ad,.h5,.json,.txt";
  $("#shell").classList.add("research");
  $("#new").innerHTML = icon("plus") + "New task";
  $("#new").insertAdjacentHTML(
    "afterend",
    btn("quick", icon("chart") + "Quick calculations"),
  );
  $(".datasets .side-title").textContent = "Task files";
  $(".datasets button").innerHTML = icon("upload") + "Attach files";
  $("#build").textContent = "";
  $("#build").title = "Model settings";
  $("#build").setAttribute("aria-label", "Model settings");
  $("#build").dataset.action = "settings";
  $("#build").innerHTML = icon("sliders") + "<span>Models</span>";
  $("#privacy").setAttribute("aria-label", "Privacy log");
  const sample = await (await fetch("/light.csv")).blob();
  const demo = () => new File([sample], "greenhouse.csv");
  function fresh(files = []) {
    if (current && !current.turns.length && !current.files.length)
      sessions = sessions.filter((s) => s !== current);
    current = { title: "New research task", files, turns: [], draft: "" };
    sessions.unshift(current);
    q.value = "";
    q.rows = 1;
    render();
  }
  function article(raw) {
    return raw
      .trim()
      .split(/\n+/)
      .map((line) => {
        let safe = esc(line)
          .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
          .replace(/`([^`\n]+)`/g, "<code>$1</code>");
        if (/^#{1,6} /.test(line))
          return "<h3>" + safe.replace(/^#+ /, "") + "</h3>";
        return "<p>" + safe.replace(/^[-*] /, "• ") + "</p>";
      })
      .join("");
  }
  function turn(t, i) {
    const r = t.state;
    let html =
      '<article class="turn"><div class="bubble">' +
      esc(t.question) +
      '</div><div class="author"><img src="/mark.svg" alt="">HALO<small>' +
      esc(t.names.join(" · ")) +
      "</small></div>";
    if (r.status === "done") {
      html += '<div class="report">' + article(r.report) + "</div>";
      if (r.output.length < 280)
        html += '<pre class="evidence">' + esc(r.output) + "</pre>";
      if (r.figure)
        html +=
          '<img alt="Figure produced by the analysis" class="figure" src="data:image/png;base64,' +
          esc(r.figure) +
          '">';
      html +=
        '<div class="receipt">' +
        icon("shield") +
        esc(
          r.requests.length
            ? r.requests.length +
                " approved coding request" +
                (r.requests.length === 1 ? "" : "s") +
                " · Executed locally"
            : "Local models · Executed locally",
        ) +
        '</div><div class="actions">' +
        btn("inspect", icon("code") + "Code & output", "", i) +
        btn("save", icon("download") + "Report", "", i) +
        (r.figure ? btn("figure", icon("chart") + "Figure", "", i) : "") +
        btn("copy", icon("copy") + "Copy", "", i) +
        "</div>";
    } else if (["error", "cancelled"].includes(r.status)) {
      html +=
        '<p class="error">' +
        esc(
          r.status === "cancelled"
            ? "Stopped. No further requests will be sent."
            : (phases[r.stage] || "Analysis") + " · " + r.message,
        ) +
        "</p>" +
        btn("retry", "Edit and retry", "", i);
    } else {
      const review = r.status === "review";
      const steps = Object.keys(phases).slice(1);
      const marker = steps.indexOf(r.stage);
      const track =
        '<div class="stage-track" aria-hidden="true">' +
        steps
          .map(
            (s, i) =>
              '<span class="' + (i <= marker ? "filled" : "") + '"></span>',
          )
          .join("") +
        "</div>";
      html +=
        '<div class="progress">' +
        track +
        '<div class="line" role="status"><span class="' +
        (review ? "waiting" : "pulse") +
        '"></span>' +
        esc(review ? "Your approval is needed" : phases[r.stage]) +
        "</div><p>" +
        esc(
          review
            ? "Check the generic request before it goes to " +
                cfg.provider +
                "."
            : hints[r.stage] || "Working locally.",
        ) +
        '</p><div class="line">' +
        (review ? btn("review", "Review request", "primary") : "") +
        btn("stop", "Stop") +
        '<small id="elapsed"></small></div></div>';
    }
    return html + "</article>";
  }
  function render(scroll = true) {
    const hasFiles = current.files.length;
    const locked = !!running;
    $("#title").innerHTML =
      "<span>" + esc(current.title) + "</span>" + icon("down");
    $("#history").innerHTML = sessions
      .map((s, i) =>
        btn(
          "select",
          icon("chat") + "<span>" + esc(s.title) + "</span>",
          s === current ? "active" : "",
          i,
        ),
      )
      .join("");
    $("#files").innerHTML = current.files
      .map((f, i) =>
        btn("data", icon("file") + "<span>" + esc(f.name) + "</span>", "", i),
      )
      .join("");
    $("#dataset").innerHTML =
      icon("file") +
      "<span>" +
      esc(
        hasFiles === 1
          ? current.files[0].name
          : hasFiles
            ? hasFiles + " files"
            : "Attach data",
      ) +
      "</span>";
    $("#mode").textContent = cloud ? "Reviewed cloud coding" : "Local models";
    $("#feed").innerHTML = current.turns.length
      ? current.turns.map(turn).join("")
      : `
  <div class="start taskstart"><img alt="" src="/mark.svg"><h1>What would you like to find out?</h1>
   <p>${hasFiles ? "Describe the question and what you want in the report." : "Attach your data and describe the task. HALO writes and tests the code, runs it locally and returns a report."}</p>
   ${hasFiles ? btn("data", icon("file") + "Review task files") : btn("import", icon("upload") + "Attach files", "primary")}
   ${hasFiles ? "" : '<div class="sample-label">Try the synthetic greenhouse dataset</div>' + examples.map((e, i) => btn("sample", icon("chart") + "<span>" + esc(e) + "</span>", "suggestion", i)).join("")}
  </div>`;
    q.placeholder = locked
      ? "Research in progress…"
      : current.turns.length
        ? "Ask a follow-up about these files…"
        : "Describe your research task…";
    q.disabled = locked;
    $("#submit").disabled = locked;
    $("#foot").textContent = cloud
      ? "Local analysis · Review each request to " + cfg.provider
      : "Local model · Python runs in Docker · No cloud coder";
    if (scroll) {
      const last = $("#feed .turn:last-child");
      $("#scroll").scrollTop = last ? last.offsetTop - 15 : 0;
    }
  }
  function attach(items) {
    if (running) return;
    const next = [...current.files, ...items];
    if (next.length > 12 || next.reduce((n, f) => n + f.size, 0) > 32000000)
      return notify("Choose up to 12 files totalling 32 MB.");
    if (new Set(next.map((f) => f.name.toLowerCase())).size !== next.length)
      return notify("Each attachment must have a different name.");
    if (
      next.some(
        (f) =>
          !f.size ||
          !/^[_\p{L}\p{N}][\p{L}\p{N}_ .()-]*\.(csv|tsv|parquet|mtx|h5ad|h5|json|txt)$/iu.test(
            f.name,
          ) ||
          f.name.length > 151,
      )
    )
      return notify(
        "Check the file type and name. Use nonempty files with simple names.",
      );
    if (current.turns.length) fresh(next);
    else current.files = next;
    render();
    q.focus();
  }
  function toData(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onerror = () => reject(Error("Could not read " + file.name));
      reader.onload = () =>
        resolve({ name: file.name, data: reader.result.split(",")[1] });
      reader.readAsDataURL(file);
    });
  }
  async function api(action, data) {
    const res = await fetch("/research/" + action, {
      method: "POST",
      headers: {
        "X-Halo-Token": cfg.token,
        "Content-Type": "application/json",
      },
      body: JSON.stringify(data),
    });
    const json = await res.json();
    if (!res.ok)
      throw Error(json.message || "The run expired or could not be reached.");
    return json;
  }
  async function follow(t, state) {
    let errors = 0;
    while (running === t) {
      const prev = t.state;
      t.started ??= Date.now();
      if ($("#elapsed")) {
        const seconds = Math.floor((Date.now() - t.started) / 1000);
        $("#elapsed").textContent =
          Math.floor(seconds / 60) +
          ":" +
          String(seconds % 60).padStart(2, "0") +
          " elapsed";
      }
      t.state = state;
      for (const body of state.requests.slice(t.logged)) {
        audit.push({ body, time: new Date().toLocaleTimeString() });
        t.logged++;
      }
      if (["done", "error", "cancelled"].includes(state.status)) {
        running = null;
        if (modal.open) modal.close();
        sessionStorage.removeItem("haloRun");
        render();
        await api("forget", { id: state.id }).catch(() => {});
        return;
      }
      if (state.id) sessionStorage.setItem("haloRun", state.id);
      if (prev.stage !== state.stage || prev.status !== state.status) render();
      await new Promise((resolve) => setTimeout(resolve, 900));
      try {
        state = await api("status", { id: state.id });
        errors = 0;
      } catch (e) {
        if (++errors > 4) throw e;
      }
    }
  }
  function failed(t, e) {
    running = null;
    t.state = { ...t.state, status: "error", message: e.message };
    render();
  }
  async function start() {
    const question = q.value.trim();
    if (running || !question) return;
    if (!current.files.length) {
      notify("Attach the files for this task first.");
      return upload.click();
    }
    const previous = current.turns
      .filter((t) => t.state.status === "done")
      .at(-1);
    const task = previous
      ? "Previous task for context: " +
        previous.question.slice(0, 650) +
        "\nPrevious computed output: " +
        previous.state.output.slice(0, 1000) +
        "\nNew task (recompute from the files): " +
        question
      : question;
    const t = {
      question,
      names: current.files.map((f) => f.name),
      state: { stage: "starting", status: "running", requests: [] },
      logged: 0,
    };
    running = t;
    if (!current.turns.length) current.title = short(question);
    current.turns.push(t);
    q.value = current.draft = "";
    q.rows = 1;
    render();
    try {
      const files = await Promise.all(current.files.map(toData));
      const state = await api("start", { task, files, cloud });
      if (t.stopRequested) await api("cancel", { id: state.id });
      await follow(t, state);
    } catch (e) {
      failed(t, e);
    }
  }
  function fileDialog() {
    if (!current.files.length) return upload.click();
    show(
      "Task files",
      current.files
        .map(
          (f, i) =>
            '<div class="row fileline"><span>' +
            esc(f.name) +
            "<small>" +
            Math.ceil(f.size / 1000) +
            " KB</small></span>" +
            btn("remove", "Remove", "", i) +
            "</div>",
        )
        .join("") +
        "<p>HALO copies these files to temporary storage on this computer. The local model can read inspection results. Changing attachments starts a new task.</p>" +
        btn("import", "Attach more files"),
    );
  }
  function markdown(t) {
    return (
      "# " +
      t.question +
      "\n\nFiles: " +
      t.names.join(", ") +
      "\n\n" +
      t.state.report +
      "\n\n## Computed output\n\n" +
      t.state.output +
      "\n"
    );
  }
  async function act(action, id) {
    if (action !== "menu" && innerWidth <= 820) sidebar(false);
    const t = current.turns[id],
      r = t?.state;
    if (
      running &&
      !["menu", "close", "stop", "audit", "review", "approve", "help"].includes(
        action,
      )
    )
      return notify("Stop or finish this task first.");
    switch (action) {
      case "menu":
        return sidebar(
          innerWidth <= 820
            ? !$("#shell").classList.contains("expanded")
            : $("#shell").classList.contains("collapsed"),
        );
      case "new":
        return fresh();
      case "select":
        current = sessions[id];
        q.value = current.draft;
        render();
        return;
      case "close":
        return modal.close();
      case "data":
        return fileDialog();
      case "import":
        modal.close();
        return upload.click();
      case "remove": {
        const files = current.files.filter((_, i) => i !== id);
        if (current.turns.length) fresh(files);
        else current.files = files;
        modal.close();
        return render();
      }
      case "sample":
        attach([demo()]);
        q.value = current.draft = examples[id];
        q.rows = 3;
        q.focus();
        return;
      case "retry":
        q.value = current.draft = t.question;
        q.focus();
        return;
      case "manage":
        return show(
          "Conversation",
          '<label for="rename">Name</label><input id="rename" type="text" maxlength="80" value="' +
            esc(current.title) +
            '"><div class="row">' +
            btn("delete", "Delete conversation", "danger") +
            btn("rename", "Save", "primary") +
            "</div>",
        );
      case "rename":
        current.title = $("#rename").value.trim() || current.title;
        modal.close();
        return render(false);
      case "delete":
        if (
          !confirm(
            "Delete this conversation and its attachments from this tab?",
          )
        )
          return;
        sessions = sessions.filter((s) => s !== current);
        modal.close();
        current = sessions[0];
        if (!current) return fresh();
        q.value = current.draft;
        return render();
      case "quick":
        return show(
          "Quick calculations",
          "<p>Open the five built-in calculations in a new tab. Your research session stays here.</p>" +
            btn("open-quick", "Open calculations", "primary"),
        );
      case "open-quick":
        window.open("/#quick", "_blank", "noopener");
        return modal.close();
      case "help":
        return show(
          "Research agent",
          "<p>Choose one or more files, describe what to investigate and specify any checks or figures. You can use CSV, TSV, JSON, TXT, Parquet, MTX, H5 and H5AD files, up to 12 files and 32 MB total.</p><p>HALO inspects the files, writes and tests a Python module, and runs it in Docker. The local model drafts a report from the printed evidence. Check the numbers and the code before relying on it.</p><p>Follow-ups reuse the files and a short excerpt of the previous result. Save reports before reloading. Reattach files after reconnecting to an active run.</p>",
        );
      case "settings":
        return show(
          "Models",
          "<h3>Local researcher</h3><p>" +
            esc(cfg.research.local) +
            (cfg.research.port
              ? " · 127.0.0.1:" + cfg.research.port
              : " · MLX on this Mac") +
            "</p><p>This model receives your question, file previews and results. Use a trusted local server and public or synthetic data.</p><h3>Code writer</h3>" +
            btn("local", (!cloud ? "✓ " : "") + "Local model", "suggestion") +
            (cfg.provider
              ? btn(
                  "cloud",
                  (cloud ? "✓ " : "") + esc(cfg.provider + " · " + cfg.model),
                  "suggestion",
                )
              : "<p>For cloud coding, start HALO with --cloud and --model. Keep the provider key in the server environment.</p>") +
            "<p>Review every cloud request before sending. An abstract description can still reveal your research intent.</p>" +
            btn("clear", "Clear session", "danger"),
        );
      case "local":
      case "cloud":
        cloud = action === "cloud";
        modal.close();
        return render(false);
      case "clear":
        if (
          confirm(
            "Delete all conversations, files and log entries in this tab?",
          )
        ) {
          sessions = [];
          current = null;
          audit = [];
          modal.close();
          fresh();
        }
        return;
      case "stop":
        modal.close();
        running.stopRequested = true;
        if (running.state.id) await api("cancel", { id: running.state.id });
        return;
      case "review": {
        const pending = running.state.pending;
        if (!pending) return;
        show(
          "Review cloud request",
          "<p>Check for identifying details. The provider can infer the method and may charge for this call. HALO will send this body to " +
            esc(cfg.provider) +
            ".</p><pre>" +
            esc(JSON.stringify(pending.body, null, 2)) +
            "</pre><div class='row'>" +
            btn("stop", "Stop task") +
            btn("approve", "Send once", "primary") +
            "</div>",
        );
        modal.dataset.token = pending.token;
        return;
      }
      case "approve": {
        const token = modal.dataset.token;
        modal.close();
        await api("approve", { id: running.state.id, token });
        return;
      }
      case "audit":
        return show(
          "Privacy log",
          "<p>The local model sees your task, file inspection and results. Generated Python runs in temporary Docker containers. Only coding requests you approve go to a configured cloud provider. They can still contain sensitive details.</p>" +
            (audit.length
              ? audit
                  .map(
                    (a) =>
                      "<h3>" +
                      esc(a.time) +
                      " · " +
                      esc(cfg.provider) +
                      " · Approved</h3><pre>" +
                      esc(JSON.stringify(a.body, null, 2)) +
                      "</pre>",
                  )
                  .join("")
              : "<p>No cloud requests approved in this tab.</p>") +
            "<p>This log covers HALO requests. Model servers and providers may keep their own logs.</p>",
        );
      case "inspect":
        return show(
          "Code & output",
          "<h3>Computed output</h3><pre>" +
            esc(r.output) +
            "</pre><h3>Analysis script</h3><pre>" +
            esc(r.script) +
            "</pre><h3>Tested module</h3><pre>" +
            esc(r.utility) +
            "</pre><p>Generated code is untrusted. Review it before use.</p>" +
            btn("source", "Save code as text", "", id),
        );
      case "source":
        return download(
          "halo-code.txt",
          "# utility.py\n" + r.utility + "\n# analysis.py\n" + r.script,
        );
      case "copy":
        await navigator.clipboard.writeText(r.report);
        return notify("Report copied");
      case "figure": {
        const a = document.createElement("a");
        a.download = "halo-figure.png";
        a.href = "data:image/png;base64," + r.figure;
        a.click();
        return;
      }
      case "export":
      case "save": {
        const done = t
          ? [t]
          : current.turns.filter((x) => x.state.status === "done");
        if (!done.length) return notify("Complete a task before exporting.");
        return download(
          "halo-report.md",
          done.map(markdown).join("\n---\n"),
          "text/markdown",
        );
      }
    }
  }
  document.addEventListener("click", (e) => {
    const b = e.target.closest("[data-action]");
    if (b)
      act(b.dataset.action, Number(b.dataset.id)).catch((e) =>
        notify(e.message),
      );
  });
  modal.onclose = () => {
    if (!modal.open) $("#content").replaceChildren();
  };
  $("#ask").onsubmit = (e) => {
    e.preventDefault();
    start();
  };
  q.oninput = () => {
    current.draft = q.value;
    q.rows = Math.min(4, q.value.split("\n").length);
  };
  q.onkeydown = (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      start();
    }
  };
  upload.onchange = () => {
    attach(Array.from(upload.files));
    upload.value = "";
  };
  document.ondragover = (e) => e.preventDefault();
  document.ondrop = (e) => {
    e.preventDefault();
    if (e.dataTransfer.files.length) attach([...e.dataTransfer.files]);
  };
  fresh();
  const saved = sessionStorage.getItem("haloRun");
  if (saved) {
    try {
      const state = await api("status", { id: saved });
      const t = {
        question: "Reconnected research task",
        names: [],
        logged: 0,
        state,
      };
      current.turns.push(t);
      running = t;
      render();
      follow(t, state).catch((e) => failed(t, e));
    } catch {
      sessionStorage.removeItem("haloRun");
    }
  }
}
