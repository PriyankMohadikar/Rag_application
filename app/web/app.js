// Folio landing page: backend status, sequential upload queue, document library.
// Talks only to this FastAPI server (/health, /documents, /documents/upload).

(() => {
  const $ = (sel) => document.querySelector(sel);
  const state = {
    supported: [".pdf", ".docx", ".txt", ".md"],
    maxMb: 25,
    queue: [],        // { file, el, status }
    running: false,
    newIds: new Set(),
  };

  const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
  const ext = (name) => (name.match(/\.[^.]+$/)?.[0] || "").toLowerCase();
  const fmtSize = (b) => b < 1024 * 1024 ? `${Math.max(1, Math.round(b / 1024))} KB` : `${(b / 1048576).toFixed(1)} MB`;

  function fmtWhen(iso) {
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return "-";
    const mins = Math.round((Date.now() - d.getTime()) / 60000);
    if (mins < 1) return "just now";
    if (mins < 60) return `${mins} min ago`;
    if (mins < 60 * 24) return `${Math.round(mins / 60)} h ago`;
    return d.toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
  }

  async function errorText(resp) {
    try {
      const body = await resp.json();
      const d = body.detail;
      if (Array.isArray(d)) return d.map((x) => x.msg || JSON.stringify(x)).join("; ");
      return d || `HTTP ${resp.status}`;
    } catch {
      return `HTTP ${resp.status}`;
    }
  }

  // --- Status ---------------------------------------------------------------
  async function loadHealth() {
    const pill = $("#status");
    const text = $("#status-text");
    try {
      const resp = await fetch("/health");
      const h = await resp.json();
      const o = h.ollama || {};
      state.supported = h.supported_extensions || state.supported;
      state.maxMb = h.max_upload_mb || state.maxMb;
      $("#limits").textContent =
        `${state.supported.map((e) => e.slice(1).toUpperCase()).join(", ")} · up to ${state.maxMb} MB each`;
      $("#file-input").accept = state.supported.join(",");
      if (o.llm_model) $("#llm-model").textContent = o.llm_model;
      if (o.embedding_model) $("#embed-model").textContent = o.embedding_model;
      document.querySelectorAll(".js-chat-link").forEach((a) => { a.href = h.chat_ui_url || a.href; });

      if (!o.reachable) {
        pill.dataset.state = "down"; text.textContent = "Ollama not running";
        pill.title = o.error || "";
      } else if (!o.llm_model_installed || !o.embedding_model_installed) {
        const missing = [!o.embedding_model_installed && o.embedding_model, !o.llm_model_installed && o.llm_model]
          .filter(Boolean).join(", ");
        pill.dataset.state = "warn"; text.textContent = "Model missing";
        pill.title = `Run: ollama pull ${missing}`;
      } else {
        pill.dataset.state = "ok"; text.textContent = "Ready · local";
        pill.title = `${o.embedding_model} + ${o.llm_model}`;
      }
    } catch {
      pill.dataset.state = "down"; text.textContent = "API unreachable";
    }
  }

  // --- Library --------------------------------------------------------------
  async function loadLibrary() {
    const body = $("#library-body");
    try {
      const resp = await fetch("/documents");
      if (!resp.ok) throw new Error(await errorText(resp));
      const docs = await resp.json();
      const pages = docs.reduce((n, d) => n + d.total_pages, 0);
      const chunks = docs.reduce((n, d) => n + d.chunks, 0);
      $("#library-summary").textContent = docs.length
        ? `${docs.length} document${docs.length === 1 ? "" : "s"} · ${pages} pages · ${chunks} indexed passages`
        : "Documents available to the chat.";
      if (!docs.length) {
        body.innerHTML = `<tr><td colspan="5" class="empty">Nothing indexed yet. Add a document above to begin.</td></tr>`;
        return;
      }
      body.innerHTML = docs.map((d) => `
        <tr class="${state.newIds.has(d.doc_id) ? "is-new" : ""}">
          <td class="doc-name">${escapeHtml(d.source_name)}</td>
          <td><span class="badge badge--${escapeHtml(d.file_type)}">${escapeHtml(d.file_type)}</span></td>
          <td class="num">${d.file_type === "pdf" ? d.total_pages : "-"}</td>
          <td class="num">${d.chunks}</td>
          <td class="when" title="${escapeHtml(d.ingested_at)}">${fmtWhen(d.ingested_at)}</td>
        </tr>`).join("");
    } catch (err) {
      body.innerHTML = `<tr><td colspan="5" class="empty">Couldn't load the library: ${escapeHtml(err.message)}</td></tr>`;
    }
  }

  // --- Upload queue -----------------------------------------------------------
  function renderItem(item) {
    const { file, el, status, detail } = item;
    const type = ext(file.name).slice(1) || "?";
    const label = {
      waiting: "Waiting",
      indexing: `Reading &amp; indexing… ${item.elapsed || 0}s`,
      done: detail,
      error: "Failed",
    }[status];
    el.dataset.state = status;
    el.innerHTML = `
      <span class="badge badge--${escapeHtml(type)}">${escapeHtml(type)}</span>
      <div>
        <div class="q-name" title="${escapeHtml(file.name)}">${escapeHtml(file.name)}</div>
        <div class="q-meta">${fmtSize(file.size)}</div>
      </div>
      <span class="q-state">${label}</span>
      ${status === "indexing" ? '<div class="bar"><span></span></div>' : ""}
      ${status === "error" ? `<p class="q-error">${escapeHtml(detail)}</p>` : ""}`;
  }

  function enqueue(files) {
    $("#after").hidden = true;
    for (const file of files) {
      const el = document.createElement("li");
      $("#queue").append(el);
      const item = { file, el, status: "waiting" };
      const e = ext(file.name);
      if (!state.supported.includes(e)) {
        item.status = "error";
        item.detail = `Unsupported type "${e || "none"}". Use ${state.supported.join(", ")}.`;
      } else if (file.size > state.maxMb * 1048576) {
        item.status = "error";
        item.detail = `Larger than the ${state.maxMb} MB limit.`;
      } else if (file.size === 0) {
        item.status = "error";
        item.detail = "The file is empty.";
      }
      renderItem(item);
      if (item.status === "waiting") state.queue.push(item);
    }
    processQueue();
  }

  async function uploadOne(item) {
    item.status = "indexing";
    item.elapsed = 0;
    renderItem(item);
    const timer = setInterval(() => { item.elapsed += 1; renderItem(item); }, 1000);
    try {
      const form = new FormData();
      form.append("file", item.file, item.file.name);
      const resp = await fetch("/documents/upload", { method: "POST", body: form });
      if (!resp.ok) throw new Error(await errorText(resp));
      const r = await resp.json();
      state.newIds.add(r.doc_id);
      item.status = "done";
      const pages = r.file_type === "pdf" ? `${r.pages_with_text}/${r.total_pages} pages · ` : "";
      item.detail = `Indexed · ${pages}${r.indexed_chunks} passages`;
    } catch (err) {
      item.status = "error";
      item.detail = err.message === "Failed to fetch" ? "The API is not reachable. Is run_api.py running?" : err.message;
    } finally {
      clearInterval(timer);
      renderItem(item);
    }
  }

  async function processQueue() {
    if (state.running) return;
    state.running = true;
    let ok = 0, failed = 0;
    while (state.queue.length) {
      const item = state.queue.shift();
      await uploadOne(item);
      item.status === "done" ? ok++ : failed++;
      loadLibrary();
    }
    state.running = false;
    if (ok || failed) {
      $("#after-text").textContent = failed
        ? `${ok} indexed, ${failed} failed. Check the messages above.`
        : `${ok === 1 ? "Document" : `${ok} documents`} indexed. Add more, or start asking questions.`;
      $("#after").hidden = false;
      loadHealth();
    }
  }

  // --- Wiring ---------------------------------------------------------------
  const drop = $("#drop");
  const input = $("#file-input");
  input.addEventListener("change", () => { if (input.files.length) enqueue([...input.files]); input.value = ""; });
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("is-over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("is-over"); }));
  drop.addEventListener("drop", (e) => { if (e.dataTransfer.files.length) enqueue([...e.dataTransfer.files]); });
  $("#add-more").addEventListener("click", () => input.click());
  $("#refresh").addEventListener("click", () => { loadLibrary(); loadHealth(); });

  loadHealth();
  loadLibrary();
})();
