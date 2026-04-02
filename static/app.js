const state = {
  configured: false,
  kb: null,
  chatId: null,
  messages: [],
  selectedCitation: null,
  previewUrl: null,
};

const elements = {
  statusBadge: document.querySelector("#statusBadge"),
  uploadForm: document.querySelector("#uploadForm"),
  fileInput: document.querySelector("#fileInput"),
  uploadButton: document.querySelector("#uploadButton"),
  kbSummary: document.querySelector("#kbSummary"),
  messages: document.querySelector("#messages"),
  chatForm: document.querySelector("#chatForm"),
  messageInput: document.querySelector("#messageInput"),
  sendButton: document.querySelector("#sendButton"),
  chatHint: document.querySelector("#chatHint"),
  citationMeta: document.querySelector("#citationMeta"),
  previewImage: document.querySelector("#previewImage"),
  previewEmpty: document.querySelector("#previewEmpty"),
  pdfFrame: document.querySelector("#pdfFrame"),
  openPdfLink: document.querySelector("#openPdfLink"),
  viewerHint: document.querySelector("#viewerHint"),
  toast: document.querySelector("#toast"),
};

init();

async function init() {
  bindEvents();
  await loadStatus();
  render();
}

function bindEvents() {
  elements.uploadForm.addEventListener("submit", handleUpload);
  elements.chatForm.addEventListener("submit", handleChat);
  elements.messageInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (!elements.sendButton.disabled) {
        elements.chatForm.requestSubmit();
      }
    }
  });
}

async function loadStatus() {
  try {
    const response = await fetch("/api/status");
    const data = await response.json();
    state.configured = Boolean(data.configured);
    elements.statusBadge.textContent = state.configured
      ? `OpenRAG ready · ${data.base_url}`
      : `Missing OPENRAG_API_KEY · ${data.base_url}`;
    elements.statusBadge.classList.toggle("warning", !state.configured);
  } catch (error) {
    state.configured = false;
    elements.statusBadge.textContent = "Backend unavailable";
    elements.statusBadge.classList.add("warning");
  }
}

async function handleUpload(event) {
  event.preventDefault();

  if (!state.configured) {
    showToast("Set OPENRAG_API_KEY first, then retry.");
    return;
  }

  const file = elements.fileInput.files[0];
  if (!file) {
    showToast("Choose a PDF to upload.");
    return;
  }

  setUploadBusy(true, "Uploading PDF and creating the knowledge base…");

  try {
    const formData = new FormData();
    formData.append("file", file);

    const response = await fetch("/api/upload", {
      method: "POST",
      body: formData,
    });

    const data = await parseResponse(response);
    state.kb = data;
    state.chatId = null;
    state.messages = [];
    state.selectedCitation = null;
    releasePreviewUrl();
    showToast("Knowledge base created. You can start chatting now.");
    render();
  } catch (error) {
    showToast(error.message);
  } finally {
    setUploadBusy(false, "Create knowledge base");
  }
}

async function handleChat(event) {
  event.preventDefault();

  if (!state.kb) {
    showToast("Upload a PDF first.");
    return;
  }

  const message = elements.messageInput.value.trim();
  if (!message) {
    return;
  }

  state.messages.push({ role: "user", content: message, sources: [] });
  elements.messageInput.value = "";
  setChatBusy(true);
  renderMessages();

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        kb_id: state.kb.kb_id,
        message,
        chat_id: state.chatId,
      }),
    });

    const data = await parseResponse(response);
    state.chatId = data.chat_id ?? state.chatId;
    state.messages.push({
      role: "assistant",
      content: data.response,
      sources: data.sources ?? [],
    });

    renderMessages();

    if (data.sources?.length) {
      await selectCitation(data.sources[0]);
    }
  } catch (error) {
    showToast(error.message);
  } finally {
    setChatBusy(false);
  }
}

function render() {
  elements.messageInput.disabled = !state.kb;
  elements.sendButton.disabled = !state.kb;
  elements.chatHint.textContent = state.kb
    ? `Chat limited to ${state.kb.filename} · ${state.kb.backend_label || "Knowledge base"}`
    : "Upload a PDF to enable chat.";

  renderKnowledgeBase();
  renderMessages();
  renderViewer();
}

function renderKnowledgeBase() {
  if (!state.kb) {
    elements.kbSummary.className = "kb-summary empty";
    elements.kbSummary.innerHTML = "No knowledge base uploaded yet.";
    return;
  }

  const modeLine = `<div><strong>Mode:</strong> ${escapeHtml(state.kb.backend_label || "Knowledge base")}</div>`;
  const filterLine = state.kb.filter_id
    ? `<div><strong>Filter:</strong> ${escapeHtml(state.kb.filter_name)}</div>`
    : "";
  const chunkLine = state.kb.chunk_count
    ? `<div><strong>Local chunks:</strong> ${escapeHtml(String(state.kb.chunk_count))}</div>`
    : "";

  const warnings = [state.kb.ingest_warning, state.kb.filter_warning]
    .filter(Boolean)
    .map((warning) => `<div class="warning-text">${escapeHtml(warning)}</div>`)
    .join("");

  elements.kbSummary.className = "kb-summary";
  elements.kbSummary.innerHTML = `
    <div><strong>PDF:</strong> ${escapeHtml(state.kb.filename)}</div>
    ${modeLine}
    ${filterLine}
    ${chunkLine}
    ${warnings}
  `;
}

function renderMessages() {
  elements.messages.innerHTML = "";

  if (!state.messages.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "Your chat messages and citations will show up here.";
    elements.messages.appendChild(empty);
    return;
  }

  for (const message of state.messages) {
    const article = document.createElement("article");
    article.className = `message ${message.role}`;

    const label = document.createElement("div");
    label.className = "message-label";
    label.textContent = message.role === "assistant" ? "Assistant" : "You";

    const body = document.createElement("div");
    body.className = "message-body";
    body.textContent = message.content;

    article.append(label, body);

    if (message.role === "assistant" && message.sources?.length) {
      const citations = document.createElement("div");
      citations.className = "citations";

      message.sources.forEach((source) => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "citation-pill";
        button.textContent = formatCitationLabel(source);
        button.addEventListener("click", () => {
          void selectCitation(source);
        });
        citations.appendChild(button);
      });

      article.appendChild(citations);
    }

    elements.messages.appendChild(article);
  }

  elements.messages.scrollTop = elements.messages.scrollHeight;
}

async function selectCitation(source) {
  if (!state.kb) {
    return;
  }

  state.selectedCitation = source;
  renderViewer();

  if (!source.page || !source.text) {
    elements.viewerHint.textContent = "This citation has no page/snippet metadata to preview.";
    return;
  }

  try {
    const response = await fetch("/api/highlight", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        kb_id: state.kb.kb_id,
        page: source.page,
        snippet: source.text,
      }),
    });

    if (!response.ok) {
      throw new Error(await response.text());
    }

    releasePreviewUrl();
    const blob = await response.blob();
    state.previewUrl = URL.createObjectURL(blob);

    const matched = response.headers.get("x-highlight-matched") === "true";
    elements.viewerHint.textContent = matched
      ? "Showing the highlighted chunk preview and the original PDF page."
      : "Jumped to the right page, but exact text matching for the highlight was not available.";
    renderViewer();
  } catch (error) {
    showToast(error.message || "Could not preview citation.");
  }
}

function renderViewer() {
  if (!state.kb || !state.selectedCitation) {
    elements.citationMeta.className = "citation-meta empty";
    elements.citationMeta.textContent = "No citation selected yet.";
    elements.previewImage.hidden = true;
    elements.previewEmpty.hidden = false;
    elements.pdfFrame.removeAttribute("src");
    elements.openPdfLink.classList.add("disabled");
    elements.openPdfLink.removeAttribute("href");
    return;
  }

  const citation = state.selectedCitation;
  const page = citation.page || 1;
  const pageUrl = `${state.kb.pdf_url}#page=${page}`;

  elements.citationMeta.className = "citation-meta";
  elements.citationMeta.innerHTML = `
    <div><strong>${escapeHtml(citation.filename)}</strong> · page ${page}</div>
    <div>${escapeHtml(citation.text || "No snippet available.")}</div>
  `;

  if (state.previewUrl) {
    elements.previewImage.hidden = false;
    elements.previewEmpty.hidden = true;
    elements.previewImage.src = state.previewUrl;
  } else {
    elements.previewImage.hidden = true;
    elements.previewEmpty.hidden = false;
  }

  elements.pdfFrame.src = pageUrl;
  elements.openPdfLink.href = pageUrl;
  elements.openPdfLink.classList.remove("disabled");
}

function setUploadBusy(isBusy, label) {
  elements.uploadButton.disabled = isBusy;
  elements.uploadButton.textContent = label;
}

function setChatBusy(isBusy) {
  elements.sendButton.disabled = isBusy || !state.kb;
  elements.messageInput.disabled = isBusy || !state.kb;
  elements.sendButton.textContent = isBusy ? "Thinking…" : "Send";
}

async function parseResponse(response) {
  const contentType = response.headers.get("content-type") || "";
  const payload = contentType.includes("application/json")
    ? await response.json()
    : { detail: await response.text() };

  if (!response.ok) {
    throw new Error(payload.detail || "Request failed.");
  }

  return payload;
}

function formatCitationLabel(source) {
  const pageLabel = source.page ? `p.${source.page}` : "page?";
  return `[${source.id}] ${pageLabel}`;
}

function showToast(message) {
  elements.toast.textContent = message;
  elements.toast.hidden = false;
  window.clearTimeout(showToast.timeoutId);
  showToast.timeoutId = window.setTimeout(() => {
    elements.toast.hidden = true;
  }, 4200);
}

function releasePreviewUrl() {
  if (!state.previewUrl) {
    return;
  }
  URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = null;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}
