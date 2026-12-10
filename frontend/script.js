const API_BASE_URL =
  window.MINI_RAG_API_URL ||
  (window.location.protocol.startsWith("http") && window.location.port !== "5500"
    ? ""
    : "http://127.0.0.1:8000");
const ALLOWED_EXTENSIONS = [".pdf", ".txt"];

const state = {
  documentUploaded: false,
  documentId: null,
  documentName: null,
  isUploading: false,
  isQuerying: false,
};

const configWarning = document.getElementById("config-warning");
// Upload elements
const dropZone = document.getElementById("drop-zone");
const fileInput = document.getElementById("file-input");
const browseBtn = document.getElementById("browse-btn");
const uploadError = document.getElementById("upload-error");
const docNameEl = document.getElementById("doc-name");
const docStatusEl = document.getElementById("doc-status");
const docChunksEl = document.getElementById("doc-chunks");
const docIndexedEl = document.getElementById("doc-indexed");

// Chat elements
const chatMessages = document.getElementById("chat-messages");
const chatEmptyState = document.getElementById("chat-empty-state");
const chatLoading = document.getElementById("chat-loading");
const chatError = document.getElementById("chat-error");
const queryForm = document.getElementById("query-form");
const questionInput = document.getElementById("question-input");
const sendBtn = document.getElementById("send-btn");
const clearChatBtn = document.getElementById("clear-chat-btn");

// Citations elements
const citationsList = document.getElementById("citations-list");
const citationsEmptyState = document.getElementById("citations-empty-state");

function showError(element, message) {
  element.textContent = message;
  element.hidden = false;
}

function clearError(element) {
  element.textContent = "";
  element.hidden = true;
}

function isSupportedFile(file) {
  const lowerName = file.name.toLowerCase();
  return ALLOWED_EXTENSIONS.some((ext) => lowerName.endsWith(ext));
}

function updateDocumentStatus({ name, status, chunks, indexedText, statusState }) {
  docNameEl.textContent = name;
  docStatusEl.textContent = status;
  docChunksEl.textContent = chunks !== null && chunks !== undefined ? String(chunks) : "—";
  docIndexedEl.textContent = indexedText;

  docIndexedEl.classList.remove("is-success", "is-error");
  if (statusState === "success") {
    docIndexedEl.classList.add("is-success");
  } else if (statusState === "error") {
    docIndexedEl.classList.add("is-error");
  }
}

async function handleFileUpload(file) {
  clearError(uploadError);
  clearError(chatError);

  if (!file) {
    return;
  }

  if (!isSupportedFile(file)) {
    showError(uploadError, `Unsupported file format "${file.name}". Please upload a .pdf or .txt file.`);
    return;
  }

  if (file.size === 0) {
    showError(uploadError, `The file "${file.name}" is empty. Please choose a document with readable text.`);
    return;
  }

  state.isUploading = true;
  browseBtn.disabled = true;
  updateDocumentStatus({
    name: file.name,
    status: "Uploading and indexing...",
    chunks: null,
    indexedText: "In progress",
    statusState: null,
  });

  const formData = new FormData();
  formData.append("file", file);

  try {
    const response = await fetch(`${API_BASE_URL}/upload`, {
      method: "POST",
      body: formData,
    });

    const data = await response.json().catch(() => null);

    if (!response.ok) {
      const detail = data && data.detail ? data.detail : `Upload failed (HTTP ${response.status}).`;
      throw new Error(detail);
    }

    state.documentUploaded = true;
    state.documentId = data.document_id || null;
    state.documentName = data.filename || file.name;

    updateDocumentStatus({
      name: state.documentName,
      status: "Completed",
      chunks: data.chunks_created ?? 0,
      indexedText: data.indexed ? "Succeeded" : "Failed",
      statusState: data.indexed ? "success" : "error",
    });

    if (!data.indexed) {
      showError(uploadError, data.message || "Document was processed, but indexing did not succeed.");
      state.documentUploaded = false;
      state.documentId = null;
    }
  } catch (error) {
    state.documentUploaded = false;
    state.documentId = null;
    updateDocumentStatus({
      name: file.name,
      status: "Failed",
      chunks: null,
      indexedText: "Failed",
      statusState: "error",
    });
    showError(
      uploadError,
      error.message === "Failed to fetch"
        ? `Cannot reach the backend server at ${API_BASE_URL}. Make sure the FastAPI server is running.`
        : error.message
    );
  } finally {
    state.isUploading = false;
    browseBtn.disabled = false;
    fileInput.value = "";
  }
}

function appendMessage(role, text, citations = []) {
  if (chatEmptyState) {
    chatEmptyState.hidden = true;
  }
  clearChatBtn.hidden = false;

  const wrapper = document.createElement("div");
  wrapper.className = `message ${role === "user" ? "message-user" : "message-assistant"}`;

  const roleLabel = document.createElement("div");
  roleLabel.className = "message-role";
  roleLabel.textContent = role === "user" ? "You" : "Assistant";

  const body = document.createElement("div");
  body.className = "message-body";

  if (role === "assistant" && citations.length > 0) {
    renderAnswerWithCitationLinks(body, text);
  } else {
    body.textContent = text;
  }

  wrapper.appendChild(roleLabel);
  wrapper.appendChild(body);
  chatMessages.appendChild(wrapper);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function renderAnswerWithCitationLinks(container, text) {
  const parts = text.split(/(\[\d+\])/g);
  parts.forEach((part) => {
    const match = part.match(/^\[(\d+)\]$/);
    if (match) {
      const citationNumber = match[1];
      const link = document.createElement("a");
      link.href = `#citation-${citationNumber}`;
      link.className = "citation-badge";
      link.textContent = part;
      link.addEventListener("click", (event) => {
        event.preventDefault();
        highlightCitation(citationNumber);
      });
      container.appendChild(link);
    } else {
      container.appendChild(document.createTextNode(part));
    }
  });
}

function highlightCitation(citationNumber) {
  document.querySelectorAll(".citation-item").forEach((item) => {
    item.classList.remove("is-highlighted");
  });

  const target = document.getElementById(`citation-${citationNumber}`);
  if (target) {
    target.classList.add("is-highlighted");
    target.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
}

function renderCitations(citations, fallbackReason = null) {
  citationsList.innerHTML = "";

  if (fallbackReason) {
    const note = document.createElement("p");
    note.className = "citation-note";
    note.textContent = `Note: ${fallbackReason}`;
    citationsList.appendChild(note);
  }

  if (!citations || citations.length === 0) {
    const empty = document.createElement("p");
    empty.className = "empty-state";
    empty.textContent = "No supporting source chunks were found for this question.";
    citationsList.appendChild(empty);
    return;
  }

  citations.forEach((citation, index) => {
    const number = citation.index || index + 1;
    const card = document.createElement("div");
    card.className = "citation-item";
    card.id = `citation-${number}`;

    const meta = document.createElement("div");
    meta.className = "citation-meta";

    const leftMeta = document.createElement("div");
    const idBadge = document.createElement("span");
    idBadge.className = "citation-id";
    idBadge.textContent = `[${number}] `;

    const sourceName = document.createElement("span");
    sourceName.className = "citation-source";
    sourceName.textContent = citation.document_name || "Unknown document";

    leftMeta.appendChild(idBadge);
    leftMeta.appendChild(sourceName);
    meta.appendChild(leftMeta);

    if (citation.page !== null && citation.page !== undefined) {
      const pageSpan = document.createElement("span");
      pageSpan.className = "citation-page";
      pageSpan.textContent = `Page ${citation.page}`;
      meta.appendChild(pageSpan);
    }

    const snippet = document.createElement("p");
    snippet.className = "citation-snippet";
    snippet.textContent = citation.snippet || "";

    card.appendChild(meta);
    card.appendChild(snippet);
    citationsList.appendChild(card);
  });
}

async function handleQuerySubmit(event) {
  event.preventDefault();
  clearError(chatError);

  const question = questionInput.value.trim();

  if (!state.documentUploaded) {
    showError(chatError, "Please upload and index a PDF or TXT document before asking a question.");
    return;
  }

  if (!question) {
    showError(chatError, "Please enter a question.");
    questionInput.focus();
    return;
  }

  if (state.isQuerying) {
    return;
  }

  appendMessage("user", question);
  questionInput.value = "";
  state.isQuerying = true;
  sendBtn.disabled = true;
  chatLoading.hidden = false;

  try {
    const response = await fetch(`${API_BASE_URL}/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        document_id: state.documentId,
      }),
    });

    const data = await response.json().catch(() => null);

    if (!response.ok) {
      const detail = data && data.detail ? data.detail : `Query failed (HTTP ${response.status}).`;
      throw new Error(detail);
    }

    const citations = Array.isArray(data.citations) ? data.citations : [];
    appendMessage("assistant", data.answer || "No answer returned.", citations);
    renderCitations(citations, data.rerank_fallback_reason || null);
  } catch (error) {
    showError(
      chatError,
      error.message === "Failed to fetch"
        ? `Cannot reach the backend server at ${API_BASE_URL}. Make sure the FastAPI server is running.`
        : error.message
    );
  } finally {
    state.isQuerying = false;
    sendBtn.disabled = false;
    chatLoading.hidden = true;
    questionInput.focus();
  }
}

function clearSessionMessages() {
  clearError(chatError);
  chatMessages.innerHTML = "";
  if (chatEmptyState) {
    chatEmptyState.hidden = false;
    chatMessages.appendChild(chatEmptyState);
  }
  citationsList.innerHTML = "";
  if (citationsEmptyState) {
    citationsList.appendChild(citationsEmptyState);
  }
  clearChatBtn.hidden = true;
}

// Event listeners
browseBtn.addEventListener("click", (event) => {
  event.stopPropagation();
  fileInput.click();
});

dropZone.addEventListener("click", () => {
  fileInput.click();
});

dropZone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    fileInput.click();
  }
});

fileInput.addEventListener("change", (event) => {
  const file = event.target.files[0];
  handleFileUpload(file);
});

dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("drag-over");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("drag-over");
});

dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("drag-over");
  const file = event.dataTransfer.files[0];
  handleFileUpload(file);
});

queryForm.addEventListener("submit", handleQuerySubmit);
clearChatBtn.addEventListener("click", clearSessionMessages);

async function checkBackendHealth(attempt = 0) {
  const maxRetries = 12;
  try {
    const response = await fetch(`${API_BASE_URL}/health`);
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const data = await response.json();
    const providers = data.providers || {};
    const missing = [];
    if (!providers.embeddings_configured) missing.push("GEMINI_API_KEY");
    if (!providers.vector_store_configured) missing.push("PINECONE_API_KEY (or QDRANT_URL / QDRANT_API_KEY)");
    if (!providers.llm_configured) missing.push("GROQ_API_KEY or GEMINI_API_KEY");

    if (missing.length > 0 && configWarning) {
      configWarning.textContent =
        `Backend is running, but required environment variables are not configured yet: ${missing.join(", ")}. Add them to backend/.env to enable indexing and Q&A.`;
      configWarning.hidden = false;
    } else if (configWarning) {
      configWarning.textContent = "";
      configWarning.hidden = true;
    }
  } catch {
    if (configWarning) {
      if (attempt < maxRetries) {
        configWarning.textContent =
          `Waking up backend server at ${API_BASE_URL || window.location.origin} (Render free tier can take ~50s after idle/deploy). Retrying...`;
        configWarning.hidden = false;
        setTimeout(() => checkBackendHealth(attempt + 1), 5000);
      } else {
        configWarning.textContent = `Cannot reach backend API at ${API_BASE_URL || window.location.origin}.`;
        configWarning.hidden = false;
      }
    }
  }
}

checkBackendHealth();
