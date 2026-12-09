/* Lipiqo Standalone ChatGPT-Style Frontend — Zero-Build ES6 JS with Strict XSS Safety */
(() => {
  "use strict";

  const API_BASE_URL = (
    window.LIPIQO_API_BASE ||
    (["3000", "5173"].includes(window.location.port) ? "http://127.0.0.1:8000" : "")
  ).replace(/\/+$/, "");
  const THEME_STORAGE_KEY = "lipiqo.chatgpt.theme.v1";
  const THREADS_STORAGE_KEY = "lipiqo.chatgpt.threads.v1";
  const MAX_THREADS = 25;

  const SUGGESTIONS = [
    {
      label: "Table A.1.1",
      question: "Which algorithms are slow to scale to big data?",
    },
    {
      label: "Figure 7.1.1",
      question: "Loan tree: income above 40k, debt ratio 0.5. Approve?",
    },
    {
      label: "Calculation",
      question: "House-price model: 70 m2, 5 years old. Price?",
    },
    {
      label: "False premise",
      question: "Does ridge regression set weights to exactly zero?",
    },
    {
      label: "Out of book",
      question: "What default values for beta1, beta2, and epsilon does the book specify for the Adam optimiser?",
    },
  ];

  const state = {
    threads: [],
    activeThreadId: null,
    drawerTurnId: null,
    drawerHighlightIdx: null,
    inFlight: false,
    pendingQuestion: null,
    sidebarCollapsed: false,
    theme: "dark",
  };

  // DOM References
  const sidebar = document.getElementById("sidebar");
  const sidebarBackdrop = document.getElementById("sidebar-backdrop");
  const sidebarCollapseBtn = document.getElementById("sidebar-collapse-btn");
  const sidebarOpenBtn = document.getElementById("sidebar-open-btn");
  const newChatBtn = document.getElementById("new-chat-btn");
  const threadListEl = document.getElementById("thread-list");
  const healthPill = document.getElementById("health-pill");
  const healthLabel = document.getElementById("health-label");
  const themeToggleBtn = document.getElementById("theme-toggle-btn");
  const themeIconEl = document.getElementById("theme-icon");
  const themeLabelEl = document.getElementById("theme-label");

  const sourcesDrawerBtn = document.getElementById("sources-drawer-btn");
  const sourcesBtnLabel = document.getElementById("sources-btn-label");
  const chatScrollRegion = document.getElementById("chat-scroll-region");
  const chatContainer = document.getElementById("chat-container");
  const emptyState = document.getElementById("empty-state");
  const suggestionGrid = document.getElementById("suggestion-grid");

  const askForm = document.getElementById("ask-form");
  const questionInput = document.getElementById("question-input");
  const sendBtn = document.getElementById("send-btn");

  const sourcesDrawer = document.getElementById("sources-drawer");
  const drawerSubtitle = document.getElementById("drawer-subtitle");
  const drawerCloseBtn = document.getElementById("drawer-close-btn");
  const drawerBody = document.getElementById("drawer-body");

  const lightboxModal = document.getElementById("lightbox-modal");
  const lightboxBackdrop = document.getElementById("lightbox-backdrop");
  const lightboxCloseBtn = document.getElementById("lightbox-close-btn");
  const lightboxImage = document.getElementById("lightbox-image");
  const lightboxCaption = document.getElementById("lightbox-caption");

  // Safe localStorage wrappers
  function storageGet(key) {
    try {
      return window.localStorage.getItem(key);
    } catch (_err) {
      return null;
    }
  }

  function storageSet(key, value) {
    try {
      window.localStorage.setItem(key, value);
    } catch (_err) {
      // Graceful fallback when storage is disabled or full
    }
  }

  // Strict HTML escaping helper + pure textContent DOM creation (XSS defense-in-depth)
  function escapeHtml(text) {
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function createEl(tag, className, textValue) {
    const el = document.createElement(tag);
    if (className) {
      el.className = className;
    }
    if (textValue !== undefined && textValue !== null) {
      el.textContent = String(textValue);
    }
    return el;
  }

  function makeSvg(viewBox, width, height, paths) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", viewBox);
    svg.setAttribute("width", String(width));
    svg.setAttribute("height", String(height));
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "1.8");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");
    for (const d of paths) {
      const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
      p.setAttribute("d", d);
      svg.appendChild(p);
    }
    return svg;
  }

  // Map "Table A.1.1" -> `${API_BASE_URL}/assets/table_A.1.1.png`
  function labelToAssetUrl(sourceType, label) {
    if (!label || (sourceType !== "table" && sourceType !== "figure")) {
      return null;
    }
    const parts = String(label).trim().split(/\s+/);
    if (parts.length < 2) {
      return null;
    }
    const prefix = parts[0].toLowerCase();
    if (prefix !== "table" && prefix !== "figure") {
      return null;
    }
    const stem = `${prefix}_${parts.slice(1).join("_")}`;
    if (!/^[A-Za-z0-9._-]+$/.test(stem)) {
      return null;
    }
    return `${API_BASE_URL}/assets/${stem}.png`;
  }

  function formatErrorDetail(statusCode, payload) {
    if (payload && typeof payload.detail === "string" && payload.detail.trim()) {
      return payload.detail.trim();
    }
    if (payload && Array.isArray(payload.detail) && payload.detail.length > 0) {
      const first = payload.detail[0];
      if (first && typeof first.msg === "string") {
        const loc = Array.isArray(first.loc) ? first.loc.join(".") : "request";
        return `${loc}: ${first.msg}`;
      }
    }
    const defaults = {
      400: "Question rejected by input validation.",
      422: "Invalid request payload schema.",
      502: "Upstream provider or grounding verification failed.",
      503: "Retrieval index or LLM configuration is unavailable.",
      504: "LLM provider timed out before completing the response.",
    };
    return defaults[statusCode] || "Unable to complete request.";
  }

  // Theme handling (Dark mode default)
  function applyTheme(theme) {
    const mode = theme === "light" ? "light" : "dark";
    state.theme = mode;
    document.documentElement.setAttribute("data-theme", mode);
    storageSet(THEME_STORAGE_KEY, mode);

    themeIconEl.textContent = "";
    if (mode === "dark") {
      themeIconEl.appendChild(
        makeSvg("0 0 24 24", 16, 16, [
          "M12 3v2m0 14v2m9-9h-2M5 12H3m15.364 6.364-1.414-1.414M7.05 7.05 5.636 5.636m12.728 0-1.414 1.414M7.05 16.95l-1.414 1.414M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0Z",
        ])
      );
      themeLabelEl.textContent = "Light mode";
    } else {
      themeIconEl.appendChild(
        makeSvg("0 0 24 24", 16, 16, ["M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79Z"])
      );
      themeLabelEl.textContent = "Dark mode";
    }
  }

  // Sidebar open/collapse state
  function setSidebarCollapsed(collapsed) {
    state.sidebarCollapsed = collapsed;
    sidebar.classList.toggle("is-collapsed", collapsed);
    const isMobile = window.matchMedia("(max-width: 960px)").matches;
    sidebarBackdrop.hidden = collapsed || !isMobile;
    sidebarOpenBtn.hidden = !collapsed && !isMobile;
  }

  // Backend health probe
  async function refreshHealth() {
    try {
      const resp = await fetch(`${API_BASE_URL}/health`, { headers: { Accept: "application/json" } });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }
      const data = await resp.json();
      if (data && data.status === "ok" && data.index_loaded) {
        healthPill.className = "health-row health-row--ok";
        healthLabel.textContent = `Online · ${data.chunk_count} chunks`;
      } else {
        healthPill.className = "health-row health-row--degraded";
        healthLabel.textContent = "Backend Degraded";
      }
    } catch (_err) {
      healthPill.className = "health-row health-row--degraded";
      healthLabel.textContent = "Backend Offline / Degraded";
    }
  }

  // Multi-thread persistence
  function saveThreads() {
    state.threads = state.threads.slice(0, MAX_THREADS);
    storageSet(THREADS_STORAGE_KEY, JSON.stringify(state.threads));
  }

  function loadThreads() {
    const raw = storageGet(THREADS_STORAGE_KEY);
    if (!raw) {
      return;
    }
    try {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        state.threads = parsed
          .filter((t) => t && typeof t.id === "string" && Array.isArray(t.turns))
          .slice(0, MAX_THREADS);
      }
    } catch (_err) {
      state.threads = [];
    }
  }

  function getActiveThread() {
    return state.threads.find((t) => t.id === state.activeThreadId) || null;
  }

  function renderThreadSidebar() {
    threadListEl.textContent = "";
    if (state.threads.length === 0) {
      threadListEl.appendChild(createEl("div", "thread-empty-hint", "No saved conversations yet"));
      return;
    }

    for (const thread of state.threads) {
      const row = createEl("div", "thread-item");
      if (thread.id === state.activeThreadId) {
        row.classList.add("is-active");
      }

      const selectBtn = createEl("button", "thread-select-btn", thread.title || "Untitled chat");
      selectBtn.type = "button";
      selectBtn.title = thread.title || "Untitled chat";
      selectBtn.addEventListener("click", () => {
        if (state.inFlight) {
          return;
        }
        state.activeThreadId = thread.id;
        const lastWithSources = [...thread.turns]
          .reverse()
          .find((turn) => Array.isArray(turn.payload?.sources) && turn.payload.sources.length > 0);
        state.drawerTurnId = lastWithSources ? lastWithSources.id : null;
        state.drawerHighlightIdx = null;
        if (window.matchMedia("(max-width: 960px)").matches) {
          setSidebarCollapsed(true);
        }
        renderAll();
      });

      const delBtn = createEl("button", "thread-delete-btn");
      delBtn.type = "button";
      delBtn.title = "Delete chat";
      delBtn.setAttribute("aria-label", `Delete ${thread.title || "chat"}`);
      delBtn.appendChild(makeSvg("0 0 24 24", 13, 13, ["M18 6 6 18", "m6 6 12 12"]));
      delBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        if (state.inFlight) {
          return;
        }
        state.threads = state.threads.filter((t) => t.id !== thread.id);
        if (state.activeThreadId === thread.id) {
          state.activeThreadId = state.threads[0] ? state.threads[0].id : null;
          state.drawerTurnId = null;
          state.drawerHighlightIdx = null;
          closeSourcesDrawer();
        }
        saveThreads();
        renderAll();
      });

      row.appendChild(selectBtn);
      row.appendChild(delBtn);
      threadListEl.appendChild(row);
    }
  }

  // Safe answer formatting via pure DOM text nodes (zero innerHTML with untrusted text)
  function buildSafeAnswerNodes(answerText) {
    const wrap = createEl("div", "answer-content");
    const normalized = String(answerText || "").replace(/\r\n/g, "\n");
    const lines = normalized.split("\n");
    for (const line of lines) {
      if (!line.trim()) {
        continue;
      }
      const isStep = /^\s*(?:\d+\.|[-*•])\s+/.test(line);
      wrap.appendChild(createEl("p", isStep ? "answer-step-line" : "answer-line", line));
    }
    if (wrap.childElementCount === 0) {
      wrap.appendChild(createEl("p", "answer-line", ""));
    }
    return wrap;
  }

  // Lightbox Modal
  function openLightbox(srcUrl, captionText) {
    lightboxImage.src = srcUrl;
    lightboxImage.alt = captionText;
    lightboxCaption.textContent = captionText;
    lightboxModal.hidden = false;
    lightboxCloseBtn.focus();
  }

  function closeLightbox() {
    lightboxModal.hidden = true;
    lightboxImage.removeAttribute("src");
  }

  // Right Slide-Over Sources Drawer
  function openSourcesDrawer(turnId, highlightIdx = null) {
    state.drawerTurnId = turnId;
    state.drawerHighlightIdx = highlightIdx;
    sourcesDrawer.hidden = false;
    renderSourcesDrawer();
    renderChatMessages();
  }

  function closeSourcesDrawer() {
    sourcesDrawer.hidden = true;
    state.drawerHighlightIdx = null;
    renderChatMessages();
  }

  function renderSourcesDrawer() {
    drawerBody.textContent = "";
    const thread = getActiveThread();
    if (!thread) {
      drawerSubtitle.textContent = "No conversation selected";
      return;
    }
    const turn = thread.turns.find((t) => t.id === state.drawerTurnId) || null;
    if (!turn) {
      drawerSubtitle.textContent = "Click any source chip to inspect";
      return;
    }
    const sources = Array.isArray(turn.payload?.sources) ? turn.payload.sources : [];
    drawerSubtitle.textContent = `${sources.length} cited ${sources.length === 1 ? "source" : "sources"} (PDF pp. 1–48)`;

    if (sources.length === 0) {
      drawerBody.appendChild(
        createEl("div", "drawer-fallback-note", "No textbook sources cited for this answer.")
      );
      return;
    }

    let highlightEl = null;
    sources.forEach((src, idx) => {
      const card = createEl("article", "drawer-source-card");
      if (state.drawerHighlightIdx === idx) {
        card.classList.add("is-highlighted");
        highlightEl = card;
      }

      const grid = createEl("div", "drawer-meta-grid");
      const pairs = [
        ["Section", src.section || "—"],
        ["PDF Page", `p. ${src.page} of 48`],
        ["Type", String(src.type || "text").toUpperCase()],
        ["Label", src.label || "—"],
      ];
      for (const [k, v] of pairs) {
        const cell = createEl("div");
        cell.appendChild(createEl("div", "drawer-meta-k", k));
        cell.appendChild(createEl("div", "drawer-meta-v", v));
        grid.appendChild(cell);
      }
      card.appendChild(grid);

      if ((src.type === "table" || src.type === "figure") && src.label) {
        const assetUrl = labelToAssetUrl(src.type, src.label);
        if (assetUrl) {
          const zoomBtn = createEl("button", "drawer-crop-btn");
          zoomBtn.type = "button";
          const caption = `${src.label} — ${src.section} (PDF p. ${src.page})`;
          zoomBtn.setAttribute("aria-label", `Zoom ${caption}`);

          const img = document.createElement("img");
          img.className = "drawer-crop-img";
          img.src = assetUrl;
          img.alt = caption;
          img.loading = "lazy";

          const fallback = createEl(
            "div",
            "drawer-fallback-note",
            "Visual crop unavailable — start backend with extracted assets."
          );
          fallback.hidden = true;

          img.onerror = () => {
            img.hidden = true;
            zoomBtn.hidden = true;
            fallback.hidden = false;
          };

          zoomBtn.addEventListener("click", () => openLightbox(assetUrl, caption));
          zoomBtn.appendChild(img);
          card.appendChild(zoomBtn);
          card.appendChild(fallback);
        }
      }
      drawerBody.appendChild(card);
    });

    if (highlightEl && typeof highlightEl.scrollIntoView === "function") {
      highlightEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  function updateHeaderSourcesButton() {
    const thread = getActiveThread();
    if (!thread) {
      sourcesDrawerBtn.hidden = true;
      return;
    }
    const targetTurn =
      thread.turns.find((t) => t.id === state.drawerTurnId) ||
      [...thread.turns].reverse().find((t) => Array.isArray(t.payload?.sources) && t.payload.sources.length > 0);
    if (!targetTurn || !Array.isArray(targetTurn.payload?.sources) || targetTurn.payload.sources.length === 0) {
      sourcesDrawerBtn.hidden = true;
      return;
    }
    sourcesDrawerBtn.hidden = false;
    sourcesBtnLabel.textContent = `Sources (${targetTurn.payload.sources.length})`;
  }

  function renderChatMessages() {
    chatContainer.textContent = "";
    const thread = getActiveThread();
    const turns = thread ? thread.turns : [];

    if (turns.length === 0 && !state.inFlight) {
      chatContainer.appendChild(emptyState);
      updateHeaderSourcesButton();
      return;
    }

    for (const turn of turns) {
      const turnEl = createEl("div", "turn-block");

      const userRow = createEl("div", "user-row");
      userRow.appendChild(createEl("div", "user-bubble", turn.question));
      turnEl.appendChild(userRow);

      const assistantRow = createEl("div", "assistant-row");
      const avatar = createEl("div", "assistant-avatar");
      avatar.appendChild(
        makeSvg("0 0 24 24", 15, 15, [
          "M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1 0-5H20",
          "M8 7h8",
        ])
      );
      assistantRow.appendChild(avatar);

      const body = createEl("div", "assistant-body");

      if (turn.kind === "error") {
        const callout = createEl("div", "error-callout");
        callout.appendChild(
          createEl("p", "error-callout-title", `Request failed (HTTP ${turn.errorStatus || "Network"})`)
        );
        callout.appendChild(createEl("p", "error-callout-msg", turn.errorDetail));
        body.appendChild(callout);
      } else {
        const payload = turn.payload || { answer: "", sources: [] };
        body.appendChild(buildSafeAnswerNodes(payload.answer));

        const sources = Array.isArray(payload.sources) ? payload.sources : [];
        const citationsBar = createEl("div", "citations-bar");
        if (sources.length === 0) {
          citationsBar.appendChild(createEl("span", "abstention-pill", "Not in textbook · sources: []"));
        } else {
          sources.forEach((src, idx) => {
            const pill = createEl("button", "source-pill");
            pill.type = "button";
            if (!sourcesDrawer.hidden && state.drawerTurnId === turn.id && state.drawerHighlightIdx === idx) {
              pill.classList.add("is-active");
            }
            const labelText = src.label ? src.label : src.section;
            pill.textContent = `${labelText} · p. ${src.page}`;
            pill.addEventListener("click", () => openSourcesDrawer(turn.id, idx));
            citationsBar.appendChild(pill);
          });
        }
        body.appendChild(citationsBar);

        // Compact inline visual crop previews for table / figure citations
        const visualSources = sources.filter(
          (src) => (src.type === "table" || src.type === "figure") && src.label
        );
        if (visualSources.length > 0) {
          const previewsWrap = createEl("div", "inline-previews");
          for (const src of visualSources) {
            const assetUrl = labelToAssetUrl(src.type, src.label);
            if (!assetUrl) {
              continue;
            }
            const previewCard = createEl("button", "inline-preview-card");
            previewCard.type = "button";
            const caption = `${src.label} — ${src.section} (PDF p. ${src.page})`;
            previewCard.setAttribute("aria-label", `Inspect ${caption}`);

            const img = document.createElement("img");
            img.className = "inline-preview-img";
            img.src = assetUrl;
            img.alt = caption;
            img.loading = "lazy";
            img.onerror = () => {
              previewCard.hidden = true;
            };

            const metaRow = createEl("div", "inline-preview-meta");
            metaRow.appendChild(createEl("span", null, `${src.label} · p. ${src.page}`));
            metaRow.appendChild(createEl("span", null, "Zoom"));

            previewCard.addEventListener("click", () => openLightbox(assetUrl, caption));
            previewCard.appendChild(img);
            previewCard.appendChild(metaRow);
            previewsWrap.appendChild(previewCard);
          }
          if (previewsWrap.childElementCount > 0) {
            body.appendChild(previewsWrap);
          }
        }

        // Compact Action Bar: Copy + Latency + API JSON toggle
        const actionBar = createEl("div", "action-bar");
        const copyBtn = createEl("button", "subtle-action-btn");
        copyBtn.type = "button";
        const copyIcon = makeSvg("0 0 24 24", 14, 14, [
          "M8 8h10a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2V10a2 2 0 0 1 2-2Z",
          "M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2",
        ]);
        const copyLabel = createEl("span", null, "Copy");
        copyBtn.appendChild(copyIcon);
        copyBtn.appendChild(copyLabel);
        copyBtn.addEventListener("click", async () => {
          try {
            if (navigator.clipboard && navigator.clipboard.writeText) {
              await navigator.clipboard.writeText(payload.answer || "");
              copyLabel.textContent = "Copied";
              setTimeout(() => {
                copyLabel.textContent = "Copy";
              }, 1500);
            }
          } catch (_err) {
            copyLabel.textContent = "Copy failed";
            setTimeout(() => {
              copyLabel.textContent = "Copy";
            }, 1500);
          }
        });
        actionBar.appendChild(copyBtn);

        const jsonPre = createEl("pre", "api-json-block", JSON.stringify(payload, null, 2));
        jsonPre.hidden = true;

        const jsonBtn = createEl("button", "subtle-action-btn", "API JSON");
        jsonBtn.type = "button";
        jsonBtn.setAttribute("aria-expanded", "false");
        jsonBtn.addEventListener("click", () => {
          const show = jsonPre.hidden;
          jsonPre.hidden = !show;
          jsonBtn.setAttribute("aria-expanded", show ? "true" : "false");
        });
        actionBar.appendChild(jsonBtn);

        if (typeof turn.latencyMs === "number") {
          actionBar.appendChild(createEl("span", "latency-badge", `${turn.latencyMs} ms`));
        }

        body.appendChild(actionBar);
        body.appendChild(jsonPre);
      }

      assistantRow.appendChild(body);
      turnEl.appendChild(assistantRow);
      chatContainer.appendChild(turnEl);
    }

    // In-flight thinking dots
    if (state.inFlight && state.pendingQuestion !== null) {
      const pendingBlock = createEl("div", "turn-block");
      const userRow = createEl("div", "user-row");
      userRow.appendChild(createEl("div", "user-bubble", state.pendingQuestion));
      pendingBlock.appendChild(userRow);

      const assistantRow = createEl("div", "assistant-row");
      const avatar = createEl("div", "assistant-avatar");
      avatar.appendChild(
        makeSvg("0 0 24 24", 15, 15, [
          "M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1 0-5H20",
          "M8 7h8",
        ])
      );
      assistantRow.appendChild(avatar);

      const body = createEl("div", "assistant-body");
      const dots = createEl("div", "thinking-dots");
      dots.setAttribute("aria-label", "Generating grounded answer");
      dots.appendChild(createEl("span", "thinking-dot"));
      dots.appendChild(createEl("span", "thinking-dot"));
      dots.appendChild(createEl("span", "thinking-dot"));
      body.appendChild(dots);
      assistantRow.appendChild(body);
      pendingBlock.appendChild(assistantRow);
      chatContainer.appendChild(pendingBlock);
    }

    updateHeaderSourcesButton();
    chatScrollRegion.scrollTop = chatScrollRegion.scrollHeight;
  }

  function renderAll() {
    renderThreadSidebar();
    renderChatMessages();
    if (!sourcesDrawer.hidden) {
      renderSourcesDrawer();
    }
  }

  function updateComposerState() {
    questionInput.style.height = "auto";
    questionInput.style.height = `${Math.min(questionInput.scrollHeight, 180)}px`;
    const hasText = questionInput.value.trim().length > 0;
    sendBtn.disabled = state.inFlight || !hasText;
    for (const card of suggestionGrid.querySelectorAll("button")) {
      card.disabled = state.inFlight;
    }
  }

  function ensureActiveThread(firstQuestion) {
    let thread = getActiveThread();
    if (!thread) {
      const cleanTitle = firstQuestion.trim().slice(0, 44) || "New chat";
      thread = {
        id: `thr-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        title: cleanTitle,
        turns: [],
      };
      state.threads.unshift(thread);
      state.activeThreadId = thread.id;
    }
    return thread;
  }

  async function submitQuestion(rawText) {
    if (state.inFlight) {
      return;
    }
    const questionText = String(rawText || "");
    if (!questionText.trim()) {
      return;
    }

    const thread = ensureActiveThread(questionText);
    state.inFlight = true;
    state.pendingQuestion = questionText.trim();
    questionInput.value = "";
    updateComposerState();
    renderAll();

    const started = performance.now();
    const turnId = `turn-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;

    try {
      const resp = await fetch(`${API_BASE_URL}/ask`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
        },
        body: JSON.stringify({ question: questionText }),
      });
      const elapsedMs = Math.max(1, Math.round(performance.now() - started));

      let parsedBody = null;
      try {
        parsedBody = await resp.json();
      } catch (_err) {
        parsedBody = null;
      }

      if (!resp.ok) {
        thread.turns.push({
          id: turnId,
          question: questionText,
          kind: "error",
          errorStatus: resp.status,
          errorDetail: formatErrorDetail(resp.status, parsedBody),
          latencyMs: elapsedMs,
        });
      } else {
        const sources = Array.isArray(parsedBody?.sources) ? parsedBody.sources : [];
        thread.turns.push({
          id: turnId,
          question: questionText,
          kind: "answer",
          payload: {
            answer: typeof parsedBody?.answer === "string" ? parsedBody.answer : "",
            sources,
          },
          latencyMs: elapsedMs,
        });
        if (sources.length > 0) {
          state.drawerTurnId = turnId;
          state.drawerHighlightIdx = null;
        }
      }
    } catch (_netErr) {
      const elapsedMs = Math.max(1, Math.round(performance.now() - started));
      thread.turns.push({
        id: turnId,
        question: questionText,
        kind: "error",
        errorStatus: "Network",
        errorDetail: `Could not reach backend API at ${API_BASE_URL}. Start uvicorn on port 8000.`,
        latencyMs: elapsedMs,
      });
    } finally {
      state.inFlight = false;
      state.pendingQuestion = null;
      // Keep most recently updated thread at the top
      state.threads = [thread, ...state.threads.filter((t) => t.id !== thread.id)].slice(0, MAX_THREADS);
      saveThreads();
      updateComposerState();
      renderAll();
    }
  }

  function renderSuggestions() {
    suggestionGrid.textContent = "";
    for (const item of SUGGESTIONS) {
      const btn = createEl("button", "suggestion-card");
      btn.type = "button";
      btn.appendChild(createEl("span", "suggestion-tag", item.label));
      btn.appendChild(createEl("span", "suggestion-text", item.question));
      btn.addEventListener("click", () => submitQuestion(item.question));
      suggestionGrid.appendChild(btn);
    }
  }

  function init() {
    window.__lipiqoUtils = Object.freeze({ escapeHtml, labelToAssetUrl, API_BASE_URL });

    const savedTheme = storageGet(THEME_STORAGE_KEY);
    applyTheme(savedTheme === "light" ? "light" : "dark");

    renderSuggestions();
    loadThreads();
    if (state.threads.length > 0) {
      state.activeThreadId = state.threads[0].id;
    }

    const startMobile = window.matchMedia("(max-width: 960px)").matches;
    setSidebarCollapsed(startMobile);
    renderAll();
    updateComposerState();
    refreshHealth();

    sidebarCollapseBtn.addEventListener("click", () => setSidebarCollapsed(true));
    sidebarOpenBtn.addEventListener("click", () => setSidebarCollapsed(false));
    sidebarBackdrop.addEventListener("click", () => setSidebarCollapsed(true));
    window.addEventListener("resize", () => setSidebarCollapsed(state.sidebarCollapsed));

    newChatBtn.addEventListener("click", () => {
      if (state.inFlight) {
        return;
      }
      state.activeThreadId = null;
      state.drawerTurnId = null;
      state.drawerHighlightIdx = null;
      closeSourcesDrawer();
      if (window.matchMedia("(max-width: 960px)").matches) {
        setSidebarCollapsed(true);
      }
      renderAll();
      questionInput.focus();
    });

    themeToggleBtn.addEventListener("click", () => {
      applyTheme(state.theme === "dark" ? "light" : "dark");
    });

    sourcesDrawerBtn.addEventListener("click", () => {
      if (!sourcesDrawer.hidden) {
        closeSourcesDrawer();
        return;
      }
      const thread = getActiveThread();
      if (!thread) {
        return;
      }
      const targetTurn =
        thread.turns.find((t) => t.id === state.drawerTurnId) ||
        [...thread.turns].reverse().find((t) => Array.isArray(t.payload?.sources) && t.payload.sources.length > 0);
      if (targetTurn) {
        openSourcesDrawer(targetTurn.id, null);
      }
    });

    drawerCloseBtn.addEventListener("click", closeSourcesDrawer);

    questionInput.addEventListener("input", updateComposerState);
    questionInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && !ev.shiftKey) {
        ev.preventDefault();
        submitQuestion(questionInput.value);
      }
    });

    askForm.addEventListener("submit", (ev) => {
      ev.preventDefault();
      submitQuestion(questionInput.value);
    });

    lightboxCloseBtn.addEventListener("click", closeLightbox);
    lightboxBackdrop.addEventListener("click", closeLightbox);
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") {
        if (!lightboxModal.hidden) {
          closeLightbox();
        } else if (!sourcesDrawer.hidden) {
          closeSourcesDrawer();
        }
      }
    });
  }

  document.addEventListener("DOMContentLoaded", init);
})();
