(function () {
  "use strict";

  const grid = document.getElementById("history-grid");
  if (!grid) return;

  const totalEl = document.getElementById("history-total");
  const statusEl = document.getElementById("history-status");
  const clearButton = document.getElementById("clear-history");
  const errorBox = document.getElementById("history-error");
  const errorMessage = document.getElementById("history-error-message");
  const retryButton = document.getElementById("history-retry");
  const empty = document.getElementById("history-empty");
  const emptyTitle = document.getElementById("history-empty-title");
  const emptyText = document.getElementById("history-empty-text");
  const emptyAction = document.getElementById("history-empty-action");
  const showAllButton = document.getElementById("show-all-button");
  const detailDialog = document.getElementById("history-detail-dialog");
  const detailTitle = document.getElementById("history-detail-title");
  const detailEyebrow = document.getElementById("history-detail-eyebrow");
  const detailCatIcon = document.getElementById("history-detail-cat-icon");
  const detailContent = document.getElementById("history-detail-content");
  const detailClose = document.getElementById("history-detail-close");
  const filterButtons = Array.from(document.querySelectorAll(".filter-pill"));
  const esc =
    (window.EcoSort && window.EcoSort.escapeHtml) ||
    function (value) {
      return String(value == null ? "" : value)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
    };

  const state = {
    filter: "",
    items: [],
    total: 0,
    controller: null,
    loading: false,
    activeDetailId: null,
    analysisCache: {}
  };

  const categoryIcons = {
    plastic: "bottle",
    paper: "file",
    cardboard: "box",
    glass: "glass",
    metal: "can",
    organic: "apple"
  };

  function icon(name, cls) {
    return (
      '<svg class="' +
      (cls || "icon") +
      '" aria-hidden="true" focusable="false"><use href="/static/img/icons.svg#i-' +
      name +
      '"></use></svg>'
    );
  }

  function catIcon(category, cls) {
    return icon(categoryIcons[category] || "recycle", cls);
  }

  function formatDate(value) {
    if (!value) return "Unknown date";
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return value;
    try {
      return new Intl.DateTimeFormat(undefined, {
        day: "numeric",
        month: "short",
        year: "numeric",
        hour: "2-digit",
        minute: "2-digit"
      }).format(date);
    } catch (error) {
      return date.toLocaleString();
    }
  }

  function filterLabel() {
    const active = filterButtons.find(function (button) {
      return button.dataset.category === state.filter;
    });
    return active ? active.textContent.trim() : "items";
  }

  function updatePills() {
    filterButtons.forEach(function (button) {
      const active = button.dataset.category === state.filter;
      button.classList.toggle("is-active", active);
      button.setAttribute("aria-pressed", String(active));
    });
  }

  function skeletonMarkup() {
    let markup = "";
    for (let i = 0; i < 6; i += 1) {
      markup +=
        '<div class="history-card skeleton-card" aria-hidden="true">' +
        '<div class="skeleton skeleton-image"></div>' +
        '<div class="skeleton-body"><div class="skeleton skeleton-line skeleton-line-lg"></div>' +
        '<div class="skeleton skeleton-line"></div><div class="skeleton skeleton-line skeleton-line-sm"></div></div></div>';
    }
    return markup;
  }

  function setLoading() {
    state.loading = true;
    errorBox.hidden = true;
    empty.hidden = true;
    grid.hidden = false;
    grid.innerHTML = skeletonMarkup();
    grid.setAttribute("aria-busy", "true");
    statusEl.textContent = "Loading your history...";
    clearButton.disabled = true;
  }

  function showError(message) {
    grid.innerHTML = "";
    grid.hidden = true;
    grid.setAttribute("aria-busy", "false");
    empty.hidden = true;
    errorBox.hidden = false;
    errorMessage.textContent =
      message ||
      "Please check that the server is running and try again.";
    statusEl.textContent = "History couldn't be loaded.";
    clearButton.disabled = true;
  }

  function renderEmpty() {
    grid.innerHTML = "";
    grid.hidden = true;
    empty.hidden = false;
    if (state.filter) {
      const label = filterLabel().toLowerCase();
      emptyTitle.textContent = "No " + label + " items yet";
      emptyText.textContent =
        "There are other items in your history, but none in this category. Try another filter or classify something new.";
      if (emptyAction) emptyAction.hidden = true;
      showAllButton.hidden = false;
    } else {
      emptyTitle.textContent = "No classifications yet";
      emptyText.textContent =
        "Take your first photo and it will appear here automatically, with its category and confidence.";
      if (emptyAction) emptyAction.hidden = false;
      showAllButton.hidden = true;
    }
  }

  function cardMarkup(item, index) {
    const dateText = formatDate(item.created_at);
    const percent =
      item.confidence_percent != null
        ? item.confidence_percent
        : Math.round(Number(item.confidence) * 100);
    const confidenceClass = item.uncertain ? "caution" : "positive";
    const imageMarkup = item.image_available
      ? '<img src="' + esc(item.image_url) + '" alt="Saved photo of ' + esc(item.display_name) + '" loading="lazy">'
      : "";
    return (
      '<article class="history-card" data-id="' +
      Number(item.id) +
      '" style="--card-index:' +
      index +
      '">' +
      '<div class="history-thumb cat-bg-soft-' +
      esc(item.category) +
      '">' +
      '<span class="history-thumb-fallback" aria-hidden="true">' +
      catIcon(item.category, "icon icon-xl") +
      "</span>" +
      imageMarkup +
      '<span class="history-cat-badge cat-' +
      esc(item.category) +
      '">' +
      catIcon(item.category, "icon icon-sm") +
      " " +
      esc(item.display_name) +
      "</span>" +
      '<span class="history-confidence">' +
      percent +
      "%</span>" +
      "</div>" +
      '<div class="history-body">' +
      '<div class="history-card-top"><div><h2>' +
      esc(item.display_name) +
      '</h2><p class="history-date">' +
      icon("clock", "icon icon-sm") +
      " " +
      esc(dateText) +
      "</p></div>" +
      '<button class="icon-btn delete-button" type="button" data-id="' +
      Number(item.id) +
      '" aria-label="Delete ' +
      esc(item.display_name) +
      " classification from " +
      esc(dateText) +
      '">' +
      icon("trash") +
      "</button></div>" +
      '<div class="history-meta"><span class="badge badge-' +
      confidenceClass +
      '">' +
      esc(item.confidence_label) +
      "</span>" +
      '<span class="history-note">' +
      (item.uncertain ? "No bin advice given" : "Recycling advice shown") +
      "</span>" +
      '<button class="history-detail-trigger" type="button" data-id="' +
      Number(item.id) +
      '" aria-label="View detailed analysis for ' +
      esc(item.display_name) +
      '">View details ' +
      icon("arrow-right", "icon icon-sm") +
      "</button></div>" +
      "</div></article>"
    );
  }

  function listItems(items, tone) {
    return (items || [])
      .map(function (entry) {
        return (
          "<li>" +
          icon(tone === "do" ? "check" : "x") +
          "<span>" +
          esc(entry) +
          "</span></li>"
        );
      })
      .join("");
  }

  function renderTopPredictions(topPredictions) {
    return (topPredictions || [])
      .map(function (prediction) {
        const percent = Math.round(Number(prediction.confidence) * 100);
        return (
          '<div class="top-prediction" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="' +
          percent +
          '" aria-label="' +
          esc(prediction.display_name) +
          ": " +
          percent +
          ' percent">' +
          '<div class="top-prediction-head"><span>' +
          catIcon(prediction.category, "icon icon-sm") +
          " " +
          esc(prediction.display_name) +
          '</span><span class="top-prediction-value">' +
          percent +
          "%</span></div>" +
          '<div class="prediction-track"><span style="width: ' +
          percent +
          '%"></span></div>' +
          "</div>"
        );
      })
      .join("");
  }

  function renderLiveAnalysisSection(analysis) {
    const container = document.getElementById("history-detail-ai");
    if (!container) return;
    if (!analysis || !analysis.analysis_available) {
      container.hidden = true;
      return;
    }
    const topHtml =
      analysis.top_predictions && analysis.top_predictions.length
        ? '<div class="history-detail-side"><h3>Top 3 class probabilities</h3>' +
          renderTopPredictions(analysis.top_predictions) +
          "</div>"
        : "";
    const gradcamHtml = analysis.gradcam
      ? '<div class="history-detail-gradcam"><h3>What the AI looked at (Grad-CAM)</h3><div class="gradcam-panel">' +
        '<img src="' +
        esc(analysis.gradcam) +
        '" alt="Grad-CAM heatmap showing influential regions">' +
        "<p>Warmer colours had stronger influence on this prediction.</p>" +
        "</div></div>"
      : "";
    if (!topHtml && !gradcamHtml) {
      container.hidden = true;
      return;
    }
    container.hidden = false;
    container.innerHTML = '<div class="history-detail-ai-grid">' + topHtml + gradcamHtml + "</div>";
  }

  async function loadDetailAnalysis(item) {
    if (!item || !item.image_available) {
      renderLiveAnalysisSection(null);
      return;
    }
    if (state.analysisCache[item.id]) {
      renderLiveAnalysisSection(state.analysisCache[item.id]);
      return;
    }
    try {
      const response = await fetch("/api/history/" + item.id + "/analysis", {
        headers: { Accept: "application/json" }
      });
      if (!response.ok) throw new Error("Analysis request failed");
      const payload = await response.json();
      state.analysisCache[item.id] = payload;
      if (state.activeDetailId === item.id) {
        renderLiveAnalysisSection(payload);
      }
    } catch (error) {
      if (state.activeDetailId === item.id) {
        renderLiveAnalysisSection(null);
      }
    }
  }

  function closeDetail() {
    state.activeDetailId = null;
    if (detailDialog && detailDialog.open) {
      detailDialog.close();
    }
  }

  function openDetail(item) {
    if (!item || !detailDialog || !detailContent) return;
    state.activeDetailId = item.id;
    const dateText = formatDate(item.created_at);
    const percent =
      item.confidence_percent != null
        ? item.confidence_percent
        : Math.round(Number(item.confidence) * 100);
    const ringColor = item.uncertain
      ? "var(--warning)"
      : Number(item.confidence) >= 0.8
      ? "var(--success)"
      : "var(--warning)";

    if (detailTitle) detailTitle.textContent = item.display_name;
    if (detailEyebrow) {
      detailEyebrow.textContent =
        (item.uncertain ? "Low confidence · " : "Classification complete · ") + dateText;
    }
    if (detailCatIcon) {
      detailCatIcon.className = "cat-icon cat-" + item.category + " result-cat-icon";
      detailCatIcon.innerHTML = catIcon(item.category);
    }

    const photoMarkup = item.image_available
      ? '<div class="history-detail-photo"><img src="' +
        esc(item.image_url) +
        '" alt="Saved photo of ' +
        esc(item.display_name) +
        '"></div>'
      : '<div class="history-detail-photo history-detail-photo-empty cat-bg-soft-' +
        esc(item.category) +
        '">' +
        catIcon(item.category, "icon icon-xl") +
        "<p>Preview image no longer available on disk.</p></div>";

    const confidenceMarkup =
      '<div class="confidence-wrap"><div class="confidence-ring" role="img" aria-label="' +
      percent +
      ' percent confidence" style="--pct: ' +
      percent +
      "%;--ring-color: " +
      ringColor +
      '"><span>' +
      percent +
      '%</span></div><div><p class="confidence-label">' +
      esc(item.confidence_label) +
      '</p><p class="confidence-copy">Saved score for ' +
      esc(item.display_name.toLowerCase()) +
      ".</p></div></div>";

    let bodyMarkup = "";
    const rec = item.recommendation;
    if (!item.uncertain && rec) {
      const tone =
        rec.recyclable === "Yes"
          ? "positive"
          : rec.recyclable === "No"
          ? "negative"
          : "caution";
      const steps = (rec.how_to_prepare || [])
        .map(function (step, idx) {
          return (
            '<li><span class="prep-number">' +
            (idx + 1) +
            "</span><span>" +
            esc(step) +
            "</span></li>"
          );
        })
        .join("");
      bodyMarkup =
        '<div class="result-badges">' +
        '<div class="status-panel status-panel-' +
        tone +
        '"><span class="status-panel-label">Recyclable</span><strong>' +
        esc(rec.recyclable) +
        "</strong><p>" +
        (tone === "positive"
          ? "This item is normally accepted in recycling."
          : tone === "negative"
          ? "Keep this out of your recycling bin."
          : "Accepted items and bin colours depend on your local service.") +
        "</p></div>" +
        '<div class="status-panel status-panel-bin"><span class="status-panel-label">' +
        icon("map-pin") +
        " Typical bin</span><strong>" +
        esc(rec.bin_colour) +
        "</strong><p>Always check your local council's rules before binning.</p></div>" +
        "</div>" +
        '<section class="result-block" aria-label="How to prepare it"><div class="result-block-head"><h3>How to prepare it</h3><span class="muted-pill">' +
        (rec.how_to_prepare || []).length +
        ' steps</span></div><ol class="prep-steps">' +
        steps +
        "</ol></section>" +
        '<div class="dos-grid">' +
        '<section class="dos-card dos-yes" aria-label="Do"><h3>' +
        icon("check-circle") +
        ' Do</h3><ul class="check-list">' +
        listItems(rec.do_list, "do") +
        "</ul></section>" +
        '<section class="dos-card dos-no" aria-label="Don\'t"><h3>' +
        icon("x") +
        ' Don\'t</h3><ul class="cross-list">' +
        listItems(rec.dont_list, "dont") +
        "</ul></section>" +
        "</div>" +
        '<div class="fact-panel">' +
        icon("leaf") +
        "<div><h3>Good to know</h3><p>" +
        esc(rec.fun_fact) +
        "</p></div></div>" +
        '<p class="impact-copy"><strong>Why it matters:</strong> ' +
        esc(rec.environmental_impact) +
        "</p>";
    } else {
      const tips = (item.tips || [])
        .map(function (tip) {
          return "<li>" + icon("check") + "<span>" + esc(tip) + "</span></li>";
        })
        .join("");
      bodyMarkup =
        '<div class="history-detail-uncertain">' +
        '<div class="history-detail-uncertain-head">' +
        icon("question") +
        "<div><h3>Not confident enough to recommend a bin</h3><p>" +
        esc(
          item.message ||
            "Confidence was below the fallback threshold, so no recycling advice was given."
        ) +
        "</p></div></div>" +
        (tips ? '<div class="uncertain-tips"><h4>Try again with</h4><ul class="check-list">' + tips + "</ul></div>" : "") +
        "</div>";
    }

    const aiPlaceholder = item.image_available
      ? '<section class="history-detail-ai" id="history-detail-ai"><p class="history-detail-loading">Loading top predictions & Grad-CAM focus...</p></section>'
      : '<section class="history-detail-ai" id="history-detail-ai" hidden></section>';

    detailContent.innerHTML =
      '<div class="history-detail-hero">' +
      photoMarkup +
      '<div class="history-detail-summary">' +
      confidenceMarkup +
      '<p class="history-detail-timestamp">' +
      icon("clock", "icon icon-sm") +
      " Saved " +
      esc(dateText) +
      "</p></div></div>" +
      aiPlaceholder +
      bodyMarkup +
      '<div class="history-detail-actions">' +
      '<a class="btn btn-primary" href="/classify">' +
      icon("scan") +
      " Classify another</a>" +
      '<a class="btn btn-ghost" href="/learn#category-' +
      esc(item.category) +
      '">' +
      icon("book") +
      " Full " +
      esc(item.display_name.toLowerCase()) +
      " guide</a>" +
      '<button class="btn btn-ghost btn-danger-text" type="button" id="history-detail-delete">' +
      icon("trash") +
      " Delete</button></div>";

    const deleteModalBtn = document.getElementById("history-detail-delete");
    if (deleteModalBtn) {
      deleteModalBtn.addEventListener("click", function () {
        closeDetail();
        deleteItem(item.id);
      });
    }

    if (typeof detailDialog.showModal === "function") {
      detailDialog.showModal();
    } else {
      detailDialog.setAttribute("open", "open");
    }
    loadDetailAnalysis(item);
  }

  function findItemById(id) {
    return state.items.find(function (entry) {
      return Number(entry.id) === Number(id);
    });
  }

  function bindCardEvents() {
    grid.querySelectorAll(".history-card").forEach(function (card) {
      card.addEventListener("click", function (event) {
        if (event.target.closest(".delete-button")) return;
        const item = findItemById(card.dataset.id);
        if (item) openDetail(item);
      });
    });
    grid.querySelectorAll(".delete-button").forEach(function (button) {
      button.addEventListener("click", function (event) {
        event.stopPropagation();
        deleteItem(Number(button.dataset.id));
      });
    });
    grid.querySelectorAll(".history-thumb img").forEach(function (image) {
      image.addEventListener("error", function () {
        image.hidden = true;
      });
    });
  }

  function render() {
    grid.setAttribute("aria-busy", "false");
    totalEl.textContent = String(state.total);
    if (state.total === 0) {
      // Never imply that other filtered items exist when the whole history is
      // empty (for example after deleting the last filtered result).
      state.filter = "";
    }
    updatePills();
    if (!state.items.length) {
      statusEl.textContent = state.total
        ? "No items in this view. " + state.total + " saved in total."
        : "Newest first";
      clearButton.disabled = state.total === 0;
      renderEmpty();
      return;
    }
    clearButton.disabled = false;
    empty.hidden = true;
    grid.hidden = false;
    grid.innerHTML = state.items.map(cardMarkup).join("");
    bindCardEvents();
    statusEl.textContent = state.filter
      ? "Showing " + state.items.length + " of " + state.total + " items · Newest first"
      : state.total + (state.total === 1 ? " item" : " items") + " · Newest first";
  }

  async function load() {
    if (state.controller) state.controller.abort();
    const controller = new AbortController();
    state.controller = controller;
    setLoading();
    const query = state.filter
      ? "?category=" + encodeURIComponent(state.filter)
      : "";
    try {
      const [historyResponse, statsResponse] = await Promise.all([
        fetch("/api/history" + query, {
          headers: { Accept: "application/json" },
          signal: controller.signal
        }),
        fetch("/api/stats", {
          headers: { Accept: "application/json" },
          signal: controller.signal
        })
      ]);
      if (!historyResponse.ok) {
        let message = "The history endpoint returned an error.";
        try {
          const payload = await historyResponse.json();
          message = payload.message || payload.error || message;
        } catch (error) {
          /* Keep the default message. */
        }
        throw new Error(message);
      }
      if (!statsResponse.ok) {
        throw new Error("The statistics endpoint returned an error.");
      }
      const data = await historyResponse.json();
      const stats = await statsResponse.json();
      if (state.controller !== controller) return;
      state.items = Array.isArray(data.items) ? data.items : [];
      state.total = Number(stats.total) || 0;
      state.loading = false;
      render();
    } catch (error) {
      if (error.name === "AbortError") return;
      if (state.controller !== controller) return;
      state.loading = false;
      state.items = [];
      showError(
        error && error.message
          ? error.message
          : "We couldn't load your history. Please try again."
      );
    }
  }

  async function deleteItem(id) {
    if (!id) return;
    const accepted = await window.EcoSort.confirmAction({
      title: "Delete this result?",
      message:
        "This removes the classification and its saved preview image from this device. This can't be undone.",
      confirmLabel: "Delete item"
    });
    if (!accepted) return;
    try {
      const response = await fetch("/api/history/" + id, {
        method: "DELETE",
        headers: { Accept: "application/json" }
      });
      const payload = await response.json().catch(function () {
        return {};
      });
      if (!response.ok) {
        throw new Error(
          payload.message || "The item couldn't be deleted. Please try again."
        );
      }
      window.EcoSort.toast("Item deleted.", "success");
      load();
    } catch (error) {
      window.EcoSort.toast(
        error.message || "The item couldn't be deleted. Please try again.",
        "error"
      );
    }
  }

  async function clearAll() {
    if (state.total === 0) return;
    const accepted = await window.EcoSort.confirmAction({
      title: "Clear all history?",
      message:
        "This deletes all " +
        state.total +
        " saved results and their preview images. This can't be undone.",
      confirmLabel: "Clear everything"
    });
    if (!accepted) return;
    try {
      const response = await fetch("/api/history", {
        method: "DELETE",
        headers: { Accept: "application/json" }
      });
      const payload = await response.json().catch(function () {
        return {};
      });
      if (!response.ok) {
        throw new Error(
          payload.message || "History couldn't be cleared. Please try again."
        );
      }
      state.filter = "";
      window.EcoSort.toast("History cleared.", "success");
      load();
    } catch (error) {
      window.EcoSort.toast(
        error.message || "History couldn't be cleared. Please try again.",
        "error"
      );
    }
  }

  filterButtons.forEach(function (button) {
    button.addEventListener("click", function () {
      const nextFilter = button.dataset.category || "";
      if (nextFilter === state.filter) return;
      state.filter = nextFilter;
      load();
    });
  });
  clearButton.addEventListener("click", clearAll);
  retryButton.addEventListener("click", load);
  showAllButton.addEventListener("click", function () {
    state.filter = "";
    load();
  });

  if (detailClose) {
    detailClose.addEventListener("click", closeDetail);
  }
  if (detailDialog) {
    detailDialog.addEventListener("click", function (event) {
      if (event.target === detailDialog) {
        closeDetail();
      }
    });
    detailDialog.addEventListener("close", function () {
      state.activeDetailId = null;
    });
  }

  load();
})();
