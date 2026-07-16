/**
 * Lirik & Serupa — interaksi frontend.
 * Menangani perpindahan tab Mode 1 / Mode 2 dan pemanggilan endpoint
 * rekomendasi (/recommend/song dan /recommend/text) via fetch API.
 */

(function () {
  "use strict";

  function initTabs() {
    const buttons = document.querySelectorAll(".mode-tab-btn");
    const panels = document.querySelectorAll(".mode-panel");

    buttons.forEach((btn) => {
      btn.addEventListener("click", () => {
        buttons.forEach((b) => b.classList.remove("active"));
        panels.forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        document.getElementById(btn.dataset.target).classList.add("active");
      });
    });
  }

  function emotionClass(emotion) {
    if (!emotion) return "";
    return "emotion-" + String(emotion).toLowerCase();
  }

  function renderRecommendations(container, payload, sourceLabel) {
    if (!payload.success) {
      container.innerHTML =
        '<div class="alert-custom error">' + escapeHtml(payload.error || "Terjadi kesalahan.") +
        (payload.suggestions && payload.suggestions.length
          ? "<br>Mungkin maksud Anda: " + payload.suggestions.map(escapeHtml).join(", ") + "?"
          : "") +
        "</div>";
      return;
    }

    const recs = payload.recommendations || [];
    let html = "";

    if (sourceLabel) {
      html += '<div class="result-source">' + sourceLabel + "</div>";
    }

    if (recs.length === 0) {
      html += '<div class="alert-custom">Tidak ditemukan lagu yang relevan. Coba judul atau kalimat lain.</div>';
      container.innerHTML = html;
      return;
    }

    recs.forEach((rec, i) => {
      const pct = Math.round(rec.similarity_score * 100);
      html += `
        <div class="rank-item">
          <div class="rank-num">${String(i + 1).padStart(2, "0")}</div>
          <div class="rank-body">
            <div class="rank-title"><a href="/song/${rec.id}">${escapeHtml(rec.title)}</a></div>
            <div class="rank-artist">${escapeHtml(rec.artist)}</div>
            ${rec.emotion ? `<span class="emotion-tag ${emotionClass(rec.emotion)}">${escapeHtml(rec.emotion)}</span>` : ""}
          </div>
          <div class="rank-score-wrap">
            <div class="rank-score-bar"><div class="rank-score-fill" style="width:${pct}%;"></div></div>
            <div class="rank-score-val">${pct}%</div>
          </div>
        </div>`;
    });

    container.innerHTML = html;
  }

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
  }

  function setLoading(container, isLoading) {
    if (isLoading) {
      container.innerHTML = '<div class="alert-custom loading-dots">Mencari lagu yang mirip</div>';
    }
  }

  async function handleModeSong() {
    const input = document.getElementById("input-title");
    const container = document.getElementById("result-mode-1");
    const title = input.value.trim();

    if (!title) {
      container.innerHTML = '<div class="alert-custom error">Masukkan judul lagu terlebih dahulu.</div>';
      return;
    }

    setLoading(container, true);

    try {
      const res = await fetch("/recommend/song", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title, top_k: 5 }),
      });
      const data = await res.json();
      const sourceLabel = data.success
        ? `Rekomendasi untuk: <strong>${escapeHtml(data.source_song.title)}</strong> — ${escapeHtml(data.source_song.artist)}`
        : "";
      renderRecommendations(container, data, sourceLabel);
    } catch (err) {
      container.innerHTML = '<div class="alert-custom error">Gagal menghubungi server. Coba lagi.</div>';
    }
  }

  async function handleModeText() {
    const input = document.getElementById("input-text");
    const container = document.getElementById("result-mode-2");
    const text = input.value.trim();

    if (!text) {
      container.innerHTML = '<div class="alert-custom error">Ceritakan dulu suasana hatimu.</div>';
      return;
    }

    setLoading(container, true);

    try {
      const res = await fetch("/recommend/text", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, top_k: 5 }),
      });
      const data = await res.json();
      const sourceLabel = data.success
        ? `Kalimat setelah preprocessing: <span style="font-family:var(--font-mono);">"${escapeHtml(data.clean_query)}"</span>`
        : "";
      renderRecommendations(container, data, sourceLabel);
    } catch (err) {
      container.innerHTML = '<div class="alert-custom error">Gagal menghubungi server. Coba lagi.</div>';
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    initTabs();

    const btnSong = document.getElementById("btn-mode-1");
    const btnText = document.getElementById("btn-mode-2");

    if (btnSong) btnSong.addEventListener("click", handleModeSong);
    if (btnText) btnText.addEventListener("click", handleModeText);

    const titleInput = document.getElementById("input-title");
    if (titleInput) {
      titleInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") handleModeSong();
      });
    }
  });
})();
