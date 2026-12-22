(function () {
  function fmtHms(sec) {
    const s = Math.max(0, Number(sec) || 0);
    const tenths = Math.round(s * 10);
    const hh = String(Math.floor(tenths / 36000)).padStart(2, "0");
    const mm = String(Math.floor((tenths / 600) % 60)).padStart(2, "0");
    const ss = String(Math.floor((tenths / 10) % 60)).padStart(2, "0");
    return `${hh}:${mm}:${ss}.${tenths % 10}`;
  }

  // --- Template Cycle Video Controls ---
  const tplVideo = document.getElementById("template-video");
  if (tplVideo) {
    const segScript = document.getElementById("template-segments-data");
    const segments = segScript ? JSON.parse(segScript.textContent) : [];
    const segSelect = document.getElementById("template-segment-select");
    const curLabel = document.getElementById("tpl-current-sec");
    const startInput = document.getElementById("tpl-start-sec");
    const endInput = document.getElementById("tpl-end-sec");
    const durLabel = document.getElementById("tpl-duration-display");
    const rangeFill = document.getElementById("tpl-range-fill");
    const totalDur = parseFloat(tplVideo.dataset.totalDuration || "0") || 1;
    let activeSeg = 0;

    function unifiedSec() {
      const offset = segments[activeSeg] ? segments[activeSeg].start_sec : 0;
      return offset + (tplVideo.currentTime || 0);
    }

    function updateRangeBar() {
      const a = parseFloat(startInput.value) || 0;
      const b = parseFloat(endInput.value) || 0;
      const dur = Math.max(0, b - a);
      durLabel.textContent = `${dur.toFixed(2)} 秒 (${fmtHms(a)} 〜 ${fmtHms(b)})`;
      if (rangeFill) {
        const leftPct = Math.max(0, Math.min(100, (a / totalDur) * 100));
        const widthPct = Math.max(0.5, Math.min(100 - leftPct, (dur / totalDur) * 100));
        rangeFill.style.left = `${leftPct}%`;
        rangeFill.style.width = `${widthPct}%`;
      }
    }

    tplVideo.addEventListener("timeupdate", () => {
      const t = unifiedSec();
      curLabel.textContent = `${t.toFixed(2)} s (${fmtHms(t)})`;
    });

    if (segSelect) {
      segSelect.addEventListener("change", () => {
        activeSeg = parseInt(segSelect.value, 10) || 0;
        const base = tplVideo.dataset.videoBase;
        tplVideo.src = `${base}/${activeSeg}`;
        tplVideo.load();
      });
    }

    document.getElementById("btn-mark-start").addEventListener("click", () => {
      startInput.value = unifiedSec().toFixed(2);
      updateRangeBar();
    });

    document.getElementById("btn-mark-end").addEventListener("click", () => {
      endInput.value = unifiedSec().toFixed(2);
      updateRangeBar();
    });

    document.querySelectorAll("[data-tpl-step]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const delta = parseFloat(btn.dataset.tplStep);
        tplVideo.pause();
        tplVideo.currentTime = Math.max(0, Math.min(tplVideo.duration || 99999, tplVideo.currentTime + delta));
      });
    });

    document.getElementById("btn-jump-start").addEventListener("click", () => {
      const target = parseFloat(startInput.value) || 0;
      const offset = segments[activeSeg] ? segments[activeSeg].start_sec : 0;
      tplVideo.currentTime = Math.max(0, target - offset);
    });

    document.getElementById("btn-jump-end").addEventListener("click", () => {
      const target = parseFloat(endInput.value) || 0;
      const offset = segments[activeSeg] ? segments[activeSeg].start_sec : 0;
      tplVideo.currentTime = Math.max(0, target - offset);
    });

    [startInput, endInput].forEach((el) => el.addEventListener("input", updateRangeBar));
    updateRangeBar();
  }

  // --- Candidate Review Video Seek Helper (works across htmx swaps via delegation) ---
  let stopAtSec = null;
  document.addEventListener("click", (ev) => {
    const trigger = ev.target.closest("[data-seek-sec]");
    if (!trigger) return;
    const video = document.getElementById("review-video");
    if (!video) return;
    const sec = Math.max(0, parseFloat(trigger.dataset.seekSec) || 0);
    const seg = trigger.dataset.seekSeg;
    const autoPlay = trigger.dataset.seekPlay === "1";
    const span = parseFloat(trigger.dataset.seekSpan || "0") || 0;
    const base = video.dataset.videoBase;

    function seekNow() {
      video.currentTime = sec;
      stopAtSec = span > 0 ? sec + span : null;
      if (autoPlay) {
        video.play().catch(() => {});
      } else {
        video.pause();
      }
    }

    if (seg !== undefined && base && video.dataset.currentSeg !== seg) {
      video.dataset.currentSeg = seg;
      video.src = `${base}/${seg}`;
      video.addEventListener("loadedmetadata", seekNow, { once: true });
      video.load();
    } else if (video.readyState >= 1) {
      seekNow();
    } else {
      video.addEventListener("loadedmetadata", seekNow, { once: true });
    }
  });

  document.addEventListener("timeupdate", (ev) => {
    if (ev.target && ev.target.id === "review-video") {
      const read = document.getElementById("review-video-time");
      if (read) read.textContent = `${ev.target.currentTime.toFixed(2)} s`;
      if (stopAtSec !== null && ev.target.currentTime >= stopAtSec) {
        ev.target.pause();
        stopAtSec = null;
      }
    }
  }, true);

  // --- Native <dialog> open/close ---
  document.addEventListener("click", (ev) => {
    const openBtn = ev.target.closest("[data-open-dialog]");
    if (openBtn) {
      const dlg = document.getElementById(openBtn.dataset.openDialog);
      if (dlg) dlg.showModal();
    }
    const closeBtn = ev.target.closest("[data-close-dialog]");
    if (closeBtn) {
      const dlg = closeBtn.closest("dialog");
      if (dlg) dlg.close();
    }
  });

  // --- Queue selection highlight sync ---
  document.addEventListener("click", (ev) => {
    const item = ev.target.closest(".queue-item");
    if (!item) return;
    document.querySelectorAll(".queue-item.is-selected").forEach((el) => el.classList.remove("is-selected"));
    item.classList.add("is-selected");
  });
})();
