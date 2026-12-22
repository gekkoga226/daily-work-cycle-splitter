(function () {
  const ROLE_COLORS = {
    workstation: "#D95F02",
    shelf: "#1B7F79",
    output: "#2C5AA0",
    aisle: "#8C6D3F",
    other: "#6A51A3",
  };

  const canvas = document.getElementById("zone-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");

  const initialScript = document.getElementById("zones-initial-data");
  let doc = JSON.parse(initialScript.textContent);
  let selectedIdx = 0;
  let draggingPointIdx = -1;
  let bgImage = null;

  const listEl = document.getElementById("zone-list");
  const jsonArea = document.getElementById("zones-json-text");
  const payloadInput = document.getElementById("zones-payload-hidden");
  const cameraIdInput = document.getElementById("zones-camera-id");
  const fieldId = document.getElementById("z-id");
  const fieldName = document.getElementById("z-name");
  const fieldRole = document.getElementById("z-role");
  const fieldPriority = document.getElementById("z-priority");
  const fieldDwell = document.getElementById("z-dwell");
  const pointCountEl = document.getElementById("z-point-count");

  function colorFor(role) {
    return ROLE_COLORS[role] || ROLE_COLORS.other;
  }

  function loadFrame(sec) {
    const base = canvas.dataset.frameUrl;
    if (!base) {
      draw();
      return;
    }
    const img = new Image();
    img.onload = () => {
      bgImage = img;
      canvas.width = img.naturalWidth || 960;
      canvas.height = img.naturalHeight || 540;
      draw();
    };
    img.onerror = () => {
      bgImage = null;
      draw();
    };
    img.src = `${base}?sec=${encodeURIComponent(sec)}&width=960`;
  }

  function syncJson() {
    doc.camera_id = cameraIdInput.value.trim() || doc.camera_id;
    const text = JSON.stringify(doc, null, 2);
    payloadInput.value = text;
    if (document.activeElement !== jsonArea) {
      jsonArea.value = text;
    }
  }

  function renderList() {
    listEl.innerHTML = "";
    doc.zones.forEach((z, idx) => {
      const li = document.createElement("li");
      if (idx === selectedIdx) li.classList.add("is-selected");
      const left = document.createElement("span");
      const sw = document.createElement("span");
      sw.className = "swatch";
      sw.style.background = colorFor(z.role);
      left.appendChild(sw);
      left.appendChild(document.createTextNode(`${z.name} (${z.zone_id})`));
      const meta = document.createElement("span");
      meta.className = "mono";
      meta.style.fontSize = "11px";
      meta.textContent = `${z.polygon_norm.length}点`;
      li.append(left, meta);
      li.addEventListener("click", () => {
        selectedIdx = idx;
        renderInspector();
        renderList();
        draw();
      });
      listEl.appendChild(li);
    });
  }

  function renderInspector() {
    const z = doc.zones[selectedIdx];
    if (!z) return;
    fieldId.value = z.zone_id;
    fieldName.value = z.name;
    fieldRole.value = z.role;
    fieldPriority.value = z.priority;
    fieldDwell.value = z.min_dwell_sec;
    pointCountEl.textContent = `${z.polygon_norm.length} 頂点`;
    syncJson();
  }

  function draw() {
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    if (bgImage) {
      ctx.drawImage(bgImage, 0, 0, w, h);
    } else {
      ctx.fillStyle = "#1B2024";
      ctx.fillRect(0, 0, w, h);
      ctx.fillStyle = "#9BA5A0";
      ctx.font = "14px sans-serif";
      ctx.fillText("動画フレーム未読込（先に動画索引化を実行してください）", 24, 40);
    }

    doc.zones.forEach((z, idx) => {
      const pts = z.polygon_norm;
      if (!pts.length) return;
      const color = colorFor(z.role);
      const isSelected = idx === selectedIdx;

      ctx.save();
      ctx.beginPath();
      pts.forEach(([nx, ny], i) => {
        const px = nx * w;
        const py = ny * h;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      if (pts.length >= 3) ctx.closePath();

      ctx.fillStyle = isSelected ? "rgb(200 90 23 / 24%)" : "rgb(20 23 26 / 22%)";
      if (pts.length >= 3) ctx.fill();
      ctx.lineWidth = isSelected ? 3 : 2;
      ctx.strokeStyle = color;
      ctx.stroke();

      // Label at centroid
      const cx = (pts.reduce((acc, p) => acc + p[0], 0) / pts.length) * w;
      const cy = (pts.reduce((acc, p) => acc + p[1], 0) / pts.length) * h;
      const label = `${z.name} [${z.zone_id}]`;
      ctx.font = "bold 13px 'BIZ UDPGothic', sans-serif";
      const tw = ctx.measureText(label).width;
      ctx.fillStyle = "rgb(20 23 26 / 82%)";
      ctx.fillRect(cx - tw / 2 - 6, cy - 12, tw + 12, 22);
      ctx.fillStyle = "#FFFFFF";
      ctx.fillText(label, cx - tw / 2, cy + 4);

      // Vertices
      pts.forEach(([nx, ny], pIdx) => {
        const px = nx * w;
        const py = ny * h;
        ctx.beginPath();
        ctx.arc(px, py, isSelected ? 6 : 4, 0, Math.PI * 2);
        ctx.fillStyle = isSelected ? "#FFFFFF" : color;
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = color;
        ctx.stroke();
        if (isSelected) {
          ctx.fillStyle = "#FFFFFF";
          ctx.font = "11px monospace";
          ctx.fillText(String(pIdx + 1), px + 8, py - 6);
        }
      });
      ctx.restore();
    });
  }

  function eventToNorm(ev) {
    const rect = canvas.getBoundingClientRect();
    const nx = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height));
    return [Number(nx.toFixed(4)), Number(ny.toFixed(4))];
  }

  function hitVertex(nx, ny) {
    const z = doc.zones[selectedIdx];
    if (!z) return -1;
    const tolX = 12 / canvas.width;
    const tolY = 12 / canvas.height;
    return z.polygon_norm.findIndex(([vx, vy]) => Math.abs(vx - nx) <= tolX && Math.abs(vy - ny) <= tolY);
  }

  canvas.addEventListener("mousedown", (ev) => {
    const z = doc.zones[selectedIdx];
    if (!z) return;
    const [nx, ny] = eventToNorm(ev);
    const hit = hitVertex(nx, ny);
    if (ev.button === 2) {
      if (hit >= 0 && z.polygon_norm.length > 3) {
        z.polygon_norm.splice(hit, 1);
        renderInspector();
        renderList();
        draw();
      }
      return;
    }
    if (hit >= 0) {
      draggingPointIdx = hit;
    } else {
      z.polygon_norm.push([nx, ny]);
      renderInspector();
      renderList();
      draw();
    }
  });

  canvas.addEventListener("mousemove", (ev) => {
    if (draggingPointIdx < 0) return;
    const z = doc.zones[selectedIdx];
    if (!z) return;
    z.polygon_norm[draggingPointIdx] = eventToNorm(ev);
    syncJson();
    draw();
  });

  window.addEventListener("mouseup", () => {
    if (draggingPointIdx >= 0) {
      draggingPointIdx = -1;
      renderInspector();
    }
  });

  canvas.addEventListener("contextmenu", (ev) => ev.preventDefault());

  [fieldId, fieldName, fieldRole, fieldPriority, fieldDwell, cameraIdInput].forEach((el) => {
    el.addEventListener("input", () => {
      const z = doc.zones[selectedIdx];
      if (!z) return;
      z.zone_id = fieldId.value.trim();
      z.name = fieldName.value.trim();
      z.role = fieldRole.value;
      z.priority = parseInt(fieldPriority.value, 10) || 1;
      z.min_dwell_sec = parseFloat(fieldDwell.value) || 0;
      syncJson();
      renderList();
      draw();
    });
  });

  document.getElementById("btn-add-zone").addEventListener("click", () => {
    const n = doc.zones.length + 1;
    doc.zones.push({
      zone_id: `zone_${n}`,
      name: `新規ゾーン ${n}`,
      role: "other",
      priority: n,
      min_dwell_sec: 0.5,
      polygon_norm: [[0.35, 0.35], [0.55, 0.35], [0.55, 0.55], [0.35, 0.55]],
    });
    selectedIdx = doc.zones.length - 1;
    renderInspector();
    renderList();
    draw();
  });

  document.getElementById("btn-clear-points").addEventListener("click", () => {
    const z = doc.zones[selectedIdx];
    if (!z) return;
    z.polygon_norm = [];
    renderInspector();
    renderList();
    draw();
  });

  document.getElementById("btn-undo-point").addEventListener("click", () => {
    const z = doc.zones[selectedIdx];
    if (!z || z.polygon_norm.length === 0) return;
    z.polygon_norm.pop();
    renderInspector();
    renderList();
    draw();
  });

  document.getElementById("btn-delete-zone").addEventListener("click", () => {
    if (doc.zones.length <= 1) return;
    doc.zones.splice(selectedIdx, 1);
    selectedIdx = Math.max(0, selectedIdx - 1);
    renderInspector();
    renderList();
    draw();
  });

  document.getElementById("btn-apply-json").addEventListener("click", () => {
    try {
      const parsed = JSON.parse(jsonArea.value);
      if (!Array.isArray(parsed.zones) || !parsed.zones.length) {
        throw new Error("zones 配列が空です");
      }
      doc = parsed;
      selectedIdx = 0;
      cameraIdInput.value = doc.camera_id || "";
      renderInspector();
      renderList();
      draw();
    } catch (err) {
      document.getElementById("zones-save-result").innerHTML =
        `<div class="status-banner is-error">JSON構文エラー: ${err.message}</div>`;
    }
  });

  const frameSecInput = document.getElementById("frame-sec-input");
  const loadFrameBtn = document.getElementById("btn-load-frame");
  if (loadFrameBtn && frameSecInput) {
    loadFrameBtn.addEventListener("click", () => loadFrame(parseFloat(frameSecInput.value) || 0));
  }

  renderList();
  renderInspector();
  loadFrame(parseFloat(canvas.dataset.initialSec || "0") || 0);
})();
