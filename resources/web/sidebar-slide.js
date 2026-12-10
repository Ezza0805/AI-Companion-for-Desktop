(() => {
  "use strict";

  const STORAGE_LEFT = "vtuber_sidebar_left_collapsed";
  const STORAGE_RIGHT = "vtuber_sidebar_right_collapsed";

  function isOverlayMode() {
    const cls = `${document.body.className} ${document.documentElement.className}`;
    return /overlay/i.test(cls);
  }

  function createIconSVG(side) {
    if (side === "left") {
      return `<svg viewBox="0 0 24 24" aria-hidden="true">
        <rect x="3" y="4" width="18" height="16" rx="3"></rect>
        <line x1="9" y1="4" x2="9" y2="20"></line>
      </svg>`;
    }
    return `<svg viewBox="0 0 24 24" aria-hidden="true">
      <rect x="3" y="4" width="18" height="16" rx="3"></rect>
      <line x1="15" y1="4" x2="15" y2="20"></line>
    </svg>`;
  }

  function findLeafByText(root, regex) {
    return Array.from(root.querySelectorAll("*")).find(
      (el) => el.children.length === 0 && regex.test((el.textContent || "").trim())
    );
  }

  function findLayoutByMarkers() {
    const canvas = document.querySelector("canvas");
    const leftMarker = findLeafByText(document.body, /^jane companion$/i);
    const rightMarker = findLeafByText(document.body, /^chat log$/i);
    if (!canvas || !leftMarker || !rightMarker) return null;

    let appRoot = canvas.parentElement;
    while (appRoot && appRoot !== document.documentElement) {
      if (appRoot.contains(leftMarker) && appRoot.contains(rightMarker)) {
        break;
      }
      appRoot = appRoot.parentElement;
    }
    if (!appRoot || appRoot === document.documentElement) return null;

    const children = Array.from(appRoot.children).filter(
      (el) => el.tagName !== "SCRIPT" && el.tagName !== "STYLE"
    );
    const leftPanel = children.find((el) => el.contains(leftMarker));
    const stagePanel = children.find((el) => el.contains(canvas));
    const rightPanel = children.find((el) => el.contains(rightMarker));

    if (!leftPanel || !stagePanel || !rightPanel) return null;
    if (leftPanel === stagePanel || rightPanel === stagePanel || leftPanel === rightPanel) return null;

    return { appRoot, leftPanel, stagePanel, rightPanel };
  }

  function mountHeaderButtons(stagePanel, onToggleLeft, onToggleRight) {
    document.querySelectorAll(".vt-sidebar-toggle-btn").forEach((el) => el.remove());

    const leftBtn = document.createElement("button");
    leftBtn.type = "button";
    leftBtn.id = "btn-toggle-left-sidebar";
    leftBtn.className = "vt-sidebar-toggle-btn";
    leftBtn.title = "Sembunyikan / Tampilkan Jane Companion (Ctrl+[)";
    leftBtn.innerHTML = createIconSVG("left");
    leftBtn.addEventListener("click", onToggleLeft);

    const rightBtn = document.createElement("button");
    rightBtn.type = "button";
    rightBtn.id = "btn-toggle-right-sidebar";
    rightBtn.className = "vt-sidebar-toggle-btn";
    rightBtn.title = "Sembunyikan / Tampilkan Chat Log (Ctrl+])";
    rightBtn.innerHTML = createIconSVG("right");
    rightBtn.addEventListener("click", onToggleRight);

    const stageBadge = findLeafByText(stagePanel, /^live2d stage$/i);
    if (stageBadge && stageBadge.parentElement) {
      stageBadge.parentElement.insertBefore(leftBtn, stageBadge.parentElement.firstChild);
    }

    const overlayBtn = Array.from(stagePanel.querySelectorAll("button")).find(
      (btn) => /overlay mode/i.test((btn.textContent || "").trim())
    );
    if (overlayBtn && overlayBtn.parentElement) {
      let rightGroup = stagePanel.querySelector(".vt-stage-right-group");
      if (!rightGroup) {
        rightGroup = document.createElement("div");
        rightGroup.className = "vt-stage-right-group";
        rightGroup.style.display = "inline-flex";
        rightGroup.style.alignItems = "center";
        rightGroup.style.gap = "8px";
        rightGroup.style.marginLeft = "auto";
        overlayBtn.parentElement.insertBefore(rightGroup, overlayBtn);
        rightGroup.appendChild(overlayBtn);
      }
      rightGroup.appendChild(rightBtn);
    }

    return { leftBtn, rightBtn };
  }

  function boot(attempt = 0) {
    const found = findLayoutByMarkers();
    if (!found) {
      if (attempt < 25) {
        setTimeout(() => boot(attempt + 1), 150);
      }
      return;
    }

    const { appRoot, leftPanel, stagePanel, rightPanel } = found;
    appRoot.classList.add("vt-app-slide-root");
    stagePanel.classList.add("vt-stage-panel");
    leftPanel.classList.add("vt-side-panel");
    rightPanel.classList.add("vt-side-panel");
    leftPanel.dataset.vtSide = "left";
    rightPanel.dataset.vtSide = "right";

    appRoot.style.gridTemplateColumns = "";
    leftPanel.style.marginRight = "";
    rightPanel.style.marginLeft = "";

    const computedRoot = getComputedStyle(appRoot);
    const colGap = parseFloat(computedRoot.columnGap) || 6;
    const leftW = Math.round(leftPanel.getBoundingClientRect().width) || 272;
    const rightW = Math.round(rightPanel.getBoundingClientRect().width) || 340;
    document.documentElement.style.setProperty("--vt-col-gap", `${colGap}px`);
    document.documentElement.style.setProperty("--vt-left-w", `${leftW}px`);
    document.documentElement.style.setProperty("--vt-right-w", `${rightW}px`);

    let leftCollapsed = localStorage.getItem(STORAGE_LEFT) === "1";
    let rightCollapsed = localStorage.getItem(STORAGE_RIGHT) === "1";
    let buttons = null;
    let resizeRaf = null;
    let switchTimer = null;

    function fireSingleResize() {
      if (resizeRaf) cancelAnimationFrame(resizeRaf);
      resizeRaf = requestAnimationFrame(() => {
        if (!isOverlayMode()) {
          window.dispatchEvent(new Event("resize"));
        }
      });
    }

    function playOpenAnim(panel, cls) {
      panel.classList.remove(cls);
      void panel.offsetWidth;
      panel.classList.add(cls);
      setTimeout(() => panel.classList.remove(cls), 260);
    }

    function applyState(changedSide = null) {
      const prevLeft = document.body.classList.contains("vt-left-closed");
      const prevRight = document.body.classList.contains("vt-right-closed");

      document.body.classList.toggle("vt-left-closed", leftCollapsed);
      document.body.classList.toggle("vt-right-closed", rightCollapsed);

      if (changedSide === "left" && prevLeft && !leftCollapsed) {
        playOpenAnim(leftPanel, "vt-anim-in-left");
      }
      if (changedSide === "right" && prevRight && !rightCollapsed) {
        playOpenAnim(rightPanel, "vt-anim-in-right");
      }

      if (buttons) {
        buttons.leftBtn.classList.toggle("is-collapsed", leftCollapsed);
        buttons.rightBtn.classList.toggle("is-collapsed", rightCollapsed);
      }

      localStorage.setItem(STORAGE_LEFT, leftCollapsed ? "1" : "0");
      localStorage.setItem(STORAGE_RIGHT, rightCollapsed ? "1" : "0");

      if (!isOverlayMode()) {
        fireSingleResize();
      }
    }

    buttons = mountHeaderButtons(
      stagePanel,
      () => {
        leftCollapsed = !leftCollapsed;
        applyState("left");
      },
      () => {
        rightCollapsed = !rightCollapsed;
        applyState("right");
      }
    );

    window.addEventListener("keydown", (e) => {
      if (e.ctrlKey && !e.shiftKey && !e.altKey && !isOverlayMode()) {
        if (e.key === "[") {
          e.preventDefault();
          leftCollapsed = !leftCollapsed;
          applyState("left");
        } else if (e.key === "]") {
          e.preventDefault();
          rightCollapsed = !rightCollapsed;
          applyState("right");
        }
      }
    });

    let wasOverlay = isOverlayMode();
    const observer = new MutationObserver(() => {
      const nowOverlay = isOverlayMode();
      if (nowOverlay !== wasOverlay) {
        wasOverlay = nowOverlay;
        document.body.classList.add("vt-mode-switching");
        if (switchTimer) clearTimeout(switchTimer);
        switchTimer = setTimeout(() => {
          document.body.classList.remove("vt-mode-switching");
        }, 320);
        if (!nowOverlay) {
          setTimeout(fireSingleResize, 160);
        }
      }
    });
    observer.observe(document.body, { attributes: true, attributeFilter: ["class"] });

    applyState(null);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => boot(0));
  } else {
    boot(0);
  }
})();
