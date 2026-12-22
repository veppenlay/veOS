(() => {
  const STORAGE_KEY = "veos-study-progress-v1";

  function loadProgress() {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      return raw ? JSON.parse(raw) : {};
    } catch {
      return {};
    }
  }

  function saveProgress(data) {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(data));
    } catch {
      // Ignore storage quota or private-mode errors.
    }
  }

  function getPageKey() {
    let path = window.location.pathname || "/";
    try {
      path = decodeURIComponent(path);
    } catch {
      // Keep raw path if decoding fails.
    }
    return path.replace(/index\.html$/, "").replace(/\/+$/, "") || "/";
  }

  function initProgress() {
    const tocList = document.querySelector(
      '.md-sidebar--secondary ul.md-nav__list[data-md-component="toc"]'
    );
    if (!tocList) return;

    const topItems = Array.from(tocList.children).filter((el) =>
      el.classList.contains("md-nav__item")
    );
    if (topItems.length === 0) return;

    const pageKey = getPageKey();
    const store = loadProgress();
    const pageDone = new Set(Array.isArray(store[pageKey]) ? store[pageKey] : []);

    function persist() {
      const latest = loadProgress();
      if (pageDone.size > 0) {
        latest[pageKey] = Array.from(pageDone);
      } else {
        delete latest[pageKey];
      }
      saveProgress(latest);
    }

    topItems.forEach((item) => {
      if (item.querySelector(":scope > .veos-toc-row")) return;

      const link = Array.from(item.children).find(
        (el) => el.tagName === "A" && el.classList.contains("md-nav__link")
      );
      if (!link) return;

      const href = link.getAttribute("href");
      if (!href || !href.startsWith("#") || href.length <= 1) return;

      let sectionId = href.slice(1);
      try {
        sectionId = decodeURIComponent(sectionId);
      } catch {
        // Keep raw anchor id.
      }

      const row = document.createElement("div");
      row.className = "veos-toc-row";

      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.className = "veos-toc-check";
      cb.checked = pageDone.has(sectionId);
      cb.title = "标记本节为已学";
      cb.setAttribute("aria-label", `标记「${link.textContent.trim()}」为已学`);

      const applyState = () => {
        link.classList.toggle("veos-toc-done", cb.checked);
      };

      cb.addEventListener("change", () => {
        if (cb.checked) {
          pageDone.add(sectionId);
        } else {
          pageDone.delete(sectionId);
        }
        persist();
        applyState();
      });

      item.insertBefore(row, link);
      row.appendChild(cb);
      row.appendChild(link);
      applyState();
    });
  }

  function boot() {
    initProgress();
    if (typeof document$ !== "undefined" && document$.subscribe) {
      document$.subscribe(initProgress);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
