(() => {
  function syncTheme() {
    const dark = document.body.dataset.mdColorScheme === "slate";
    document.querySelector("giscus-widget")?.setAttribute("theme", dark ? "dark_dimmed" : "light");
  }

  new MutationObserver(syncTheme).observe(document.body, {
    attributeFilter: ["data-md-color-scheme"],
  });

  // Material replaces the article during instant navigation.
  document$.subscribe(() => {
    const widget = document.querySelector("giscus-widget");
    if (!widget) return;
    syncTheme();
    import("https://esm.sh/giscus@1.6.0?bundle").catch(() => {
      widget.textContent = "评论暂时无法加载，请稍后刷新页面。";
    });
  });
})();
