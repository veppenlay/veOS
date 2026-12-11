window.MathJax = {
  options: {
    ignoreHtmlClass: ".*",
    processHtmlClass: "arithmatex",
  },
  svg: { fontCache: "local" },
  startup: {
    typeset: false,
    ready() {
      const math = window.MathJax;
      math.startup.defaultReady();
      let pending = math.startup.promise;
      document$.subscribe(() => {
        pending = pending.then(() => {
          math.typesetClear();
          math.texReset();
          return math.typesetPromise();
        }).catch(error => console.error("MathJax:", error));
      });
    },
  },
};
