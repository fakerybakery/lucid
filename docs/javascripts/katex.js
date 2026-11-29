function renderLucidMath(root) {
  if (typeof renderMathInElement !== "function") {
    return;
  }
  renderMathInElement(root || document.body, {
    delimiters: [
      { left: "$$", right: "$$", display: true },
      { left: "\\[", right: "\\]", display: true },
      { left: "\\(", right: "\\)", display: false },
      { left: "$", right: "$", display: false },
    ],
    throwOnError: false,
  });
}

if (typeof document$ !== "undefined") {
  document$.subscribe(({ body }) => renderLucidMath(body));
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", () => renderLucidMath(document.body));
} else {
  renderLucidMath(document.body);
}
