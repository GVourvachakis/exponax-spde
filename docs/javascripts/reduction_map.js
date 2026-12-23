(() => {
  const diagrams = document.querySelectorAll(".reduction-diagram");
  if (!diagrams.length) return;

  // Keep the text list available even if Mermaid is unavailable.
  for (const diagram of diagrams) diagram.hidden = true;
  const script = document.createElement("script");
  script.src = "https://unpkg.com/mermaid@11.17.2/dist/mermaid.min.js";
  script.integrity = "sha384-EOXBFmc3gx5mb+vn0vPvvGqACToJD24hhacX5Yx+8NUUQrHIle/Qi5Bg9o3zKwW2";
  script.crossOrigin = "anonymous";
  script.addEventListener("load", async () => {
    window.mermaid.initialize({ startOnLoad: false, securityLevel: "strict", htmlLabels: false });
    const links = new Map(
      Array.from(document.querySelectorAll("a[data-reduction-edge]"),
        link => [link.dataset.reductionEdge, link]),
    );
    for (const [index, diagram] of diagrams.entries()) {
      const { svg } = await window.mermaid.render(
        `reduction-map-${index}`, diagram.textContent,
      );
      const parsed = new DOMParser().parseFromString(svg, "image/svg+xml");
      for (const edge of parsed.querySelectorAll(
        "path.flowchart-link:not(.edge-thickness-invisible)",
      )) {
        const reference = links.get(edge.getAttribute("data-id"));
        const href = reference?.getAttribute("href");
        if (!href?.startsWith("../reductions/#")) throw new Error("Missing local reduction link");
        const link = parsed.createElementNS("http://www.w3.org/2000/svg", "a");
        link.setAttribute("href", href);
        link.setAttribute("aria-label", reference.textContent.trim());
        link.setAttribute("tabindex", "0");
        edge.replaceWith(link);
        link.append(edge);
        link.style.cursor = "pointer";
      }
      const graphic = document.createElement("div");
      graphic.className = "reduction-diagram";
      parsed.documentElement.style.maxWidth = "100%";
      graphic.append(parsed.documentElement);
      diagram.replaceWith(graphic);
    }
  });
  document.head.append(script);
})();
