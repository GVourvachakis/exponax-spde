(() => {
  const diagrams = document.querySelectorAll(".reduction-diagram");
  if (!diagrams.length) return;

  // The two tables hold every link, so the page also works without Mermaid.
  for (const diagram of diagrams) diagram.hidden = true;
  const collect = (attribute) => new Map(
    Array.from(document.querySelectorAll(`a[${attribute}]`),
      link => [link.getAttribute(attribute), link]),
  );
  const models = collect("data-model");
  const reductions = collect("data-reduction-edge");
  const arrow = /(\w+)\s+(\w+)@<?(?:-->|-\.->)\|\d+\|\s*(\w+)/g;

  const wrap = (element, reference, label) => {
    const link = document.createElementNS("http://www.w3.org/2000/svg", "a");
    link.setAttribute("href", reference.getAttribute("href"));
    link.setAttribute("aria-label", label);
    element.replaceWith(link);
    link.append(element);
    return link;
  };

  // The card repeats the table row: name, equation or reduction, and status.
  const card = document.createElement("div");
  card.className = "reduction-card";
  card.setAttribute("aria-hidden", "true");
  card.hidden = true;
  const fill = (link) => {
    const [first, second, third] = link.closest("tr").cells;
    const isModel = link.dataset.model !== undefined;
    const line = (tag, ...content) => {
      const element = document.createElement(tag);
      element.append(...content);
      return element;
    };
    const copy = cell => Array.from(cell.cloneNode(true).childNodes);
    card.replaceChildren(
      line("strong", ...(isModel ? [link.textContent] : copy(second))),
      line("span", ...copy(isModel ? second : third)),
      line("small", isModel
        ? `${third.textContent.trim()} · ${link.hostname === "github.com" ? "open the issue on GitHub"
          : link.pathname.includes("/reductions/") ? "open the references" : "open the documentation"}`
        : `Arrow ${first.textContent.trim()} · open the assumptions`),
    );
  };
  // Below the diagram the card covers no block. It moves up only to stay on screen.
  const place = (target, graphic) => {
    graphic.append(card);
    card.hidden = false;
    const box = target.getBoundingClientRect();
    const frame = graphic.getBoundingClientRect();
    const left = box.left - frame.left + (box.width - card.offsetWidth) / 2;
    const visible = window.innerHeight - frame.top - card.offsetHeight - 8;
    card.style.left = `${Math.max(0, Math.min(left, frame.width - card.offsetWidth))}px`;
    card.style.top = `${Math.min(frame.height + 4, visible)}px`;
  };

  const connect = (parsed, source) => {
    const items = new Map();
    const add = (name, link, reference) => {
      if (!items.has(name)) items.set(name, { links: [], related: new Set([name]), reference });
      items.get(name).links.push(link);
    };
    for (const node of parsed.querySelectorAll("g.node")) {
      const name = node.id.replace(/^.*-flowchart-(\w+)-\d+$/, "$1");
      const reference = models.get(name);
      if (!reference) throw new Error(`Missing model row: ${name}`);
      const status = reference.closest("tr").cells[2].textContent.trim();
      add(name, wrap(node, reference, `${reference.textContent.trim()}. ${status}`), reference);
    }
    for (const [, from, edge, to] of source.matchAll(arrow)) {
      const reference = reductions.get(edge);
      if (!reference) throw new Error(`Missing reduction row: ${edge}`);
      const path = parsed.querySelector(`path.flowchart-link[data-id="${edge}"]`);
      // A wide invisible copy of the arrow makes it easy to point at.
      const target = path.cloneNode();
      target.setAttribute("class", "reduction-target");
      for (const attribute of ["id", "style", "marker-start", "marker-end"]) target.removeAttribute(attribute);
      const label = `${reference.closest("tr").cells[1].textContent.trim()}. ${reference.textContent.trim()}`;
      const link = wrap(path, reference, label);
      link.append(target);
      add(edge, link, reference);
      const number = wrap(parsed.querySelector(`.edgeLabel .label[data-id="${edge}"]`), reference, label);
      number.setAttribute("tabindex", "-1");
      number.setAttribute("aria-hidden", "true");
      add(edge, number, reference);
      items.get(edge).related.add(from).add(to);
      items.get(from).related.add(edge).add(to);
      items.get(to).related.add(edge).add(from);
    }
    return items;
  };

  const listen = (graphic, items) => {
    const svg = graphic.querySelector("svg");
    const clear = () => {
      card.hidden = true;
      svg.classList.remove("has-focus");
      for (const { links } of items.values()) for (const link of links) link.classList.remove("is-related");
    };
    for (const { links, related, reference } of items.values()) {
      const show = (event) => {
        if (event.pointerType === "touch") return;
        clear();
        svg.classList.add("has-focus");
        for (const name of related) for (const link of items.get(name).links) link.classList.add("is-related");
        fill(reference);
        place(event.currentTarget.querySelector(".node, .label") ?? links.at(-1), graphic);
      };
      for (const link of links) {
        link.addEventListener("pointerenter", show);
        link.addEventListener("pointerleave", clear);
        link.addEventListener("focus", (event) => {
          if (event.currentTarget.matches(":focus-visible")) show(event);
        });
        link.addEventListener("blur", clear);
      }
    }
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") clear();
    });
  };

  const script = document.createElement("script");
  script.src = "https://unpkg.com/mermaid@11.17.2/dist/mermaid.min.js";
  script.integrity = "sha384-EOXBFmc3gx5mb+vn0vPvvGqACToJD24hhacX5Yx+8NUUQrHIle/Qi5Bg9o3zKwW2";
  script.crossOrigin = "anonymous";
  script.addEventListener("load", async () => {
    await document.fonts.ready;
    window.mermaid.initialize({
      startOnLoad: false,
      securityLevel: "strict",
      htmlLabels: false,
      flowchart: { nodeSpacing: 28, rankSpacing: 44, padding: 12 },
      themeVariables: { fontFamily: getComputedStyle(document.body).fontFamily, fontSize: "14px" },
    });
    for (const [index, diagram] of diagrams.entries()) {
      const source = diagram.textContent;
      const { svg } = await window.mermaid.render(`reduction-map-${index}`, source);
      const parsed = new DOMParser().parseFromString(svg, "image/svg+xml");
      const items = connect(parsed, source);
      const graphic = document.createElement("div");
      graphic.className = "reduction-diagram";
      const scroll = document.createElement("div");
      scroll.className = "reduction-scroll";
      const image = document.adoptNode(parsed.documentElement);
      // On a narrow screen, scroll sideways instead of shrinking the text further.
      image.style.minWidth = `${0.8 * image.viewBox.baseVal.width}px`;
      scroll.append(image);
      graphic.append(scroll);
      diagram.replaceWith(graphic);
      listen(graphic, items);
    }
  });
  document.head.append(script);
})();
