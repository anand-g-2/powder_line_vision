(() => {
  "use strict";

  // Minimal grouped-bar-chart renderer (success vs. fail, one pair per
  // category) built as plain DOM/CSS -- no charting library, no CDN
  // dependency. Bar heights are percentages of a "nice" rounded axis
  // max so gridline labels read as clean numbers, per dataviz mark
  // conventions (thin capped bars, a 2px surface gap between the two
  // bars in a group, a legend rather than relying on color alone).
  const TICK_COUNT = 4;

  function niceMax(rawMax) {
    if (rawMax <= 0) return 4;
    const exp = Math.floor(Math.log10(rawMax));
    const base = Math.pow(10, exp);
    const fraction = rawMax / base;
    let niceFraction;
    if (fraction <= 1) niceFraction = 1;
    else if (fraction <= 2) niceFraction = 2;
    else if (fraction <= 5) niceFraction = 5;
    else niceFraction = 10;
    return niceFraction * base;
  }

  function formatTick(value) {
    return Number(value.toFixed(2)).toString();
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  /**
   * Renders a grouped success/fail bar chart into `container`.
   * @param {HTMLElement} container
   * @param {{labels: string[], success: number[], fail: number[]}} data
   */
  function renderBarChart(container, data) {
    container.textContent = "";
    const { labels, success, fail } = data;

    const total = success.reduce((a, b) => a + b, 0) + fail.reduce((a, b) => a + b, 0);
    if (!labels.length || total === 0) {
      container.appendChild(el("div", "chart-empty", "No batches recorded yet for this period."));
      return;
    }

    const rawMax = Math.max(1, ...success, ...fail);
    const axisMax = niceMax(rawMax);

    const plot = el("div", "chart-plot");

    const yAxis = el("div", "chart-y-axis");
    for (let i = TICK_COUNT; i >= 0; i--) {
      yAxis.appendChild(el("span", "chart-y-tick", formatTick((axisMax * i) / TICK_COUNT)));
    }
    plot.appendChild(yAxis);

    const scrollArea = el("div", "chart-scroll");
    const gridWrap = el("div", "chart-grid-wrap");

    const gridlines = el("div", "chart-gridlines");
    for (let i = 0; i <= TICK_COUNT; i++) {
      gridlines.appendChild(el("div", "chart-gridline"));
    }
    gridWrap.appendChild(gridlines);

    // A day-style label ("Tue 09/15") is ~49px wide at this font size --
    // wider than the 34px category slot -- so it collides with its
    // neighbor even with just two categories on screen (an hour label
    // like "00:00" fits the slot fine and is never rotated). Detect by
    // format rather than count: any "/" means a day label.
    const dense = labels.some((label) => label.includes("/"));
    const bars = el("div", dense ? "chart-bars chart-bars-dense" : "chart-bars");
    labels.forEach((label, i) => {
      const group = el("div", "bar-group");
      const barsRow = el("div", "bar-group-bars");

      const successBar = el("div", "bar bar-success");
      successBar.style.height = `${(success[i] / axisMax) * 100}%`;
      successBar.title = `${label} · Success: ${success[i]}`;
      barsRow.appendChild(successBar);

      const failBar = el("div", "bar bar-fail");
      failBar.style.height = `${(fail[i] / axisMax) * 100}%`;
      failBar.title = `${label} · Fail: ${fail[i]}`;
      barsRow.appendChild(failBar);

      group.appendChild(barsRow);
      group.appendChild(el("span", "bar-cat-label", label));
      bars.appendChild(group);
    });
    gridWrap.appendChild(bars);
    scrollArea.appendChild(gridWrap);
    plot.appendChild(scrollArea);

    container.appendChild(plot);
  }

  window.PLVCharts = { renderBarChart };
})();
