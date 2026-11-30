"use strict";

const ink = "#F2F4F7";
const secondary = "#98A0AD";
const sheet = "#111316";
const mono = "JetBrains Mono, monospace";
const methodMarks = {
  source: {color:"#949BA6", dash:"6 4", mark:"open"},
  projection: {color:"#F97066", dash:"", mark:"circle"},
  unprotected: {color:"#60A5FA", dash:"", mark:"square"},
  random: {color:"#C084FC", dash:"2 4", mark:"diamond"},
  leace: {color:"#FBBF24", dash:"8 3 2 3", mark:"triangle"},
  entropy: {color:"#D99B66", dash:"10 4", mark:"cross"},
};
const fixedTicks = [0,.25,.50,.75,1];

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, mark => ({
    "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"
  })[mark]);
}

function fmt(value, places=3) {
  return Number.isFinite(value) ? value.toFixed(places).replace("-", "−") : "Undefined";
}

function signed(value, places=4) {
  return Number.isFinite(value) && value > 0 ? "+" + fmt(value, places) : fmt(value, places);
}

function ciText(bounds, places=3) {
  return hasInterval(bounds) ? `[${fmt(bounds[0], places)}, ${fmt(bounds[1], places)}]` : "Undefined";
}

function hasInterval(bounds) {
  return Array.isArray(bounds) && bounds.length === 2 && bounds.every(Number.isFinite);
}

function levelText(value) {
  return value === 0 ? "Clean" : fmt(value, 2);
}

function ticksBetween(lo, hi, step) {
  return Array.from({length:Math.round((hi-lo)/step)+1}, (_, i) => Number((lo+i*step).toFixed(8)));
}

function quantitativeScale(observed) {
  const valid = observed.filter(Number.isFinite);
  if (!valid.length) return fixedTicks;
  const lower = Math.min(...valid), upper = Math.max(...valid);
  const pad = Math.max(0.006, (upper-lower)*.045);
  const step = upper-lower > .30 ? .10 : .05;
  let first = Math.max(0, Math.floor((lower-pad)/step)*step);
  let last = Math.min(1, Math.ceil((upper+pad)/step)*step);
  if (last-first < 2*step-1e-8) {
    first = Math.max(0, Math.min(first, last-2*step));
    last = Math.min(1, Math.max(last, first+2*step));
  }
  return ticksBetween(first,last,step);
}

function axisCountTicks(series) {
  const peak = Math.max(1, ...series.flatMap(trace => trace.points.map(point => point?.y ?? 0)));
  const unit = 10 ** Math.floor(Math.log10(Math.max(peak/4,1)));
  const candidates = [1,1.25,2,2.5,5,10].map(factor=>Math.max(1,Math.round(unit*factor)));
  const spacing = candidates.reduce((best,step)=>Math.abs(peak/step-4)<Math.abs(peak/best-4) ? step : best);
  return ticksBetween(0, Math.max(2,Math.ceil(peak/spacing))*spacing, spacing);
}

function validPoint(point) {
  return point && Number.isFinite(point.x) && Number.isFinite(point.y);
}

function runsOf(points, predicate) {
  const segments = [];
  let segment = [];
  for (const point of points) {
    if (predicate(point)) segment.push(point);
    else if (segment.length) {
      segments.push(segment);
      segment = [];
    }
  }
  if (segment.length) segments.push(segment);
  return segments;
}

function glyph(shape, x, y, half, color) {
  if (shape === "open" || shape === "circle") {
    return `<circle cx="${x}" cy="${y}" r="${half}" stroke="${color}" stroke-width="1.3" fill="${shape==="open"?sheet:color}"/>`;
  }
  if (shape === "square") {
    return `<rect x="${x-half}" y="${y-half}" width="${2*half}" height="${2*half}" fill="${color}"/>`;
  }
  if (shape === "cross") {
    return `<path d="M${x-half},${y}h${half*2}m${-half},${-half}v${half*2}" stroke="${color}" stroke-width="1.5"/>`;
  }
  const points = shape === "diamond"
    ? [[x-half,y],[x,y-half],[x+half,y],[x,y+half]]
    : [[x-half,y+half],[x,y-half],[x+half,y+half]];
  return `<polygon points="${points.map(pair=>pair.join(",")).join(" ")}" fill="${color}"/>`;
}

function legendArt(trace) {
  return `<svg aria-hidden="true" viewBox="0 0 25 12"><path d="M0,6h25" stroke="${trace.color}" stroke-width="1.6" stroke-dasharray="${trace.dash}"/>${glyph(trace.mark,12.5,6,2.5,trace.color)}</svg>`;
}

function intervalIsVisible(trace, point, options) {
  return hasInterval(point.ci) && (trace.selected || (trace.id === "source" && point.x === options.active));
}

function pointReadings(point, options) {
  const readings = [
    [options.xKey ?? options.xLabel, options.severity ? levelText(point.x)
      : point.bin ? `${fmt(point.bin[0])}–${fmt(point.bin[1])}` : fmt(point.x)],
    [options.yKey ?? options.yLabel, options.histogram ? String(point.y) : fmt(point.y)],
  ];
  if (Number.isInteger(point.n)) readings.push(["Count", String(point.n)]);
  if (hasInterval(point.ci)) readings.push(["95% CI", ciText(point.ci,4)]);
  return readings;
}

const downloadIcon = '<svg aria-hidden="true" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.25"><path d="M8 2v8m-3-3 3 3 3-3M3 11v3h10v-3"/></svg>';

function chart(options) {
  const {id,title,series,width,height,xLabel,yLabel} = options;
  const selectable = series.filter(trace => trace.points.some(validPoint));
  const xTicks = options.xTicks ?? fixedTicks;
  const observations = selectable.flatMap(trace => trace.points.filter(validPoint).flatMap(point =>
    intervalIsVisible(trace,point,options) ? [point.y,...point.ci] : [point.y]));
  const auto = options.scale === "auto";
  const yTicks = options.histogram ? axisCountTicks(selectable) : auto ? quantitativeScale(observations) : fixedTicks;
  const left = 54, top = 14, bottom = height-35;
  const x0 = xTicks[0], x1 = xTicks.at(-1);
  const y0 = yTicks[0], y1 = yTicks.at(-1);
  const y = value => bottom - (value-y0)/(y1-y0)*(bottom-top);
  const ends = selectable.map(trace => trace.points.filter(validPoint).at(-1));
  const direct = !options.histogram && !options.stableLegend && width>=580 && selectable.length>=2 && selectable.length<=3 &&
      selectable.every(trace=>trace.name.length<=26) &&
      ends.every((end,i)=>ends.every((other,j)=>i===j || Math.abs(y(other.y)-y(end.y))>=16));
  const right = width-(direct ? 150 : 22);
  const x = value => left + (value-x0)/(x1-x0 || 1)*(right-left);
  const range = `Y-axis ${fmt(y0,2)}–${fmt(y1,2)}`;
  const legend = options.histogram || direct ? "" : `<ul class="plot-legend${selectable.length>3 ? " six-series" : ""}${selectable.length ? "" : " is-empty"}" ${selectable.length ? 'aria-label="Series"' : 'aria-hidden="true"'}>${selectable.map(trace =>
    `<li${trace.selected && selectable.length>2 ? " data-focused-series" : ""}>${legendArt(trace)}<span>${esc(trace.name)}</span></li>`).join("")}</ul>`;
  const scale = options.scale ? `<label>Y scale <span class="picker"><select aria-label="${esc(title)} y scale" data-scale="${id}" data-focus="scale-${id}">
    <option value="auto" ${auto ? "selected" : ""}>Auto</option><option value="fixed" ${auto ? "" : "selected"}>0–1</option></select></span></label>` : "";
  const front = `<div class="figure-header"><h2 id="${id}-title">${esc(title)}</h2>${options.inlineLegend ? legend : ""}
    <div class="figure-actions">${scale}${selectable.length
      ? `<button class="figure-export" type="button" data-export="${id}" aria-label="Export ${esc(title)} SVG">${downloadIcon}SVG</button>` : ""}</div></div>
    ${options.scale ? `<p class="range-note" data-domain="${y0},${y1}">${range}${y0 > 0 ? " · starts above zero" : ""}</p>` : ""}
    ${options.inlineLegend ? "" : legend}`;
  const caption = options.caption ? `<figcaption class="caption figure-caption">${esc(options.caption)}</figcaption>` : "";
  if (!selectable.length) {
    return `<figure class="panel" data-figure="${id}" aria-labelledby="${id}-title">${front}
      <p class="plot-unavailable" style="--plot-ratio:${width}/${height}">${esc(options.unavailable ?? "No measured points in this view.")}</p>${caption}</figure>`;
  }
  const guide = options.severity ? `<line x1="${x(options.active)}" x2="${x(options.active)}" y1="${top}" y2="${bottom}" stroke="${secondary}" opacity=".55" stroke-width="1"/>`
    : options.fullCoverage ? `<line x1="${x(1)}" x2="${x(1)}" y1="${top}" y2="${bottom}" stroke="${secondary}" opacity=".65" stroke-width="1" stroke-dasharray="4 4"/>` : "";
  let reference = "";
  if (options.identity) {
    reference = `<line x1="${x(x0)}" y1="${y(x0)}" x2="${x(x1)}" y2="${y(x1)}" stroke="${secondary}" opacity=".65" stroke-dasharray="4 4"/>`;
  } else if (Number.isFinite(options.reference)) {
    reference = `<line x1="${left}" x2="${right}" y1="${y(options.reference)}" y2="${y(options.reference)}" stroke="${secondary}" opacity=".65" stroke-dasharray="4 4"/>`;
  }
  const referenceText = options.referenceLabel ? `<text x="${right-4}" y="${y(options.reference)-5}" text-anchor="end"
    stroke="${sheet}" stroke-width="4" paint-order="stroke">${esc(options.referenceLabel)}</text>` : "";
  let focusIndex = [0,0];
  selectable.forEach((trace,i)=>{
    if (!trace.selected) return;
    const index = trace.points.findIndex(point=>validPoint(point) && point.x===options.active);
    focusIndex = [i,index >= 0 ? index : trace.points.findIndex(validPoint)];
  });
  if (!validPoint(selectable[focusIndex[0]].points[focusIndex[1]])) focusIndex=[0,selectable[0].points.findIndex(validPoint)];

  const lines = selectable.map(trace=>{
    const bands = trace.selected ? runsOf(trace.points,p=>validPoint(p) && hasInterval(p.ci)).map(batch=>{
      if (batch.length === 1) {
        const [point]=batch;
        const xx=x(point.x), low=y(point.ci[0]), high=y(point.ci[1]);
        return `<path d="M${xx-4},${low}h8m-4,0V${high}m-4,0h8" stroke="${trace.color}" fill="none"/>`;
      }
      const area = [...batch.map(p=>[x(p.x),y(p.ci[1])]),...batch.slice().reverse().map(p=>[x(p.x),y(p.ci[0])])];
      return `<polygon points="${area.map(pair=>pair.join(",")).join(" ")}" fill="${trace.color}" opacity=".14"/>`;
    }).join("") : "";
    const line = options.histogram ? "" : runsOf(trace.points,validPoint).map(batch=>
      `<polyline points="${batch.map(p=>`${x(p.x)},${y(p.y)}`).join(" ")}" fill="none" stroke="${trace.color}"
        stroke-width="${trace.selected || trace.id==="projection" ? 2.25 : trace.id==="source" ? 1.75 : 1.5}" stroke-dasharray="${trace.dash}"/>`).join("");
    return bands + line;
  }).join("");
  const maxBin = Math.max(1,...selectable.flatMap(trace=>trace.points.filter(validPoint).map(p=>p.n||0)));
  const plotPoints = selectable.map((trace,i)=>trace.points.map((point,j)=>{
    if (!validPoint(point)) return "";
    const xx = x(point.x), yy = y(point.y);
    const interval = !trace.selected && intervalIsVisible(trace,point,options)
      ? `<path d="M${xx-4},${y(point.ci[0])}h8m-4,0V${y(point.ci[1])}m-4,0h8" stroke="${trace.color}" fill="none"/>` : "";
    const radius = point.n ? 2.5+2.5*Math.sqrt(point.n/maxBin) : options.severity && point.x===options.active ? 3.5 : 2.5;
    const barW = point.bin ? Math.abs(x(point.bin[1])-x(point.bin[0]))*.9 : 5;
    const mark = options.histogram
      ? `<rect x="${xx-barW/2}" y="${yy}" width="${barW}" height="${Math.max(0,bottom-yy)}" fill="${trace.color}" opacity=".87"/>`
      : glyph(trace.mark,xx,yy,radius,trace.color);
    const readings = pointReadings(point,options);
    const info = [trace.name,...readings.map(row=>row.join(" "))].join(", ");
    return `<g class="plot-point" tabindex="${i===focusIndex[0] && j===focusIndex[1] ? 0 : -1}" role="${options.severity ? "button" : "img"}"
      data-trace="${i}" data-index="${j}" data-focus="${id}-p-${i}-${j}" ${options.severity ? `data-station="${point.x}"` : ""}
      data-readings="${esc(JSON.stringify([trace.name,readings]))}" aria-label="${esc(info)}">${interval}${mark}
      <circle class="point-focus" cx="${xx}" cy="${yy}" r="${radius+3}" fill="none" stroke="${ink}" stroke-width="1.5"/>
      <circle data-hit cx="${xx}" cy="${yy}" r="${options.histogram ? Math.max(6,barW/2) : 9}" fill="transparent"/></g>`;
  }).join("")).join("");
  const endLabels = direct ? selectable.map((trace,i)=>`<text x="${x(ends[i].x)+6}" y="${Math.max(12,y(ends[i].y)+4)}" font-size="11" fill="${ink}">${esc(trace.name)}</text>`).join("") : "";

  return `<figure class="panel" data-figure="${id}" aria-labelledby="${id}-title">${front}<div class="figure-area">
    <svg class="workbench-plot" xmlns="http://www.w3.org/2000/svg" role="group" aria-label="${esc(title)} plot"
      viewBox="0 0 ${width} ${height}" data-y-min="${y0}" data-y-max="${y1}">
      <title>${esc(title)}</title><rect width="${width}" height="${height}" fill="${sheet}"/>
      <g font-family="${mono}" font-size="11" fill="${secondary}">
      ${yTicks.map(v=>`<line x1="${left}" y1="${y(v)}" x2="${right}" y2="${y(v)}" stroke="#FFFFFF" stroke-opacity=".06" stroke-width="1"/>
        <text x="${left-8}" y="${y(v)+4}" text-anchor="end">${options.histogram ? v : fmt(v,2)}</text>`).join("")}
      <path d="M${left},${top}V${bottom}H${right}" fill="none" stroke="#646C79" stroke-width=".75"/>
      ${xTicks.map(v=>`<text x="${x(v)}" y="${bottom+15}" text-anchor="middle" ${options.severity && v===options.active ? `font-weight="500" fill="${ink}"` : ""}>${options.severity ? levelText(v) : fmt(v,2)}</text>`).join("")}
      <text x="${(left+right)/2}" y="${height-5}" text-anchor="middle">${esc(xLabel)}</text>
      <text transform="translate(14,${(top+bottom)/2}) rotate(-90)" text-anchor="middle">${esc(yLabel)}</text>
      ${reference}${lines}${guide}${plotPoints}${endLabels}${referenceText}
      </g>
    </svg><div class="figure-tooltip" aria-hidden="true" hidden></div></div>
    ${caption}
  </figure>`;
}

function figureTooltip(target) {
  const area = target.closest(".figure-area");
  if (!area) return;
  const tooltip = area.querySelector(".figure-tooltip");
  const [name,readings] = JSON.parse(target.dataset.readings);
  tooltip.innerHTML = `<strong>${esc(name)}</strong><dl>${readings.map(([key,value])=>`<dt>${esc(key)}</dt><dd>${esc(value)}</dd>`).join("")}</dl>`;
  tooltip.hidden = false;
  const dot = target.querySelector("[data-hit]").getBoundingClientRect();
  const rect = area.getBoundingClientRect();
  const left = Math.max(3,Math.min(rect.width-tooltip.offsetWidth-3,dot.right-rect.left+8));
  const above = dot.top-rect.top-tooltip.offsetHeight-4;
  tooltip.style.left = `${left}px`;
  tooltip.style.top = `${above > 0 ? above : Math.max(0,Math.min(rect.height-tooltip.offsetHeight,dot.bottom-rect.top+4))}px`;
}

function exportFigure(figure, context) {
  const plot = figure.querySelector("svg.workbench-plot").cloneNode(true);
  const [,,width,height] = plot.getAttribute("viewBox").split(" ").map(Number);
  const ns = "http://www.w3.org/2000/svg";
  const legend = [...figure.querySelectorAll(".plot-legend li")];
  const footer = 54+Math.ceil(legend.length/3)*20;
  plot.setAttribute("viewBox",`0 0 ${width} ${height+footer}`);
  plot.setAttribute("width",String(width));
  plot.setAttribute("height",String(height+footer));
  plot.setAttribute("role","img");
  plot.querySelector("rect").setAttribute("height",String(height+footer));
  const style = document.createElementNS(ns,"style");
  style.textContent = document.getElementById("workbench-fonts").textContent;
  plot.append(style);
  const frame = plot.querySelector(":scope > g");
  frame.setAttribute("transform","translate(0,30)");
  const label = (value, x, y, size, font=mono) => {
    const svgText = document.createElementNS(ns,"text");
    for (const [key,val] of Object.entries({x,y,fill:ink,"font-size":size,"font-family":font})) svgText.setAttribute(key,val);
    svgText.textContent = value;
    plot.append(svgText);
  };
  label(figure.querySelector("h2").textContent, 16, 22, 16, "Inter, sans-serif");
  legend.forEach((item,index)=>{
    const x=16+index%3*(width-30)/3, y=height+38+Math.floor(index/3)*20;
    const styleMark = item.querySelector("svg").cloneNode(true);
    styleMark.setAttribute("x",x);
    styleMark.setAttribute("y",y-10);
    styleMark.setAttribute("width","25");
    styleMark.setAttribute("height","12");
    plot.append(styleMark);
    label(item.textContent,x+30,y,10);
  });
  label(context,16,height+footer-5,10);
  plot.querySelectorAll(".plot-point").forEach(node=>{
    const description = document.createElementNS(ns,"title");
    description.textContent = node.getAttribute("aria-label");
    node.prepend(description);
    for (const name of ["role","tabindex","aria-label","data-readings"]) node.removeAttribute(name);
    node.querySelectorAll(".point-focus,[data-hit]").forEach(el=>el.remove());
  });
  return new XMLSerializer().serializeToString(plot);
}
