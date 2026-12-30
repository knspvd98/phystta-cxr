"use strict";

const root = document.getElementById("workspace");
const primary = JSON.parse(document.getElementById("experiment-data").textContent);
const experiments = new Map([[primary.id,primary]]);
const routeNames = ["technical-shifts","representations","reliability","experiments"];
const runSelect = document.getElementById("active-run");
const fileInput = document.getElementById("import-files");
const feedback = document.getElementById("import-feedback");
const announcer = document.getElementById("announcement");
const runStatus = document.getElementById("run-status");

const state = {
  route: "technical-shifts", run: primary.id, family: Object.keys(primary.shifts)[0],
  level: primary.config.levels.includes(.5) ? .5 : primary.config.levels[0],
  method: primary.methods.projection ? "projection" : Object.keys(primary.methods)[0],
  caseFilter: "all", caseIndex: 0, comparison: "", zoom: 1, panX: 0, panY: 0,
  scales: {}, reading: false, notices: [], open: new Set(),
};

const activeRun = () => experiments.get(state.run);
const countText = value => Number.isSafeInteger(value) ? String(value) : "Undefined";
const decisionPlaces = 4;

function getTrace(run, key, points) {
  return {id:key, name:run.methods[key], selected:state.method===key, points, ...(methodMarks[key] ?? methodMarks.source)};
}

function scenario(run, level=state.level) {
  return run.rows.filter(r => r.shift===state.family && r.level===level);
}

function selected(run) {
  return scenario(run).find(row=>row.method===state.method);
}

function familyRows(run, method) {
  return run.config.levels.map(level=>scenario(run,level).find(row=>row.method===method));
}

function announce(message) {
  announcer.textContent = message;
}

function option(value, title, current) {
  return `<option value="${esc(value)}" ${String(value)===String(current) ? "selected" : ""}>${esc(title)}</option>`;
}

function selectControl(id, title, choices, value, disabled=false) {
  return `<div class="control"><label for="control-${id}">${esc(title)}</label>
    <span class="picker"><select id="control-${id}" data-control="${id}" data-focus="${id}" ${disabled ? "disabled" : ""}>${choices.map(pair=>option(...pair,value)).join("")}</select></span>
    </div>`;
}

function familyControl(run) {
  return selectControl("family","Shift family",Object.entries(run.shifts).map(([id,shift])=>[id,shift.name]),state.family);
}

function methodControl(run) {
  return selectControl("method","Method",Object.entries(run.methods),state.method);
}

function stations(run) {
  return `<fieldset class="stations"><legend>Intensity</legend><div class="segments">${run.config.levels.map((level,i)=>
    `<span class="station"><input class="sr-only" type="radio" name="intensity" id="intensity-${i}" data-control="level"
        data-focus="level-${level}" value="${level}" ${state.level===level?"checked":""}>
      <label for="intensity-${i}">${levelText(level)}</label></span>`).join("")}</div></fieldset>`;
}

function workspaceStart(title, controls="") {
  return `<h1 class="sr-only" id="workspace-heading" tabindex="-1">${esc(title)}</h1>${controls ? `<div class="sub-toolbar">${controls}</div>` : ""}`;
}

function paneHeader(title, extra="") {
  return `<div class="pane-header"><h2>${esc(title)}</h2>${extra}</div>`;
}

function table(headers, rows, {label, dense=false, className=""}={}) {
  return `<div class="data-table-wrap" data-table-wrap aria-label="${esc(label || "Results table")}">
    <table class="data-table${dense ? " dense" : ""}${className ? " "+className : ""}">
      ${label ? `<caption class="sr-only">${esc(label)}</caption>` : ""}
      <thead><tr>${headers.map(([name,numeric])=>`<th scope="col"${numeric ? ' class="num"' : ""}>${esc(name)}</th>`).join("")}</tr></thead>
      <tbody>${rows.join("")}</tbody>
    </table></div>`;
}

function dataRow(label, values, {method=null, selectable=false, active=false, numeric=true, depth=0}={}) {
  const rowName = selectable
    ? `<button type="button" class="method-select" data-pick-method="${esc(method)}" data-focus="method-row-${esc(method)}"
       aria-pressed="${active}"><svg class="method-dot" viewBox="0 0 6 6" style="--series-color:${(methodMarks[method] ?? methodMarks.source).color}" aria-hidden="true"><circle cx="3" cy="3" r="2.25"/></svg><span>${esc(label)}</span></button>`
    : esc(label);
  return `<tr${selectable ? ` data-method-row="${esc(method)}"` : ""}${active ? ' class="selected"' : ""}>
    <th scope="row"${depth ? ` style="--depth:${depth}"` : ""}>${rowName}</th>${values.map(value=>`<td${numeric ? ' class="num"' : ""}>${value}</td>`).join("")}</tr>`;
}

function numberCell(value, places=3, missing="Undefined") {
  const precision = Number.isFinite(value) ? ` title="${value}"` : "";
  return `<span class="metric-main"${precision}>${precision ? fmt(value,places) : missing}</span>`;
}

function deltaValue(value, direction, places=decisionPlaces) {
  if (!Number.isFinite(value)) return "—";
  const shown = Number(value.toFixed(places)) || 0;
  return `<span class="metric-main delta-pill${direction && shown ? " "+direction : ""}" title="${value}">${signed(shown,places)}</span>`;
}

function columnDomain(rows, metric, includeZero=false) {
  const values = rows.flatMap(row=>{
    const {value,ci95} = row.metrics[metric];
    return [value,...(hasInterval(ci95) ? ci95 : [])].filter(Number.isFinite);
  });
  if (includeZero) values.push(0);
  if (!values.length) return null;
  const lo = Math.min(...values), hi = Math.max(...values);
  return lo===hi ? [lo-.005,hi+.005] : [lo,hi];
}

function intervalTrack(stats, domain, method, places, includeZero) {
  if (!domain || !Number.isFinite(stats.value)) return "";
  const [lo,hi] = domain;
  const x = value => (4+48*(value-lo)/(hi-lo)).toFixed(2);
  const whisker = hasInterval(stats.ci95) ? stats.ci95.map(x) : null;
  const color = (methodMarks[method] ?? methodMarks.source).color;
  return `<svg class="interval-track" width="56" height="12" viewBox="0 0 56 12" aria-hidden="true" data-domain="${lo},${hi}">
    <title>Shared column scale ${fmt(lo,places)} to ${fmt(hi,places)}</title>
    <path stroke="var(--control-edge)" d="M4 6H52"/>
    ${includeZero ? `<path class="interval-zero" stroke="var(--muted)" d="M${x(0)} 1V11"/>` : ""}
    ${whisker ? `<path class="interval-whisker" stroke="${color}" d="M${whisker[0]} 3V9M${whisker[0]} 6H${whisker[1]}M${whisker[1]} 3V9"/>` : ""}
    <circle fill="${color}" cx="${x(stats.value)}" cy="6" r="2.2"/></svg>`;
}

function metricCell(stats, {domain,method,delta=false}) {
  const places = delta ? decisionPlaces : 3;
  const [lo,hi] = hasInterval(stats.ci95) ? stats.ci95 : [];
  const direction = delta && hasInterval(stats.ci95) && Number.isFinite(stats.value)
    ? (hi<0 ? "favourable" : lo>0 ? "unfavourable" : "") : "";
  return `<span class="metric-cluster">${delta ? deltaValue(stats.value,direction,places) : numberCell(stats.value,places,"—")}
    <small class="interval" aria-label="95% interval ${esc(ciText(stats.ci95,places))}">${hasInterval(stats.ci95) ? ciText(stats.ci95,places) : "—"}</small>
    ${intervalTrack(stats,domain,method,places,delta)}</span>`;
}

function properties(pairs) {
  return `<dl class="properties">${pairs.map(([label,value,numeric])=>`<dt>${esc(label)}</dt>
    <dd${numeric ? ' class="mono"' : ""}>${numeric ? formattedValue(value,label) : esc(value)}</dd>`).join("")}</dl>`;
}

function pngURI(uri) {
  return typeof uri === "string" && /^data:image\/png;base64,[a-z0-9+/=]+$/i.test(uri);
}

function sourceDimensions(uri) {
  try {
    const raw = atob(uri.split(",")[1].slice(0,36));
    const width = (raw.charCodeAt(16)<<24)+(raw.charCodeAt(17)<<16)+(raw.charCodeAt(18)<<8)+raw.charCodeAt(19);
    const height = (raw.charCodeAt(20)<<24)+(raw.charCodeAt(21)<<16)+(raw.charCodeAt(22)<<8)+raw.charCodeAt(23);
    return width>0 && height>0 ? `${width}×${height}` : "Saved grayscale image";
  } catch {
    return "Saved grayscale image";
  }
}

function intensityPlot(run, id, metric, label, width, height, inlineLegend=false) {
  const series = Object.keys(run.methods).map(key=>getTrace(run,key,familyRows(run,key).map(row=>{
    const value = row.metrics[metric];
    return {x:row.level,y:value.value,ci:value.ci95};
  })));
  return chart({id,title:label,series,width,height,xLabel:"Transform intensity",xKey:"Intensity",yLabel:metric==="auroc"?"AUROC":"Brier score",inlineLegend,
    xTicks:run.config.levels,active:state.level,severity:true,scale:state.scales[id] ?? "auto",
    caption:"Shading shows the focused method’s 95% interval. The source interval is marked at the selected intensity."
  });
}

function caseOptions(run) {
  const row = selected(run);
  const before = scenario(run,0).find(item=>item.method===row.method);
  const labels = run.case_labels;
  const threshold = run.config.threshold;
  return run.cases.flatMap((id,i)=>{
    const predicted = row.example_predictions[i]>=threshold;
    const flipped = predicted !== (before.example_predictions[i]>=threshold);
    const wrong = labels && predicted !== Boolean(labels[i]);
    if (state.caseFilter==="wrong" && !wrong || state.caseFilter==="flipped" && !flipped) return [];
    const outcome = wrong ? (predicted ? "FP" : "FN") : "";
    return [[i, [`Test row ${id}`,outcome,flipped?"Flip":""].filter(Boolean).join(" · ")]];
  });
}

function renderShifts(run) {
  const current = selected(run);
  const clean = scenario(run,0);
  const options = caseOptions(run);
  if (!options.some(([i])=>i===state.caseIndex)) state.caseIndex = options[0]?.[0] ?? 0;
  const reference = run.images[clean[0].scenario]?.[state.caseIndex];
  const image = run.images[current.scenario]?.[state.caseIndex];
  const paired = options.length > 0 && [reference,image].every(pngURI);
  const caseId = run.cases[state.caseIndex];
  const family = run.shifts[state.family];
  const filters = [["all","All examples"],["flipped","Decision changed"]];
  if (run.case_labels) filters.push(["wrong","Incorrect"]);
  const controls = run.cases.length ? selectControl("caseFilter","Cases",filters,state.caseFilter)
    + selectControl("caseIndex","Case",options.length ? options : [["","No matches"]],state.caseIndex,!options.length) : "";
  const preview = run.images.reference_224?.[state.caseIndex];
  const label = run.case_labels?.[state.caseIndex];
  const target = run.dataset.task || "Positive class";
  const truth = label===undefined ? "Label unavailable" : label ? target : `No ${target.toLowerCase()}`;
  const verdict = value => value>=run.config.threshold ? "Positive" : "Negative";
  const cleanScore = clean.find(row=>row.method===state.method).example_predictions[state.caseIndex];
  const shiftedScore = current.example_predictions[state.caseIndex];
  const viewControl = paired ? `<div class="view-control" aria-label="Paired image display"><div class="segments">
    <button type="button" data-zoom="1" data-focus="zoom-1" aria-pressed="${state.zoom===1}">Fit</button>
    <button type="button" data-zoom="2" data-focus="zoom-2" aria-pressed="${state.zoom===2}">2×</button></div>
    <button type="button" data-reset data-focus="zoom-reset">Reset</button></div>` : "";
  const parameterNames = {
    applied_kernel_px:"Kernel length (px)", motion_axis:"Axis",
    glare_sigma_px:"Gaussian sigma (px)", glare_weight:"Mixing weight",
  };
  const params = state.level === 0 ? [["Transform","Identity reference",false]]
    : Object.entries(current.parameters).filter(([key])=>Object.hasOwn(parameterNames,key)).map(([key,val])=>
      [parameterNames[key],typeof val==="number" ? Number(val.toPrecision(4)) : val,true]);
  const plate = (title, uri, meta, focus) => `<figure class="image-plate"><h2>${esc(title)}</h2>
    <div class="optical-image" tabindex="0" role="group" data-pan data-focus="${focus}" aria-label="${esc(title)} viewport">
    <img alt="${esc(title)}, test row ${caseId}" src="${uri}" draggable="false"></div><figcaption>${esc(meta)}</figcaption></figure>`;
  const attribution = run.dataset.source === "https://doi.org/10.5281/zenodo.10519652"
    ? ' · <a href="https://doi.org/10.5281/zenodo.10519652">MedMNIST+</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>' : "";
  const stage = !options.length && run.cases.length
    ? '<p class="aggregate-note">No matching examples for this method and intensity. Choose another filter.</p>'
    : paired ? `<div class="image-stage" data-zoom="${state.zoom}" aria-label="Paired image plates" data-preview="${pngURI(preview)}">
    ${pngURI(preview) ? plate("Reference only",preview,"224×224 · display","preview-plate") : ""}
    ${plate("Clean input",reference,`Clean · ${sourceDimensions(reference)}`,"clean-plate")}
    ${plate(state.level===0 ? "Identity transform" : family.name,image,`${state.level===0 ? "Clean" : `Intensity ${fmt(state.level,2)}`} · ${state.zoom===2?"2× inspection":"Fit"}`,"shifted-plate")}
    </div><p class="case-summary">Label: <strong>${esc(truth)}</strong> · ${esc(run.methods[state.method])}: ${verdict(cleanScore)} → ${verdict(shiftedScore)} at ${fmt(run.config.threshold,2)}</p>
    <p class="caption plate-notes">${pngURI(preview) ? "Only the 28×28 inputs were scored. The 224×224 view is for inspection. " : ""}${esc(run.dataset.attribution || "Synthetic stripe phantom · held-out simulated patient.")}${attribution}</p>`
    : `<p class="aggregate-note">${run.cases.length ? "Paired images unavailable for this condition." : "Image examples omitted at export."}
       Cohort AUROC is shown below.</p>`;
  const scores = scenario(run).map(row=>{
    const before = clean.find(ref=>ref.method===row.method);
    const data = paired ? [before.example_predictions[state.caseIndex],row.example_predictions[state.caseIndex]]
      : [before.metrics.auroc.value,row.metrics.auroc.value];
    const delta = data.every(Number.isFinite) ? data[1]-data[0] : null;
    return dataRow(run.methods[row.method],[...data.map(value=>numberCell(value,4,"—")),deltaValue(delta,"")],
      {method:row.method,selectable:true,active:row.method===state.method});
  });
  const comparisonTitle = paired ? `${target} scores` : "Cohort discrimination";
  const cols = [["Method",false],[paired ? "Clean" : "Clean AUROC",true],[paired ? "Shifted" : "Shifted AUROC",true],["Δ",true]];
  const transform = `<section class="transform">${paneHeader("Applied transform")}
      <div class="transform-details"><p class="caption">${esc(state.level===0 ? "Matched clean input." : family.description)}</p>
      <dl class="transform-fields">${params.map(([label,value])=>`<div><dt>${esc(label)}</dt><dd>${esc(value)}</dd></div>`).join("")}</dl></div></section>`;
  const scoresPanel = `<section>${paneHeader(comparisonTitle,'<span class="caption">Δ = Shifted − Clean</span>')}
      ${table(cols,scores,{label:comparisonTitle,dense:true})}</section>`;
  const inspection = paired
    ? `<div class="shift-plate-layout"><section class="panel shift-stage" aria-label="Paired image inspection">${stage}</section>
        <aside class="panel reading-column">${scoresPanel}${transform}</aside></div>`
    : `<div class="panel aggregate-panel">${stage}
        <div class="aggregate-layout">${scoresPanel}${transform}</div></div>`;
  return `${workspaceStart("Technical shifts",familyControl(run)+controls+stations(run)+viewControl)}
    <div class="work-area">${inspection}${intensityPlot(run,"task-auroc","auroc","Task AUROC by intensity",1240,225,true)}</div>`;
}

function renderRepresentations(run) {
  const chosen = selected(run);
  const cols = [["Method",false],["Task Δ AUROC",true],["Linear AUROC",true],["RBF AUROC",true],["Feature RMS",true],["Δ Brier / 95% CI",true]];
  const measured = scenario(run);
  const domain = columnDomain(measured,"delta_brier",true);
  const rows = measured.map(row=>dataRow(run.methods[row.method],[
    deltaValue(row.metrics.delta_auroc?.value,"",4),
    numberCell(row.nuisance?.linear,3,"—"),numberCell(row.nuisance?.rbf,3,"—"),numberCell(row.distortion_rms,4,"—"),
    metricCell(row.metrics.delta_brier,{domain,method:row.method,delta:true}),
  ],{method:row.method,selectable:true,active:row.method===state.method}));
  const traceRows = familyRows(run,state.method);
  const probes = [["linear","Linear probe","circle",""],["rbf","RBF probe","open","2 4"]].map(([key,name,mark,dash])=>({
    id:key,name,mark,dash,color:(methodMarks[state.method] ?? methodMarks.source).color,selected:true,
    points:traceRows.map(row=>({x:row.level,y:row.nuisance?.[key]})),
  }));
  const methodNote = state.level===0 ? "No probe at Clean." : "No probe for linear-head MEMO.";
  return `${workspaceStart("Representations",familyControl(run)+stations(run))}
    <div class="work-area representations-workspace">
    <div class="representations-composition">
    <section class="panel method-pane">${paneHeader("Method comparison",`<span class="caption mono">${countText(chosen.support.rows)} paired observations</span>`)}
      ${table(cols,rows,{label:"Representation method comparison",className:"method-table"})}
      <p class="caption table-context">${methodNote} Task Δ AUROC and Δ Brier compare with the frozen source at the same intensity. Feature RMS is in source units. CI tracks share a scale.</p></section>
      ${chart({id:"probe",title:"Nuisance decodability",series:probes,width:610,height:245,xLabel:"Transform intensity",xKey:"Intensity",yLabel:"Probe AUROC",
        xTicks:run.config.levels,severity:true,active:state.level,reference:.5,referenceLabel:"0.50 chance",stableLegend:true,
        unavailable:state.method==="entropy" ? "No shift-decoding probe for linear-head MEMO" : "No measured nuisance results.",
        caption:run.methods[state.method]})}
    </div>
    ${intensityPlot(run,"task-brier","brier","Brier by intensity",1240,240,true)}</div>`;
}

function calibrationPoints(calibration) {
  const points = [];
  let previousBin = -1;
  calibration.confidence.forEach((value,i)=>{
    const bin = calibration.bins?.findIndex((edge,j)=>j>0 && value<edge) ?? -1;
    if (bin>0 && previousBin>0 && bin-previousBin>1) points.push(null);
    points.push({x:value,y:calibration.accuracy[i],n:calibration.count[i]});
    previousBin=bin;
  });
  return points;
}

function disclosure(id, title, body) {
  return `<details class="disclosure" data-disclosure="${id}" ${state.open.has(id) ? "open" : ""}>
    <summary data-focus="details-${id}">${esc(title)}</summary>${body}</details>`;
}

function externalQueues() {
  const evidence = primary.external_reports;
  if (!evidence) return "";
  const results = evidence.vindr_v4_v5;
  const rows = [];
  for (const label of ["Nodule/Mass","Abnormal","Pleural effusion","Pneumothorax"]) {
    const entry = results[label];
    for (const [index,slots] of [600,300].entries()) {
      const values = ["v4","v5"].flatMap(model=>{
        const found = Math.round(entry[model].recall[index]*entry.positives);
        return [countText(found), countText(entry.positives-found)];
      });
      const delta = 100*(entry.v5.recall[index]-entry.v4.recall[index]);
      rows.push(dataRow(label,[countText(entry.positives),`${slots} (${index?10:20}%)`,...values,deltaValue(delta,"",1)]));
    }
  }
  const columns = ["Finding","Positive","Reviews","v4 found","v4 missed","v5 found","v5 missed","Δ recall (pp)"];
  return `<section class="panel report-section" id="external-queues">
    ${paneHeader("VinDr-CXR · Review queues",'<span class="caption">3,000 images · separate rankings by finding</span>')}
    ${table(columns.map((name,i)=>[name,i>0]),rows,{label:"VinDr-CXR review queues"})}
    <p class="caption table-context">Missed means outside the review quota. Nodule/Mass uses the larger of the two scores. The paired 95% interval for the v5 − v4 recall difference at 20% is ${ciText(results["Nodule/Mass"].delta_ci[0].map(x=>100*x),1)} percentage points. Resampling used pixel hashes.</p>
  </section>`;
}

function externalComparisons() {
  const evidence = primary.external_reports;
  if (!evidence) return "";
  const columns = ["Finding","Images","Positive","v4 AUROC","v5 AUROC","Δ AUROC (95% CI)","v4 AP","v5 AP","Δ AP (95% CI)"];
  const rows = ["exp810","exp609"].flatMap(panel=>Object.entries(evidence.nih_paired[panel]).map(([label,m])=>{
    const difference = key=>`${deltaValue(m["delta_"+key],"",4)} <small class="interval">${ciText(m["delta_"+key+"_ci95"],4)}</small>`;
    return dataRow(label,[countText(m.n),countText(m.positives),numberCell(m.v4_auroc,4),numberCell(m.v5_auroc,4),
      difference("auroc"),numberCell(m.v4_ap,4),numberCell(m.v5_ap,4),difference("ap")]);
  }));
  const ablation = evidence.frozen_lora.vindr_ablation["Nodule/Mass"];
  const ranking = evidence.vindr_v4_v5["Nodule/Mass"];
  const compare = [["v4",ranking.v4],["v5",ranking.v5],["Frozen",ablation.frozen],["LoRA",ablation.lora]]
    .map(([name,m])=>dataRow(name,[numberCell(m.auc,4),numberCell(m.ap,4),numberCell(m.brier,4),
      ...m.recall.map(r=>`${Math.round(r*ranking.positives)} / ${ranking.positives}`)]));
  return `<section class="panel report-section">
    ${paneHeader("NIH · v4 versus v5",'<span class="caption">1,550 images · patient bootstrap</span>')}
    ${table(columns.map((name,i)=>[name,i>0]),rows,{label:"NIH paired evaluation"})}
    <p class="caption table-context">The 810-image panel covers all findings. The additional 740 images have independent patient IDs and pneumothorax labels.</p>
  </section><section class="panel report-section">
    ${paneHeader("VinDr-CXR · Nodule/Mass",'<a href="#reliability" data-queues>Review queues</a>')}
    ${table(["Model","AUROC","AP","Brier","First 600","First 300"].map((name,i)=>[name,i>0]),compare,{label:"VinDr-CXR model comparison"})}
    <p class="caption table-context">Frozen and LoRA are a separate single-seed comparison on the same test split. The first epoch’s augmentations repeated in both arms. The paired recall difference at 20% had a 95% interval of ${ciText(ablation.delta_recall_lora_minus_frozen_ci95[0].map(x=>x*100),1)} percentage points.</p>
  </section>`;
}

function renderReliability(run) {
  const chosen = selected(run);
  const source = scenario(run).find(r=>r.method==="source");
  const measured = chosen.method==="source" ? [source] : [source,chosen];
  const calibration = measured.map(row=>getTrace(run,row.method,calibrationPoints(row.calibration)));
  const risk = measured.map(row=>getTrace(run,row.method,row.risk.coverage.map((x,i)=>({x,y:row.risk.risk[i]})).reverse()));
  const hist = chosen.view_sensitivity;
  const histogram = getTrace(run,state.method,hist.count.map((y,i)=>({
    x:(hist.edges[i]+hist.edges[i+1])/2, y, bin:[hist.edges[i],hist.edges[i+1]],
  })));
  const cols = [["Method",false],["AUROC / 95% CI",true],["Brier / 95% CI",true],["Confidence ECE",true]];
  const measuredRows = scenario(run);
  const aurocDomain = columnDomain(measuredRows,"auroc");
  const brierDomain = columnDomain(measuredRows,"brier");
  const rows = measuredRows.map(row=>dataRow(run.methods[row.method],[
    metricCell(row.metrics.auroc,{domain:aurocDomain,method:row.method}),metricCell(row.metrics.brier,{domain:brierDomain,method:row.method}),numberCell(row.ece),
  ],{method:row.method,selectable:true,active:row.method===state.method}));
  const monitor = run.monitor ? disclosure("monitor","Controlled monitoring",
    `<p class="caption">${esc(run.monitor.protocol)}</p>`+table(
      [["Mean step offset (SD)",true],["False alert windows",true],["Detected streams",true],["Median delay (windows)",true]],
      run.monitor.results.map(row=>dataRow(fmt(row.mean_offset_sd,1),[
        `${countText(row.false_alert_windows)} / ${countText(row.null_windows)}`,
        row.post_change_alert_streams==null ? "Undefined" : `${countText(row.post_change_alert_streams)} / ${countText(row.streams)}`,
        fmt(row.median_detection_delay_windows,1),
      ])), {label:"Controlled monitoring results",dense:true})) : "";
  const telemetry = [
    ["Entropy", `${fmt(chosen.predictive_entropy_mean)} nats`],
    ["ECE", fmt(chosen.ece)],
    ["n =", `${countText(chosen.support.rows)} / ${countText(chosen.support.positives)} pos`],
  ];
  const scope = disclosure("scope","Methodology & scope",
    `<p class="caption">Confidence is max(p, 1−p) at a 0.5 classification threshold. View sensitivity measures dispersion over fixed translations.</p>
     <ul class="scope-list">${run.dataset.limitations.map(item=>`<li>${esc(item)}</li>`).join("")}</ul>`);
  const readouts = `<dl class="telemetry" aria-label="Selected method telemetry">${telemetry.map(([key,value])=>
    `<div><dt${key==="Entropy" ? ' title="Mean predictive entropy"' : ""}>${key}</dt><dd>${value}</dd></div>`).join("")}</dl>`;
  return `${workspaceStart("Reliability",familyControl(run)+stations(run)+methodControl(run)+readouts+(primary.external_reports ? '<button type="button" data-queues>VinDr-CXR queues</button>' : ""))}
    <div class="work-area">
    <div class="reliability-composition">
      <section class="reliability-calibration" aria-label="Calibration evidence">
      ${chart({id:"calibration",title:"Confidence calibration",series:calibration,width:800,height:274,
        xLabel:"Predicted confidence (proportion)",yLabel:"Observed accuracy (proportion)",
        xKey:"Confidence",yKey:"Accuracy",xTicks:[.50,.60,.70,.80,.90,1],identity:true,stableLegend:true,caption:"Marker size shows the number of observations in each confidence bin."})}
      </section>
      <div class="reliability-diagnostics">
      ${chart({id:"risk",title:"Risk–coverage",series:risk,width:590,height:140,xLabel:"Coverage (proportion)",yLabel:"Error rate (0–1)",
        xKey:"Coverage",yKey:"Error rate",fullCoverage:true})}
      ${chart({id:"sensitivity",title:"View sensitivity",series:[histogram],width:590,height:132,
        xLabel:"Probability SD over five translations",yLabel:"Observations",xTicks:[0,.10,.20,.30,.40,.50],histogram:true,
        xKey:"Probability SD",yKey:"Count"})}</div>
    </div><section class="panel performance-pane">${paneHeader("Held-out performance",
      `<span class="caption">Paired intervals resample by ${esc(run.dataset.unit)} (${countText(chosen.support.clusters)} units). CI tracks share a scale per column.</span>`)}
      ${table(cols,rows,{label:"Held-out performance",className:"method-table"})}
    <section class="reliability-disclosures" aria-label="Reliability details">${scope}${monitor}</section></section>${externalQueues()}</div>`;
}

function runName(run) {
  return `${run.dataset.name} · ${run.id.slice(-6)}`;
}

function identifier(value, label) {
  return `<span class="identifier" title="${esc(value)}"><span>${esc(value.slice(0,8))}…${esc(value.slice(-9))}</span>
    <button type="button" data-copy-value="${esc(value)}" aria-label="Copy ${esc(label)}" title="${esc(value)}">Copy</button></span>`;
}

function formattedValue(value, label) {
  if (value===undefined) return "—";
  if (value===null) return "null";
  if (Array.isArray(value)) return value.length ? value.map(item=>formattedValue(item,label)).join(", ") : "Empty list";
  if (typeof value==="object") return "Empty object";
  return typeof value==="string" && /^[a-f\d]{32,}$/i.test(value) ? identifier(value,label) : esc(value);
}

function flattenValues(record) {
  const values = new Map();
  function visit(value, key, depth) {
    if (value && typeof value==="object") {
      const entries = Object.entries(value);
      if (entries.length && (!Array.isArray(value) || !value.every(item=>typeof item==="number"))) {
        for (const [child,item] of entries) visit(item,key ? `${key}.${child}` : child,key ? depth+1 : depth);
        return;
      }
    }
    values.set(key,{value,depth});
  }
  visit(record,"",0);
  return values;
}

function settingsTable(record, comparison) {
  const current = flattenValues(record);
  const other = comparison ? flattenValues(comparison) : null;
  const keys = [...new Set([...current.keys(),...(other?.keys() ?? [])])];
  const rows = keys.flatMap(key=>{
    const a = current.get(key);
    const b = other?.get(key);
    if (other && JSON.stringify(a?.value)===JSON.stringify(b?.value)) return [];
    const values = other ? [formattedValue(a?.value,`active ${key}`),formattedValue(b?.value,`comparison ${key}`)] : [formattedValue(a?.value,key)];
    return [dataRow(key,values,{numeric:false,depth:Math.min(3,(a ?? b).depth)})];
  });
  if (!rows.length) return "";
  const headers = other ? ["Setting","Active","Comparison"] : ["Setting","Value"];
  return table(headers.map(name=>[name,false]),rows,{
    label:other ? "Experiment configuration differences" : "Recorded values",dense:true,className:"structured-values",
  });
}

function runRecord(run) {
  const cohortRows = Object.entries(run.cohorts).map(([name,cohort])=>
    dataRow(name,[cohort.rows,cohort.positives,cohort.clusters].map(countText)));
  const scope = [
    ["Run ID",run.id,true],["Evidence",run.dataset.evidence,false],["Dataset",run.dataset.name,false],
    ["Target",run.dataset.task,false],["Model",run.config.source_model.name,false],
    ["Code revision",run.code.git_sha_or_repo_fingerprint,true],["Split unit",run.dataset.unit,false],
  ];
  const assets = run.id===primary.id
    ? run.artifacts.filter(name=>/^[a-z0-9][a-z0-9_.-]*$/i.test(name)).map(name=>{
      const extension = name.match(/\.[^.]+$/)?.[0] ?? "";
      return `<li><a href="${esc(name)}" download target="_blank" rel="noopener">${esc(extension ? name.slice(0,-extension.length) : name)}<span data-extension="${esc(extension)}">${esc(extension)}</span></a></li>`;
    }).join("") : "";
  return `<div class="run-details"><section class="panel">${paneHeader("Run provenance")}${properties(scope)}</section>
    <section class="panel">${paneHeader("Cohorts")}${table([["Split",false],["Observations",true],["Positive",true],["Clusters",true]],cohortRows,{label:"Cohorts",dense:true})}
      <p class="caption table-context">${esc(run.preprocessing)}</p></section></div>
    <section class="panel artifact-pane">${paneHeader("Experiment artifacts",
      `<button class="figure-export" type="button" data-download-json data-focus="download-json">${downloadIcon}Download experiment JSON</button>`)}
      ${assets ? `<ul class="artifact-links">${assets}</ul>` : '<p class="caption table-context">Bundle-local files are available from the embedded experiment’s own export.</p>'}
      ${disclosure("config","Resolved configuration",settingsTable(run.config))}
      ${disclosure("fingerprints","Dataset and code fingerprints",settingsTable({dataset:run.dataset,cohorts:run.cohorts,code:run.code}))}</section>`;
}

function renderExperiments(run) {
  const choices = [...experiments.values()].filter(candidate=>candidate.id!==run.id);
  const comparison = experiments.get(state.comparison);
  const compareControl = selectControl("comparison","Compare with",
    [["","Select experiment"],...choices.map(candidate=>[candidate.id,runName(candidate)])],state.comparison,!choices.length);
  const list = [...experiments.values()].map(candidate=>`<li>
    <button type="button" class="run-entry" data-run="${esc(candidate.id)}" data-focus="run-${esc(candidate.id)}"
      aria-current="${candidate.id===run.id ? "true" : "false"}">
      <span>${esc(candidate.dataset.name)}</span><span>${esc(candidate.dataset.evidence)}</span>
      <span><span class="mono" style="display:inline">${esc(candidate.id.slice(-6))}</span> · ${countText(candidate.cohorts.test.rows)} observations</span>
    </button></li>`).join("");
  let comparisonBody = "";
  if (!comparison) {
    comparisonBody = `<p class="inline-status">${choices.length ? "Choose a comparison experiment." : "Import another experiment JSON to compare."}</p>`;
  } else if (comparison.compatibility !== run.compatibility) {
    comparisonBody = `<section class="key-diff">
      <div class="inline-status"><h3 class="comparison-status incompatible"><span aria-hidden="true">≠</span> <span>Incompatible evaluation keys</span></h3></div>
      ${properties([["Active key",run.compatibility,true],["Comparison key",comparison.compatibility,true]])}</section>`;
  } else {
    const rows = familyRows(run,state.method).map(row=>{
      const matched = comparison.rows.find(entry=>entry.key===row.key);
      const a = row.metrics.brier.value;
      const b = matched?.metrics.brier.value;
      const delta = Number.isFinite(a) && Number.isFinite(b) ? b-a : null;
      return dataRow(levelText(row.level),[numberCell(a),numberCell(b),deltaValue(delta,delta<0 ? "favourable" : "unfavourable")]);
    });
    comparisonBody = `<section>${paneHeader("Brier comparison by intensity",
      `<span class="comparison-status">Compatible runs</span><span class="caption">${esc(run.shifts[state.family].name)} · ${esc(run.methods[state.method])}</span>`)}
      ${table([["Intensity",false],[`Active · ${run.id.slice(-6)}`,true],[`Comparison · ${comparison.id.slice(-6)}`,true],["Δ Brier",true]],rows,
        {label:"Compatible run Brier scores",dense:true})}<p class="caption table-context">Δ Brier is comparison minus active. Differences are aggregate.</p></section>`;
  }
  if (comparison) {
    const differences = settingsTable(run.config,comparison.config);
    if (differences) comparisonBody += disclosure("differences","Configuration differences",differences);
  }
  return `${workspaceStart("Experiments")}
    <div class="experiment-composition"><aside class="catalogue">${paneHeader("Run catalogue")}<ul class="run-list">${list}</ul></aside>
    <section class="record" aria-label="Experiment record"><section class="panel">${paneHeader(run.dataset.name,
      `<span class="caption">${esc(run.dataset.evidence)} · ${countText(run.cohorts.test.rows)} held-out observations</span>`)}
      <div class="record-controls sub-toolbar">${compareControl}${comparison?.compatibility===run.compatibility ? familyControl(run)+methodControl(run) : ""}</div>
      ${comparisonBody}</section>${externalComparisons()}${runRecord(run)}</section></div>`;
}

function supportedExperiment(run) {
  if (run?.schema!==1 || typeof run.id!=="string" || !/^[a-z0-9-]+$/.test(run.id)
    || !/^[a-f0-9]{64}$/.test(run.compatibility) || typeof run.dataset?.name!=="string"
    || !Array.isArray(run.dataset.limitations) || !Number.isInteger(run.cohorts?.test?.rows) || run.cohorts.test.rows < 1
    || !Array.isArray(run.config?.levels) || !run.config.levels.includes(0) || !run.config.levels.every(Number.isFinite)
    || !run.config.source_model || !run.code || !Array.isArray(run.artifacts) || !Array.isArray(run.cases)
    || !run.cases.every(Number.isSafeInteger) || !run.images || !run.shifts || !run.methods || !Array.isArray(run.rows)) return false;
  const families = Object.keys(run.shifts);
  const methods = Object.keys(run.methods);
  if (!families.length || !methods.includes("source")) return false;
  if (run.case_labels !== undefined && (!Array.isArray(run.case_labels) || run.case_labels.length!==run.cases.length
    || !run.case_labels.every(y=>y===0 || y===1))) return false;
  if (run.monitor && (!Array.isArray(run.monitor.results) || !run.monitor.results.every(row=>row && typeof row==="object"))) return false;
  return families.every(family=>run.shifts[family] && run.config.levels.every(level=>methods.every(method=>
    run.rows.some(row=>row?.shift===family && row.level===level && row.method===method
      && row.metrics?.brier && row.metrics.auroc && row.metrics.delta_brier && row.support && row.parameters
      && Array.isArray(row.example_predictions) && Array.isArray(row.calibration?.confidence)
      && Array.isArray(row.calibration.accuracy) && Array.isArray(row.calibration.count)
      && Array.isArray(row.risk?.coverage) && Array.isArray(row.risk.risk)
      && Array.isArray(row.view_sensitivity?.count) && Array.isArray(row.view_sensitivity.edges)))));
}

const importButton = document.querySelector("[data-import]");
let feedbackTimer;

function paintFeedback() {
  feedback.hidden = !state.reading && !state.notices.length;
  const content = state.reading ? "Reading local JSON…" : state.notices.map(item=>item.message).join(" ");
  feedback.innerHTML = content ? `<span title="${esc(content)}"${state.notices.some(item=>item.error) ? ' class="inline-error"' : ""}>${esc(content)}</span>
    ${state.reading ? "" : '<button type="button" data-dismiss-feedback aria-label="Dismiss feedback">×</button>'}` : "";
  importButton.disabled=state.reading;
  if (state.reading) importButton.setAttribute("aria-busy","true");
  else importButton.removeAttribute("aria-busy");
}

function clearFeedback() {
  clearTimeout(feedbackTimer);
  state.notices = [];
  paintFeedback();
}

function scheduleFeedback() {
  clearTimeout(feedbackTimer);
  if (!state.notices.some(item=>item.error)) feedbackTimer=setTimeout(clearFeedback,8000);
}

function applyPan() {
  const stage = root.querySelector(".image-stage");
  if (!stage) return;
  stage.style.setProperty("--image-zoom",String(state.zoom));
  stage.style.setProperty("--pan-x",`${state.panX*100}%`);
  stage.style.setProperty("--pan-y",`${state.panY*100}%`);
}

function focusNamed(key) {
  [...document.querySelectorAll("[data-focus]")].find(el=>el.dataset.focus===key)?.focus({preventScroll:true});
}

function render({focus=document.activeElement?.dataset.focus, headingFocus=false}={}) {
  const run = activeRun();
  const scrollPanes = [".catalogue",".record"].map(selector=>[selector,root.querySelector(selector)?.scrollTop ?? 0]);
  document.querySelectorAll(".command-bar nav a").forEach(link=>{
    if (link.hash==="#" + state.route) link.setAttribute("aria-current","page");
    else link.removeAttribute("aria-current");
  });
  runSelect.innerHTML = [...experiments.values()].map(item=>option(item.id,
    experiments.size > 1 ? runName(item) : item.dataset.name,run.id)).join("");
  const content = {
    "technical-shifts":renderShifts, representations:renderRepresentations,
    reliability:renderReliability, experiments:renderExperiments,
  };
  root.innerHTML = content[state.route](run);
  root.dataset.route=state.route;
  for (const [selector,top] of scrollPanes) root.querySelector(selector)?.scrollTo(0,top);
  runStatus.textContent = `${run.dataset.name} · ${run.dataset.evidence}`;
  document.querySelector(".tier-dot").title = run.dataset.evidence;
  document.title = `${root.querySelector("h1").textContent} · PhysTTA-CXR`;
  applyPan();
  paintFeedback();
  root.querySelectorAll("[data-table-wrap]").forEach(wrapper=>{
    if (wrapper.scrollWidth>wrapper.clientWidth) {
      wrapper.setAttribute("tabindex","0");
      wrapper.setAttribute("role","region");
    }
  });
  mountRadiographPlates();
  if (state.route === "reliability" && state.showQueues) {
    state.showQueues = false;
    requestAnimationFrame(()=>document.getElementById("external-queues")?.scrollIntoView());
  }
  if (headingFocus) root.querySelector("h1").focus({preventScroll:true});
  else if (focus) focusNamed(focus);
}

let disposeHairlines = [];
function mountRadiographPlates() {
  for (const fn of disposeHairlines) fn();
  disposeHairlines = [];
  const SVG_NS = "http://www.w3.org/2000/svg";
  const r2 = n => Math.round(n * 100) / 100;
  const poly = pts => "M" + pts.map(([x, y]) => `${r2(x)},${r2(y)}`).join("L") + "Z";
  const openP = pts => (pts.length ? "M" + pts.map(([x, y]) => `${r2(x)},${r2(y)}`).join("L") : "");
  const mk = (tag, attrs, parent) => {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) el.setAttribute(k, String(v));
    if (parent) parent.appendChild(el);
    return el;
  };
  const rrect = (x0, y0, x1, y1, r, n = 4) => {
    const rx = Math.min(r, (x1 - x0) / 2, (y1 - y0) / 2);
    const cs = [[x1 - rx, y1 - rx, 0, Math.PI / 2], [x0 + rx, y1 - rx, Math.PI / 2, Math.PI],
      [x0 + rx, y0 + rx, Math.PI, Math.PI * 1.5], [x1 - rx, y0 + rx, Math.PI * 1.5, Math.PI * 2]];
    const pts = [];
    for (const [cx, cy, a0, a1] of cs) {
      for (let i = 0; i <= n; i++) {
        const a = a0 + ((a1 - a0) * i) / n;
        pts.push({ u: cx + rx * Math.cos(a), v: cy + rx * Math.sin(a), nu: Math.cos(a), nv: Math.sin(a) });
      }
    }
    return pts;
  };
  const hull = pts => {
    const s = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const x = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    const lo = [], hi = [];
    for (const p of s) { while (lo.length >= 2 && x(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop(); lo.push(p); }
    for (let i = s.length - 1; i >= 0; i--) { const p = s[i]; while (hi.length >= 2 && x(hi[hi.length - 2], hi[hi.length - 1], p) <= 0) hi.pop(); hi.push(p); }
    lo.pop(); hi.pop();
    return lo.concat(hi);
  };
  const c = Math.SQRT1_2;
  const P = (x, y, z) => [200 + (x - y) * c * 1.68, 146 + ((x + y) * c * 0.5 - z) * 1.68];
  const prism = (ring, inner, z0, z1) => ({
    sil: poly(hull(ring.map(q => P(q.u, q.v, z0)).concat(ring.map(q => P(q.u, q.v, z1))))),
    cr: openP(inner.filter(q => q.nu + q.nv > 0.05).map(q => P(q.u, q.v, z1))),
  });
  const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

  root.querySelectorAll(".plot-unavailable").forEach(box => {
    const msg = box.textContent.trim();
    const wrap = document.createElement("div");
    wrap.className = "phystta-hairline";
    wrap.setAttribute("aria-hidden", "true");
    const stage = document.createElement("div");
    stage.className = "phystta-hairline-stage";
    const svg = mk("svg", { viewBox: "0 0 400 260", width: "192", height: "125" }, stage);
    const read = document.createElement("span");
    read.className = "phystta-hairline-read";
    read.textContent = "3 plates · rest";
    wrap.append(stage, read);
    const text = document.createElement("span");
    text.className = "plot-unavailable__msg";
    text.textContent = msg;
    box.replaceChildren(wrap, text);

    const g = mk("g", {}, svg);
    const plates = [
      { name: "plate 1 · clean", x0: -48, y0: -38, x1: 24, y1: 18, restZ: 0 },
      { name: "plate 2 · shift", x0: -34, y0: -24, x1: 38, y1: 32, restZ: 14 },
      { name: "plate 3 · probe", x0: -20, y0: -10, x1: 52, y1: 46, restZ: 28 },
    ].map(spec => {
      const outer = rrect(spec.x0, spec.y0, spec.x1, spec.y1, 6, 4);
      const inner = rrect(spec.x0 + 2.5, spec.y0 + 2.5, spec.x1 - 2.5, spec.y1 - 2.5, 4, 4);
      const grp = mk("g", {}, g);
      const sil = mk("path", { class: "sil" }, grp);
      const cr = mk("path", { class: "lo" }, grp);
      const bars = mk("path", { class: "lo" }, grp);
      const dot = mk("circle", { r: "2", class: "dot off" }, grp);
      return {
        ...spec, outer, inner, sil, cr, bars, dot,
        restCenter: P((spec.x0 + spec.x1) / 2, (spec.y0 + spec.y1) / 2, spec.restZ + 4),
        z: spec.restZ, v: 0, target: spec.restZ,
      };
    });

    let active = -1, raf = 0, lastTs = 0;
    const draw = () => {
      plates.forEach((p, idx) => {
        const res = prism(p.outer, p.inner, p.z, p.z + 5);
        p.sil.setAttribute("d", res.sil);
        p.cr.setAttribute("d", res.cr);
        const isHi = active === idx || (active === -1 && idx === 2);
        p.sil.classList.toggle("hi", isHi);
        if (idx === 2) {
          const lines = [-1, 10, 21, 32].map(y => openP([P(p.x0 + 12, p.y0 + 10 + y * 0.8, p.z + 5.2), P(p.x1 - 12, p.y0 + 10 + y * 0.8, p.z + 5.2)])).join(" ");
          p.bars.setAttribute("d", lines);
        }
        const [dx, dy] = P(p.x1 - 9, p.y0 + 9, p.z + 5.2);
        p.dot.setAttribute("cx", String(r2(dx)));
        p.dot.setAttribute("cy", String(r2(dy)));
        p.dot.setAttribute("class", isHi ? "dot" : "dot off");
      });
    };
    const tick = ts => {
      raf = 0;
      const dt = lastTs ? Math.min(0.05, (ts - lastTs) / 1000) : 0.016;
      lastTs = ts;
      let moving = false;
      for (const p of plates) {
        if (reduced) { p.z = p.target; p.v = 0; }
        else {
          p.v += (100 * (p.target - p.z) - 18 * p.v) * dt;
          p.z += p.v * dt;
          if (Math.abs(p.target - p.z) > 0.08 || Math.abs(p.v) > 0.08) moving = true;
          else { p.z = p.target; p.v = 0; }
        }
      }
      draw();
      if (moving) raf = requestAnimationFrame(tick);
      else lastTs = 0;
    };
    const setHover = idx => {
      if (idx === active) return;
      active = idx;
      plates.forEach((p, i) => { p.target = p.restZ + (idx < 0 ? 0 : i === idx ? 10 : i > idx ? 4 : -2); });
      read.textContent = idx < 0 ? "3 plates · rest" : plates[idx].name;
      if (!raf) raf = requestAnimationFrame(tick);
    };
    const onMove = e => {
      const rect = svg.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const vx = ((e.clientX - rect.left) / rect.width) * 400;
      const vy = ((e.clientY - rect.top) / rect.height) * 260;
      let best = -1, bestD = 54;
      plates.forEach((p, i) => { const d = Math.hypot(vx - p.restCenter[0], vy - p.restCenter[1]); if (d < bestD) { bestD = d; best = i; } });
      setHover(best);
    };
    const onLeave = () => setHover(-1);
    stage.addEventListener("pointermove", onMove);
    stage.addEventListener("pointerleave", onLeave);
    draw();
    disposeHairlines.push(() => {
      if (raf) cancelAnimationFrame(raf);
      stage.removeEventListener("pointermove", onMove);
      stage.removeEventListener("pointerleave", onLeave);
    });
  });
}

function setRun(id, focus) {
  const previous = activeRun();
  const next = experiments.get(id);
  if (!next || previous.id===next.id) return;
  const caseId = previous.cases[state.caseIndex];
  const sameCohort = typeof previous.cohorts.test.fingerprint==="string" && previous.cohorts.test.fingerprint===next.cohorts.test.fingerprint;
  state.caseFilter = "all";
  state.caseIndex = sameCohort ? Math.max(0,next.cases.indexOf(caseId)) : 0;
  state.run = next.id;
  if (!Object.hasOwn(next.shifts,state.family)) state.family=Object.keys(next.shifts)[0];
  if (!Object.hasOwn(next.methods,state.method)) state.method="source";
  state.level=nearestLevel(next,state.level);
  if (state.comparison===next.id) state.comparison="";
  state.zoom=1;
  state.panX=state.panY=0;
  state.open.clear();
  render({focus});
  announce(`Active experiment ${next.dataset.name}.`);
}

function nearestLevel(run, current) {
  return run.config.levels.reduce((best,level)=>
    Math.abs(level-current)<Math.abs(best-current) ? level : best);
}

function setCondition(control, value, focus) {
  const run = activeRun();
  state[control]=value;
  if (control==="family") state.level=nearestLevel(run,state.level);
  if (control==="comparison") state.open.add("differences");
  render({focus});
  if (["level","family","caseIndex","method"].includes(control)) {
    announce(`${run.shifts[state.family].name}, intensity ${levelText(state.level)}, ${run.methods[state.method]}.`);
  }
}

function navigate(headingFocus) {
  const route = location.hash.slice(1);
  if (route==="workspace-heading") {
    root.querySelector("h1")?.focus();
    return;
  }
  state.route = routeNames.includes(route) ? route : "technical-shifts";
  render({headingFocus});
  if (headingFocus) {
    root.scrollTo(0,0);
    window.scrollTo(0,0);
  }
}

function saveLocal(body, filename, type) {
  const url = URL.createObjectURL(new Blob([body],{type}));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}

async function copyValue(button) {
  const value = button.dataset.copyValue;
  try {
    await navigator.clipboard.writeText(value);
    if (!state.reading) {
      state.notices=[{message:"Copied full value."}];
      paintFeedback();
      scheduleFeedback();
    }
    announce("Copied full value.");
  } catch {
    const dialog = document.getElementById("copy-dialog");
    const input = dialog.querySelector("input");
    input.value=value;
    dialog.showModal();
    input.select();
  }
}

document.querySelector(".skip-link").addEventListener("click",event=>{
  event.preventDefault();
  root.querySelector("h1").focus();
});

runSelect.addEventListener("change",event=>setRun(event.target.value,"active-run"));
window.addEventListener("hashchange",()=>navigate(true));

document.addEventListener("click",event=>{
  if (event.target.closest("[data-dismiss-feedback]")) {
    clearFeedback();
    importButton.focus();
  }
  const trigger = event.target.closest("[data-import]");
  if (trigger && !state.reading) {
    fileInput.dataset.returnFocus=trigger.dataset.focus;
    fileInput.click();
  }
});

fileInput.addEventListener("change",async event=>{
  const files = [...event.target.files];
  if (!files.length || state.reading) return;
  clearTimeout(feedbackTimer);
  state.reading = true;
  state.notices = [];
  paintFeedback();
  announce("Reading local JSON.");
  for (const file of files) {
    try {
      const run = JSON.parse(await file.text());
      if (!supportedExperiment(run)) throw new Error("Unsupported workbench artifact");
      if (experiments.has(run.id)) state.notices.push({message:`${file.name} is already loaded.`});
      else {
        experiments.set(run.id,run);
        state.notices.push({message:`Imported ${runName(run)}.`});
      }
    } catch {
      state.notices.push({error:true,message:`Could not read ${file.name}. Select an exported experiment.json.`});
    }
  }
  state.reading = false;
  event.target.value="";
  render({focus:fileInput.dataset.returnFocus});
  scheduleFeedback();
  announce(state.notices.map(item=>item.message).join(" "));
});

root.addEventListener("click",event=>{
  if (!event.target.closest("[data-queues]")) return;
  if (state.route==="reliability") document.getElementById("external-queues")?.scrollIntoView();
  else state.showQueues=true;
});

root.addEventListener("change",event=>{
  const el = event.target;
  const {control,scale,focus} = el.dataset;
  if (scale) {
    state.scales[scale]=el.value;
    render({focus});
  } else if (control) setCondition(control,["level","caseIndex"].includes(control) ? Number(el.value) : el.value,focus);
});

root.addEventListener("toggle",event=>{
  const id = event.target.dataset.disclosure;
  if (!id) return;
  if (event.target.open) state.open.add(id);
  else state.open.delete(id);
},true);

root.addEventListener("click",event=>{
  const row = event.target.closest("[data-method-row]");
  const point = event.target.closest(".plot-point");
  const action = event.target.closest("button");
  if (row) {
    setCondition("method",row.dataset.methodRow,`method-row-${row.dataset.methodRow}`);
  } else if (point) {
    if ("station" in point.dataset && state.level!==Number(point.dataset.station)) {
      setCondition("level",Number(point.dataset.station),point.dataset.focus);
    } else {
      point.focus({preventScroll:true});
      figureTooltip(point);
    }
  } else if (action) {
    const {zoom,reset,run,focus} = action.dataset;
    if (zoom || reset!==undefined) {
      state.zoom = zoom ? Number(zoom) : 1;
      if (state.zoom===1) state.panX=state.panY=0;
      render({focus});
    } else if (run) setRun(run,focus);
    else if ("copyValue" in action.dataset) copyValue(action);
    else if ("export" in action.dataset) {
      const archive = activeRun();
      const figure = action.closest("figure");
      const context = `${archive.id} · ${archive.shifts[state.family].name} · Intensity ${levelText(state.level)}`;
      saveLocal(exportFigure(figure,context),`${archive.id}-${state.family}-${state.level}-${action.dataset.export}.svg`,"image/svg+xml");
    } else if ("downloadJson" in action.dataset) {
      saveLocal(JSON.stringify(activeRun(),null,2)+"\n",`${state.run}.json`,"application/json");
    }
  }
});

const limitPan = value=>Math.max(-.5,Math.min(.5,value));
let drag = null;
root.addEventListener("pointerdown",event=>{
  const view=event.target.closest("[data-pan]");
  if (!view || state.zoom!==2 || event.button!==0) return;
  const image=view.querySelector("img");
  drag={x:event.clientX,y:event.clientY,baseX:state.panX,baseY:state.panY,width:image.clientWidth,height:image.clientHeight};
  view.setPointerCapture(event.pointerId);
});
root.addEventListener("pointermove",event=>{
  if (!drag) return;
  state.panX=limitPan(drag.baseX+(event.clientX-drag.x)/Math.max(1,drag.width));
  state.panY=limitPan(drag.baseY+(event.clientY-drag.y)/Math.max(1,drag.height));
  applyPan();
});
for (const event of ["pointerup","pointercancel","lostpointercapture"]) root.addEventListener(event,()=>{drag=null;});

for (const event of ["pointerover","focusin"]) root.addEventListener(event,e=>{
  const point=e.target.closest?.(".plot-point");
  if (point) figureTooltip(point);
});
for (const event of ["pointerout","focusout"]) root.addEventListener(event,e=>{
  const point=e.target.closest?.(".plot-point");
  if (point && !point.contains(e.relatedTarget) && (event==="focusout" || document.activeElement!==point)) {
    const tooltip=point.closest(".figure-area").querySelector(".figure-tooltip");
    if (tooltip) tooltip.hidden=true;
  }
});

root.addEventListener("keydown",event=>{
  const directions = {ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]};
  const movement=directions[event.key];
  if (event.target.matches("[data-pan]") && state.zoom===2 && movement) {
    event.preventDefault();
    state.panX=limitPan(state.panX+movement[0]*.04);
    state.panY=limitPan(state.panY+movement[1]*.04);
    applyPan();
    return;
  }
  const point=event.target.closest?.(".plot-point");
  if (!point) return;
  if (event.key==="Escape") point.closest(".figure-area").querySelector(".figure-tooltip").hidden=true;
  if ((event.key==="Enter" || event.key===" ") && "station" in point.dataset) {
    event.preventDefault();
    setCondition("level",Number(point.dataset.station),point.dataset.focus);
  }
  if (!movement) return;
  event.preventDefault();
  const plot=point.closest("svg");
  const trace=Number(point.dataset.trace);
  const index=Number(point.dataset.index);
  const peers=[...plot.querySelectorAll(".plot-point")];
  const nextTrace=trace+movement[1];
  const next = movement[0]===0
    ? peers.find(p=>Number(p.dataset.trace)===nextTrace && Number(p.dataset.index)===index)
      ?? peers.find(p=>Number(p.dataset.trace)===nextTrace)
    : peers.filter(p=>Number(p.dataset.trace)===trace && (Number(p.dataset.index)-index)*movement[0]>0)
      .sort((a,b)=>movement[0]*(Number(a.dataset.index)-Number(b.dataset.index)))[0];
  if (next) {
    plot.querySelector('[tabindex="0"]')?.setAttribute("tabindex","-1");
    next.setAttribute("tabindex","0");
    next.focus({preventScroll:true});
  }
});

navigate(false);
