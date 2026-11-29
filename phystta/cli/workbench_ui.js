"use strict";

const root = document.getElementById("workspace");
const primary = JSON.parse(document.getElementById("experiment-data").textContent);
const experiments = new Map([[primary.id,primary]]);
const routeNames = ["technical-shifts","representations","reliability","experiments"];
const runSelect = document.getElementById("active-run");
const fileInput = document.getElementById("import-files");
const feedback = document.getElementById("import-feedback");
const announcer = document.getElementById("announcement");

const state = {
  route: "technical-shifts", run: primary.id, family: Object.keys(primary.shifts)[0],
  level: primary.config.levels.includes(.5) ? .5 : primary.config.levels[0],
  method: primary.methods.projection ? "projection" : Object.keys(primary.methods)[0],
  caseIndex: 0, comparison: "", zoom: 1, panX: 0, panY: 0,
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
    <select id="control-${id}" data-control="${id}" data-focus="${id}" ${disabled ? "disabled" : ""}>${choices.map(pair=>option(...pair,value)).join("")}</select>
    </div>`;
}

function familyControl(run) {
  return selectControl("family","Shift family",Object.entries(run.shifts).map(([id,shift])=>[id,shift.name]),state.family);
}

function methodControl(run) {
  return selectControl("method","Method",Object.entries(run.methods),state.method);
}

function stations(run) {
  return `<fieldset class="stations"><legend>Intensity</legend><div class="station-positions">${run.config.levels.map((level,i)=>
    `<span class="station"><input class="sr-only" type="radio" name="intensity" id="intensity-${i}" data-control="level"
        data-focus="level-${level}" value="${level}" ${state.level===level?"checked":""}>
      <label for="intensity-${i}">${levelText(level)}</label></span>`).join("")}</div></fieldset>`;
}

function heading(title, note, controls="") {
  return `<div class="workspace-heading">
    <div><h1 id="workspace-heading" tabindex="-1">${title}</h1><p class="page-note">${esc(note)}</p></div>
    <div class="control-cluster">${controls}</div></div>`;
}

function table(headers, rows, {label, dense=false}={}) {
  return `<div class="data-table-wrap" data-table-wrap aria-label="${esc(label || "Results table")}">
    <table class="data-table${dense ? " dense" : ""}">
      ${label ? `<caption class="sr-only">${esc(label)}</caption>` : ""}
      <thead><tr>${headers.map(([name,numeric])=>`<th scope="col"${numeric ? ' class="num"' : ""}>${esc(name)}</th>`).join("")}</tr></thead>
      <tbody>${rows.join("")}</tbody>
    </table></div>`;
}

function dataRow(label, values, {method=null, selectable=false, active=false, numeric=true}={}) {
  const rowName = selectable
    ? `<button type="button" class="method-select" data-pick-method="${esc(method)}" data-focus="method-row-${esc(method)}"
       aria-pressed="${active}"><span class="method-radio" aria-hidden="true"></span><span>${esc(label)}</span></button>`
    : esc(label);
  return `<tr${selectable ? ` data-method-row="${esc(method)}"` : ""}${active ? ' class="selected"' : ""}>
    <th scope="row">${rowName}</th>${values.map(value=>`<td${numeric ? ' class="num"' : ""}>${value}</td>`).join("")}</tr>`;
}

function numberCell(value, places=3) {
  const precision = Number.isFinite(value) ? ` title="${value}"` : "";
  return `<span class="metric-main"${precision}>${fmt(value,places)}</span>`;
}

function metricCell(stats, {delta=false}={}) {
  const places = delta ? decisionPlaces : 3;
  const [lo,hi] = hasInterval(stats.ci95) ? stats.ci95 : [];
  const direction = delta && hasInterval(stats.ci95) && Number.isFinite(stats.value)
    ? (hi<0 ? "favourable" : lo>0 ? "unfavourable" : "") : "";
  const value = delta ? signed(stats.value,places) : fmt(stats.value,places);
  return `<span class="metric-main ${direction}"${Number.isFinite(stats.value) ? ` title="${stats.value}"` : ""}>${value}</span>
    <small class="interval" aria-label="95% interval ${esc(ciText(stats.ci95,places))}">${ciText(stats.ci95,places)}</small>`;
}

function properties(pairs) {
  return `<dl class="properties">${pairs.map(([label,value,numeric])=>`<dt>${esc(label)}</dt>
    <dd${numeric?' class="param"':""}>${esc(value)}</dd>`).join("")}</dl>`;
}

function pngURI(uri) {
  return typeof uri === "string" && /^data:image\/png;base64,[a-z0-9+/=]+$/i.test(uri);
}

function sourceDimensions(uri) {
  try {
    const raw = atob(uri.split(",")[1].slice(0,36));
    const width = (raw.charCodeAt(16)<<24)+(raw.charCodeAt(17)<<16)+(raw.charCodeAt(18)<<8)+raw.charCodeAt(19);
    const height = (raw.charCodeAt(20)<<24)+(raw.charCodeAt(21)<<16)+(raw.charCodeAt(22)<<8)+raw.charCodeAt(23);
    return width>0 && height>0 ? `${width} × ${height} px` : "Saved grayscale image";
  } catch {
    return "Saved grayscale image";
  }
}

function intensityPlot(run, id, metric, label, height) {
  const series = Object.keys(run.methods).map(key=>getTrace(run,key,familyRows(run,key).map(row=>{
    const value = row.metrics[metric];
    return {x:row.level,y:value.value,ci:value.ci95};
  })));
  return chart({id,title:label,series,width:1190,height,xLabel:"Transform intensity",yLabel:metric==="auroc"?"AUROC":"Brier score",
    xTicks:run.config.levels,active:state.level,severity:true,scale:state.scales[id] ?? "auto",
    caption:"Shading shows the focused method’s pointwise 95% interval. The source interval is marked at the selected intensity."
  });
}

function renderShifts(run) {
  const current = selected(run);
  const clean = scenario(run,0);
  const reference = run.images[clean[0].scenario]?.[state.caseIndex];
  const image = run.images[current.scenario]?.[state.caseIndex];
  const paired = run.cases.length > 0 && [reference,image].every(pngURI);
  const caseId = run.cases[state.caseIndex];
  const family = run.shifts[state.family];
  const controls = run.cases.length ? selectControl("caseIndex","Case",run.cases.map((key,i)=>[i,`Test row ${key}`]),state.caseIndex) : "";
  const viewControl = paired ? `<div class="view-control" aria-label="Paired image display">
    <button type="button" data-zoom="1" data-focus="zoom-1" aria-pressed="${state.zoom===1}">Fit</button>
    <button type="button" data-zoom="2" data-focus="zoom-2" aria-pressed="${state.zoom===2}">2×</button>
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
  const stage = paired ? `<div class="image-stage" data-zoom="${state.zoom}" aria-label="Paired image plates">
    ${plate("Clean reference",reference,`Test row ${caseId} · ${sourceDimensions(reference)}`,"clean-plate")}
    ${plate(state.level===0 ? "Identity transform" : family.name,image,`${state.level===0 ? "Clean" : `Intensity ${fmt(state.level,2)}`} · ${state.zoom===2?"2× inspection":"Fit"}`,"shifted-plate")}
    </div><p class="caption plate-notes">${esc(run.dataset.attribution || "Synthetic stripe phantom · held-out simulated patient.")}${attribution}</p>`
    : `<div class="notice"><strong>${run.cases.length ? "Paired images unavailable for this condition." : "Image examples omitted at export."}</strong>
       <p>The measured cohort AUROC values remain available.</p></div>`;
  const scores = scenario(run).map(row=>{
    const before = clean.find(ref=>ref.method===row.method);
    const data = paired ? [before.example_predictions[state.caseIndex],row.example_predictions[state.caseIndex]]
      : [before.metrics.auroc.value,row.metrics.auroc.value];
    return dataRow(run.methods[row.method],data.map(value=>numberCell(value,paired ? 4 : 3)),
      {method:row.method,selectable:true,active:row.method===state.method});
  });
  const comparisonTitle = paired ? "Positive-class scores" : "Cohort discrimination";
  const cols = [["Method",false],[paired ? "Clean score" : "Clean AUROC",true],[paired ? "Shifted score" : "Shifted AUROC",true]];
  const transform = `<section class="transform"><h2>Applied transform</h2>
      <p class="caption">${esc(state.level===0 ? "Matched clean input." : family.description)}</p>
      <dl class="transform-fields">${params.map(([label,value])=>`<div><dt>${esc(label)}</dt><dd>${esc(value)}</dd></div>`).join("")}</dl></section>`;
  const scoresPanel = `<section><div class="table-heading"><h2>${comparisonTitle}</h2></div>
      ${table(cols,scores,{label:comparisonTitle,dense:true})}</section>`;
  const inspection = paired
    ? `<div class="shift-plate-layout"><section aria-label="Paired image inspection">${stage}</section>
        <aside class="reading-column">${transform}${scoresPanel}</aside></div>`
    : `<section class="aggregate-note">${stage}</section>
        <div class="aggregate-layout">${transform}${scoresPanel}</div>`;
  return `${heading("Technical shifts",`${run.dataset.name} · ${run.dataset.evidence}`,familyControl(run))}
    <div class="local-band"><div class="plate-controls">${controls}${stations(run)}${viewControl}</div></div>
    ${inspection}<section class="analysis-section">${intensityPlot(run,"task-auroc","auroc","Task discrimination by intensity",218)}</section>`;
}

function renderRepresentations(run) {
  const chosen = selected(run);
  const cols = [["Method",false],["Linear probe AUROC",true],["RBF probe AUROC",true],["Feature RMS",true],["Δ Brier / 95% CI",true]];
  const rows = scenario(run).map(row=>dataRow(run.methods[row.method],[
    numberCell(row.nuisance?.linear),numberCell(row.nuisance?.rbf),numberCell(row.distortion_rms,4),
    metricCell(row.metrics.delta_brier,{delta:true}),
  ],{method:row.method,selectable:true,active:row.method===state.method}));
  const traceRows = familyRows(run,state.method);
  const probes = [["linear","Linear probe","circle",""],["rbf","RBF probe","open","2 4"]].map(([key,name,mark,dash])=>({
    id:key,name,mark,dash,color:(methodMarks[state.method] ?? methodMarks.source).color,selected:true,
    points:traceRows.map(row=>({x:row.level,y:row.nuisance?.[key]})),
  }));
  const methodNote = state.method==="entropy"
    ? "Nuisance probes are undefined for MEMO (linear head)."
    : state.level===0 ? "Nuisance probes are undefined at the clean station. Shifted stations remain visible." : "";
  return `${heading("Representations",`${run.dataset.name} · ${countText(chosen.support.rows)} paired observations`,familyControl(run)+stations(run))}
    <section><div class="table-heading"><h2>Method comparison</h2>
      <p class="caption">Δ Brier uses the frozen source at the same intensity. Intervals are pointwise.</p></div>
      ${table(cols,rows,{label:"Representation method comparison"})}
      ${methodNote ? `<p class="caption table-context">${esc(methodNote)}</p>` : ""}</section>
    <section class="analysis-section probe-composition">
      ${chart({id:"probe",title:"Nuisance decodability",series:probes,width:800,height:220,xLabel:"Transform intensity",yLabel:"Probe AUROC",
        xTicks:run.config.levels,severity:true,active:state.level,reference:.5,unavailable:methodNote || "No measured nuisance results.",
        caption:`${run.methods[state.method]} · linear and RBF probes on held-out clean and shifted representations.`})}
      <aside class="plot-note"><h3>Reading the probes</h3><p><em>0.50</em> is the chance reference. Probe AUROC measures decodability under each fitted probe.</p>
        <p>Feature RMS uses the source representation’s units. Zero on the intensity control selects the clean performance comparison.</p></aside>
    </section>
    <section class="analysis-section">${intensityPlot(run,"task-brier","brier","Brier by intensity",195)}</section>`;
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
  const cols = [["Method",false],["AUROC / 95% CI",true],["Brier / 95% CI",true],["Confidence ECE",true],["Evaluated / positive",true]];
  const rows = scenario(run).map(row=>dataRow(run.methods[row.method],[
    metricCell(row.metrics.auroc),metricCell(row.metrics.brier),numberCell(row.ece),
    `${countText(row.support.rows)} / ${countText(row.support.positives)}`,
  ],{active:row.method===state.method}));
  const monitor = run.monitor ? disclosure("monitor","Controlled monitoring evaluation",
    `<p class="caption">${esc(run.monitor.protocol)}</p>`+table(
      [["Mean step offset (SD)",true],["False alert windows",true],["Detected streams",true],["Median delay (windows)",true]],
      run.monitor.results.map(row=>dataRow(fmt(row.mean_offset_sd,1),[
        `${countText(row.false_alert_windows)} / ${countText(row.null_windows)}`,
        row.post_change_alert_streams==null ? "Undefined" : `${countText(row.post_change_alert_streams)} / ${countText(row.streams)}`,
        fmt(row.median_detection_delay_windows,1),
      ])), {label:"Controlled monitoring results"})) : "";
  return `${heading("Reliability",`${run.dataset.name} · ${run.dataset.evidence}`,familyControl(run)+stations(run)+methodControl(run))}
    <div class="reliability-composition">
      <section aria-label="Calibration evidence">
      ${chart({id:"calibration",title:"Confidence calibration",series:calibration,width:690,height:333,
        xLabel:"Predicted confidence (proportion)",yLabel:"Observed accuracy (proportion)",
        xTicks:[.50,.60,.70,.80,.90,1],identity:true,caption:"Marker size reflects the number of observations in each confidence bin."})}
      <aside class="plot-note"><h3>Confidence and uncertainty</h3><p>Confidence is max(p, 1−p) with a 0.5 classification threshold.
        The selected method’s mean predictive entropy is <span class="mono">${fmt(chosen.predictive_entropy_mean)} nats</span>.</p>
        <p class="caption">View sensitivity describes dispersion over fixed translations. It measures sensitivity to those views.</p></aside>
      </section>
      <div class="reliability-diagnostics">
      ${chart({id:"risk",title:"Risk–coverage",series:risk,width:510,height:176,xLabel:"Coverage (proportion)",yLabel:"Error rate (proportion)",
        fullCoverage:true,caption:"The right-hand reference marks full coverage."})}
      ${chart({id:"sensitivity",title:"View sensitivity",series:[histogram],width:510,height:164,
        xLabel:"Probability SD over five translations",yLabel:"Observations",xTicks:[0,.10,.20,.30,.40,.50],histogram:true,
        caption:run.methods[state.method]})}</div>
    </div><section class="analysis-section"><div class="table-heading"><h2>Held-out performance</h2>
      <p class="caption">Paired 95% intervals resample by ${esc(run.dataset.unit)} (${countText(chosen.support.clusters)} units).</p></div>
      ${table(cols,rows,{label:"Held-out performance"})}</section>
    <section class="analysis-section scope"><h2>Reliability scope</h2>
      <ul class="scope-list">${run.dataset.limitations.map(item=>`<li>${esc(item)}</li>`).join("")}</ul>${monitor}</section>`;
}

function runName(run) {
  return `${run.dataset.name} · ${run.id.slice(-6)}`;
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
    ? run.artifacts.filter(name=>/^[a-z0-9][a-z0-9_.-]*$/i.test(name)).map(name=>
      `<li><a href="${esc(name)}" download target="_blank" rel="noopener">${esc(name)}</a></li>`).join("") : "";
  const pre = value=>`<pre>${esc(JSON.stringify(value,null,2))}</pre>`;
  return `<div class="run-details"><section><h3>Run provenance</h3>${properties(scope)}</section>
    <section><h3>Cohorts</h3>${table([["Split",false],["Observations",true],["Positive",true],["Clusters",true]],cohortRows,{label:"Cohorts"})}
      <p class="caption table-context">${esc(run.preprocessing)}</p></section></div>
    <section class="analysis-section"><h2>Experiment artifacts</h2>
      <button type="button" data-download-json data-focus="download-json">Download experiment JSON</button>
      ${assets ? `<ul class="artifact-links">${assets}</ul>` : '<p class="caption table-context">Bundle-local files are available from the embedded experiment’s own export.</p>'}
      ${disclosure("config","Resolved configuration",pre(run.config))}
      ${disclosure("fingerprints","Dataset and code fingerprints",pre({dataset:run.dataset,cohorts:run.cohorts,code:run.code}))}</section>`;
}

function renderExperiments(run) {
  const choices = [...experiments.values()].filter(candidate=>candidate.id!==run.id);
  const comparison = experiments.get(state.comparison);
  const compareControl = selectControl("comparison","Compare with",
    [["","Select experiment"],...choices.map(candidate=>[candidate.id,runName(candidate)])],state.comparison,!choices.length);
  const activeControl = selectControl("recordRun","Active record",[...experiments.values()].map(candidate=>[candidate.id,runName(candidate)]),run.id);
  const list = [...experiments.values()].map(candidate=>`<li>
    <button type="button" class="run-entry" data-run="${esc(candidate.id)}" data-focus="run-${esc(candidate.id)}"
      aria-current="${candidate.id===run.id ? "true" : "false"}">
      <span>${esc(candidate.dataset.name)}</span><span>${esc(candidate.dataset.evidence)}</span>
      <span><span class="mono" style="display:inline">${esc(candidate.id.slice(-6))}</span> · ${countText(candidate.cohorts.test.rows)} observations</span>
    </button></li>`).join("");
  let comparisonBody = "";
  if (!comparison) {
    comparisonBody = `<p class="notice">${choices.length ? "Choose a comparison experiment." : "Import another experiment JSON to compare."}</p>`;
  } else if (comparison.compatibility !== run.compatibility) {
    comparisonBody = `<section class="notice warning"><strong>Comparison unavailable</strong>
      <p>${esc(run.dataset.name)} and ${esc(comparison.dataset.name)} have different evaluation compatibility keys. Their provenance remains available.</p>
      ${properties([["Active key",run.compatibility,true],["Comparison key",comparison.compatibility,true]])}</section>`;
  } else {
    const rows = familyRows(run,state.method).map(row=>{
      const matched = comparison.rows.find(entry=>entry.key===row.key);
      const a = row.metrics.brier.value;
      const b = matched?.metrics.brier.value;
      return dataRow(levelText(row.level),[numberCell(a),numberCell(b),signed(Number.isFinite(a) && Number.isFinite(b) ? b-a : null)]);
    });
    comparisonBody = `<section><div class="table-heading"><h2>Brier comparison by intensity</h2>
      <p class="caption">Compatible runs · ${esc(run.shifts[state.family].name)} · ${esc(run.methods[state.method])}</p></div>
      ${table([["Intensity",false],[`Active · ${run.id.slice(-6)}`,true],[`Comparison · ${comparison.id.slice(-6)}`,true],["Δ Brier",true]],rows,
        {label:"Compatible run Brier scores"})}<p class="caption table-context">Δ Brier is comparison minus active. Differences are aggregate.</p></section>`;
  }
  if (comparison) {
    const keys = [...new Set([...Object.keys(run.config),...Object.keys(comparison.config)])];
    const diffs = keys.filter(key=>JSON.stringify(run.config[key])!==JSON.stringify(comparison.config[key]));
    if (diffs.length) comparisonBody += disclosure("differences","Configuration differences",table(
      [["Setting",false],["Active",false],["Comparison",false]],
      diffs.map(key=>dataRow(key,[run.config[key],comparison.config[key]].map(value=>
        `<span class="mono">${esc(value===undefined ? "Unavailable" : JSON.stringify(value))}</span>`),{numeric:false})),
      {label:"Experiment configuration differences"}));
  }
  return `${heading("Experiments","Compare compatible runs and inspect provenance.",
    '<button type="button" data-import data-focus="import-record">Import JSON</button>')}
    <div class="experiment-composition"><aside class="catalogue"><h2>Run catalogue</h2><ul class="run-list">${list}</ul></aside>
    <section class="record" aria-label="Experiment record"><h2>${esc(run.dataset.name)}</h2>
      <p class="caption">${esc(run.dataset.evidence)} · ${countText(run.cohorts.test.rows)} held-out observations</p>
      <div class="record-controls control-cluster">${activeControl}${compareControl}${comparison?.compatibility===run.compatibility ? familyControl(run)+methodControl(run) : ""}</div>
      ${comparisonBody}${runRecord(run)}</section></div>`;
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
  if (run.monitor && (!Array.isArray(run.monitor.results) || !run.monitor.results.every(row=>row && typeof row==="object"))) return false;
  return families.every(family=>run.shifts[family] && run.config.levels.every(level=>methods.every(method=>
    run.rows.some(row=>row?.shift===family && row.level===level && row.method===method
      && row.metrics?.brier && row.metrics.auroc && row.metrics.delta_brier && row.support && row.parameters
      && Array.isArray(row.example_predictions) && Array.isArray(row.calibration?.confidence)
      && Array.isArray(row.calibration.accuracy) && Array.isArray(row.calibration.count)
      && Array.isArray(row.risk?.coverage) && Array.isArray(row.risk.risk)
      && Array.isArray(row.view_sensitivity?.count) && Array.isArray(row.view_sensitivity.edges)))));
}

function paintFeedback() {
  feedback.hidden = !state.reading && !state.notices.length;
  feedback.innerHTML = state.reading ? '<p class="notice">Reading local JSON…</p>'
    : state.notices.map(({message,error})=>`<p class="notice ${error ? "error" : ""}">${esc(message)}</p>`).join("");
  document.querySelectorAll("[data-import]").forEach(button=>{
    button.disabled=state.reading;
    if (state.reading) button.setAttribute("aria-busy","true");
    else button.removeAttribute("aria-busy");
  });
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
  document.querySelectorAll(".folio nav a").forEach(link=>{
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
  document.title = `${root.querySelector("h1").textContent} · PhysTTA-CXR`;
  applyPan();
  paintFeedback();
  root.querySelectorAll("[data-table-wrap]").forEach(wrapper=>{
    if (wrapper.scrollWidth>wrapper.clientWidth) {
      wrapper.setAttribute("tabindex","0");
      wrapper.setAttribute("role","region");
    }
  });
  if (headingFocus) root.querySelector("h1").focus({preventScroll:true});
  else if (focus) focusNamed(focus);
}

function setRun(id, focus) {
  const previous = activeRun();
  const next = experiments.get(id);
  if (!next || previous.id===next.id) return;
  const caseId = previous.cases[state.caseIndex];
  const sameCohort = typeof previous.cohorts.test.fingerprint==="string" && previous.cohorts.test.fingerprint===next.cohorts.test.fingerprint;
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
  if (headingFocus) window.scrollTo(0,0);
}

function saveLocal(body, filename, type) {
  const url = URL.createObjectURL(new Blob([body],{type}));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}

document.querySelector(".skip-link").addEventListener("click",event=>{
  event.preventDefault();
  root.querySelector("h1").focus();
});

runSelect.addEventListener("change",event=>setRun(event.target.value,"active-run"));
window.addEventListener("hashchange",()=>navigate(true));

document.addEventListener("click",event=>{
  const trigger = event.target.closest("[data-import]");
  if (trigger && !state.reading) {
    fileInput.dataset.returnFocus=trigger.dataset.focus;
    fileInput.click();
  }
});

fileInput.addEventListener("change",async event=>{
  const files = [...event.target.files];
  if (!files.length || state.reading) return;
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
  announce(state.notices.map(item=>item.message).join(" "));
});

root.addEventListener("change",event=>{
  const el = event.target;
  const {control,scale,focus} = el.dataset;
  if (scale) {
    state.scales[scale]=el.value;
    render({focus});
  } else if (control==="recordRun") setRun(el.value,focus);
  else if (control) setCondition(control,["level","caseIndex"].includes(control) ? Number(el.value) : el.value,focus);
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
