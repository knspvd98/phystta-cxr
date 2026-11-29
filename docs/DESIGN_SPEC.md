# PhysTTA-CXR redesign specification

**Approved for Phase 2 · Four approved revisions included**

Audit baseline `54c5cc2` on `research/phystta-workbench`

## Decision

**Option A · Clinical Monograph.** The workbench should read like an interactive study monograph with a dedicated optical well for paired radiographs. Three of the four workspaces are primarily quantitative. Researchers compare saved benchmark conditions, inspect probe and reliability measurements, and verify provenance. The image workspace needs its own strong visual hierarchy and dark surround. An all-dark console would apply that treatment to plots and tables where it provides little benefit. An instrument-panel design would give too much prominence to controls for a fixed set of exported conditions.

Use one compact folio header with the four workspace links, the active experiment and **Import JSON**. Use a 48 px header at desktop widths, with a thin rule and one forest underline under the active workspace. Each workspace begins at its analytic content, with its own heading and controls beside the material they update. Preserve the original publication link and the research-use statement in the footer. Motion is limited to a 100 ms control-state transition and optional 120 ms disclosure transition. Both respect reduced motion. Images and curves update directly with the selection.

## Audit of the current workflows

I inspected the rendered workbench and its browser code and checked the embedded artifact fields. The released PneumoniaMNIST run has six image examples and 621 held-out observations. The CPU fixture has 144 test rows in 72 simulated patient clusters and includes a controlled monitoring evaluation. I changed severity and case in the live image view, visited all four workspaces, and imported and compared the released CPU runs. The live comparison accepted the preservation ablation and rejected the cross-dataset pair.

| Research task | Current behavior and evidence | Redesign consequence |
| --- | --- | --- |
| Choose an experiment and establish scope | The global run selector and local JSON import serve all four views. The rail shows the evidence tier, run ID and test count. | Put run switching and import in the folio header. Put evidence tier and evaluated sample unit where each view uses them. Distinguish a CPU verification fixture from bounded real-data evaluation in text. |
| Compare a clean and transformed case | Family and severity choose exported pixels. Changing severity leaves the clean plate fixed. Selecting another case updates both plates and each method's score. The transform inspector reports applied settings. Real examples carry attribution. | Make the paired plates the first visual element. Group case, severity and display controls with the plates. Pair the acquisition settings and scores in one adjacent reading column. |
| Compare methods and severity response | Six methods share the scenario grid. The image view includes AUROC by intensity. The representation view compares linear and RBF probe AUROC, feature RMS edit, and paired Brier difference. | Use chart selection and method rows to set the current condition. Keep data-dependent context next to the table or figure. Surface the paired interval already stored in the artifact. |
| Inspect clean preservation and missing probe results | Severity zero provides the clean comparison. Its shift-decoding probes are undefined, as are probe results for MEMO (linear head). | Give the clean reference a named severity station. Use an explicit explanation for undefined probes and keep the rest of the row usable. |
| Assess reliability | Confidence calibration includes bin counts. Risk–coverage contains empirical points. View sensitivity records a histogram over translated inputs. Held-out AUROC and Brier have intervals. The CPU run also has a monitoring table. | Give calibration the largest figure, keep risk and view sensitivity adjacent, and place the audit table underneath. Retain the meanings of predictive entropy, view sensitivity and controlled monitoring. |
| Check compatibility and audit provenance | Experiment comparison checks the saved compatibility key before computing cross-run Brier differences. It also exposes configuration changes, cohort counts, fingerprints and available artifacts. | Use a run catalogue and a selected-run record. Put the compatibility decision beside the comparison target, above any numeric differences. Preserve provenance access in all pairing states. |
| Export evidence | Current exports include interactive figures as SVG, experiment JSON, and bundle-local reports, arrays and vector PDFs. | Put SVG beside the figure title. List artifact actions in the experiment record. Keep every download attributable to the run and condition that generated it. |

The current navigation rail, masthead, introductory heading and separate filter band consume a large part of the viewport before the researcher reaches a plate or figure. The representation, reliability and provenance views also reuse equal-width panels despite different evidence hierarchies. Curves rely on a legend below the plot and omit stored intervals from severity figures. Case images abut at the centre, leaving little optical separation. Those are composition and information-design defects.

The existing archive is the authority for displayable evidence. It supplies grayscale PNG examples, scalar scores, aggregate curves and measurements. It supplies no spatial attributions, masks, uncertainty maps, original DICOM pixel values or scanner calibration for these runs. The redesign continues to display the saved PNGs and existing artifact measurements. Native MIMIC and external results continue to use their native reporting path.

## Browser references

| Reference inspected | Structural mechanic adopted |
| --- | --- |
| Distill's marginalization and conditioning figure | The central plot and subordinate traces form one comparison with in-place quantity labels and a caption immediately below. Group related marks into a scientific figure with one reading order. Place selected-condition annotations within the figure and keep interpretation close to the marks. [Distill figure](https://distill.pub/2019/visual-exploration-gaussian-processes/#MargCond) |
| OHIF's documented viewer viewport | The grayscale anatomy sits on a black field. Series metadata and display controls occupy the perimeter. Apply the same isolation to the two PhysTTA plates, with matching display geometry and labels in the bezel. [OHIF viewport](https://docs.ohif.org/user-guide/viewer/viewport/) |
| Observable Plot's rendered line examples | The y grid carries the scale while exterior plot framing stays quiet. Use only horizontal quantitative gridlines, with reference and selected-condition rules drawn for identifiable analytical purposes. [Observable Plot](https://observablehq.github.io/plot/marks/line) |
| Braun T3 in MoMA's collection | The operational scale and its selector are physically adjacent. Put the five severity stations on a single ruled control beside the paired image stage. Group controls by the evidence they change. [MoMA collection](https://www.moma.org/collection/works/4134) |

## Locked tokens

| Role | Value | Use |
| --- | --- | --- |
| Archival canvas | `#F6F4EF` | Page field and folio |
| Figure and table sheet | `#FDFCFA` | Flat reading surfaces and SVG export background |
| Control strip | `#ECE8DF` | Local groups of controls and subtle hover surface |
| Main hairline | `#D5CFC4` | Section divisions and table rules |
| Secondary hairline | `#E6E1D7` | Chart grid and secondary divisions |
| Primary ink | `#181816` | Titles, body, values and plotted labels |
| Secondary ink | `#57534B` | Labels, captions, units, intervals and non-colour status text |
| Muted ink | `#847F75` | Graphic guides and disabled ornament. Use secondary ink for informative small text |
| Optical well | `#0D0F11` | Surround for every grayscale image |
| Optical frame | `#25292E` | Bezel and seam around paired plates |
| Optical HUD | `#B6BDC6` | Case identifier, source size and display magnification |
| Interactive accent | `#1B4D3E` | Focus, active links and selection only |
| Accent hover and tint | `#143B2F`, `#E6EFEA` | Action hover, selected station or method row |
| Improved | `#1E6B4B` | An explicitly defined favourable metric direction |
| Degraded and error | `#B3261E` | An explicitly defined unfavourable direction or a failed operation |
| Caution | `#A86416` | Caution mark and rule. Accompany it with secondary-ink text |
| Unavailable | `#57534B` | The words “Undefined” or “Unavailable”, with a reason |

Spacing uses `4 / 8 / 12 / 16 / 24 / 32 / 48 px`. Use 32 px desktop side margins at 1440 and 28 px at 1280, a 24 px composition gutter, and an 8 px gap within a control group. Controls and optical wells have a maximum 2 px radius. Sheet sections have square edges. Shadows are 0 px. A normal control is at least 34 px high. Keyboard focus uses a 2 px forest outline with a 2 px offset. Active states also have an underline, check mark, or selected label.

### Typography

Google Fonts source for the locked faces and weights

```css
@import url("https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500&family=Newsreader:ital,wght@0,400..500;1,400&display=swap");
```

Bundle six Latin-subset WOFF2 files and their licenses. Newsreader upright 400–500 shares one variable file, Newsreader italic 400 uses one file, and each Plex family uses separate 400 and 500 files. Bundle them with the export template so the portable HTML can render offline. The import above specifies the font source for authoring. An exported experiment should make zero third-party font requests. Use Georgia for missing Newsreader, system sans for Plex Sans, and the system monospace for Plex Mono.

| Element | Face | Size / line-height | Weight |
| --- | --- | --- | --- |
| Folio wordmark | Newsreader | 22 / 24 px | 500 |
| Workspace heading | Newsreader | 32 / 36 px | 500 |
| Figure and table titles | Newsreader | 22 / 26 px | 500 |
| Subordinate heading | Newsreader | 18 / 22 px | 500 |
| Body and table text labels | IBM Plex Sans | 14 / 21 px | 400 |
| Navigation and control values | IBM Plex Sans | 13 / 18 px | 500 |
| Control labels and column heads | IBM Plex Sans | 12 / 16 px | 500 |
| Captions and static annotations | IBM Plex Sans | 12 / 18 px | 400 |
| Figure annotations where emphasis is needed | Newsreader italic | 14 / 18 px | 400 |
| Point estimates, case IDs and parameters | IBM Plex Mono | 13 / 18 px | 400 or 500 for an emphasized value |
| Axes, tooltips, interval lines and optical HUD | IBM Plex Mono | 11 / 16 px for axes and intervals, 12 / 17 px for tooltips and HUD | 400 |

Apply `font-variant-numeric: tabular-nums lining-nums` to all numeric content, including units, native control values, interval text, tooltips and exported figure labels. Use sentence case for labels and controls. Use text for navigation and metric titles. Any necessary viewport or download icon uses a 16 px frame and a 1.5 px stroke with an accessible action name.

### Method marks

The released workbench has six methods. The first five colours come from Option A. Chart-only Espresso distinguishes the sixth method. It has 8.27:1 contrast on the figure sheet. Keep the complete names in tables, accessible names and exports.

| Method | Stroke colour | Line and point |
| --- | --- | --- |
| Frozen source | `#78756E` | Dash `6 4`, open circle |
| Soft task-preserving | `#B8332A` | Solid, filled circle |
| Unprotected projection | `#255C99` | Solid, square |
| Matched random | `#8A5A9E` | Dash `2 4`, diamond |
| LEACE | `#C27D16` | Dash `8 3 2 3`, triangle |
| MEMO (linear head) | `#6B4423` (Espresso) | Dash `10 4`, cross |

The stroke identifies the method. Use primary ink for text labels, including amber and source series labels. Every series stroke reaches a 3:1 contrast ratio on the figure sheet. Probe family and other within-method encodings use filled versus open marks or solid versus dotted lines. The forest accent stays in interface chrome.

## Composition blueprints

The widths below describe the desktop content area after the shared folio. At 1280 the compositions keep their reading order and priority. Independent groups wrap within their own area when needed.

### Technical shifts · Paired plates

```text
Technical shifts                         Family [Horizontal blur ▾]
Case [▾]  Intensity   Clean   .25   .50   .75   1.00   [Fit / 2×] [Reset]
┌─ Optical well · flexible, about two thirds ─┐  Transform · about one third
│ Clean reference      │ Shifted               │  Applied settings and units
│ [same scale, same    │ same image, same      │  Positive-class scores
│  neutral surround]   │ display position]     │  Method          Clean   Shifted
└──────────────────────┴───────────────────────┘  six compact rows
Attribution · source dimensions · selected case
Task discrimination by intensity · full-width trace with selected station and Export SVG
```

The seam is a 12 px optically neutral gutter. The paired plate viewport is 280–340 px at Fit across 1280×800 and 1440×900, including the bezel. Align the adjacent transform and score table with the plate so the intensity figure begins directly below the comparison. The labels, case identifier and display scale sit at the bezel. Fit and 2× magnification change both plates together, anchored at the same centre. At 2×, dragging within either plate or pressing arrow keys on its focused viewport pans both using the same image coordinates. Reset restores fit and centring. Use nearest-neighbour scaling for the low-resolution benchmark at both zoom settings, with identical scaling for the two plates. Display controls affect only the view. Show “Image examples omitted at export” in place of the stage for aggregate-only runs. The score table then exposes the current clean and shifted AUROC values. A button in each method-name cell selects that method and marks its row without changing either image.

### Representations · Method table first

```text
Representations                        Family [▾]  Intensity [Clean · .25 · .50 · .75 · 1]
Method comparison · full-width booktabs
Method                    Linear AUROC   RBF AUROC   Feature RMS   Δ Brier / 95% CI
[Method rows select the focus method for the figures]
Thin break
Nuisance decodability · wide single figure       Reading note · narrow text
[selected method: linear and RBF across severity] [chance reference; observed support]
Brier response · horizontal figure with a shallower plot and its own method legend
```

Method-name buttons select the focused method and retain table semantics. Here and in Technical shifts, selectable rows use a small radio indicator and pointer hover. The active row has a 2 px `#1B4D3E` left rule and `#E6EFEA` tint. The selected method and frozen-source task effects stay in view while the probes show their separate responses. Represent the clean and MEMO nuisance entries as undefined with the relevant reason. Brier difference uses the frozen source at the same intensity. The note beside the probe figure identifies the 0.50 chance level and says that linear decodability describes the tested probe family.

### Reliability · One primary figure and two diagnostics

```text
Reliability                           Family [▾]  Intensity [stations]  Method [▾]
┌─ Confidence calibration · about 58% ─┐  Risk–coverage · about 42%
│ large plot with identity reference   │  compact plot with its own scales
│ bin observations and exact tooltip   │  View sensitivity · second short figure
└─────────────────────────────────────┘
Held-out performance · full-width table · row count / positives / resampling units
Scope and definitions · expandable controlled monitoring results when available
```

Put the plot context next to the metric names. Use “Probability SD over five translations” for the histogram. Present predictive entropy as a value in nats in the reading note. The methods compared in the primary and risk figures are the frozen source and the selected method. One trace suffices when the source is selected.

### Experiments · Run catalogue and record

```text
Experiments                                                       [Import JSON]
┌─ Run catalogue · 264 px ─┐  Run record · remaining width
│ dataset, evidence tier   │  Active / comparison selectors and compatibility outcome
│ run suffix, observations │  Brier comparison across intensities, when compatible
│ [selected run]           │  Configuration differences with Active / Comparison columns
└──────────────────────────┘  Cohorts and lineage in the same reading column
                              Download JSON · available local artifacts · expandable fingerprints
```

A single run opens its provenance record. A compatible pair displays the current family and method above the cross-run table. The record labels `Δ Brier` as comparison minus active and notes the use of aggregate differences. An incompatible pair displays its metadata and the mismatch warning in place of metric differences. Name the specific differences only when visible metadata supports them. An opaque key mismatch alone establishes incompatibility. Imported JSON exposes its own downloadable record. Relative artifact links stay scoped to the embedded run's own bundle.

## Figures and tables

### Figures

- Figure sheets are flat with no outline. Use `0.75 px` horizontal gridlines on the primary quantitative axis. A `1 px` reference rule uses secondary ink at 65% opacity and dash `4 4`. The selected severity guide uses a 1 px secondary-ink hairline with a labelled station, with extra emphasis on the selected point.
- Draw the selected method at 2.25 px, the source at 1.75 px and other traces at 1.5 px. The selected weight takes precedence when the source is selected. Point marks are 5 px across, rising to 7 px for the selected sample point. Keep full opacity for figure strokes. Calibrated bin marks use observed count, with radius `2.5 + 2.5 × sqrt(bin count / largest displayed bin count)` px and the exact count in the tooltip.
- Use endpoint labels for up to three non-colliding traces, with at least 16 px between label baselines. Otherwise use a compact line-and-mark legend beside the title, with at most three entries per line. Six-method plots always use the compact legend. Use a 6 px label offset from the last mark and save sufficient plot margin to fit the longest label.
- The severity x-axis uses the ordered artifact levels, ordinarily `0.00 / 0.25 / 0.50 / 0.75 / 1.00`, with “Clean” at zero. Calibration and risk–coverage keep a fixed 0–1 y-axis with 0.25 steps. Calibration x-axis uses 0.50–1.00 at 0.10 steps. Probe AUROC keeps 0.50 in view. For task AUROC and Brier by intensity, Auto fits the visible values and intervals to an outward-padded 0.05 or 0.10 tick grid. The figure states the y-range, including a non-zero start, and provides a compact Auto / 0–1 control. Add “proportion” to probability, accuracy, risk and coverage axis labels. Risks and accuracies use the actual saved coordinates. Bin sensitivity uses the saved 0–0.50 probability SD edges, with integer counts and four or five count ticks.
- Reference marks include the 0.50 chance line for probe AUROC, the identity line for confidence calibration, and a zero line for any signed-difference plot. In risk–coverage, identify full coverage at the saved endpoint. Keep unknown bins and invalid points out of rendered traces and break any line over an undefined position.
- Use the stored 95% interval for AUROC and Brier by severity. Show a 12% opacity band for the focused series and a 1 px capped interval for the source at the selected station when a different series is focused. Treat them as pointwise intervals. Calibration, risk–coverage, nuisance probes and view-sensitivity data in these artifacts supply no pointwise interval. Their marks display observed values and counts where available. Keep across-run aggregate differences separate from within-run paired estimates.
- Tooltips show the method, exact saved condition, value, unit, count when supplied and interval when supplied. Focus reveals the same detail as hover, arrow keys move among plotted conditions, and touch selects a point. On severity traces only, activating a plotted station also sets the shared condition. SVG includes the title, axes, ticks, series keys, saved marks and run/scenario context.

### Tables

- Use horizontal rules only. A 1 px main rule opens and closes the table. One 1 px secondary rule underlines the column headers and divides real row groups. There are no vertical dividers or alternating fills. Headers and rows use 8–10 px vertical padding, 12 px column gaps and a larger gap before the first estimate column.
- Left-align names and text, and right-align numeric headings and values. Show absolute scores to three decimals, image prediction scores and feature RMS to four, and counts as integers. Use a tabular monospace column with reserved sign and decimal slots. Use Unicode minus and a leading plus for positive differences. Very small values that round to zero are available at full precision in the accessible value or detail view.
- Show confidence intervals on a second line in 11 px secondary ink. Use three decimals for ordinary absolute metrics and four for paired Brier differences and their endpoints. Align endpoints within the column with fixed-width character slots. Keep `[lower, upper]` intact at both desktop widths. Keep interval labels associated with their point estimates for assistive technology.
- Use 500 weight for a selected method or a supported directional result. Interpret a paired interval excluding zero in the metric's stated direction and label it as pointwise. Leave other rankings at regular weight. Explicit zero means zero, a missing result reads “Undefined,” and a missing file reads “Unavailable.”

## Interaction and state contract

- **Family and severity.** One shared condition persists when navigating between Technical shifts, Representations and Reliability. Experiments uses the family and method over all compatible levels. Represent severity as a labelled native radio group on the five available stations. Arrow keys traverse stations. Choosing one changes the shifted plate, applied parameter values, condition rows and plot marker together. Family changes use the existing level if present and then the closest available saved level. Ties choose the lower level.
- **Case and display.** A case change redraws both plates and the case score table together. A method change updates emphasis and score or plot selection. For a new run, keep the case only if its test cohort fingerprint and case ID match. Otherwise select the first available case and reset zoom. Preserve method and condition only where valid. Use run and export IDs as stable keys.
- **Navigation and focus.** The four workspaces have shareable hash locations, with browser Back and Forward restoring the selected workspace within the page. Maintain focused controls across derived updates. After a workspace link is activated, focus its heading for keyboard navigation. Use one polite status region for completed import and condition changes. Allow ordinary scrolling or a focusable horizontal overflow region when columns genuinely require it.
- **State treatment.** Hover uses the control strip colour or an underline. Active uses the forest rule or selected station. Focus is distinct from hover. Keep disabled controls in place with a plain reason, such as “Import another experiment to compare.” While reading local JSON, keep the current run visible, show “Reading local JSON…” and disable import re-entry. Show failed parsing, duplicates and incompatible protocols with specific inline outcomes and recovery actions. Missing images, plots, intervals and artifacts use compact textual states in the corresponding region. Retain provenance even when a comparison is unavailable.
- **Scientific fidelity.** Preserve the embedded artifact schema, dataset and run IDs, values, labels, code fingerprints, current validation rules, compatibility checks and artifact downloads. Never use synthetic fixtures as evidence for clinical performance. Change only the viewer and its presentation assets. The redesigned viewer consumes the existing JSON unchanged and preserves direct offline opening.

## Phase 2 acceptance after approval

Build the tokens, controls, table, figures and optical well first. Then assemble the four compositions. Inspect each workspace at **1440×900** and **1280×800** and capture these states at both sizes.

| Workspace | Required visual and interaction evidence |
| --- | --- |
| Technical shifts | Real paired plates; clean and maximum severity; case switch; fit and linked zoom; aggregate-only output with no image examples |
| Representations | Both probe families and paired Brier intervals; clean undefined state; MEMO nuisance unavailable; selected method and intensity reflected in figures |
| Reliability | Frozen-source and selected-method calibration and risk; source-only state; view-sensitivity figure; CPU monitoring section expanded |
| Experiments | Single run; reading/import state; compatible CPU preservation ablation; mismatched dataset; malformed and duplicate import; expanded provenance and a download |

Use the released PneumoniaMNIST and CPU artifacts for populated states. Use local copies of existing artifact inputs for unavailable and malformed states, and keep those fixtures out of the evidence bundles. Verify that mouse, keyboard and touch select the same condition, that SVG contains the labels and marks visible in the figure, and that both generated and imported records render without network access. Check displayed values and denominators against the unchanged JSON. Compare the artifact hashes before and after implementation.

Record each visual defect with viewport, workspace, state, screenshot and severity. Check for KPI cards, nested panels, decorative icons, pills, stock chart themes, leftover navigation chrome and repetitive layouts. Check label and interval clipping, decimal alignment, visual hierarchy, keyboard focus and radiograph contrast. Fix each material defect and recapture the affected state before closing Phase 2.
