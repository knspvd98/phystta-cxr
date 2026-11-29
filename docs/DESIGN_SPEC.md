# PhysTTA-CXR desktop workbench

The workbench keeps the paired radiographs beside their scores, the representation table beside its plots, and reliability diagnostics above the held-out table. The command bar stays anchored as researchers inspect analytical state and run provenance. A condition or method change updates the evidence in place.

## Shell and visual system

The 40 px command bar holds the four workspace tabs, a borderless experiment picker, and one Import JSON action. Analysis controls sit in a flush 36 px toolbar. Import progress and errors appear in one dismissible status line. The lower status bar identifies the active evidence tier and preserves the research-use limitation and publication link. Desktop overflow is contained within the workspace or experiment pane.

| Role | Value |
| --- | --- |
| Canvas, pane and hover | `#FFFFFF`, `#F7F7F7`, `#EFEFEF` |
| Selected row and structural rules | `#F2F2F2`, `#DFDFDF`, `#ECECEC` |
| Ink, secondary and muted | `#0D0D0D`, `#595959`, `#8C8C8C` |
| Optical well | `#0B0B0C` |
| Source, task-preserving and unprotected | `#737373` dashed, `#C82829` circle, `#1D5B9B` square |
| Matched random, LEACE and MEMO | `#7A49A5` diamond, `#C17D11` triangle, `#6B4423` cross with dash `10 4` |

The six method colors identify scientific series and their 6 px table markers. Explicit numeric deltas and inline error text can use `#166534` or `#B3261E`. Pane edges are square and flat. The selected tab has a dark underline, and selected segments use light text on dark ink. Active rows use neutral gray and 500 weight. Native form controls retain keyboard behavior and visible neutral focus.

IBM Plex Sans carries interface text and IBM Plex Mono carries values, identifiers, parameters and axes. Both use 400 and 500 weights from four bundled Latin WOFF2 files. Compact interface text is 12–13 px, secondary labels and ticks are 11 px, and pane headers are 13–15 px. SVGs embed the same font assets.

The command bar and divider layout draw on the arrangement of tracks and data panes in Instruments. The paired wells use the perimeter controls and isolated grayscale field of an imaging console. [Apple Instruments](https://developer.apple.com/tutorials/instruments/executing-work-asynchronously) · [OHIF viewport](https://docs.ohif.org/user-guide/viewer/viewport/)

## Workspace compositions

- **Technical shifts** places two square optical wells opposite the selected-case score table and transform parameters. A 16 px surround isolates each image. Case and severity change the saved plates and scores. Fit, 2×, linked panning and Reset affect display only. The table shows Shifted − Clean at four decimal places. The full-width AUROC plot sits directly below the paired view with a six-series key in the pane header. Aggregate-only exports retain cohort comparisons, transform settings and the plot.
- **Representations** uses a 46/54 split. The compact method table and paired Brier intervals sit on the left. The right pane keeps Nuisance decodability and Brier by intensity in view together. A method change updates the probe and highlights its Brier curve and interval. A dash and one local note explain missing probe values. The 0.50 chance annotation is drawn in the plot. The MEMO empty state reserves the same figure height as measured probes.
- **Reliability** places a 32 px telemetry strip immediately below the toolbar. It reports the method's entropy, ECE and support once. Calibration occupies the left pane, with risk–coverage and view sensitivity on the right. The held-out table supplies paired intervals and selects the toolbar method on click or keyboard activation. Tooltips use a two-column key-value grid. Methodology and CPU-only monitoring start collapsed.
- **Experiments** has a run catalogue and a separately scrolling record pane. Comparisons require an exact evaluation-key match. The incompatibility state shows both keys and keeps provenance accessible. Long hashes show their start and end on one line, expose the full value, and offer Copy. Configurations and fingerprints are inspectable as indented key-value rows. The downloadable experiment JSON preserves the complete artifact.

## Figure and provenance rules

Calibration and risk–coverage use a fixed 0–1 domain. Probe AUROC includes 0.50. Task AUROC and Brier Auto domains include visible values and intervals and round out to 0.05 or 0.10 ticks. Both have a 0–1 option and state when the axis starts above zero. Hover and keyboard focus report actual saved points and intervals. Export SVG uses a borderless pane action.

The portable viewer embeds the frozen experiment JSON and requests no network assets. The values, scientific methods, compatibility contract and release artifacts are preserved. Verification uses the public PneumoniaMNIST run, CPU engineering fixtures, and distinct test fixtures for missing and malformed inputs.
