# PhysTTA-CXR dark studio workbench

Carbon surfaces separate image inspection, method comparison and run provenance. Scientific series carry color and the interface keeps a consistent contrast hierarchy.

## Visual system

| Role | Value |
| --- | --- |
| Canvas and track | `#0A0B0D` |
| Panel and optical well | `#111316`, `#050607` |
| Popover and control | `#181B20`, `#1E2229` |
| Control hover and active segment | `#262B34`, `#242933` |
| Primary, secondary and muted ink | `#F2F4F7`, `#98A0AD`, `#646C79` |
| Source, task-preserving, unprotected | `#949BA6` dashed, `#F97066` circle, `#60A5FA` square |
| Matched random, LEACE, MEMO | `#C084FC` diamond, `#FBBF24` triangle, `#D99B66` cross with dash `10 4` |

The command bar is 48 px. Its recessed workspace switcher and each 28 px native selector use the same rounded control treatment. There is one 40 px workspace toolbar at desktop widths. Reliability places live telemetry in that toolbar. Panels use an 8 px radius and 8 px gutters, structural hairlines and a subtle inset top highlight. Focus outlines remain visible. Control and tooltip transitions honor reduced motion.

Inter carries interface text. JetBrains Mono carries numeric values, axes, identifiers and files. Both use 400 and 500 from two bundled Latin variable WOFF2 files. Axes use the muted value on structural marks and the higher-contrast secondary value for readable tick text. The SVG export embeds the same fonts and uses the same paper and trace colors. [Google Fonts CSS API](https://developers.google.com/fonts/docs/css2)

The shell uses layered navigation and consistently placed controls, and the research panes use the analytical layout of an instrument and run workspace. [Linear interface refresh](https://linear.app/now/behind-the-latest-design-refresh) · [Apple Instruments](https://developer.apple.com/tutorials/instruments/executing-work-asynchronously) · [Weights & Biases workspaces](https://github.com/wandb/wandb-workspaces)

## Workspace composition

- **Technical shifts** places matched square radiograph wells in one optical deck. The saved images retain nearest-neighbor rendering. The paired score table and transform parameters sit in the adjacent panel. The full-width Task AUROC intensity plot sits below. Aggregate-only exports retain cohort metrics, transform settings and the plot.
- **Representations** uses a 56/44 split for the method comparison and nuisance probe above a full-width Brier intensity plot. Selecting a method updates the charts. The MEMO probe panel retains its height and names the unavailable result. Clean and missing probe values use a dash.
- **Reliability** uses a 58/42 split for calibration beside risk–coverage and view sensitivity. The full-width held-out table shows estimates and paired intervals beside the tracks. Methodology and CPU monitoring stay collapsible, and table selection updates the toolbar.
- **Experiments** uses a 260 px recessed catalogue and a scrollable run record with compatibility, configuration differences, provenance, cohorts and artifact links. Compatibility requires equal evaluation keys. The incompatible state exposes the two keys and their copy actions. File chips retain the original local files.

## Quantitative display

The 56×12 px CI tracks use one linear scale for each displayed metric column. Its limits come from the saved estimates and interval bounds in that condition. Δ Brier includes zero in the domain and marks it. Text retains the reported estimate and interval so scale changes remain interpretable. An unavailable interval has no whisker.

Delta pills distinguish the sign of score and compatible-run differences. For paired Δ Brier, favorable or unfavorable tint requires the stored interval to be entirely below or above zero. Intervals spanning zero use a neutral pill.

Calibration and risk–coverage retain fixed 0–1 domains. Probe AUROC includes the 0.50 chance reference. Task AUROC and Brier Auto domains include visible values and intervals. Both retain the 0–1 option and label an automatic axis that starts above zero. Focused curves show their saved pointwise confidence band.

The standalone app embeds all required display assets and the saved experiment JSON. QA uses the released PneumoniaMNIST and CPU runs. Import-loading and omitted-image cases use explicit verification fixtures.
