# DataLens Guided Workspace — UI system

## Direction

Use **Minimalism & Swiss Style** for a clear, data-dense local analysis workspace. The supplied screenshot is a layout reference, not a source of placeholder content. Prefer measured values from the local DataLens report, plain-language next actions, and visible provenance over decorative dashboards.

## Tokens

- Primary action: `#1E40AF`; hover: `#1E3A8A`
- App background: `#F8FAFC`; surface: `#FFFFFF`
- Primary text: `#17243A`; secondary text: `#475569`
- Border: `#D8E1EF`; soft blue surface: `#EEF3FA`
- Success: `#167A5A`; warning: `#A7640A`; danger: `#B42332`
- Display and body type: Fira Sans; compact data labels use Fira Code.
- 4 px spacing base, 10 px radius for controls, 16 px for workspace cards.

## Interaction and accessibility

- The six workflow steps are keyboard-operable buttons with visible completed/current/upcoming states.
- Every form input has a visible label; errors stay beside the action that needs correction.
- Upload supports file picker, drag and drop, and a local bundled sample.
- Keep body text at 16 px or larger except compact data labels, never use color alone to indicate a quality finding, and retain focus outlines.
- Charts use an accessible SVG label and include a compact table of their plotted values.
- On narrow screens, collapse the side rails, wrap the progress steps, and prevent horizontal page scrolling.
- Motion is limited to short state transitions and respects `prefers-reduced-motion`.
- Step changes, card entry, and chart marks use short, low-distance animations. Avoid bouncing or continuous motion.
- Show every ranked chart idea, group by supported type, and explain when detected columns do not meet a chart rule.
- Label target suggestions as name-based heuristics, never as confident data inference.

## Layout pattern

A focused guided workspace: compact header, six-step rail, one primary work surface, and a contextual recommendation panel. Prepare creates a separate in-memory chart copy. Duplicate handling is shared with training; imputer strategies carry forward, while learned fill values are fitted inside training folds. Train shows evidence-based feature exclusion recommendations and explains any supported keep override. On phones, the rails stack into a compact header and the recommendation panel follows the main task.

## Scope

This is a local demo UI for the current DataLens Python analysis and classification core. It does not imply accounts, cloud storage, hosted model execution, or AI generated recommendations.
