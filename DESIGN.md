# Design System

## Direction

Focused laboratory notebook under clear daylight. The product uses a restrained white workspace, graphite structure, amber for active computation, teal for data flow, and coral for gradients and loss.

## Color

- Background: `oklch(1 0 0)`
- Surface: `oklch(0.965 0.004 70)`
- Surface strong: `oklch(0.925 0.008 70)`
- Ink: `oklch(0.22 0.018 60)`
- Muted ink: `oklch(0.47 0.018 60)`
- Primary amber: `oklch(0.60 0.124 70)`
- Primary dark: `oklch(0.46 0.11 67)`
- Data teal: `oklch(0.56 0.105 185)`
- Gradient coral: `oklch(0.61 0.16 30)`
- Success: `oklch(0.54 0.12 145)`

## Typography

Use a single system sans-serif family for Chinese and interface text. Mathematical expressions use KaTeX's serif math fonts. Desktop UI type follows a compact fixed scale from 11px secondary labels to 22px page titles; mobile instructional text and controls use a 14px minimum. Long formulas scroll inside their own containers and never overlap adjacent content.

## Layout

The site shell uses one compact top navigation shared by course notes and the workbench. When the workbench is active, its four tutorial presets appear inside this same navigation rather than creating a second bar. Notes use a course sidebar, a constrained reading column, and an optional chapter outline. The desktop workbench uses four regions: settings rail, network canvas, calculation inspector, and bottom timeline. On narrower screens, note navigation becomes a drawer; workbench settings and inspector move below the canvas, and the timeline remains sticky.

## Components

Controls use 6px radii, clear 1px borders, and consistent 32-36px heights. Buttons use Lucide icons where a familiar symbol exists. Panels are structural regions rather than floating cards. Reading surfaces cap prose width at roughly 72 characters and keep source attribution visible. Network nodes use stable circular dimensions and semantic rings for active states.

## Motion

State changes run at 180-450ms with ease-out curves. Values travel along connections only during propagation steps; gradient particles reverse direction during backpropagation. Reduced motion disables travel and uses instantaneous emphasis changes.
