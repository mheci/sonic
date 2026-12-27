# Sonic Brand Identity

Sonic is a local-first, native desktop agentic coding harness paired with a zero-waste CUDA inference engine. Its visual and verbal identity reflects three engineering values: **speed**, **precision**, and **flow**.

---

## 1. Brand Pillars

- **Speed**: Sub-second cold launch, 120 FPS native rendering, 60 Hz coalesced token streams, and single-keystroke navigation. Motion is crisp (80–200 ms) and never decorative.
- **Precision**: Clear typographic hierarchy, tabular numerals for tokens/latency/cost, unambiguous sandbox capability boundaries, and explicit diffs before writes.
- **Flow**: Flat inbox-first session triage (active threads on top, settled threads tucked away), calm dark charcoal surfaces, and zero-chrome focus when reading code or reviewing patches.

Our aesthetic bar is the quiet craft of **Linear**, **Raycast**, and **JetBrains Fleet/IDE** rendered natively with Windows 11 **Mica** (WinUI 3) and **Rune** GPU primitives (Linux).

---

## 2. Sonic Voice & UX Copy Guidelines

Sonic sounds like a sharp, calm staff engineer sitting beside you.

| Principle | Do | Don't |
|---|---|---|
| Direct and active | "Approve shell command" / "3 checks failed in `sonic-lsp`" | "Would you like Sonic to proceed with running this command?" |
| Honest about state | "Strict sandbox: network blocked, writes jailed to workspace" | "Safe mode enabled!" |
| Concise labels | "Settle", "Snooze 1h", "Fork here", "Fix all (4)" | "Mark this conversation thread as completed" |
| Zero filler or hype | "Cold start: 412 ms" / "283.9 tok/s (MTP-Tree)" | "Blazingly fast AI magic ready!" |
| Specific errors | "clangd exited (code 1); restarting in 2s (attempt 2/5)" | "Something went wrong with the language server." |

---

## 3. Logo & Mark System

Sonic's mark is a minimal geometric monogram combining an **S-curve**, a **directional speed trail**, and a **harmonic soundwave** inside a precision rounded squircle (`rx=112` on a `512x512` grid).

### Asset Inventory

| File | Use Case |
|---|---|
| `assets/logo/sonic-mark.svg` | Standalone icon, favicon, launcher tile, title bar mark |
| `assets/logo/sonic-logo-dark.svg` | Primary horizontal lockup on dark charcoal (`#0B0F17`) or deep sonic blue (`#0A1628`) |
| `assets/logo/sonic-logo-light.svg` | Horizontal lockup on light surfaces (`#F6F9FC`, `#FFFFFF`) |
| `assets/logo/sonic-logo-hc.svg` | Windows High Contrast / monochrome print lockup (`#FFFFFF` + `#00E5FF` on `#000000`) |
| `assets/logo/sonic-{16,32,48,64,128,256,512}.png` | MSIX/WiX/Desktop icon sizes, splash tiles, notification badges |
| `assets/logo/sonic.ico` | Multi-resolution Windows executable and shortcut icon (16–256 px) |
| `assets/icons/tray-{idle,running,attention}.{svg,png}` | System tray status icons (32x32 PNG + SVG source) |

### Usage Rules

- **Clear space**: Maintain at least `0.25x` mark width on all sides of the mark or lockup.
- **Minimum size**: `16x16 px` for `sonic-mark` (bitmap-snapped PNG/ICO); `96 px` width for the horizontal wordmark lockup.
- **Backgrounds**: Prefer `#0B0F17`, `#0A1628`, `#FFFFFF`, or `#F6F9FC`. Use `sonic-logo-hc.svg` when system High Contrast is active.
- **Do not**: Stretch or skew the S-curve, apply drop shadows behind the wordmark, rotate the speed trails, or recolor the cyan waveform into low-contrast pastels on light backgrounds.

---

## 4. Color Palette & WCAG AA Contrast Ratios

Canonical machine-readable tokens live in [`design/tokens.json`](design/tokens.json). All foreground/background pairs meet or exceed **WCAG 2.1 AA** (4.5:1 normal text, 3.0:1 large text and UI controls), with primary reading pairs exceeding **AAA** (7.0:1).

### Core Brand Swatches

| Token | Hex | Role |
|---|---|---|
| `brand.deepCharcoal` | `#0B0F17` | Primary dark workspace canvas |
| `brand.sonicBlue` | `#0A1628` | Inbox sidebar, deep brand container |
| `brand.electricCyan` | `#00D4FF` | Primary accent, active stream pulse, focus ring (dark) |
| `brand.electricCyanDark` | `#006B8F` | Primary accent, links, focus ring (light) |
| `brand.pulseViolet` | `#7C5CFF` | Custom sandbox badge & secondary telemetry accent |

### Verified Contrast Matrix

| Theme | Foreground | Background | Ratio | WCAG Level |
|---|---|---|---|---|
| Dark | `#F0F6FC` (`text.primary`) | `#0B0F17` (`surface.canvas`) | **17.62:1** | AAA |
| Dark | `#F0F6FC` (`text.primary`) | `#111A2B` (`surface.card`) | **15.99:1** | AAA |
| Dark | `#9BAAC2` (`text.secondary`) | `#0B0F17` (`surface.canvas`) | **8.15:1** | AAA |
| Dark | `#9BAAC2` (`text.secondary`) | `#111A2B` (`surface.card`) | **7.40:1** | AAA |
| Dark | `#7386A3` (`text.tertiary`) | `#0B0F17` (`surface.canvas`) | **5.18:1** | AA |
| Dark | `#00D4FF` (`text.accent`) | `#0B0F17` (`surface.canvas`) | **10.83:1** | AAA |
| Dark | `#00D4FF` (`text.accent`) | `#0A1628` (`surface.sidebar`) | **10.24:1** | AAA |
| Dark | `#060E1A` (`text.inverse`) | `#00D4FF` (`brand.electricCyan`) | **10.93:1** | AAA |
| Light | `#0A1628` (`text.primary`) | `#F6F9FC` (`surface.canvas`) | **17.16:1** | AAA |
| Light | `#3F5068` (`text.secondary`) | `#F6F9FC` (`surface.canvas`) | **7.77:1** | AAA |
| Light | `#56677F` (`text.tertiary`) | `#F6F9FC` (`surface.canvas`) | **5.46:1** | AA |
| Light | `#006B8F` (`text.accent`) | `#F6F9FC` (`surface.canvas`) | **5.68:1** | AA |
| Light | `#006B8F` (`text.accent`) | `#FFFFFF` (`surface.card`) | **6.00:1** | AA |
| High Contrast | `#FFFFFF` (`text.primary`) | `#000000` (`surface.canvas`) | **21.00:1** | AAA |
| High Contrast | `#00E5FF` (`text.accent`) | `#000000` (`surface.canvas`) | **13.65:1** | AAA |
| High Contrast | `#FFFF00` (`border.focus`) | `#000000` (`surface.canvas`) | **19.56:1** | AAA |
| Colorblind-Safe | `#56B4E9` (`semantic.success`) | `#0B0F17` (`surface.canvas`) | **8.31:1** | AAA |
| Colorblind-Safe | `#E69F00` (`semantic.danger`) | `#0B0F17` (`surface.canvas`) | **8.52:1** | AAA |

> **Accessibility invariant**: Never encode status by color alone. Every thread status badge, sandbox profile pill, diff marker, and diagnostic severity pairs color with a distinct glyph and text label.

---

## 5. Typography Ramp

Sonic uses native system variable UI fonts paired with **Cascadia Code** for code, diffs, terminal output, and live telemetry metrics.

- **Windows 11 UI**: `Segoe UI Variable` (optical sizing `Display`, `Text`, `Small`), falling back to `Segoe UI`.
- **Linux UI**: `Inter` (bundled/recommended), falling back to `Noto Sans` and `system-ui`.
- **Arabic / RTL UI**: `Segoe UI Variable` (Windows) / `Noto Sans Arabic` (Linux), with code blocks, file paths, and terminal panes explicitly forced to `LTR` (`FlowDirection.LeftToRight`).
- **Monospace / Code**: `Cascadia Code` (ligatures enabled in editor/diff, disabled in raw terminal copies), falling back to `JetBrains Mono` / `Consolas`.

| Role | Size / Line Height | Weight | Tracking | Family | Usage |
|---|---:|---:|---:|---|---|
| `display` | 28 / 36 px | 600 | -0.020 em | UI | Empty-state welcome, major view headers |
| `titleLarge` | 22 / 28 px | 600 | -0.015 em | UI | Section headers, modal titles |
| `title` | 18 / 24 px | 600 | -0.010 em | UI | Thread detail header, panel titles |
| `subtitle` | 15 / 20 px | 600 | -0.005 em | UI | Card group headers, inspector sections |
| `body` | 14 / 20 px | 400 | 0 em | UI | Assistant prose, settings descriptions |
| `bodyStrong` | 14 / 20 px | 600 | 0 em | UI | Active inbox card titles, primary buttons |
| `caption` | 12 / 16 px | 500 | +0.010 em | UI | Project chips, timestamps, helper labels |
| `micro` | 11 / 14 px | 500 | +0.020 em | UI | Badges, keyboard shortcut hints |
| `code` | 13 / 20 px | 400 | 0 em | Mono | Split diffs, code blocks, terminal lines |
| `codeSmall` | 12 / 18 px | 400 | 0 em | Mono | Tool call arguments, file paths, JSON previews |
| `monoMetric` | 12 / 16 px | 600 | +0.010 em | Mono (tabular) | Token counts, USD cost, tok/s, VRAM/latency |

---

## 6. Motion, Layout & Surface Craft

- **4 px spacing rhythm**: `4, 8, 12, 16, 20, 24, 32` px. Active inbox cards use `12 px` padding and `8 px` vertical gap; Settled rows compress to `6 px` padding for high scan density.
- **Radii**: `6 px` for chips/inputs, `8 px` for inbox cards and buttons, `12 px` for dialogs and command palette.
- **Motion**: `80 ms` hover/press feedback, `140 ms` popover/tooltip reveal, `200 ms` settle/unsettle card transition using `cubic-bezier(0.2, 0.0, 0.0, 1.0)`. Respects OS `prefers-reduced-motion` / Windows `UISettings.AnimationsEnabled` by clamping transitions to `<= 80 ms` opacity fades.
- **Native materials**: Windows 11 uses `MicaBackdrop` on the main frame and subtle `1 px` crisp borders (`#1C2940` dark / `#DCE5F0` light) instead of heavy drop shadows. Linux Rune renders hardware-accelerated surfaces with identical color, spacing, and typography tokens.
