# react-one-update-gpu

Live browser benchmark stacking [`next-use-gpu`](https://github.com/anusheel/next-use-gpu) (`"use wasm"` / `"use gpu"` -> 7 pre-built Wasm SIMD targets) directly on top of Sebastian McKenzie's single-fiber React branch ([`sebmck/one-update-path`](https://github.com/sebmck/react/blob/sebmck/one-update-path/BRANCH.md), `react@19.3.0+e9f3e9fd74`).

**Live demo:** https://react-one-update-gpu.vercel.app

## Measured Results (Apple M5 Pro 18c, Chrome, exact parity `Msg 0: 7017.5`)

On Sebastian's `interruptions-app.js` workload (240 memoized compute cards, 260K elements each = 62.4M elements, opened via `startTransition` while keystrokes fire every 110 ms):

| Stack | Open Time | Renders | Notes |
| :--- | ---: | ---: | :--- |
| **1. Stock React `19.3.1` + Plain JS** | `9.89 s` | `475` | Restarts unfinished transition on keystrokes |
| **2. `+ sebmck/one-update-path` (`19.3.0+e9f3e9fd74`)** | `5.29 s` | `240` | `1.9x` faster — resumes paused renders cleanly |
| **3. `+ next-use-gpu@0.1.0` (`relaxed-fma-u4.wasm`)** | **`696 ms`** | `240` | **`7.6x` faster again (`14.2x` total)** |

## Why They Stack

- **`sebmck/one-update-path`** optimizes React's scheduling and fiber reconciliation layer (resumes interrupted transitions instead of throwing away renders, and wins pure 4,000-row DOM updates on its own).
- **`next-use-gpu`** optimizes compute-heavy numeric/canvas/table/trig loops inside components by compiling plain TypeScript functions marked `"use wasm"` / `"use gpu"` to 7 pre-built hardware-specific Wasm binaries (up to 16-wide Relaxed SIMD FMA) and probing the visitor's device on load. Pure DOM components stay plain JS with zero overhead.

## Repository Layout

- `index.html` — Live 3-lane browser race, 4M-row analytics split (`computeMs` vs `reactCommitMs`), pure 4K-row DOM control, and hardware probe bar.
- `build.mjs` — Compiles the `"use wasm"` kernels via `next-use-gpu@0.1.0` across all 7 targets and bundles both `react@19.3.1` (`runners/stock-react.js`) and `react@19.3.0+e9f3e9fd74` (`runners/sebmck-react.js`) into isolated ES modules.
- `runners/` — Pre-built production ES bundles for both React runtimes.
- `wasm/` — All 7 pre-built Wasm binaries (`scalar-u1` through `relaxed-fma-u4`).

## License

MIT
