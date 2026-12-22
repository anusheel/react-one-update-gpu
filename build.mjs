import fs from "node:fs";
import path from "node:path";
import esbuild from "esbuild";
import { compileKernelBundle, emitWasm } from "next-use-gpu";

const SITE = process.cwd();
const PUB = SITE;

// 1. Compile real "use wasm" TypeScript kernels across all 7 hardware targets via next-use-gpu@0.1.0
const kernelSource = `
export function scoreCardChunk(
  price: Float32Array,
  qty: Float32Array,
  beta: Float32Array,
  out: Float32Array,
  shock: f32,
  count: i32
): i32 {
  "use wasm";
  for (let i: i32 = 0; i < count; i++) {
    const p: f32 = price[i];
    const q: f32 = qty[i];
    const b: f32 = beta[i];
    const s1: f32 = Math.sin(b * shock);
    const c1: f32 = Math.cos(b * shock);
    const adj: f32 = p * shock + b * 1.25;
    const r1: f32 = adj * q + s1 * p;
    const h1: f32 = r1 * 0.92 + c1 * q;
    const s2: f32 = Math.sin(b + 0.35);
    const c2: f32 = Math.cos(b + 0.35);
    const r2: f32 = h1 * 1.03 + s2 * adj;
    out[i] = r2 * 0.97 + c2 * h1;
  }
  return count;
}

export function scoreAnalytics1M(
  price: Float32Array,
  qty: Float32Array,
  beta: Float32Array,
  out: Float32Array,
  shock: f32,
  count: i32
): i32 {
  "use wasm";
  for (let i: i32 = 0; i < count; i++) {
    const p: f32 = price[i];
    const q: f32 = qty[i];
    const b: f32 = beta[i];
    const v1: f32 = p * shock + b * 2.5;
    const v2: f32 = v1 * q + Math.sin(b) * p;
    out[i] = v2 * 0.85 + Math.cos(b) * v1;
  }
  return count;
}
`;

const TARGETS = [
  { id: "relaxed-fma-u4", label: "relaxed-fma-u4.wasm (16-wide)", opts: { simd: true, relaxedSimd: true, unrollFactor: 4 } },
  { id: "relaxed-fma-u2", label: "relaxed-fma-u2.wasm (8-wide)", opts: { simd: true, relaxedSimd: true, unrollFactor: 2 } },
  { id: "relaxed-fma-u1", label: "relaxed-fma-u1.wasm (4-wide)", opts: { simd: true, relaxedSimd: true, unrollFactor: 1 } },
  { id: "simd128-u4", label: "simd128-u4.wasm (16-wide)", opts: { simd: true, relaxedSimd: false, unrollFactor: 4 } },
  { id: "simd128-u2", label: "simd128-u2.wasm (8-wide)", opts: { simd: true, relaxedSimd: false, unrollFactor: 2 } },
  { id: "simd128-u1", label: "simd128-u1.wasm (4-wide)", opts: { simd: true, relaxedSimd: false, unrollFactor: 1 } },
  { id: "scalar-u1", label: "scalar-u1.wasm (1-wide)", opts: { simd: false, relaxedSimd: false, unrollFactor: 1 } },
];

const { kernels } = compileKernelBundle(kernelSource, "kernels.ts");
const manifest = {};
for (const k of kernels) {
  const variants = TARGETS.map(t => {
    const a = emitWasm(k.ir, t.opts);
    const fname = `${k.ir.name}.${t.id}.wasm`;
    fs.writeFileSync(path.join(PUB, "wasm", fname), a.bytes);
    return {
      id: t.id,
      label: t.label,
      file: `/wasm/${fname}`,
      bytesLen: a.bytes.length,
      exportName: a.exportName,
      simdVectorized: a.simdVectorized,
      relaxedSimdUsed: a.relaxedSimdUsed,
      unrollFactor: a.unrollFactor,
      scratchBytes: a.scratchBytes,
      usesTrigImports: a.usesTrigImports,
      base64: a.base64,
    };
  });
  manifest[k.ir.name] = { ir: k.ir, wgsl: null, variants };
  console.log(`Compiled ${k.ir.name}:`, variants.map(v => `${v.id}(${v.bytesLen}B)`).join(" | "));
}
fs.writeFileSync(path.join(SITE, "src/kernels.json"), JSON.stringify(manifest));

// 2. Shared runner module (compiled twice: once against real Stock React 19.3.1, once against real sebmck/one-update-path 19.3.0+e9f3e9fd74!)
const runnerSrc = `
import React, { memo, startTransition, useState } from "react";
import { createRoot } from "react-dom/client";
import { flushSync } from "react-dom";
import { WasmKernelRuntime, selectBestWasmArtifact } from "next-use-gpu/runtime";
import kernelsData from "./kernels.json";

function decodeKernel(entry) {
  const variants = entry.variants.map(v => {
    const bin = atob(v.base64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return { ...v, bytes };
  });
  const best = selectBestWasmArtifact(variants);
  return { ir: entry.ir, wasm: best, wgsl: null, picked: best };
}

const cardArt = decodeKernel(kernelsData.scoreCardChunk);
const analyticsArt = decodeKernel(kernelsData.scoreAnalytics1M);

// Lazy shared memory so page load stays instant (<20ms) and only allocates when first run
let _state = null;
function getState() {
  if (_state) return _state;
  const rt = new WasmKernelRuntime(0, 2048);

  const CARD_LEN = 260000;
  const cardObjs = new Array(CARD_LEN);
  const cP = new Float32Array(CARD_LEN);
  const cQ = new Float32Array(CARD_LEN);
  const cB = new Float32Array(CARD_LEN);
  const cOut = new Float32Array(CARD_LEN);
  for (let i = 0; i < CARD_LEN; i++) {
    const p = 50 + (i % 197) * 0.5;
    const q = 1 + (i % 83);
    const b = 0.1 + (i % 61) * 0.05;
    cP[i] = p; cQ[i] = q; cB[i] = b;
    cardObjs[i] = { p, q, b, out: 0 };
  }
  const rCP = rt.allocResident(Float32Array, CARD_LEN);
  const rCQ = rt.allocResident(Float32Array, CARD_LEN);
  const rCB = rt.allocResident(Float32Array, CARD_LEN);
  const rCOut = rt.allocResident(Float32Array, CARD_LEN);
  rCP.copyFrom(cP); rCQ.copyFrom(cQ); rCB.copyFrom(cB);

  const N1M = 4000000;
  const aObjs = new Array(N1M);
  const aP = new Float32Array(N1M);
  const aQ = new Float32Array(N1M);
  const aB = new Float32Array(N1M);
  const aOut = new Float32Array(N1M);
  for (let i = 0; i < N1M; i++) {
    const p = 100 + (i % 251) * 0.4;
    const q = 1 + (i % 97);
    const b = 0.05 + (i % 71) * 0.04;
    aP[i] = p; aQ[i] = q; aB[i] = b;
    aObjs[i] = { p, q, b, out: 0 };
  }
  const rAP = rt.allocResident(Float32Array, N1M);
  const rAQ = rt.allocResident(Float32Array, N1M);
  const rAB = rt.allocResident(Float32Array, N1M);
  const rAOut = rt.allocResident(Float32Array, N1M);
  rAP.copyFrom(aP); rAQ.copyFrom(aQ); rAB.copyFrom(aB);

  _state = { rt, CARD_LEN, cardObjs, cP, cQ, cB, cOut, rCP, rCQ, rCB, rCOut, N1M, aObjs, aP, aQ, aB, aOut, rAP, rAQ, rAB, rAOut };
  return _state;
}

function runCard(mode, shock) {
  const s = getState();
  if (mode === "gpu") {
    s.rt.runValue(cardArt, [s.rCP, s.rCQ, s.rCB, s.rCOut, shock, s.CARD_LEN]);
    return s.rCOut.view[0] + s.rCOut.view[s.CARD_LEN - 1];
  }
  if (mode === "typed") {
    const { cP, cQ, cB, cOut, CARD_LEN } = s;
    for (let i = 0; i < CARD_LEN; i++) {
      const p = cP[i], q = cQ[i], b = cB[i];
      const s1 = Math.sin(b * shock), c1 = Math.cos(b * shock);
      const adj = p * shock + b * 1.25;
      const r1 = adj * q + s1 * p;
      const h1 = r1 * 0.92 + c1 * q;
      const s2 = Math.sin(b + 0.35), c2 = Math.cos(b + 0.35);
      const r2 = h1 * 1.03 + s2 * adj;
      cOut[i] = r2 * 0.97 + c2 * h1;
    }
    return cOut[0] + cOut[CARD_LEN - 1];
  }
  const { cardObjs, CARD_LEN } = s;
  for (let i = 0; i < CARD_LEN; i++) {
    const o = cardObjs[i];
    const s1 = Math.sin(o.b * shock), c1 = Math.cos(o.b * shock);
    const adj = o.p * shock + o.b * 1.25;
    const r1 = adj * o.q + s1 * o.p;
    const h1 = r1 * 0.92 + c1 * o.q;
    const s2 = Math.sin(o.b + 0.35), c2 = Math.cos(o.b + 0.35);
    const r2 = h1 * 1.03 + s2 * adj;
    o.out = r2 * 0.97 + c2 * h1;
  }
  return cardObjs[0].out + cardObjs[CARD_LEN - 1].out;
}

function runAnalytics1M(mode, shock) {
  const s = getState();
  if (mode === "gpu") {
    s.rt.runValue(analyticsArt, [s.rAP, s.rAQ, s.rAB, s.rAOut, shock, s.N1M]);
    return { view: s.rAOut.view, check: s.rAOut.view[0] + s.rAOut.view[s.N1M - 1] };
  }
  if (mode === "typed") {
    const { aP, aQ, aB, aOut, N1M } = s;
    for (let i = 0; i < N1M; i++) {
      const p = aP[i], q = aQ[i], b = aB[i];
      const v1 = p * shock + b * 2.5;
      const v2 = v1 * q + Math.sin(b) * p;
      aOut[i] = v2 * 0.85 + Math.cos(b) * v1;
    }
    return { view: aOut, check: aOut[0] + aOut[N1M - 1] };
  }
  const { aObjs, N1M } = s;
  for (let i = 0; i < N1M; i++) {
    const o = aObjs[i];
    const v1 = o.p * shock + o.b * 2.5;
    const v2 = v1 * o.q + Math.sin(o.b) * o.p;
    o.out = v2 * 0.85 + Math.cos(o.b) * v1;
  }
  return { view: null, check: aObjs[0].out + aObjs[N1M - 1].out };
}

export function getInfo() {
  return {
    reactVersion: React.version,
    pickedVariant: cardArt.picked.id,
    pickedLabel: cardArt.picked.label,
    pickedBytes: cardArt.picked.bytesLen,
    allTargets: kernelsData.scoreCardChunk.variants.map(v => ({ id: v.id, label: v.label, bytesLen: v.bytesLen })),
  };
}

export function warmup() {
  runCard("js", 1.0);
  runCard("typed", 1.0);
  runCard("gpu", 1.0);
}

// 1. Exact sebmck/one-update-path interruptions-app.js benchmark (240 cards, typing every 110ms)
export function runInterruptions({ hostEl, mode, isTyping = true, messageCount = 240, keyIntervalMs = 110, onProgress }) {
  return new Promise((resolve) => {
    let renderedMessages = 0;
    let maxIdx = 0;
    let setIsPageOpen;
    const start = performance.now();

    const Message = memo(function Message({ number }) {
      renderedMessages++;
      if (number + 1 > maxIdx) maxIdx = number + 1;
      const score = runCard(mode, 1.0 + (number % 17) * 0.01);
      if (onProgress && (renderedMessages % 3 === 0 || number === messageCount - 1)) {
        onProgress({
          elapsedMs: performance.now() - start,
          renderedMessages,
          progress: Math.min(0.99, (number + 1) / messageCount),
          typedText,
        });
      }
      return React.createElement("li", null, "Msg " + number + ": " + score.toFixed(1));
    });

    function Input() {
      const [text, setText] = useState("");
      return React.createElement("input", {
        className: "hidden-bench-input",
        value: text,
        readOnly: true,
        onKeyDown: (ev) => setText(t => t + ev.key),
      });
    }

    function Page() {
      const [isOpen, setIsOpen] = useState(false);
      setIsPageOpen = setIsOpen;
      if (!isOpen) return null;
      const items = [];
      for (let i = 0; i < messageCount; i++) {
        items.push(React.createElement(Message, { key: i, number: i }));
      }
      return React.createElement("ul", { className: "bench-page" }, items);
    }

    hostEl.innerHTML = "";
    const root = createRoot(hostEl);
    flushSync(() => root.render(React.createElement(React.Fragment, null,
      React.createElement(Input),
      React.createElement(Page)
    )));

    const input = hostEl.querySelector(".hidden-bench-input");
    const phrase = "typing while 240 heavy react cards open smoothly...";
    let typedText = "";
    const typeKey = () => {
      const key = phrase[typedText.length % phrase.length];
      typedText += key;
      input.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true }));
      if (onProgress) {
        onProgress({
          elapsedMs: performance.now() - start,
          renderedMessages,
          progress: Math.min(0.98, maxIdx / messageCount),
          typedText,
        });
      }
    };

    let settled = false;
    const finish = (timedOut) => {
      if (settled) return;
      settled = true;
      if (interval) clearInterval(interval);
      clearTimeout(limit);
      obs.disconnect();
      const durationMs = +(performance.now() - start).toFixed(1);
      const sample = hostEl.querySelector(".bench-page li")?.textContent || "";
      flushSync(() => root.unmount());
      hostEl.innerHTML = "";
      resolve({ durationMs, renderedMessages, keyCount: typedText.length, timedOut, sample, typedText });
    };

    const obs = new MutationObserver(() => {
      if (hostEl.querySelector(".bench-page") !== null) finish(false);
    });
    obs.observe(hostEl, { childList: true, subtree: true });

    const limit = setTimeout(() => finish(true), 6000);
    const interval = isTyping ? setInterval(typeKey, keyIntervalMs) : null;
    startTransition(() => setIsPageOpen(true));
  });
}

// 2. 1M-Row Analytics + 500 React <tr> flushSync commit
function AnalyticsTable({ view, shock }) {
  const s = getState();
  const rows = [];
  for (let i = 0; i < 500; i++) {
    const val = view ? view[i] : s.aObjs[i].out;
    rows.push(React.createElement("tr", { key: i },
      React.createElement("td", null, i),
      React.createElement("td", null, val.toFixed(2)),
      React.createElement("td", null, shock.toFixed(2))
    ));
  }
  return React.createElement("table", null, React.createElement("tbody", null, rows));
}

export function runAnalyticsBench({ hostEl, mode, rounds = 10 }) {
  hostEl.innerHTML = "";
  const root = createRoot(hostEl);
  const init = runAnalytics1M(mode, 1.0);
  flushSync(() => root.render(React.createElement(AnalyticsTable, { view: init.view, shock: 1.0 })));
  const comp = [], commit = [], total = [];
  let check = 0;
  for (let u = 1; u <= rounds; u++) {
    const shock = 1.0 + u * 0.01;
    const t0 = performance.now();
    const r = runAnalytics1M(mode, shock);
    const t1 = performance.now();
    flushSync(() => root.render(React.createElement(AnalyticsTable, { view: r.view, shock })));
    const t2 = performance.now();
    if (u > 2) {
      comp.push(t1 - t0);
      commit.push(t2 - t1);
      total.push(t2 - t0);
    }
    check = +r.check.toFixed(1);
  }
  flushSync(() => root.unmount());
  hostEl.innerHTML = "";
  const med = (a) => { const s = [...a].sort((x,y) => x-y); return s[Math.floor(s.length/2)]; };
  return {
    computeMs: +med(comp).toFixed(2),
    reactCommitMs: +med(commit).toFixed(2),
    totalMs: +med(total).toFixed(2),
    parityCheck: check,
  };
}

// 3. Pure DOM Control (sebmck rows.js: 4,000 <tr> updates, 30 flushSync updates)
function PlainRows({ tick }) {
  const rows = [];
  for (let i = 0; i < 4000; i++) {
    rows.push(React.createElement("tr", { key: i },
      React.createElement("td", null, i),
      React.createElement("td", null, "Row " + ((i + tick) % 997)),
      React.createElement("td", null, (tick * 7 + i) & 1023)
    ));
  }
  return React.createElement("table", null, React.createElement("tbody", null, rows));
}

export function runPureDomBench({ hostEl, updates = 30 }) {
  hostEl.innerHTML = "";
  const root = createRoot(hostEl);
  flushSync(() => root.render(React.createElement(PlainRows, { tick: 0 })));
  const times = [];
  for (let u = 1; u <= updates; u++) {
    const t0 = performance.now();
    flushSync(() => root.render(React.createElement(PlainRows, { tick: u })));
    times.push(performance.now() - t0);
  }
  flushSync(() => root.unmount());
  hostEl.innerHTML = "";
  const sorted = [...times].sort((a, b) => a - b);
  return {
    q25Ms: +sorted[sorted.length >> 2].toFixed(2),
    medianMs: +sorted[Math.floor(sorted.length / 2)].toFixed(2),
  };
}
`;

fs.writeFileSync(path.join(SITE, "src/runner.jsx"), runnerSrc);

async function bundleRunner(name, reactDir) {
  await esbuild.build({
    entryPoints: [path.join(SITE, "src/runner.jsx")],
    bundle: true,
    minify: true,
    format: "esm",
    outfile: path.join(PUB, "runners", `${name}.js`),
    define: { "process.env.NODE_ENV": "\"production\"" },
    nodePaths: [path.join(reactDir, "node_modules"), path.join(SITE, "node_modules")],
    alias: {
      react: path.join(reactDir, "node_modules/react"),
      "react-dom": path.join(reactDir, "node_modules/react-dom"),
      "react-dom/client": path.join(reactDir, "node_modules/react-dom/client"),
    },
  });
}

await bundleRunner("stock-react", path.join(SITE, "vendor/stock-react"));
await bundleRunner("sebmck-react", path.join(SITE, "vendor/sebmck-react"));
console.log("Bundled /runners/stock-react.js and /runners/sebmck-react.js");
