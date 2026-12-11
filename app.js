/**
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the license found in the
 * LICENSE file in the root directory of this source tree.
 */

(function () {
  "use strict";

  const MEDIA = window.MEDIA || {};
  const el = (tag, attrs, children) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k.startsWith("aria-") && typeof v === "boolean") {
        n.setAttribute(k, String(v));
        continue;
      }
      if (v === undefined || v === null || v === false) continue;
      if (k === "class") n.className = v;
      else if (k === "text") n.textContent = v;
      else if (k === "html") n.innerHTML = v;
      else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
      else n.setAttribute(k, v === true ? "" : v);
    }
    for (const c of [].concat(children || [])) if (c) n.append(c);
    return n;
  };
  const pending = (text) => el("div", { class: "pending", text: text || "Videos for this section are being prepared." });

  // Tiered video loader (works identically on GitHub Pages and Meta Artifacts):
  //   Tier 0: only the 6 Hero videos start with preload="auto"; all below-the-fold videos start preload="none".
  //   Tier 1: `nearView` flips videos to preload="auto" ~700px before they scroll on screen.
  //   Tier 2: hovering/focusing an unselected tab jumps its clips to the front of the warmer queue.
  //   Tier 3: once Hero is buffered, a polite 2-at-a-time idle warmer pre-buffers downstream sections & unselected tabs
  //           into the browser HTTP cache, then releases the hidden decoder so hardware decoders never exhaust.
  const warmedUrls = new Set();
  const warmer = (() => {
    const conn = navigator.connection || navigator.mozConnection || navigator.webkitConnection;
    const saveData = Boolean(conn && (conn.saveData || /(^|-)2g$/.test(conn.effectiveType || "")));
    const urgent = [];
    const bg = [];
    const queued = new Set();
    let active = 0;
    let started = false;
    let pool = null;
    const MAX_CONC = 2;

    const ensurePool = () => {
      if (!pool) {
        pool = el("div", { class: "preload-pool", hidden: true, "aria-hidden": "true" });
        document.body.append(pool);
      }
      return pool;
    };

    const runVideoWarm = (src, done) => {
      const p = ensurePool();
      const v = el("video", { src, muted: true, playsinline: true, preload: "auto" });
      v.muted = true;
      let finished = false;
      const finish = () => {
        if (finished) return;
        finished = true;
        clearTimeout(cap);
        warmedUrls.add(src);
        v.pause();
        v.removeAttribute("src");
        v.load();
        v.remove();
        done();
      };
      const cap = setTimeout(finish, 8000);
      v.addEventListener("canplaythrough", finish, { once: true });
      v.addEventListener("error", finish, { once: true });
      p.append(v);
    };

    const runElemWarm = (v, done) => {
      if (!v.isConnected || v.readyState >= 3) {
        if (v.getAttribute("src")) warmedUrls.add(v.getAttribute("src"));
        return done();
      }
      let finished = false;
      const finish = () => {
        if (finished) return;
        finished = true;
        clearTimeout(cap);
        if (v.getAttribute("src")) warmedUrls.add(v.getAttribute("src"));
        done();
      };
      const cap = setTimeout(finish, 8000);
      v.addEventListener("canplaythrough", finish, { once: true });
      v.addEventListener("loadeddata", () => setTimeout(finish, 300), { once: true });
      v.addEventListener("error", finish, { once: true });
      v.preload = "auto";
    };

    const runImgWarm = (src, done) => {
      const img = new Image();
      let finished = false;
      const finish = () => {
        if (finished) return;
        finished = true;
        clearTimeout(cap);
        warmedUrls.add(src);
        done();
      };
      const cap = setTimeout(finish, 8000);
      img.onload = finish;
      img.onerror = finish;
      img.src = src;
    };

    const pump = () => {
      if (document.hidden) return;
      while (active < MAX_CONC) {
        const job = urgent.length ? urgent.shift() : started && !saveData ? bg.shift() : null;
        if (!job) break;
        if (job.key && warmedUrls.has(job.key)) continue;
        active++;
        const next = () => {
          active--;
          pump();
        };
        if (job.kind === "elem") runElemWarm(job.el, next);
        else if (job.kind === "img") runImgWarm(job.src, next);
        else runVideoWarm(job.src, next);
      }
    };

    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) pump();
    });

    return {
      // Hover/focus intent: jump immediately to the front of the queue (even before Hero idle fires).
      prioritize(urls) {
        for (const src of urls || []) {
          if (!src || warmedUrls.has(src)) continue;
          urgent.push({ kind: "video", src, key: src });
        }
        pump();
      },
      enqueueElem(v) {
        const src = v && v.getAttribute("src");
        if (!v || !src || warmedUrls.has(src) || queued.has("el:" + src)) return;
        queued.add("el:" + src);
        bg.push({ kind: "elem", el: v, key: src });
        if (started) pump();
      },
      enqueueVideo(src) {
        if (!src || warmedUrls.has(src) || queued.has("v:" + src)) return;
        queued.add("v:" + src);
        bg.push({ kind: "video", src, key: src });
        if (started) pump();
      },
      enqueueImg(src) {
        if (!src || warmedUrls.has(src) || queued.has("i:" + src)) return;
        queued.add("i:" + src);
        bg.push({ kind: "img", src, key: src });
        if (started) pump();
      },
      startIdle() {
        if (started) return;
        started = true;
        const kick = () => pump();
        if (typeof requestIdleCallback === "function") requestIdleCallback(kick, { timeout: 1200 });
        else setTimeout(kick, 200);
      },
    };
  })();

  // Tier 1: begin buffering any off-screen video ~700px (~1 screen) before it enters the viewport.
  const nearView = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (!e.isIntersecting) continue;
        nearView.unobserve(e.target);
        const v = e.target;
        if (v.tagName === "VIDEO" && v.preload !== "auto") {
          v.preload = "auto";
          const src = v.getAttribute("src");
          if (src) warmedUrls.add(src);
        }
      }
    },
    { rootMargin: "700px 0px" }
  );

  // Subtle buffering shimmer on any video card while frames are still arriving (mirrors AMP1's LOADING_EVENTS pattern).
  const LOADING_EVENTS = ["play", "playing", "pause", "waiting", "seeking", "seeked", "canplay", "loadeddata", "ended", "error", "emptied"];
  const updateLoading = ({ target: v }) => {
    if (!(v instanceof HTMLVideoElement)) return;
    const host = v.closest(".video-card, .tile-vid, .tile-video, .blend-img");
    if (!host) return;
    host.classList.toggle("is-loading", !v.error && (v.seeking || (!v.paused && v.readyState < 3)));
  };
  for (const ev of LOADING_EVENTS) document.addEventListener(ev, updateLoading, true);

  // Videos play only while on screen; always keep the real `src` attribute so both GitHub Pages and
  // Meta Artifacts' URL-resolver load them reliably, starting off-screen videos at preload="none".
  const visible = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        const v = e.target;
        if (e.isIntersecting) {
          v.dataset.wantPlay = "1";
          v.preload = "auto";
          const go = () => {
            if (v.dataset.wantPlay === "1") v.play().catch(() => {});
          };
          if (v.readyState >= 2) go();
          else {
            v.addEventListener("loadeddata", go, { once: true });
            v.addEventListener("canplay", go, { once: true });
            go();
          }
        } else {
          v.dataset.wantPlay = "0";
          v.pause();
        }
      }
    },
    { threshold: 0.05 }
  );
  function video(m, opts) {
    const eager = opts && opts.preload === "auto";
    const managed = opts && opts.managed;
    const pre = eager || warmedUrls.has(m.src) ? "auto" : "none";
    const v = el("video", {
      src: m.src,
      poster: m.poster,
      muted: true,
      loop: !managed,
      playsinline: true,
      preload: pre,
      "aria-label": m.label || "",
    });
    v.muted = true;
    if (pre === "auto") warmedUrls.add(m.src);
    else nearView.observe(v);
    if (!managed) visible.observe(v);
    return v;
  }

  // Keeps a side-by-side group frame-aligned: buffers members before starting together at t=0,
  // auto-recovers any late-loading member onto the leader's clock, nudges playbackRate smoothly
  // for small drift (no seek stutter), and restarts every member together on loop.
  function syncGroup(container, opts) {
    const unequal = Boolean(opts && opts.unequalDuration);
    const members = new Set();
    const handlers = new Map();
    let inView = false;
    let started = false;
    let startWait = null;
    let stopped = false;

    const getLead = () => {
      for (const v of members) if (!v.paused && !v.ended && !v.seeking && v.readyState >= 2 && v.duration && isFinite(v.duration)) return v;
      return null;
    };
    const clearStartWait = () => {
      if (startWait) {
        clearTimeout(startWait);
        startWait = null;
      }
    };
    const kickMember = (v, targetTime) => {
      if (stopped || !inView) return;
      v.preload = "auto";
      v.playbackRate = 1;
      const go = () => {
        if (stopped || !inView) return;
        if (targetTime !== null && v.duration && isFinite(v.duration)) {
          try { v.currentTime = Math.min(targetTime, Math.max(0, v.duration - 0.05)); } catch (_) {}
        }
        v.play().catch(() => {});
      };
      if (v.readyState >= 2) go();
      else {
        v.addEventListener("loadeddata", go, { once: true });
        v.addEventListener("canplay", go, { once: true });
        v.play().catch(() => {});
      }
    };
    const playAllFromZero = () => {
      if (stopped || !inView) return;
      clearStartWait();
      started = true;
      for (const v of members) kickMember(v, 0);
    };
    const tryStart = () => {
      if (stopped || !inView || started || !members.size) return;
      for (const v of members) v.preload = "auto";
      const ready = [...members].every((v) => v.readyState >= 2);
      if (ready) playAllFromZero();
      else if (!startWait) startWait = setTimeout(playAllFromZero, 1500);
    };
    const onEnded = () => {
      if (stopped || !inView || !members.size) return;
      if ([...members].every((v) => v.ended || v.paused)) playAllFromZero();
    };
    const timer = setInterval(() => {
      if (stopped || !inView) return;
      if (!started) {
        tryStart();
        return;
      }
      const lead = getLead();
      for (const v of members) {
        if (v.paused && !v.ended && v.readyState >= 2) {
          if (lead && !unequal && v.duration && isFinite(v.duration)) {
            try { v.currentTime = Math.min(lead.currentTime, Math.max(0, v.duration - 0.05)); } catch (_) {}
          }
          v.play().catch(() => {});
        }
      }
      if (unequal || !lead) return;
      const t = lead.currentTime;
      for (const v of members) {
        if (v === lead || v.paused || v.ended || v.seeking || v.readyState < 2 || !v.duration) continue;
        const d = v.currentTime - t;
        if (Math.abs(d) < 0.05) {
          if (v.playbackRate !== 1) v.playbackRate = 1;
        } else if (Math.abs(d) <= 0.35) {
          v.playbackRate = d > 0 ? 0.92 : 1.08;
        } else {
          v.playbackRate = 1;
          try { v.currentTime = Math.min(t, v.duration - 0.05); } catch (_) {}
        }
      }
    }, 250);

    const io = new IntersectionObserver(
      (entries) => {
        const now = entries.some((e) => e.isIntersecting);
        if (now === inView) return;
        inView = now;
        if (inView) {
          if (!started) tryStart();
          else for (const v of members) if (!v.ended) kickMember(v, null);
        } else {
          clearStartWait();
          for (const v of members) {
            v.playbackRate = 1;
            v.pause();
          }
        }
      },
      { threshold: 0.01 }
    );
    io.observe(container);

    const api = {
      add: (v, joinRunning) => {
        v.loop = false;
        v.removeAttribute("loop");
        members.add(v);
        let handled = false;
        const onReady = () => {
          if (stopped || !inView || handled) return;
          if (started) {
            handled = true;
            if (!v.paused) return;
            const lead = getLead();
            kickMember(v, joinRunning ? (lead ? lead.currentTime : 0) : (lead && !unequal ? lead.currentTime : 0));
          } else {
            tryStart();
          }
        };
        v.addEventListener("loadeddata", onReady);
        v.addEventListener("canplay", onReady);
        v.addEventListener("ended", onEnded);
        handlers.set(v, onReady);
        if (inView) {
          v.preload = "auto";
          if (v.readyState >= 2) onReady();
        }
      },
      remove: (v) => {
        const onReady = handlers.get(v);
        if (onReady) {
          v.removeEventListener("loadeddata", onReady);
          v.removeEventListener("canplay", onReady);
        }
        v.removeEventListener("ended", onEnded);
        handlers.delete(v);
        v.playbackRate = 1;
        members.delete(v);
      },
      stop: () => {
        stopped = true;
        clearStartWait();
        clearInterval(timer);
        io.disconnect();
        for (const v of [...members]) api.remove(v);
      },
    };
    return api;
  }
  const card = (m, cap) => {
    const c = el("div", { class: "video-card" }, [video(m)]);
    if (cap) c.append(el("div", { class: "cap", html: cap }));
    return c;
  };

  const CUBE = { red: "#d93025", blue: "#1a73e8", green: "#1e8e3e", yellow: "#f9ab00" };
  // A cube tower icon, drawn bottom to top.
  const tower = (order, size) =>
    el(
      "span",
      { class: `tower ${size}`, role: "img", "aria-label": `Tower, bottom to top: ${order.join(", ")}`, title: `Bottom to top: ${order.join(", ")}` },
      order
        .slice()
        .reverse()
        .map((c) => el("i", { style: `background:${CUBE[c] || c}` }))
    );

  function hero() {
    const stage = document.getElementById("hero-stage");
    const h = MEDIA.hero;
    if (!h || !h.main) return stage.append(pending("Hero video in preparation."));
    document.getElementById("hero-caption").textContent = h.caption || "";
    // Hydrate pre-rendered first-paint Hero in place (zero DOM replacement, zero layout shift, zero video reload).
    const ssrMain = stage.dataset.ssr === "1" ? stage.querySelector(".tile.main video") : null;
    if (ssrMain && ssrMain.getAttribute("src") === h.main.src) {
      const mainGroup = syncGroup(stage);
      for (const v of stage.querySelectorAll(".tile.main video, .tile.dec video")) {
        v.muted = true;
        if (v.getAttribute("src")) warmedUrls.add(v.getAttribute("src"));
        mainGroup.add(v);
      }
      const twinTile = stage.querySelector(".tile.dec2");
      if (twinTile) {
        const twinGroup = syncGroup(twinTile);
        for (const v of twinTile.querySelectorAll("video")) {
          v.muted = true;
          if (v.getAttribute("src")) warmedUrls.add(v.getAttribute("src"));
          twinGroup.add(v);
        }
      }
      return;
    }
    stage.replaceChildren();
    const tile = (m, cls, barText, extra) => {
      const v = video(m, { preload: "auto", managed: true });
      if (m.focus) v.style.objectPosition = m.focus;
      const vidWrap = el("div", { class: "tile-vid" }, [v, extra].filter(Boolean));
      const t = el("div", { class: `tile ${cls || ""}` }, [vidWrap, el("div", { class: "tile-bar", text: barText || m.label })]);
      if (m.pos) t.dataset.pos = m.pos;
      return [t, v];
    };
    const arrowSvg = (cls, x1, y1, x2, y2, fill) => {
      const dx = x2 - x1;
      const dy = y2 - y1;
      const len = Math.hypot(dx, dy) || 1;
      const ux = dx / len;
      const uy = dy / len;
      const px = -uy;
      const py = ux;
      const hl = 15;
      const hw = 9.5;
      const sx = x2 - ux * (hl - 3);
      const sy = y2 - uy * (hl - 3);
      const ax = x2 - ux * hl + px * hw;
      const ay = y2 - uy * hl + py * hw;
      const bx = x2 - ux * hl - px * hw;
      const by = y2 - uy * hl - py * hw;
      const head = `${x2.toFixed(1)},${y2.toFixed(1)} ${ax.toFixed(1)},${ay.toFixed(1)} ${bx.toFixed(1)},${by.toFixed(1)}`;
      return el("span", {
        class: `hero-arrow ${cls}`,
        "aria-hidden": "true",
        html: `<svg viewBox="0 0 68 44" width="68" height="44" fill="none" xmlns="http://www.w3.org/2000/svg">
          <line x1="${x1}" y1="${y1}" x2="${sx.toFixed(1)}" y2="${sy.toFixed(1)}" stroke="#ffffff" stroke-width="9" stroke-linecap="round"/>
          <polygon points="${head}" fill="#ffffff" stroke="#ffffff" stroke-width="4" stroke-linejoin="round"/>
          <line x1="${x1}" y1="${y1}" x2="${sx.toFixed(1)}" y2="${sy.toFixed(1)}" stroke="${fill}" stroke-width="4.8" stroke-linecap="round"/>
          <polygon points="${head}" fill="${fill}"/>
        </svg>`,
      });
    };
    const [mainTile, mainVideo] = tile(h.main, "main enc", `Encoded \u00b7 ${h.main.label}`);
    const mainGroup = syncGroup(stage);
    mainGroup.add(mainVideo);
    stage.append(mainTile);
    for (const m of h.tiles) {
      const [t, v] = tile(m, "dec", `Decoded \u00b7 ${m.label}`);
      mainGroup.add(v);
      stage.append(t);
    }
    if (h.twin) {
      const inset = video(h.twin.hand, { preload: "auto", managed: true });
      const pip = el("div", { class: "pip pip-pair" }, [inset, el("div", { class: "pip-bar", text: "Encoded \u00b7 Two hands" })]);
      const rtwArrow = arrowSvg("ha-rtw", 56, 36, 12, 10, "#7c3aed");
      const [t, v] = tile(h.twin.robot, "dec2", "Bimanual \u00b7 RoboTwin", pip);
      t.querySelector(".tile-vid").append(rtwArrow);
      stage.append(t);
      const twinGroup = syncGroup(t);
      twinGroup.add(v);
      twinGroup.add(inset);
    }
    stage.append(
      arrowSvg("ha-tl", 60, 29, 8, 15, "#e8710a"),
      arrowSvg("ha-bl", 60, 15, 8, 29, "#e8710a"),
      arrowSvg("ha-tr", 8, 29, 60, 15, "#e8710a")
    );
  }

  function hands() {
    const stage = document.getElementById("hands-stage");
    const h = MEDIA.hands;
    if (!h) return stage.append(pending());
    const chips = el("div", { class: "chips", role: "group", "aria-label": "Held-out evaluation" });
    const orderBar = el("div", { class: "hands-order" });
    const rollouts = el("div", { class: "hands-rollouts" });
    const counter = el("div", { class: "counter" });
    const note = el("p", { class: "note" });
    const demoBox = el("div", { class: "hands-demo" }, [
      el("div", { class: "col-label", text: "Fine-tuning data · Human hand video" }),
      card(h.demo),
      el("p", {
        class: "note",
        text: "Example hand video used to fine-tune the latent policy. Every test case on the right uses a stacking order or cube layout never shown in any hand video.",
      }),
    ]);
    let group = null;
    const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
    const show = (c, userClick) => {
      for (const b of chips.children) b.setAttribute("aria-pressed", String(b.dataset.id === c.id));
      if (group) group.stop();
      drop(rollouts);
      const steps = [];
      c.order.forEach((col, i) => {
        if (i) steps.push(el("span", { class: "ho-arr", text: "\u2192" }));
        steps.push(el("span", { class: "ho-cube" }, [el("i", { style: `background:${CUBE[col] || col}` }), cap(col)]));
      });
      orderBar.replaceChildren(
        tower(c.order, "md"),
        el("span", { class: "ho-lbl", text: "Target cube order (bottom \u2192 top):" }),
        el("span", { class: "ho-seq" }, steps)
      );
      const opts = { managed: true, preload: userClick ? "auto" : "none" };
      const before = video(c.before, opts);
      const after = video(c.after, opts);
      rollouts.replaceChildren(
        el("div", { class: "hands-col hands-before" }, [
          el("div", { class: "col-head" }, [
            el("div", { class: "col-label", text: "Before fine-tuning" }),
            el("span", { class: "order-badge bad", text: "\u2717 Incorrect order" }),
          ]),
          el("div", { class: "video-card" }, [before]),
        ]),
        el("div", { class: "hands-col hands-after" }, [
          el("div", { class: "col-head" }, [
            el("div", { class: "col-label", text: "After fine-tuning" }),
            el("span", { class: "order-badge good", text: "\u2713 Correct order" }),
          ]),
          el("div", { class: "video-card" }, [after]),
        ])
      );
      group = syncGroup(rollouts, { unequalDuration: true });
      group.add(after);
      group.add(before);
      counter.replaceChildren(
        el("span", { class: "counter-what" }, [tower(c.order, "md"), el("span", { text: `${c.label} · correct towers of 40:` })]),
        el("b", { text: c.counter.before.split("/")[0] }),
        el("span", { class: "arrow", text: "\u2192" }),
        el("b", { class: "after", text: c.counter.after.split("/")[0] })
      );
      note.textContent = c.note;
    };
    for (const c of h.cases) {
      const warmCase = () => warmer.prioritize([c.before && c.before.src, c.after && c.after.src]);
      chips.append(
        el(
          "button",
          {
            class: "chip chip-tower",
            "data-id": c.id,
            onclick: () => show(c, true),
            onpointerenter: warmCase,
            onfocus: warmCase,
          },
          [tower(c.order, "sm"), el("span", { text: c.label })]
        )
      );
    }
    const evalBox = el("div", { class: "hands-eval" }, [
      el("div", { class: "col-label", text: "Held-out robot evaluations · icon shows target cube order" }),
      chips,
      orderBar,
      rollouts,
      counter,
      note,
    ]);
    stage.append(el("div", { class: "hands-split" }, [demoBox, evalBox]));
    show(h.cases[0], false);
  }

  // Stops and unloads the videos inside a node before it is replaced, so replaced players free their decoders.
  function drop(node) {
    for (const v of node.querySelectorAll("video")) {
      visible.unobserve(v);
      nearView.unobserve(v);
      v.pause();
      v.removeAttribute("src");
      v.load();
    }
  }

  // Encoder -> z -> decoder in the paper's colors: a horizontal drawing for wide screens, a vertical one for narrow ones.
  const PIPE = `
<svg class="pipe pipe-h" viewBox="0 0 240 120" role="img" aria-label="Encoder, latent action z, decoder">
  <defs>
    <marker id="pah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10z" fill="#9aa3ad"/></marker>
    <marker id="poh" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10z" fill="#e8710a"/></marker>
  </defs>
  <line class="flow" x1="0" y1="60" x2="27" y2="60" marker-end="url(#pah)"/>
  <polygon class="enc" points="30,18 100,42 100,78 30,102"/>
  <text class="lab" x="63" y="61">Encoder</text>
  <line class="zl" x1="101" y1="60" x2="109" y2="60" marker-end="url(#poh)"/>
  <rect class="z" x="111" y="52" width="16" height="16" rx="2"/>
  <text class="zt" x="119" y="43">z</text>
  <line class="zl" x1="128" y1="60" x2="137" y2="60" marker-end="url(#poh)"/>
  <polygon class="dec" points="140,42 210,18 210,102 140,78"/>
  <text class="lab" x="177" y="61">Decoder</text>
  <line class="flow" x1="211" y1="60" x2="238" y2="60" marker-end="url(#pah)"/>
</svg>
<svg class="pipe pipe-v" viewBox="0 0 160 220" role="img" aria-label="Encoder, latent action z, decoder">
  <defs>
    <marker id="pav" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10z" fill="#9aa3ad"/></marker>
    <marker id="pov" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10z" fill="#e8710a"/></marker>
  </defs>
  <line class="flow" x1="80" y1="0" x2="80" y2="21" marker-end="url(#pav)"/>
  <polygon class="enc" points="18,24 142,24 106,80 54,80"/>
  <text class="lab" x="80" y="51">Encoder</text>
  <line class="zl" x1="80" y1="81" x2="80" y2="92" marker-end="url(#pov)"/>
  <rect class="z" x="72" y="95" width="16" height="16" rx="2"/>
  <text class="zt" x="100" y="108">z</text>
  <line class="zl" x1="80" y1="112" x2="80" y2="123" marker-end="url(#pov)"/>
  <polygon class="dec" points="54,126 106,126 142,182 18,182"/>
  <text class="lab" x="80" y="158">Decoder</text>
  <line class="flow" x1="80" y1="184" x2="80" y2="216" marker-end="url(#pav)"/>
</svg>`;

  function switcher() {
    const stage = document.getElementById("switch-stage");
    const s = MEDIA.switcher;
    if (!s) return stage.append(pending());
    const lead = document.querySelector("#switch .lead");
    if (lead && s.lead_extra) lead.append(` ${s.lead_extra}`);
    const label = (id) => s.targets.find((t) => t.id === id).label;
    const chips = el("div", { class: "a2a-chips", role: "group", "aria-label": "Source clip" });
    const srcBox = el("div", { class: "video-card" });
    const dstBox = el("div", { class: "video-card" });
    const strip = el("div", { class: "target-strip", role: "group", "aria-label": "Results on every robot; choose one to show above" });
    const svgNS = "http://www.w3.org/2000/svg";
    const linkSvg = document.createElementNS(svgNS, "svg");
    linkSvg.setAttribute("class", "a2a-links");
    linkSvg.setAttribute("aria-hidden", "true");
    const lLeft = document.createElementNS(svgNS, "line");
    const lRight = document.createElementNS(svgNS, "line");
    linkSvg.append(lLeft, lRight);
    const drawLinks = () => {
      const sel = strip.querySelector('.target-tile[aria-pressed="true"]');
      if (!sel || !dstBox.offsetWidth || !sel.offsetWidth) {
        linkSvg.style.display = "none";
        return;
      }
      const sr = stage.getBoundingClientRect();
      const dr = dstBox.getBoundingClientRect();
      const tr = sel.getBoundingClientRect();
      if (tr.top <= dr.bottom + 2) {
        linkSvg.style.display = "none";
        return;
      }
      linkSvg.style.display = "";
      linkSvg.setAttribute("viewBox", `0 0 ${sr.width} ${sr.height}`);
      const pad = 6;
      const setLine = (ln, x1, y1, x2, y2) => {
        ln.setAttribute("x1", x1.toFixed(1));
        ln.setAttribute("y1", y1.toFixed(1));
        ln.setAttribute("x2", x2.toFixed(1));
        ln.setAttribute("y2", y2.toFixed(1));
      };
      setLine(lLeft, dr.left - sr.left + pad, dr.bottom - sr.top + 3, tr.left - sr.left + pad, tr.top - sr.top - 2);
      setLine(lRight, dr.right - sr.left - pad, dr.bottom - sr.top + 3, tr.right - sr.left - pad, tr.top - sr.top - 2);
    };
    const scheduleLinks = () => requestAnimationFrame(drawLinks);
    let src = s.sources[0].id;
    let tgt = null;
    let clock = null;
    const show = (id, joinRunning, eager) => {
      tgt = id;
      for (const b of strip.children) b.setAttribute("aria-pressed", String(b.dataset.id === id));
      const old = dstBox.querySelector("video");
      if (old && clock) clock.remove(old);
      drop(dstBox);
      const cell = s.cells[`${src}|${id}`];
      const tileVid = strip.querySelector(`.target-tile[data-id="${id}"] video`);
      const resolved = tileVid && (tileVid.currentSrc || tileVid.getAttribute("src"));
      const v = video({ ...cell, src: resolved || cell.src }, { preload: joinRunning || eager ? "auto" : "none", managed: true });
      dstBox.replaceChildren(
        ...[
          v,
          el("span", { class: "tag", text: `Decoded · ${label(id)}${cell.view_tag ? ` · ${cell.view_tag}` : ""}` }),
          cell.score !== undefined ? el("span", { class: "speed", text: `direction ${cell.score.toFixed(2)}` }) : null,
          insetTag(cell),
          cell.note ? el("div", { class: "cap", text: cell.note }) : null,
        ].filter(Boolean)
      );
      if (clock) clock.add(v, Boolean(joinRunning));
      scheduleLinks();
    };
    const noteEl = s.note ? el("p", { class: "note", text: s.note }) : null;
    const hideScoreSentence = (txt) => txt.replace(/\s*Number:\s*direction agreement[^.]*\.?\s*/i, " ").trim();
    const choose = (id, userClick) => {
      src = id;
      for (const b of chips.children) b.setAttribute("aria-pressed", String(b.dataset.id === id));
      if (clock) clock.stop();
      clock = syncGroup(stage);
      drop(srcBox);
      drop(strip);
      const vopts = { preload: userClick ? "auto" : "none", managed: true };
      const sm = s.sources.find((x) => x.id === id);
      const sv = video(sm, vopts);
      srcBox.replaceChildren(sv, el("span", { class: "tag", text: `Encoded · ${sm.label}` }));
      clock.add(sv);
      const avail = s.targets.filter((t) => s.cells[`${id}|${t.id}`]);
      const hasScores = avail.some((t) => s.cells[`${id}|${t.id}`].score !== undefined);
      if (noteEl && s.note) {
        const txt = hasScores ? s.note : hideScoreSentence(s.note);
        noteEl.textContent = txt;
        noteEl.hidden = !txt;
      }
      strip.className = "target-strip" + (avail.length <= 2 ? " cols-2" : "");
      strip.replaceChildren(
        ...avail.map((t) => {
          const cell = s.cells[`${id}|${t.id}`];
          const v = video(cell, vopts);
          clock.add(v);
          return el(
            "button",
            { class: "target-tile", "data-id": t.id, "aria-pressed": "false", "aria-label": `Show ${t.label}`, onclick: () => show(t.id, true) },
            [
              el("div", { class: "tile-video" }, [v]),
              el("span", {
                class: "tile-label",
                html: `<b>${t.label}</b>${cell.score !== undefined ? `<small>${cell.score.toFixed(2)}</small>` : ""}`,
              }),
            ]
          );
        })
      );
      show(tgt && s.cells[`${id}|${tgt}`] ? tgt : (avail.find((t) => t.id !== id) || avail[0]).id, false, userClick);
    };
    for (const m of s.sources) {
      const warmSrc = () => {
        const urls = [m.src];
        for (const t of s.targets) {
          const cell = s.cells[`${m.id}|${t.id}`];
          if (cell && cell.src) urls.push(cell.src);
        }
        warmer.prioritize(urls);
      };
      chips.append(
        el(
          "button",
          {
            class: "source-pill",
            "data-id": m.id,
            "aria-pressed": "false",
            onclick: () => choose(m.id, true),
            onpointerenter: warmSrc,
            onfocus: warmSrc,
          },
          [el("img", { src: m.poster, alt: "", loading: "lazy" }), el("span", { text: m.label })]
        )
      );
    }
    stage.classList.add("switch-stage");
    stage.append(
      linkSvg,
      el("div", { class: "a2a" }, [
        chips,
        el("div", { class: "a2a-src" }, [srcBox]),
        el("div", { class: "a2a-pipe", html: PIPE }),
        el("div", { class: "a2a-dst" }, [dstBox]),
      ]),
      strip,
      el("p", { class: "hint", text: "The same latents decoded on every robot. Click a robot to show it above." })
    );
    if (noteEl) stage.append(noteEl);
    if (typeof ResizeObserver === "function") new ResizeObserver(scheduleLinks).observe(stage);
    window.addEventListener("resize", scheduleLinks);
    choose(src, false);
  }

  // label for a burned-in small bottom-right view
  const insetTag = (m) =>
    m && m.pip
      ? el("span", { class: "inset-tag", text: m.pip.label || "original view", style: `right:${m.pip.right * 100}%;bottom:calc(${m.pip.bottom * 100}% + 3px)` })
      : null;

  function camera() {
    const stage = document.getElementById("camera-stage");
    const c = MEDIA.camera;
    if (!c) return stage.append(pending());
    const cases = c.cases || [c];
    let cs = cases[0];
    let idx = 0;
    const slots = [el("div", { class: "video-card" }), el("div", { class: "video-card" }), el("div", { class: "video-card" })];
    const bars = el("div", { class: "score-bars" });
    const note = el("p", { class: "note" });
    const range = el("input", { type: "range", min: 0, max: c.angles.length - 1, step: 1, value: 0, "aria-label": "Camera rotation" });
    const show = (i) => {
      idx = i;
      const a = String(c.angles[i]);
      slots.forEach(drop);
      const vids = [video(cs.input[a]), video(cs.ours[a]), video(cs.uniskill[a])];
      for (const v of vids) v.addEventListener("loadedmetadata", () => (v.playbackRate = cs.rate || 1));
      sync(vids);
      const fv = cs.front_view ? " \u00b7 front view" : "";
      const labels = [`Input clip, camera rotated ${a}\u00b0`, `Ours \u00b7 decoded${fv}`, `UniSkill \u00b7 decoded${fv}`];
      const clips = [cs.input[a], cs.ours[a], cs.uniskill[a]];
      slots.forEach((s, j) => s.replaceChildren(...[vids[j], el("span", { class: "tag", text: labels[j] }), insetTag(clips[j])].filter(Boolean)));
      note.textContent = cs.note || cs.scoreNote || "";
      bars.replaceChildren(
        ...[
          ["Ours", cs.scores.ours[i], ""],
          ["UniSkill", cs.scores.uniskill[i], " other"],
        ].flatMap(([n, v, cls]) => [
          el("span", { text: n }),
          el("div", { class: "bar" + cls }, [el("i", { style: `width:${Math.max(0, v) * 100}%` })]),
          el("b", { text: v.toFixed(2) }),
        ])
      );
    };
    const chips = el("div", { class: "chips", role: "group", "aria-label": "Benchmark and clip" });
    for (const k of cases)
      chips.append(
        el("button", {
          class: "chip",
          "data-id": k.id || "",
          "aria-pressed": String(k === cs),
          text: k.label || "",
          onclick: () => {
            cs = k;
            for (const b of chips.children) b.setAttribute("aria-pressed", String(b.dataset.id === (k.id || "")));
            show(idx);
          },
        })
      );
    range.addEventListener("input", () => show(+range.value));
    stage.append(
      ...(cases.length > 1 ? [chips] : []),
      el("div", { class: "slider-wrap" }, [el("label", { text: "Camera rotation" }), range]),
      el("div", { class: "slider-ticks" }, c.angles.map((a) => el("span", { text: `${a}\u00b0` }))),
      el("div", { class: "row cols-3 camera-row", style: "margin-top:14px" }, slots),
      note,
      bars
    );
    show(0);
  }

  function robolab() {
    const stage = document.getElementById("robolab-stage");
    const r = MEDIA.robolab;
    if (!r) return stage.append(pending());
    const cleanName = (s) =>
      String(s || "")
        .replace(/Task$/, "")
        .replace(/([a-z])([A-Z])/g, "$1 $2")
        .replace(/([A-Z]+)([A-Z][a-z])/g, "$1 $2")
        .replace(/^./, (c) => c.toUpperCase());
    const rlBars = [
      ["LAXE (ours, latent policy)", 49.7, true, "Simple 53.6% · Moderate 48.2% · Complex 38.2%"],
      ["FLUX 3 Action (best open-source WAM)", 42.9, false, "Simple 49.1% · Moderate 39.2% · Complex 28.2%"],
      ["Xiaomi-Robotics-1 (DROID FT)", 40.3, false, ""],
      ["OASIS WAM", 39.0, false, ""],
      ["Cosmos3-Nano-Policy (same WAM)", 36.8, false, ""],
      ["\u03c00.5", 28.0, false, ""],
      ["DreamZero", 25.7, false, ""],
      ["Cosmos3-Edge-Policy", 22.9, false, ""],
      ["GR00T N1.6", 7.2, false, ""],
    ];
    const chart = el("div", { class: "rl-chart" }, [
      el("div", { class: "rl-chart-head" }, [
        el("b", { text: "RoboLab-120 success rate (%) — policies trained without RoboLab data" }),
        el("span", { text: "LAXE leads FLUX 3 Action across Simple (+4.5), Moderate (+9.0), and Complex (+10.0) tiers" }),
      ]),
      ...rlBars.map(([name, val, ours, sub]) =>
        el("div", { class: "rl-bar-row" + (ours ? " ours" : "") }, [
          el("div", { class: "rl-bar-lbl" }, [el("span", { text: name }), sub ? el("small", { text: sub }) : null].filter(Boolean)),
          el("div", { class: "rl-bar-track" }, [el("i", { style: `width:${(val / 55) * 100}%` })]),
          el("b", { text: `${val.toFixed(1)}%` }),
        ])
      ),
      el("div", { class: "rl-bar-row rl-bar-axis", "aria-hidden": "true" }, [
        el("div"),
        el("div", { class: "rl-axis-ticks" }, [
          el("span", { style: "left:0%", text: "0%" }),
          el("span", { style: `left:${(25 / 55) * 100}%`, text: "25%" }),
          el("span", { style: `left:${(50 / 55) * 100}%`, text: "50%" }),
        ]),
        el("div"),
      ]),
    ]);
    const stripKey = el("div", { class: "rl-strip-key" }, [
      el("span", { class: "rlk-title", text: "Example rollouts · Strip under each video:" }),
      el("span", { class: "rlk-item" }, [el("i", { class: "rlk-tick" }), "1 predicted latent"]),
      el("span", { class: "rlk-item" }, [el("i", { class: "rlk-blue" }), "gripper closed"]),
      el("span", { class: "rlk-item" }, [el("i", { class: "rlk-green" }), "subtask done"]),
    ]);
    const cards = r.items.map((it) => {
      const v = video(it);
      const head = el("i", { class: "playhead" });
      v.addEventListener("timeupdate", () => {
        if (v.duration) head.style.left = `${(100 * v.currentTime) / v.duration}%`;
      });
      const tierCls = it.tier ? ` tier-${it.tier.toLowerCase()}` : "";
      return el("figure", { class: "rl-card" }, [
        el("div", { class: "video-card" }, [
          v,
          el("span", { class: "tag" + tierCls + (it.ok ? " ok" : ""), text: it.ok ? it.tier : `${it.tier} \u00b7 not completed` }),
          it.speed > 1 ? el("span", { class: "speed", text: `${it.speed}\u00d7` }) : null,
        ]),
        el("div", { class: "timeline" }, [el("img", { src: it.timeline, alt: "", loading: "lazy" }), head]),
        el("figcaption", { html: `<b>${cleanName(it.name)}</b> \u201c${it.task}\u201d` }),
      ]);
    });
    const gal = el("div", { class: "gallery" }, cards);
    stage.append(chart, stripKey, gal);
    // Edge-clamped hover-zoom on desktop mouse hover (180ms intent delay) so readers can inspect any rollout up close.
    const updateOrigins = () => {
      const items = [...gal.children];
      if (!items.length || !gal.offsetParent) return;
      const cols = getComputedStyle(gal).gridTemplateColumns.split(" ").length;
      const s = cols >= 3 ? 1.52 : cols === 2 ? 1.28 : 1;
      gal.style.setProperty("--zoom", s.toFixed(2));
      if (s <= 1) return;
      const gw = gal.clientWidth;
      const gh = gal.clientHeight;
      const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
      const orig = (pos, size, total) => {
        const target = size * s > total ? 0 : clamp(pos - ((s - 1) * size) / 2, 0, total - size * s);
        return `${((pos - target) / (s - 1)).toFixed(1)}px`;
      };
      for (const item of items) {
        item.style.setProperty("--ox", orig(item.offsetLeft, item.offsetWidth, gw));
        item.style.setProperty("--oy", orig(item.offsetTop, item.offsetHeight, gh));
      }
    };
    let rafOrig = 0;
    const schedOrig = () => {
      if (!rafOrig) rafOrig = requestAnimationFrame(() => { rafOrig = 0; updateOrigins(); });
    };
    if (typeof ResizeObserver === "function") new ResizeObserver(schedOrig).observe(gal);
    window.addEventListener("resize", schedOrig);
    schedOrig();
    let hot = null;
    let zTimer = 0;
    const setHot = (item) => {
      if (item === hot) return;
      clearTimeout(zTimer);
      if (hot) hot.classList.remove("is-zoom");
      hot = item;
      if (item) {
        updateOrigins();
        item.classList.add("is-zoom");
      }
    };
    const inRect = (r, x, y, pad = 0) => x >= r.left - pad && x <= r.right + pad && y >= r.top - pad && y <= r.bottom + pad;
    gal.addEventListener("pointermove", (e) => {
      if (e.pointerType !== "mouse") return;
      const cols = getComputedStyle(gal).gridTemplateColumns.split(" ").length;
      if (cols < 2) return setHot(null);
      if (hot && inRect(hot.getBoundingClientRect(), e.clientX, e.clientY)) return;
      const pad = (parseFloat(getComputedStyle(gal).columnGap) || 0) / 2;
      const hit = [...gal.children].find((it) => inRect(it.getBoundingClientRect(), e.clientX, e.clientY, pad));
      if (hit === hot) return;
      clearTimeout(zTimer);
      if (!hit) setHot(null);
      else zTimer = setTimeout(() => setHot(hit), hot ? 80 : 180);
    });
    gal.addEventListener("pointerleave", () => {
      clearTimeout(zTimer);
      setHot(null);
    });
    window.addEventListener("scroll", () => { if (hot) setHot(null); }, { passive: true });
  }

  function pretrainChart() {
    const stage = document.getElementById("pretrain-stage");
    const c = (window.CHARTS || {}).pretrain;
    if (!stage) return;
    if (!c) return stage.append(pending());
    const bar = (k, v) => el("div", { class: `hbar ${k}${v >= 88 ? " inside" : ""}`, style: `--v:${v}` }, [el("span", { text: v.toFixed(1) })]);
    const groups = c.groups.map((g) =>
      el("div", { class: "bars-group" }, [
        el("div", { class: "bars-row bars-titlerow" }, [
          el("div", { class: "bars-title", text: g.title }),
          el("div"),
          el("div", { class: "bars-gain-h", text: "Gain" }),
        ]),
        ...g.rows.map((r) =>
          el("div", { class: "bars-row" }, [
            el("div", { class: "bars-label", html: `<b>${r.label}</b>${r.sub ? `<small>${r.sub}</small>` : ""}` }),
            el("div", { class: "bars-track" }, r.bars.map((b) => bar(b.k, b.v))),
            el("div", { class: "bars-delta", text: r.delta }),
          ])
        ),
      ])
    );
    const ticks = [0, 25, 50, 75, 100].map((t) => el("span", { style: `left:${t}%`, text: t === 100 ? "100%" : String(t) }));
    const box = el("div", { class: "bars" }, [
      el("div", { class: "bars-legend" }, [
        el("span"),
        ...c.legend.cols.map((t) => el("span", { class: "lg-col", text: t })),
        ...c.legend.rows.flatMap((r) => [
          el("span", { class: "lg-row", text: r.label }),
          ...r.keys.map((k) => el("span", { class: "lg-cell" }, [el("i", { class: `sw ${k}` })])),
        ]),
      ]),
      ...groups,
      el("div", { class: "bars-row bars-axis" }, [el("div"), el("div", { class: "bars-ticks" }, ticks), el("div")]),
    ]);
    stage.append(box);
    if (c.note) stage.append(el("p", { class: "note", text: c.note }));
    const grow = new IntersectionObserver(
      (entries) => {
        if (!entries.some((e) => e.isIntersecting)) return;
        box.classList.add("in");
        grow.disconnect();
      },
      { threshold: 0.2 }
    );
    grow.observe(box);
  }

  function blendGroup(g) {
    const box = el("div", { class: "blend-group" });
    const stripBox = el("div", { class: "blend-stage-out" });
    const alphaRow = el("div", { class: "alpha-row" });
    const table = el("div", { class: "mix-table" });
    let clock = null;
    const cardVideos = [];
    const warmBlendCase = (c) => {
      const urls = [];
      if (c.tiles) for (const m of c.tiles) if (m && m.src) urls.push(m.src);
      if (c.strip && c.strip.src) urls.push(c.strip.src);
      warmer.prioritize(urls);
    };
    const cards = g.cases.map((c) => {
      const ov = c.overlay_video
        ? video(c.overlay_video, { preload: "none", managed: true })
        : el("img", { src: c.overlay, alt: `Gripper paths for mixes of ${c.first} and ${c.second}`, loading: "lazy" });
      if (c.overlay_video) cardVideos.push(ov);
      return el(
        "button",
        {
          class: "blend-card",
          "aria-pressed": "false",
          onclick: () => select(c, true),
          onpointerenter: () => warmBlendCase(c),
          onfocus: () => warmBlendCase(c),
        },
        [
          el("span", { class: "blend-img" }, [
            ov,
            c.hand ? el("span", { class: "hand-src" }, [video(c.hand), el("i", { text: `mix 0 \u00b7 ${c.first}` })]) : null,
          ]),
          el("span", { class: "blend-title", html: `<b>${c.label}</b><small>${c.sub || (c.err !== undefined ? `half-way error ${c.err}\u00b0` : "")}</small>` }),
          c.hand ? el("span", { class: "blend-explain", html: `<b>mix 0</b> = encoded human hand moving left &middot; <b>mix 1</b> = ${c.second}` }) : null,
        ]
      );
    });
    const cardGrid = el("div", { class: "blend-grid" + (g.cols === 2 ? " cols-2" : "") }, cards);
    if (cardVideos.length > 1) {
      const cardClock = syncGroup(cardGrid);
      for (const v of cardVideos) cardClock.add(v);
    }
    const mixes = ["0", "0.25", "0.5", "0.75", "1"];
    const showingPills = g.cases.map((c) =>
      el("button", {
        class: "bs-pill",
        "aria-pressed": "false",
        text: c.label,
        onclick: () => select(c, true),
        onpointerenter: () => warmBlendCase(c),
        onfocus: () => warmBlendCase(c),
      })
    );
    const showing = el("div", { class: "blend-showing", role: "group", "aria-label": "Switch blend case" }, [
      el("span", { class: "bs-lbl", text: "Showing:" }),
      ...showingPills,
    ]);
    const tileLegend = el("div", { class: "blend-tile-legend" }, [
      el("span", { class: "btl-int", text: "0 \u2192 1 \u00a0Interpolate (between A and B)" }),
      el("span", { class: "btl-ext", text: "1.25, 1.5 \u00a0Extrapolate (past B)" }),
    ]);
    const select = (c, userClick) => {
      cards.forEach((k, i) => k.setAttribute("aria-pressed", String(g.cases[i] === c)));
      showingPills.forEach((p, i) => p.setAttribute("aria-pressed", String(g.cases[i] === c)));
      if (clock) clock.stop();
      drop(stripBox);
      const labels = c.alpha_labels || mixes.map((a, i) => (i === 0 ? `mix 0 (${c.first})` : i === 4 ? `mix 1 (${c.second})` : `mix ${a}`));
      if (c.tiles && c.tiles.length) {
        const hasExt = c.tiles.length > 5;
        tileLegend.hidden = !hasExt;
        stripBox.className = "blend-tiles";
        const vopts = { preload: userClick ? "auto" : "none", managed: true };
        const vids = [];
        stripBox.replaceChildren(
          ...c.tiles.map((m, i) => {
            const v = video(m, vopts);
            vids.push(v);
            const isExt = hasExt && i >= 5;
            const metrics = (c.table || []).map(([name, vals]) => {
              let val = vals[i];
              const pm = /^(\d+)%$/.exec(val);
              if (isExt && pm && Number(pm[1]) > 100) val = `${val} (+${Number(pm[1]) - 100}%)`;
              return el("div", { class: "bt-metric" }, [el("span", { text: name }), el("b", { text: val })]);
            });
            const lbl = isExt ? `${labels[i]} \u00b7 past ${c.second}` : labels[i];
            return el("div", { class: "blend-tile" + (isExt ? " ext" : "") }, [
              el("div", { class: "video-card" }, [v, isExt ? el("span", { class: "ext-badge", text: "EXTRAPOLATE" }) : null]),
              el("div", { class: "bt-meta" }, [
                el("div", { class: "bt-mix" }, [
                  g.colors && g.colors[i] ? el("i", { class: "mix-dot", style: `background:${g.colors[i]}` }) : null,
                  el("span", { text: lbl }),
                ]),
                ...metrics,
              ]),
            ]);
          })
        );
        clock = syncGroup(stripBox);
        for (const v of vids) clock.add(v);
        alphaRow.hidden = true;
        table.hidden = true;
        return;
      }
      tileLegend.hidden = true;
      stripBox.className = "video-card blend-strip";
      stripBox.replaceChildren(video(c.strip, { preload: userClick ? "auto" : "none" }));
      alphaRow.hidden = false;
      alphaRow.style.gridTemplateColumns = `repeat(${labels.length}, 1fr)`;
      alphaRow.replaceChildren(
        ...labels.map((t, i) =>
          el("span", {}, [g.colors && g.colors[i] ? el("i", { class: "mix-dot", style: `background:${g.colors[i]}` }) : null, t])
        )
      );
      table.style.gridTemplateColumns = `repeat(${labels.length}, 1fr)`;
      // one row per measure, its values aligned under the mixes of the strip
      table.replaceChildren(...(c.table || []).flatMap(([name, vals]) => [el("span", { class: "mix-l", text: name }), ...vals.map((v) => el("b", { text: v }))]));
      table.hidden = !c.table;
    };
    box.append(
      ...[
        g.title ? el("h3", { text: g.title }) : null,
        g.lead ? el("p", { class: "lead", text: g.lead }) : null,
        el("div", { class: "blend-scale" }, [
          el("div", { class: "bs-zones" }, [
            el("span", { class: "bsz-int", text: "Interpolate" }),
            el("span", { class: "bsz-ext", text: "Extrapolate" }),
          ]),
          el("div", { class: "bs-bar" }, [
            el("i", { class: "grad", style: (g.legend || {}).grad ? `background:${g.legend.grad}` : null }),
            el("span", { class: "bs-mark", "aria-hidden": "true" }),
          ]),
          el("div", { class: "bs-ticks" }, [
            el("span", { class: "bst-0", text: "0 (A)" }),
            el("span", { class: "bst-1", text: "1.0 (B)" }),
            el("span", { class: "bst-15", text: "1.5" }),
          ]),
        ]),
        cardGrid,
        el("div", { class: "blend-tiles-head" }, [
          el("h4", { class: "blend-sub", text: "The robot executing each mix" }),
          showing,
        ]),
        tileLegend,
        stripBox,
        alphaRow,
        g.viewNote ? el("p", { class: "view-note", text: g.viewNote }) : null,
        table,
        el("p", { class: "note", text: g.note || "" }),
      ].filter(Boolean)
    );
    select(g.cases[0], false);
    return box;
  }

  function blend() {
    const stage = document.getElementById("blend-stage");
    const b = MEDIA.blend;
    if (!b) return stage.append(pending());
    if (b.intro) stage.append(el("p", { class: "lead", text: b.intro }));
    for (const g of b.groups || [{ cases: b.cases, stats: b.stats, note: b.note, legend: b.legend, colors: b.colors, cols: b.cols }]) stage.append(blendGroup({ viewNote: b.view_note, ...g }));
  }

  // ---------------------------------------------------------------- latent map
  const MOTION = [
    ["left", "#2a78d6"],
    ["right", "#eb6834"],
    ["up", "#e87ba4"],
    ["down", "#008300"],
    ["close", "#6250d6"],
    ["open", "#eda100"],
    ["still", "#898781"],
  ];
  const EMB = [
    ["libero", "LIBERO", "circle"],
    ["robocasa", "RoboCasa365", "square"],
    ["robolab", "RoboLab", "triangle"],
    ["robotwin", "RoboTwin", "diamond"],
    ["human", "Human", "plus"],
  ];
  if (((window.MAP_DATA || {}).points || []).some((p) => p.e === "hand_new")) EMB.push(["hand_new", "Your hand (new)", "star"]);
  const COLOR = Object.fromEntries(MOTION);
  const SHAPE = Object.fromEntries(EMB.map(([k, , s]) => [k, s]));

  function drawMarker(ctx, shape, x, y, r, stroke) {
    ctx.beginPath();
    if (shape === "circle") ctx.arc(x, y, r, 0, 2 * Math.PI);
    else if (shape === "square") ctx.rect(x - r * 0.88, y - r * 0.88, r * 1.76, r * 1.76);
    else if (shape === "triangle") {
      ctx.moveTo(x, y - r * 1.15);
      ctx.lineTo(x + r * 1.05, y + r * 0.75);
      ctx.lineTo(x - r * 1.05, y + r * 0.75);
      ctx.closePath();
    } else if (shape === "diamond") {
      ctx.moveTo(x, y - r * 1.2);
      ctx.lineTo(x + r * 1.0, y);
      ctx.lineTo(x, y + r * 1.2);
      ctx.lineTo(x - r * 1.0, y);
      ctx.closePath();
    } else if (shape === "star") {
      for (let k = 0; k < 10; k++) {
        const rr = k % 2 ? r * 0.5 : r * 1.25;
        const ang = -Math.PI / 2 + (k * Math.PI) / 5;
        if (k) ctx.lineTo(x + rr * Math.cos(ang), y + rr * Math.sin(ang));
        else ctx.moveTo(x + rr * Math.cos(ang), y + rr * Math.sin(ang));
      }
      ctx.closePath();
    } else {
      const a = r * 1.15,
        b = r * 0.42;
      ctx.moveTo(x - b, y - a);
      ctx.lineTo(x + b, y - a);
      ctx.lineTo(x + b, y - b);
      ctx.lineTo(x + a, y - b);
      ctx.lineTo(x + a, y + b);
      ctx.lineTo(x + b, y + b);
      ctx.lineTo(x + b, y + a);
      ctx.lineTo(x - b, y + a);
      ctx.lineTo(x - b, y + b);
      ctx.lineTo(x - a, y + b);
      ctx.lineTo(x - a, y - b);
      ctx.lineTo(x - b, y - b);
      ctx.closePath();
    }
    ctx.fill();
    if (stroke) ctx.stroke();
  }

  function latentMap() {
    const D = window.MAP_DATA;
    const canvas = document.getElementById("map-canvas");
    if (!D || !canvas) return;
    const ctx = canvas.getContext("2d");
    const P = D.points;
    const n = P.length;
    let method = 0;
    let from = D.methods[0].xy.map((p) => p.slice());
    let cur = from.map((p) => p.slice());
    let anim = null;
    let hover = -1;
    const offMotion = new Set();
    const offEmb = new Set();
    const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => ((a * 7919) % n) - ((b * 7919) % n));
    let W = 0,
      H = 0,
      dpr = 1;

    let fit = { s: 1, cx: 0, cy: 0 };
    const refit = () => {
      let x0 = Infinity,
        x1 = -Infinity,
        y0 = Infinity,
        y1 = -Infinity;
      for (const [x, y] of cur) {
        x0 = Math.min(x0, x);
        x1 = Math.max(x1, x);
        y0 = Math.min(y0, y);
        y1 = Math.max(y1, y);
      }
      const pad = 22;
      fit = { s: Math.min((W - 2 * pad) / (x1 - x0), (H - 2 * pad) / (y1 - y0)), cx: (x0 + x1) / 2, cy: (y0 + y1) / 2 };
    };
    const toScreen = (p) => [W / 2 + (p[0] - fit.cx) * fit.s, H / 2 - (p[1] - fit.cy) * fit.s];
    const active = (i) => !offMotion.has(P[i].l) && !offEmb.has(P[i].e);

    function resize() {
      dpr = window.devicePixelRatio || 1;
      const r = canvas.getBoundingClientRect();
      W = r.width;
      H = r.height;
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
      draw();
    }
    function draw() {
      refit();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);
      const rad = W < 500 ? 3.4 : 4.4;
      for (const pass of [0, 1]) {
        for (const i of order) {
          if (P[i].e === "hand_new") continue;
          const on = active(i);
          if ((pass === 0) === on) continue;
          const [x, y] = toScreen(cur[i]);
          ctx.globalAlpha = on ? 0.86 : 0.1;
          ctx.fillStyle = COLOR[P[i].l];
          drawMarker(ctx, SHAPE[P[i].e], x, y, P[i].e === "human" ? rad * 1.1 : rad);
        }
      }
      // added clips (stars) go on top
      ctx.strokeStyle = "#1b1d21";
      ctx.lineWidth = 1.2;
      for (let i = 0; i < n; i++) {
        if (P[i].e !== "hand_new") continue;
        const [x, y] = toScreen(cur[i]);
        ctx.globalAlpha = active(i) ? 1 : 0.12;
        ctx.fillStyle = COLOR[P[i].l];
        drawMarker(ctx, "star", x, y, rad * 1.9, true);
      }
      ctx.globalAlpha = 1;
      // Direct motion cluster labels on LAXE (ours) so skimmers read clusters without glancing up at the legend
      if (method === 0) {
        ctx.font = "700 12px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        for (const [k, color] of MOTION) {
          if (offMotion.has(k)) continue;
          const xs = [],
            ys = [];
          for (let i = 0; i < n; i++) {
            if (P[i].l !== k || !active(i)) continue;
            const [sx, sy] = toScreen(cur[i]);
            xs.push(sx);
            ys.push(sy);
          }
          if (xs.length < 5) continue;
          xs.sort((a, b) => a - b);
          ys.sort((a, b) => a - b);
          const mx = xs[Math.floor(xs.length / 2)];
          const my = ys[Math.floor(ys.length / 2)];
          const tw = ctx.measureText(k).width + 14;
          const th = 21;
          const bx = Math.max(6, Math.min(W - tw - 6, mx - tw / 2));
          const by = Math.max(6, Math.min(H - th - 6, my - th / 2));
          ctx.fillStyle = "rgba(255, 255, 255, 0.9)";
          ctx.strokeStyle = color;
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.roundRect(bx, by, tw, th, 10.5);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = color;
          ctx.fillText(k, bx + tw / 2, by + th / 2 + 0.5);
        }
      }
      if (hover >= 0) {
        const [x, y] = toScreen(cur[hover]);
        ctx.strokeStyle = "#1b1d21";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(x, y, rad + 5, 0, 2 * Math.PI);
        ctx.stroke();
      }
    }
    function setMethod(m) {
      if (m === method) return;
      method = m;
      from = cur.map((p) => p.slice());
      const to = D.methods[m].xy;
      const t0 = performance.now();
      const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
      cancelAnimationFrame(anim);
      const step = (now) => {
        const t = Math.min(1, (now - t0) / 900);
        const k = ease(t);
        for (let i = 0; i < n; i++) {
          cur[i][0] = from[i][0] + (to[i][0] - from[i][0]) * k;
          cur[i][1] = from[i][1] + (to[i][1] - from[i][1]) * k;
        }
        draw();
        if (t < 1) anim = requestAnimationFrame(step);
      };
      anim = requestAnimationFrame(step);
      renderTabs();
      renderAgree();
    }

    const tabs = document.getElementById("map-methods");
    function renderTabs() {
      tabs.replaceChildren(
        ...D.methods.map((m, i) =>
          el("button", { role: "tab", "aria-selected": i === method, text: m.name, onclick: () => setMethod(i) })
        )
      );
    }
    const agree = document.getElementById("map-agree");
    function renderAgree() {
      const m = D.methods[method];
      agree.replaceChildren(
        el("div", { html: `<b>Motion agreement across datasets</b><br>${m.name}: ${m.agree.toFixed(1)}%` }),
        ...D.methods.map((x, i) =>
          el("div", { class: "row-a" + (i === method ? " sel" : "") }, [
            el("span", { text: x.name }),
            el("div", { class: "bar" }, [el("i", { style: `width:${x.agree}%` })]),
            el("span", { text: x.agree.toFixed(1) }),
          ])
        )
      );
    }

    const legend = document.getElementById("map-legend");
    function swatch(color, shape) {
      const c = el("canvas", { width: 28, height: 28, style: "width:14px;height:14px" });
      const g = c.getContext("2d");
      g.fillStyle = color;
      drawMarker(g, shape, 14, 14, 9);
      return c;
    }
    function renderLegend() {
      const mItems = [el("span", { class: "leg-k", text: "Color = motion:" })];
      for (const [k, color] of MOTION) {
        mItems.push(
          el(
            "button",
            {
              class: offMotion.has(k) ? "off" : "",
              title: "Show or hide this motion",
              onclick: () => {
                offMotion.has(k) ? offMotion.delete(k) : offMotion.add(k);
                renderLegend();
                draw();
              },
            },
            [swatch(color, "circle"), k]
          )
        );
      }
      const eItems = [el("span", { class: "leg-k", text: "Shape = embodiment:" })];
      for (const [k, name, shape] of EMB) {
        eItems.push(
          el(
            "button",
            {
              class: offEmb.has(k) ? "off" : "",
              title: "Show or hide this embodiment",
              onclick: () => {
                offEmb.has(k) ? offEmb.delete(k) : offEmb.add(k);
                renderLegend();
                draw();
              },
            },
            [swatch("#555b66", shape), name]
          )
        );
      }
      legend.replaceChildren(
        el("span", { class: "leg-group" }, mItems),
        el("span", { class: "sep", "aria-hidden": "true" }),
        el("span", { class: "leg-group" }, eItems)
      );
    }

    const sprite = document.getElementById("map-sprite");
    const meta = document.getElementById("map-meta");
    let frameTimer = null;
    function preview(i) {
      clearInterval(frameTimer);
      if (i < 0) return;
      const p = P[i];
      const size = sprite.clientWidth;
      const rows = D.atlas_rows ? D.atlas_rows[p.a] : Math.min(D.rows_per_atlas, n - p.a * D.rows_per_atlas);
      sprite.style.backgroundImage = `url(assets/map/${D.atlases[p.a]})`;
      sprite.style.backgroundSize = `${D.frames * size}px ${rows * size}px`;
      let f = 0;
      const show = () => {
        sprite.style.backgroundPosition = `${-f * size}px ${-p.r * size}px`;
        f = (f + 1) % D.frames;
      };
      show();
      frameTimer = setInterval(show, 100);
      meta.innerHTML = `<b>${p.en}</b> &middot; <span style="color:${COLOR[p.l]};font-weight:600">${p.l}</span><br>${p.d}`;
    }
    function nearest(evt) {
      const r = canvas.getBoundingClientRect();
      const mx = evt.clientX - r.left,
        my = evt.clientY - r.top;
      let best = -1,
        bd = 14 * 14;
      for (let i = 0; i < n; i++) {
        if (!active(i)) continue;
        const [x, y] = toScreen(cur[i]);
        const d = (x - mx) ** 2 + (y - my) ** 2;
        if (d < bd) {
          bd = d;
          best = i;
        }
      }
      return best;
    }
    canvas.addEventListener("pointermove", (e) => {
      const i = nearest(e);
      if (i !== hover && i >= 0) {
        hover = i;
        preview(i);
        draw();
      }
    });
    canvas.addEventListener("pointerdown", (e) => {
      const i = nearest(e);
      if (i >= 0) {
        hover = i;
        preview(i);
        draw();
      }
    });
    window.addEventListener("resize", resize);
    renderTabs();
    renderLegend();
    renderAgree();
    resize();
    const firstNew = P.findIndex((p) => p.e === "hand_new");
    const first = firstNew >= 0 ? firstNew : P.findIndex((p) => p.e === "human" && p.l === "left");
    hover = first;
    draw();
    // Defer downloading the first ~1 MB map sprite atlas until #map is approaching the viewport.
    const mapSec = document.getElementById("map");
    if (mapSec) {
      const mapIo = new IntersectionObserver(
        (entries) => {
          if (!entries.some((e) => e.isIntersecting)) return;
          mapIo.disconnect();
          preview(hover >= 0 ? hover : first);
        },
        { rootMargin: "700px 0px" }
      );
      mapIo.observe(mapSec);
    } else {
      preview(first);
    }
  }

  // Each section runs only when the page has it, so a page can carry any subset of the sections.
  const SECTIONS = [
    ["hero", hero],
    ["hands", hands],
    ["switch", switcher],
    ["camera", camera],
    ["map", latentMap],
    ["robolab", robolab],
    ["pretrain", pretrainChart],
    ["blend", blend],
  ];
  for (const [id, run] of SECTIONS) if (document.getElementById(id)) run();

  // Tier 3: after the Hero's videos are buffered (or 2.5s cap), gently warm downstream sections and
  // unselected tabs 2 at a time so both scrolling and clicking later tabs feel instant.
  function scheduleBackgroundWarming() {
    // Wave 1: currently selected/visible below-the-fold videos in reading order.
    for (const secId of ["robolab", "hands", "switch", "blend"]) {
      const sec = document.getElementById(secId);
      if (!sec) continue;
      const vids = [...sec.querySelectorAll("video")];
      const cap = secId === "robolab" ? 6 : vids.length;
      for (let i = 0; i < cap; i++) warmer.enqueueElem(vids[i]);
    }
    // Wave 2: unselected tab videos (so clicking any tab later is instant) + remaining rollouts + map atlases.
    if (MEDIA.hands && MEDIA.hands.cases) {
      for (const c of MEDIA.hands.cases.slice(1)) {
        if (c.before && c.before.src) warmer.enqueueVideo(c.before.src);
        if (c.after && c.after.src) warmer.enqueueVideo(c.after.src);
      }
    }
    if (MEDIA.switcher && MEDIA.switcher.sources) {
      const s = MEDIA.switcher;
      for (const src of s.sources.slice(1)) {
        if (src.src) warmer.enqueueVideo(src.src);
        for (const t of s.targets || []) {
          const cell = s.cells[`${src.id}|${t.id}`];
          if (cell && cell.src) warmer.enqueueVideo(cell.src);
        }
      }
    }
    if (MEDIA.blend) {
      const groups = MEDIA.blend.groups || [MEDIA.blend];
      for (const g of groups) {
        for (const c of (g.cases || []).slice(1)) {
          if (c.tiles) for (const m of c.tiles) if (m && m.src) warmer.enqueueVideo(m.src);
          if (c.strip && c.strip.src) warmer.enqueueVideo(c.strip.src);
        }
      }
    }
    const rlSec = document.getElementById("robolab");
    if (rlSec) {
      for (const v of [...rlSec.querySelectorAll("video")].slice(6)) warmer.enqueueElem(v);
    }
    const D = window.MAP_DATA;
    if (D && D.atlases) {
      for (const a of D.atlases) warmer.enqueueImg(`assets/map/${a}`);
    }
    warmer.startIdle();
  }

  const heroVids = [...document.querySelectorAll("#hero-stage video")];
  if (!heroVids.length) {
    scheduleBackgroundWarming();
  } else {
    let kicked = false;
    const go = () => {
      if (kicked) return;
      kicked = true;
      scheduleBackgroundWarming();
    };
    const check = () => {
      if (heroVids.every((v) => v.readyState >= 3)) go();
    };
    for (const v of heroVids) {
      v.addEventListener("canplay", check, { once: true });
      v.addEventListener("canplaythrough", check, { once: true });
    }
    check();
    setTimeout(go, 2500);
  }

  // Scroll-revealed slim sticky top navbar with active-section highlight.
  const nav = document.getElementById("sticky-nav");
  const mast = document.querySelector(".masthead");
  if (nav && mast) {
    const items = [...nav.querySelectorAll(".sn-links a[href^='#']")]
      .map((a) => ({ a, sec: document.querySelector(a.getAttribute("href")) }))
      .filter((x) => x.sec);
    let navRaf = 0;
    const syncNav = () => {
      navRaf = 0;
      const past = mast.getBoundingClientRect().bottom < 0;
      nav.classList.toggle("show", past);
      let active = items[0] && items[0].a;
      for (const { a, sec } of items) {
        if (sec.getBoundingClientRect().top <= 110) active = a;
      }
      for (const { a } of items) a.classList.toggle("active", a === active);
    };
    const tickNav = () => {
      if (!navRaf) navRaf = requestAnimationFrame(syncNav);
    };
    window.addEventListener("scroll", tickNav, { passive: true });
    window.addEventListener("resize", tickNav, { passive: true });
    syncNav();
  }
})();
