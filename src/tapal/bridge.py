"""The client-side bridge that connects the map and the feed.

The script runs inside a same-origin iframe, so it can reach the page DOM
and the parent's Plotly instance.  Everything here is client side: no
Streamlit rerun is triggered, so scrolling and zooming stay smooth.

Two rules keep it safe across Streamlit reruns:

* The bridge is installed once on the parent window and reused.  A rerun
  creates a new iframe, but the delegated listeners on the parent document
  survive, so they are not attached twice.
* Nothing is ever moved in the DOM.  Streamlit owns the nodes it renders
  and reconciles them on the next run, so a node that was moved into
  another container is simply lost.  The controls are repositioned with
  absolute positioning instead.
"""

from __future__ import annotations

import json

from tapal.icons import ALL as ICONS

TEMPLATE = r"""
<script>
(function () {
  const parentDoc = window.parent.document;
  const parentWin = window.parent;
  if (!parentDoc) return;
  const ICONS = __ICONS__;

  const existing = parentWin.__tapalBridge;
  if (existing) { existing.refresh(); return; }

  const homeRanges = new WeakMap();
  let observer = null;

  function plots() {
    return Array.from(parentDoc.querySelectorAll(".js-plotly-plot"));
  }

  function pinIndex(plot, locality) {
    const data = plot.data || [];
    for (let i = 0; i < data.length; i++) {
      const custom = data[i].customdata;
      if (!custom) continue;
      for (let j = 0; j < custom.length; j++) {
        const row = custom[j];
        if (row && row[0] === locality) return {curve: i, point: j};
      }
    }
    return null;
  }

  function emphasise(locality) {
    if (!locality || !parentWin.Plotly || !parentWin.Plotly.Fx) return;
    plots().forEach(function (plot) {
      const found = pinIndex(plot, locality);
      if (!found) return;
      try {
        parentWin.Plotly.Fx.hover(plot, [
          {curveNumber: found.curve, pointNumber: found.point}
        ]);
      } catch (e) { /* the plot may not be ready yet */ }
    });
  }

  function clearEmphasis() {
    if (!parentWin.Plotly || !parentWin.Plotly.Fx) return;
    plots().forEach(function (plot) {
      try { parentWin.Plotly.Fx.unhover(plot); } catch (e) { /* ignore */ }
    });
  }

  // ---- map controls -------------------------------------------
  // Reset returns to the full Goa geographic view.  The nominal range is
  // used so the result does not depend on the width of the container the
  // chart happens to be in; Plotly then widens the x axis to preserve the
  // aspect ratio.
  function rememberHome() {
    plots().forEach(function (plot) {
      if (homeRanges.has(plot)) return;
      const meta = (plot.layout && plot.layout.meta) || {};
      const home = meta.home_range;
      const x = plot.layout.xaxis.range;
      const y = plot.layout.yaxis.range;
      if (!x || !y) return;
      homeRanges.set(plot, {
        x: home ? home.x.slice() : x.slice(),
        y: home ? home.y.slice() : y.slice()
      });
    });
  }

  function zoomBy(factor) {
    rememberHome();
    plots().forEach(function (plot) {
      const x = plot.layout.xaxis.range;
      const y = plot.layout.yaxis.range;
      if (!x || !y) return;
      const cx = (x[0] + x[1]) / 2;
      const cy = (y[0] + y[1]) / 2;
      const halfX = (x[1] - x[0]) / 2 * factor;
      const halfY = (y[1] - y[0]) / 2 * factor;
      try {
        parentWin.Plotly.relayout(plot, {
          "xaxis.range": [cx - halfX, cx + halfX],
          "yaxis.range": [cy - halfY, cy + halfY]
        }, {transition: {duration: 320, easing: "cubic-in-out"}});
      } catch (e) { /* ignore */ }
    });
  }

  function resetView() {
    rememberHome();
    plots().forEach(function (plot) {
      const home = homeRanges.get(plot);
      if (!home) return;
      try {
        parentWin.Plotly.relayout(plot, {
          "xaxis.range": home.x,
          "yaxis.range": home.y
        }, {transition: {duration: 420, easing: "cubic-in-out"}});
      } catch (e) { /* ignore */ }
    });
  }

  function togglePulse(button) {
    const on = button.getAttribute("data-state") === "on";
    plots().forEach(function (plot) {
      const meta = (plot.layout && plot.layout.meta) || {};
      const trace = meta.pulse_trace;
      const interval = meta.pulse_interval_ms || 55;
      if (on) {
        try {
          parentWin.Plotly.animate(plot, [{
            frame: {duration: interval, redraw: false},
            transition: {duration: 0, easing: "linear"},
            fromcurrent: true,
            mode: "immediate"
          }], {
            frame: {duration: interval, redraw: false},
            transition: {duration: 0, easing: "linear"},
            fromcurrent: true,
            mode: "immediate"
          });
        } catch (e) { /* ignore */ }
      } else if (trace !== undefined && trace !== null) {
        try {
          parentWin.Plotly.animate(plot, null, {mode: "immediate"});
          parentWin.Plotly.restyle(plot, {visible: false}, [trace]);
        } catch (e) { /* ignore */ }
      }
    });
    button.setAttribute("data-state", on ? "off" : "on");
    button.textContent = on ? "Pulse: Off" : "Pulse: On";
  }

  // ---- icons --------------------------------------------------
  // The toolbar icons are drawn from scratch and injected here, so they
  // inherit currentColor and look identical on every platform.
  function themeName() {
    const state = parentDoc.getElementById("tapal-theme-state");
    return (state && state.getAttribute("data-theme")) || "System";
  }

  function injectIcons() {
    const mode = themeName();
    const wanted = {
      tp_theme_popover: mode === "Light" ? ICONS.light
        : mode === "Dark" ? ICONS.dark : ICONS.auto,
      tp_settings_popover: ICONS.settings,
      tp_theme_system: ICONS.system,
      tp_theme_light: ICONS.light,
      tp_theme_dark: ICONS.dark,
      tp_search_clear: ICONS.close,
      tp_clear_selection: ICONS.close
    };
    Object.keys(wanted).forEach(function (key) {
      const host = parentDoc.querySelector('.st-key-' + key);
      if (!host) return;
      const btn = host.tagName === "BUTTON" ? host : host.querySelector("button");
      if (!btn) return;
      if (btn.dataset.tapalIcon === wanted[key]) return;
      btn.innerHTML = wanted[key];
      btn.dataset.tapalIcon = wanted[key];
      btn.setAttribute(
        "aria-label",
        key.replace("tp_", "").replace(/_/g, " ")
      );
    });

    // Filter chips are generated at run time, so they are matched by
    // pattern rather than by a fixed key.
    parentDoc.querySelectorAll('[class*="st-key-tp_chip_"]').forEach(function (host) {
      const btn = host.querySelector("button");
      if (!btn || btn.dataset.tapalIcon === ICONS.close) return;
      const label = (btn.innerText || "").trim();
      btn.innerHTML =
        '<span class="tp-chip-label">' + label.replace(/\s*\u00d7\s*$/, "") + "</span>" +
        ICONS.close;
      btn.dataset.tapalIcon = ICONS.close;
      btn.setAttribute("aria-label", "Remove filter " + label.replace(/\s*\u00d7\s*$/, ""));
    });
  }

  // ---- marquee ------------------------------------------------
  // One copy of the headlines, scrolled by script.  Duplicating the list
  // made screen readers read every headline twice.
  function initMarquee() {
    const track = parentDoc.querySelector(".tp-marquee-track");
    if (!track) return;
    if (track.__tapalMarquee) { track.__tapalMarquee.reset(); return; }
    let offset = 0;
    let last = performance.now();
    const state = {
      reset: function () { offset = 0; last = performance.now(); }
    };
    track.__tapalMarquee = state;
    function frame(now) {
      const dt = Math.min((now - last) / 1000, 0.1);
      last = now;
      const width = track.scrollWidth;
      if (width > 0) {
        offset -= dt * 26;
        if (-offset >= width) offset += width;
        track.style.transform = "translateX(" + offset + "px)";
      }
      requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  }

  // ---- keyboard ------------------------------------------------
  function initKeyboard() {
    if (parentWin.__tapalKeys) return;
    parentWin.__tapalKeys = true;
    parentDoc.addEventListener("keydown", function (event) {
      const tag = (event.target && event.target.tagName) || "";
      const typing = tag === "INPUT" || tag === "TEXTAREA";
      if (event.key === "/" && !typing) {
        event.preventDefault();
        const box = parentDoc.querySelector('[data-testid="stTextInput"] input');
        if (box) { box.focus(); box.select(); }
      } else if (event.key === "Escape") {
        if (typing) {
          event.target.blur();
          return;
        }
        // Clear the map selection through the button the app owns.
        const clear = parentDoc.querySelector(
          '.st-key-tp_clear_selection button');
        if (clear) clear.click();
      }
    });
  }

  // ---- level of detail ----------------------------------------
  // The map carries every label level.  Which levels are shown depends on
  // how far the map is zoomed: districts when the whole state is visible,
  // the talukas as you zoom in, and towns and localities when an area is
  // focused.  A dense area is therefore never crowded out - its names wait
  // for the zoom.
  function applyLevels() {
    plots().forEach(function (plot) {
      const meta = (plot.layout && plot.layout.meta) || {};
      const bands = meta.lod_bands || {};
      const full = meta.full_span;
      const range = plot.layout.xaxis && plot.layout.xaxis.range;
      if (!full || !range) return;
      const span = Math.abs(range[1] - range[0]);
      const fraction = span / full;
      const show = {
        state: true,
        district: true,
        taluka: fraction <= (bands.taluka || 0.55),
        detail: fraction <= (bands.detail || 0.24)
      };

      // Remember what was last applied: a trace without an explicit
      // "visible" property reads as undefined, so it cannot be used to
      // decide whether anything needs changing.
      const state = plot.__tapalLevels || (plot.__tapalLevels = {});
      const indices = [];
      const values = [];
      const data = plot.data || [];
      for (let i = 0; i < data.length; i++) {
        const lod = data[i].meta && data[i].meta.lod;
        if (!lod) continue;
        const visible = show[lod] ? true : false;
        if (state[i] === visible) continue;
        state[i] = visible;
        indices.push(i);
        values.push(visible);
      }
      if (!indices.length) return;
      try {
        parentWin.Plotly.restyle(plot, {visible: values}, indices);
      } catch (e) { /* ignore */ }
    });
  }

  // ---- refresh after every Streamlit rerun -------------------
  function refresh() {
    rememberHome();
    cleanPopover();
    floatControls();
    observeCards();
    injectIcons();
    initMarquee();
    initKeyboard();
    applyCompact();
    applyLevels();
  }

  // Compact cards: the toggle's state lives in Streamlit, so the class is
  // read from a marker the app renders.
  function applyCompact() {
    const marker = parentDoc.getElementById("tapal-compact");
    const host = parentDoc.querySelector('[data-testid="stAppViewContainer"]');
    if (!host) return;
    const on = marker && marker.getAttribute("data-compact") === "1";
    host.classList.toggle("tp-compact", !!on);
  }

  // The settings trigger carries a Material "expand_more" glyph that
  // shows up as stray text next to the gear.
  function cleanPopover() {
    parentDoc.querySelectorAll(
      '[data-testid="stPopover"] button [data-testid="stIconMaterial"]'
    ).forEach(function (el) {
      const holder = el.closest("div[aria-hidden='true']") || el;
      if (holder && holder.parentElement) holder.remove();
      else el.remove();
    });
  }

  // Float the controls over the chart by positioning them, never by moving
  // them: Streamlit reconciles the nodes it owns, and a node moved into
  // another container disappears on the next rerun.
  function floatControls() {
    const row = parentDoc.querySelector(".tp-mapctl-row");
    const plot = parentDoc.querySelector(".js-plotly-plot");
    if (!row || !plot) return;
    const pr = plot.getBoundingClientRect();
    // On another tab the chart is hidden and its box is empty.  Positioning
    // from that box would throw the controls across the page and cover the
    // tab bar.
    if (!pr.width || !pr.height || pr.width < 40) {
      row.style.display = "none";
      return;
    }
    row.style.display = "";
    const host = row.offsetParent || parentDoc.body;
    if (getComputedStyle(host).position === "static") {
      host.style.position = "relative";
    }
    const hr = host.getBoundingClientRect();
    row.style.position = "absolute";
    row.style.left = Math.round(pr.left - hr.left + 12) + "px";
    row.style.top = Math.round(pr.top - hr.top + 12) + "px";
    row.style.margin = "0";
    row.style.zIndex = "20";
  }

  function observeCards() {
    if (!parentWin.IntersectionObserver) return;
    if (!observer) observer = new parentWin.IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting) return;
        emphasise(entry.target.getAttribute("data-locality"));
      });
    }, {threshold: 0.7});
    parentDoc.querySelectorAll("[data-locality]").forEach(function (el) {
      if (!el.dataset.tapalObserved) {
        el.dataset.tapalObserved = "1";
        observer.observe(el);
      }
    });
  }

  // Delegated listeners live on the parent document, which survives
  // Streamlit reruns, so they are attached exactly once.
  parentDoc.addEventListener("mouseover", function (event) {
    const target = event.target;
    const card = target && target.closest ? target.closest("[data-locality]") : null;
    if (!card) return;
    emphasise(card.getAttribute("data-locality"));
  }, true);

  parentDoc.addEventListener("mouseout", function (event) {
    const target = event.target;
    const card = target && target.closest ? target.closest("[data-locality]") : null;
    if (!card) return;
    clearEmphasis();
  }, true);

  parentDoc.addEventListener("click", function (event) {
    const target = event.target;
    if (!target || !target.getAttribute) return;
    const action = target.getAttribute("data-mapctl");
    if (!action) return;
    event.preventDefault();
    if (action === "zin") zoomBy(0.62);
    else if (action === "zout") zoomBy(1.62);
    else if (action === "reset") resetView();
    else if (action === "pulse") togglePulse(target);
  });

  parentWin.__tapalBridge = {refresh: refresh};
  refresh();
  parentWin.setInterval(refresh, 800);

  // Re-evaluate the level of detail whenever the map is zoomed, so the
  // labels follow the zoom without waiting for the poll.
  function watchZoom() {
    plots().forEach(function (plot) {
      if (plot.__tapalZoomWatched) return;
      plot.__tapalZoomWatched = true;
      plot.on("plotly_relayout", function () {
        applyLevels();
        rememberHome();
      });
    });
  }
  parentWin.setInterval(watchZoom, 900);
})();
</script>
"""


def script() -> str:
    """The bridge script with the icon set embedded."""
    return TEMPLATE.replace("__ICONS__", json.dumps(ICONS))
