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

  // The bridge is versioned by a hash of its own source.  A rerun creates a
  // new iframe, and the guard below stops the listeners being attached twice.
  // When the script itself changes, the old bridge is disposed and the new
  // one takes over - otherwise an update would need a page reload.
  const VERSION = "__VERSION__";
  const existing = parentWin.__tapalBridge;
  if (existing) {
    if (existing.version === VERSION) { existing.refresh(); return; }
    if (existing.dispose) existing.dispose();
  }

  // The opening view, keyed by the figure's revision so it survives a
  // re-run (which replaces the plot element).
  const homeRanges = parentWin.__tapalHome || (parentWin.__tapalHome = {});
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
  function homeKey(plot) {
    return (plot.layout && plot.layout.uirevision) || "tapal";
  }

  function rememberHome() {
    plots().forEach(function (plot) {
      const key = homeKey(plot);
      const x = plot.layout.xaxis && plot.layout.xaxis.range;
      const y = plot.layout.yaxis && plot.layout.yaxis.range;
      if (!x || !y) return;
      const span = x[1] - x[0];
      const known = homeRanges[key];
      // The home is the widest view the map has been in.  It used to be
      // the first one seen, which was captured before Plotly had finished
      // widening the range to preserve the aspect ratio, so "Reset view"
      // returned to a slightly different frame than the opening view.
      if (known && known.x[1] - known.x[0] >= span) return;
      // The range the chart is actually showing with, which is wider than
      // the nominal one because Plotly widens it to preserve the aspect
      // ratio.  Reset has to return to exactly this.
      homeRanges[key] = {x: x.slice(), y: y.slice()};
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
      // The home range is keyed by the figure's revision, not by the plot
      // element: looking it up with the element returned nothing, so
      // "Reset view" never restored anything.
      const home = homeRanges[homeKey(plot)];
      if (!home) return;
      try {
        parentWin.Plotly.relayout(plot, {
          "xaxis.range": home.x,
          "yaxis.range": home.y
        }, {transition: {duration: 420, easing: "cubic-in-out"}});
      } catch (e) { /* ignore */ }
    });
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
    // The toolbar triggers carry the icon only; the popover options keep
    // their label and get the icon in front of it, so they stay readable
    // and findable by name.
    const triggers = {
      tp_theme_popover: mode === "Light" ? ICONS.light
        : mode === "Dark" ? ICONS.dark : ICONS.auto,
      tp_settings_popover: ICONS.settings
    };
    Object.keys(triggers).forEach(function (key) {
      const host = parentDoc.querySelector('.st-key-' + key);
      if (!host) return;
      const btn = host.tagName === "BUTTON" ? host : host.querySelector("button");
      if (!btn) return;
      if (btn.dataset.tapalIcon === triggers[key]) return;
      btn.innerHTML = triggers[key];
      btn.dataset.tapalIcon = triggers[key];
      // The theme button names the mode it is in, so the state is clear
      // without opening the popover.
      const label = key === "tp_theme_popover"
        ? ("Theme: " + mode)
        : "Settings";
      btn.setAttribute("aria-label", label);
      btn.setAttribute("title", label);
    });

    // The theme options: icon first, then the word.  The chosen one is
    // marked with aria-pressed so the state is readable by a screen reader.
    const options = {
      tp_theme_System: ICONS.system,
      tp_theme_Light: ICONS.light,
      tp_theme_Dark: ICONS.dark
    };
    const active = {
      tp_theme_System: "System",
      tp_theme_Light: "Light",
      tp_theme_Dark: "Dark"
    };
    Object.keys(options).forEach(function (key) {
      const host = parentDoc.querySelector('.st-key-' + key);
      if (!host) return;
      const btn = host.querySelector("button");
      if (!btn) return;
      const label = (btn.innerText || "").trim();
      if (!label) return;
      if (btn.dataset.tapalIcon === options[key]) {
        // Keep the state in step even when the icon has not changed.
        btn.setAttribute("aria-pressed", mode === active[key] ? "true" : "false");
        return;
      }
      btn.innerHTML = options[key] + '<span class="tp-btn-label">' + label + "</span>";
      btn.dataset.tapalIcon = options[key];
      btn.setAttribute("aria-pressed", mode === active[key] ? "true" : "false");
    });

    // Filter chips are generated at run time, so they are matched by
    // pattern rather than by a fixed key.
    parentDoc.querySelectorAll('[class*="st-key-tp_chip_"]').forEach(function (host) {
      const btn = host.querySelector("button");
      if (!btn || btn.dataset.tapalIcon === ICONS.close) return;
      const label = (btn.innerText || "").trim();
      btn.innerHTML =
        '<span class="tp-chip-label">' + label.replace(/\s*×\s*$/, "") + "</span>" +
        ICONS.close;
      btn.dataset.tapalIcon = ICONS.close;
      btn.setAttribute("aria-label", "Remove filter " + label.replace(/\s*×\s*$/, ""));
    });

    // The tiny search-clear button carries the cross.  The "Clear
    // selection" button keeps its own label, which is already a good
    // accessible name.
    const searchClear = parentDoc.querySelector(".st-key-tp_search_clear");
    if (searchClear) {
      const btn = searchClear.querySelector("button");
      if (btn && btn.dataset.tapalIcon !== ICONS.close) {
        btn.innerHTML = ICONS.close;
        btn.dataset.tapalIcon = ICONS.close;
      }
      if (btn) btn.setAttribute("aria-label", "Clear the search");
    }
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
        district: fraction <= (bands.district || 0.85),
        taluka: fraction <= (bands.taluka || 0.55),
        detail: fraction <= (bands.detail || 0.24)
      };

      // Remember what was last applied: a trace without an explicit
      // "visible" property reads as undefined, so it cannot be used to
      // decide whether anything needs changing.
      const state = plot.__tapalLevels || (plot.__tapalLevels = {});
      const data = plot.data || [];
      const indices = [];
      const values = [];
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

  // ---- marquee ------------------------------------------------
  // One copy of the headlines, scrolled by script.  Duplicating the list
  // made screen readers read every headline twice.
  //
  // A single animation loop owns the offset and reads whichever track is
  // currently in the page.  Refreshing must not reset it: the offset is
  // only re-wrapped when the content actually changes length.
  let marqueeOffset = 0;
  let marqueeLast = performance.now();
  let marqueeWidth = 0;
  let marqueeRunning = false;

  function marqueeFrame(now) {
    const dt = Math.min((now - marqueeLast) / 1000, 0.25);
    marqueeLast = now;
    const mq = parentDoc.querySelector(".tp-marquee");
    const track = parentDoc.querySelector(".tp-marquee-track");
    if (track) {
      const width = track.scrollWidth;
      if (width > 0) {
        if (width !== marqueeWidth) {
          // New content: keep the offset inside the new width.
          marqueeWidth = width;
          marqueeOffset = -((-marqueeOffset) % width);
        }
        // The strip is scrolled by script, so the CSS "animation-play-state"
        // never paused it: the headlines moved out from under the pointer
        // and could not be clicked.  The scroll stops while the pointer is
        // over the strip.
        const hovered = mq && mq.matches(":hover");
        if (!hovered) {
          marqueeOffset -= dt * 30;
          if (-marqueeOffset >= marqueeWidth) {
            marqueeOffset += marqueeWidth;
          }
        }
        track.style.transform = "translateX(" + marqueeOffset + "px)";
      }
    }
    requestAnimationFrame(marqueeFrame);
  }

  function initMarquee() {
    if (marqueeRunning) return;
    marqueeRunning = true;
    requestAnimationFrame(marqueeFrame);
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

  // ---- fit the chart to its pane -----------------------------
  // The chart is sized by CSS and Plotly simply draws into its container.
  // Nothing is reported back to the server, so there is no stale height to
  // carry in the URL and no re-render loop.
  let lastPlotHeight = 0;

  function fitMap() {
    const plot = parentDoc.querySelector(".js-plotly-plot");
    if (!plot) return;
    const height = plot.clientHeight;
    if (!height || Math.abs(height - lastPlotHeight) < 8) return;
    lastPlotHeight = height;
    // The viewport is the user's.  A resize re-fits the plot to its
    // container, so the ranges are put back afterwards.
    const xr = plot.layout.xaxis && plot.layout.xaxis.range;
    const yr = plot.layout.yaxis && plot.layout.yaxis.range;
    try {
      parentWin.Plotly.Plots.resize(plot);
      if (xr && yr) {
        parentWin.Plotly.relayout(plot, {
          "xaxis.range": xr.slice(),
          "yaxis.range": yr.slice()
        });
      }
    } catch (e) { /* ignore */ }
  }

  // ---- pulse ------------------------------------------------------
  // The ring is breathed from here rather than by Plotly's own animation:
  // Plotly's loop does not repeat reliably, and cancelling one leaves the
  // ring stranded on a visible frame.  A restyle does not make Streamlit
  // re-render the chart, so this stays smooth and quiet.
  let pulseOn = false;
  let pulseTimer = null;
  // A generation counter closes the race where the cycle re-schedules
  // itself just after the stop cleared the timer.
  let pulseGeneration = 0;

  function pulseInfo(plot) {
    const meta = (plot.layout && plot.layout.meta) || {};
    return meta.pulse || {};
  }

  function pulseTick(generation, startedAt) {
    if (!pulseOn || generation !== pulseGeneration) return;
    const cycle = 1800;
    plots().forEach(function (plot) {
      const meta = (plot.layout && plot.layout.meta) || {};
      const trace = meta.pulse_trace;
      const info = pulseInfo(plot);
      if (trace === undefined || trace === null || !info.base_size) return;
      const phase = ((performance.now() - startedAt) % cycle) / cycle;
      // A mild shimmer around the pin: the halo grows only a little and
      // fades, so nearby pins and labels stay legible and the view never
      // appears to jump.
      const scale = 1.06 + 0.34 * Math.sin(Math.PI * phase);
      const alpha = 0.30 * Math.pow(Math.sin(Math.PI * phase), 1.4);
      try {
        parentWin.Plotly.restyle(plot, {
          "marker.size": info.base_size * scale,
          "marker.color": "rgba(" + info.rgb + "," + (alpha * 0.35).toFixed(4) + ")",
          "marker.line.color": "rgba(" + info.line_rgb + "," + alpha.toFixed(4) + ")"
        }, [trace]);
      } catch (e) { /* ignore */ }
    });
    if (!pulseOn || generation !== pulseGeneration) return;
    pulseTimer = parentWin.setTimeout(function () {
      pulseTick(generation, startedAt);
    }, 40);
  }

  function startPulse() {
    if (pulseOn) return;
    pulseOn = true;
    pulseGeneration += 1;
    // Make the pulse trace visible
    plots().forEach(function (plot) {
      const meta = (plot.layout && plot.layout.meta) || {};
      const trace = meta.pulse_trace;
      if (trace === undefined || trace === null) return;
      try {
        parentWin.Plotly.restyle(plot, {visible: true}, [trace]);
      } catch (e) { /* ignore */ }
    });
    pulseTick(pulseGeneration, performance.now());
  }

  function stopPulse() {
    pulseOn = false;
    pulseGeneration += 1;
    if (pulseTimer) {
      parentWin.clearTimeout(pulseTimer);
      pulseTimer = null;
    }
    // Hide the pulse trace
    plots().forEach(function (plot) {
      const meta = (plot.layout && plot.layout.meta) || {};
      const trace = meta.pulse_trace;
      if (trace === undefined || trace === null) return;
      try {
        parentWin.Plotly.restyle(plot, {visible: false}, [trace]);
      } catch (e) { /* ignore */ }
    });
  }

  function togglePulse(button) {
    // The button states the CURRENT state, so clicking switches it.
    const currentlyOn = button.getAttribute("data-state") === "on";
    if (currentlyOn) {
      stopPulse();
    } else {
      startPulse();
    }
    const next = currentlyOn ? "off" : "on";
    button.setAttribute("data-state", next);
    // The pressed state is what a screen reader announces, so it has to
    // follow the label.
    button.setAttribute("aria-pressed", next === "on" ? "true" : "false");
    button.textContent = currentlyOn ? "Pulse: Off" : "Pulse: On";
  }

  // ---- fit the panes to the viewport ----------------------------
  // The panes are the height of the space left below the header, so the
  // dashboard itself never scrolls: only the dispatch list does.
  // We set a CSS variable on :root so the panes size themselves via CSS.
  function fitPanes() {
    const pane = parentDoc.querySelector(".st-key-tp_map_pane");
    const feed = parentDoc.querySelector(".st-key-tp_feed_pane");
    if (!pane || !feed) return;
    const top = pane.getBoundingClientRect().top;
    if (top <= 0) return;
    // Set CSS variable for header height so CSS calc() works.
    // Use Math.round to avoid sub-pixel issues.
    const headerH = Math.round(top);
    parentDoc.documentElement.style.setProperty("--tp-header-h", headerH + "px");
  }

  // ---- name the dropdowns --------------------------------------
  // Every selectbox and multiselect gets a dropdown button labelled
  // "Open", so five of them read identically.  They are named after the
  // field they belong to.
  function labelDropdowns() {
    parentDoc.querySelectorAll(
      '[data-testid="stSelectbox"], [data-testid="stMultiSelect"]'
    ).forEach(function (host) {
      const input = host.querySelector("input[aria-label]");
      const name = input ? input.getAttribute("aria-label") : "";
      const button = host.querySelector('button[aria-label="Open"]');
      if (button && name) {
        button.setAttribute("aria-label", "Open " + name);
      }
    });
  }

  // ---- close an open dropdown on a second click -------------------
  // react-aria keeps the listbox open when the field is clicked again, so
  // a dropdown could be opened but not closed by clicking it.  Escape
  // worked, but the click-to-close behaviour is what a user expects.
  //
  // The state has to be read BEFORE the click: by the time the click
  // reaches the document, react-aria has already opened the listbox, and
  // closing it then would stop the dropdown from opening at all.
  let dropdownWasOpen = false;
  function rememberDropdownState(event) {
    const target = event.target;
    if (!target || !target.closest) {
      dropdownWasOpen = false;
      return;
    }
    const host = target.closest(
      '[data-testid="stSelectbox"], [data-testid="stMultiSelect"]'
    );
    const field = host && host.querySelector('[role="combobox"]');
    dropdownWasOpen = !!field && field.getAttribute("aria-expanded") === "true";
  }

  function onDropdownClick(event) {
    if (!dropdownWasOpen) return;
    const target = event.target;
    if (!target || !target.closest) return;
    // A click on an option belongs to react-aria; leave it alone.
    if (target.closest('[role="listbox"], [role="option"]')) return;
    const host = target.closest(
      '[data-testid="stSelectbox"], [data-testid="stMultiSelect"]'
    );
    if (!host) return;
    const field = host.querySelector('[role="combobox"]');
    if (!field || field.getAttribute("aria-expanded") !== "true") return;
    // The listbox is open: close it the way react-aria expects.
    const input = host.querySelector("input");
    if (input) {
      input.dispatchEvent(new KeyboardEvent("keydown", {
        key: "Escape", code: "Escape", keyCode: 27, which: 27, bubbles: true
      }));
      input.blur();
    }
  }

  // ---- name the landmarks --------------------------------------
  function nameLandmarks() {
    const main = parentDoc.querySelector('main[data-testid="stMain"]');
    if (main && !main.getAttribute("aria-label")) {
      main.setAttribute("aria-label", "Tapal dashboard");
    }
    // The bridge is decoration: it must not be a focus stop.
    const frame = parentDoc.querySelector("iframe.stIFrame");
    if (frame) {
      frame.setAttribute("tabindex", "-1");
      frame.setAttribute("aria-hidden", "true");
    }
  }

  // ---- keep the reader's place --------------------------------
  // The feed pane is replaced whenever the app re-runs, which sends the
  // reader back to the top.  The position is remembered and restored, so
  // paging and filtering do not throw away where they were.
  let feedElement = null;
  let feedScroll = 0;

  function keepFeedScroll() {
    const feed = parentDoc.querySelector(".st-key-tp_feed_pane");
    if (!feed) return;
    if (feed !== feedElement) {
      feedElement = feed;
      if (feedScroll > 0) {
        try { feed.scrollTop = feedScroll; } catch (e) { /* ignore */ }
      }
      return;
    }
    feedScroll = feed.scrollTop;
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
    fitMap();
    fitPanes();
    nameLandmarks();
    labelDropdowns();
    syncPulse();
    keepFeedScroll();
  }

  // Start the pulse when the figure with its frames first appears.
  let pulsePrimed = false;
  function syncPulse() {
    const button = parentDoc.querySelector('[data-mapctl="pulse"]');
    if (!button) return;
    const wanted = button.getAttribute("data-state") === "on";
    if (wanted && !pulsePrimed) {
      const ready = plots().some(function (plot) {
        const info = pulseInfo(plot);
        return !!info.base_size;
      });
      if (!ready) return;
      pulsePrimed = true;
      startPulse();
    } else if (!wanted && pulsePrimed) {
      pulsePrimed = false;
      stopPulse();
    }
    // Ensure button state matches actual pulse state
    const currentlyOn = pulseOn;
    if (button.getAttribute("data-state") === "on" !== currentlyOn) {
      button.setAttribute("data-state", currentlyOn ? "on" : "off");
      button.textContent = currentlyOn ? "Pulse: Off" : "Pulse: On";
    }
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
    // A popover keeps a second, empty trigger in the DOM once it has been
    // opened.  It has no name, so a screen reader announced it as an
    // unlabelled button, and it is a duplicate of the real trigger.
    parentDoc.querySelectorAll(
      '.st-key-tp_theme_popover button, .st-key-tp_settings_popover button'
    ).forEach(function (button) {
      const named = (button.innerText || "").trim() ||
        button.getAttribute("aria-label") || button.title;
      if (named) return;
      const box = button.getBoundingClientRect();
      if (box.width && box.height) {
        // Visible but nameless: give it a name rather than removing it.
        button.setAttribute("aria-label", "Open");
        return;
      }
      button.setAttribute("aria-hidden", "true");
      button.setAttribute("tabindex", "-1");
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
  function onMouseOver(event) {
    const target = event.target;
    const card = target && target.closest ? target.closest("[data-locality]") : null;
    if (!card) return;
    emphasise(card.getAttribute("data-locality"));
  }

  function onMouseOut(event) {
    const target = event.target;
    const card = target && target.closest ? target.closest("[data-locality]") : null;
    if (!card) return;
    clearEmphasis();
  }

  function onMapControlClick(event) {
    const target = event.target;
    if (!target || !target.getAttribute) return;
    const action = target.getAttribute("data-mapctl");
    if (!action) return;
    event.preventDefault();
    if (action === "zin") zoomBy(0.62);
    else if (action === "zout") zoomBy(1.62);
    else if (action === "reset") resetView();
    else if (action === "pulse") togglePulse(target);
  }

  function onMarqueeClick(event) {
    const target = event.target;
    if (!target || !target.getAttribute) return;
    const link = target.closest ? target.closest(".tp-marquee-item") : null;
    if (!link) return;
    const articleId = link.getAttribute("data-article-id");
    if (!articleId) return;
    // A synthetic headline points at a placeholder host that does not
    // resolve: opening it would leave the dashboard for a dead page.  It
    // selects the dispatch instead.
    const synthetic = link.getAttribute("data-demo") === "1";
    // The link opens the source article in a new tab; that default is not
    // prevented for a real story.  The feed is brought into view and the
    // pin is lit so the headline stays in sync with the map, without a
    // Streamlit rerun that would interrupt the tab that is opening.
    const card = parentDoc.querySelector('[data-article="' + articleId + '"]');
    if (card) {
      const feed = parentDoc.querySelector(".st-key-tp_feed_pane");
      if (feed) {
        const cr = card.getBoundingClientRect();
        const fr = feed.getBoundingClientRect();
        feed.scrollTo({
          top: feed.scrollTop + (cr.top - fr.top) - fr.height / 3,
          behavior: "smooth"
        });
      } else {
        card.scrollIntoView({behavior: "smooth", block: "center"});
      }
      emphasise(card.getAttribute("data-locality"));
    }
    if (synthetic) event.preventDefault();
  }

  // A theme choice re-opens the popover after the re-run, which leaves it
  // hanging open.  Close it once the choice has been applied.
  function onThemeChoice(event) {
    const target = event.target;
    if (!target || !target.closest) return;
    // The trigger's own key starts with "st-key-tp_theme_", so it has to
    // be excluded or opening the popover would immediately close it.
    if (target.closest(".st-key-tp_theme_popover")) return;
    if (!target.closest('[class*="st-key-tp_theme_"]')) return;
    parentWin.setTimeout(function () {
      const trigger = parentDoc.querySelector(".st-key-tp_theme_popover button");
      if (trigger && trigger.getAttribute("aria-expanded") === "true") {
        trigger.click();
      }
    }, 800);
  }

  parentDoc.addEventListener("click", onThemeChoice);
  parentDoc.addEventListener("mouseover", onMouseOver, true);
  parentDoc.addEventListener("mouseout", onMouseOut, true);
  parentDoc.addEventListener("pointerdown", rememberDropdownState, true);
  parentDoc.addEventListener("click", onMapControlClick);
  parentDoc.addEventListener("click", onMarqueeClick);
  parentDoc.addEventListener("click", onDropdownClick);

  function dispose() {
    parentDoc.removeEventListener("click", onThemeChoice);
    parentDoc.removeEventListener("mouseover", onMouseOver, true);
    parentDoc.removeEventListener("mouseout", onMouseOut, true);
    parentDoc.removeEventListener("click", onMapControlClick);
  }

  parentWin.__tapalBridge = {version: VERSION, refresh: refresh, dispose: dispose};
  refresh();
  parentWin.setInterval(refresh, 800);
  parentWin.addEventListener("resize", function () {
    lastPlotHeight = 0;
    fitMap();
    fitPanes();
  });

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
    """The bridge script with the icon set and a version hash embedded.

    The hash is taken from the template itself, so any change to the bridge
    makes a new script replace the old one in a live page.
    """
    import hashlib

    version = hashlib.sha256(TEMPLATE.encode("utf-8")).hexdigest()[:12]
    return (
        TEMPLATE.replace("__ICONS__", json.dumps(ICONS))
        .replace("__VERSION__", version)
    )
