"""Crawl the running dashboard and report what is broken.

Checks every tab in both themes for:
  * JavaScript errors and unhandled rejections
  * Python exceptions rendered into the page
  * horizontal overflow past the viewport
  * text that cannot be read against its background
  * elements that render but have no size
  * widgets that did not render

Usage:
    python scripts/audit_ui.py [base_url]
"""

from __future__ import annotations

import sys

from playwright.sync_api import sync_playwright

TABS = ["Map", "Briefing", "Pulse", "Ask"]

CONTRAST_JS = r"""
(() => {
  // "rgb(r, g, b)" has no alpha; "rgba(r, g, b, a)" does.  Parsing the
  // alpha out of the three-component form makes a solid black background
  // look transparent.
  function parse(colour) {
    const m = (colour || "").match(/^rgba?\(([^)]+)\)$/);
    if (!m) return null;
    const parts = m[1].split(",").map(x => parseFloat(x));
    if (parts.length < 3 || parts.some(x => isNaN(x))) return null;
    return {r: parts[0], g: parts[1], b: parts[2], a: parts.length > 3 ? parts[3] : 1};
  }
  function effectiveBackground(el) {
    let node = el;
    while (node && node.nodeType === 1) {
      const bg = getComputedStyle(node).backgroundColor;
      const parsed = parse(bg);
      if (parsed && parsed.a > 0.05) {
        if (parsed.a >= 0.95) return bg;
        // A translucent layer: blend it over what is behind it.
        const behind = effectiveBackground(node.parentElement || document.body);
        const back = parse(behind) || {r: 255, g: 255, b: 255, a: 1};
        const a = parsed.a;
        return "rgb(" + Math.round(parsed.r * a + back.r * (1 - a)) + ","
          + Math.round(parsed.g * a + back.g * (1 - a)) + ","
          + Math.round(parsed.b * a + back.b * (1 - a)) + ")";
      }
      node = node.parentElement;
    }
    return "rgb(255,255,255)";
  }
  function luminance(c) {
    const f = v => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); };
    return 0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b);
  }
  const bad = [];
  const seen = new Set();
  document.querySelectorAll("*").forEach(el => {
    if (el.children.length) return;              // leaf nodes only
    const text = (el.innerText || "").trim();
    if (!text || text.length < 2) return;
    const style = getComputedStyle(el);
    if (style.visibility === "hidden" || style.display === "none") return;
    if (parseFloat(style.opacity) < 0.2) return;
    const fg = parse(style.color);
    const bg = parse(effectiveBackground(el));
    if (!fg || !bg) return;
    const l1 = luminance(fg), l2 = luminance(bg);
    const ratio = (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
    const size = parseFloat(style.fontSize);
    const bold = parseInt(style.fontWeight, 10) >= 700;
    const large = size >= 24 || (size >= 18.66 && bold);
    const need = large ? 3.0 : 4.5;
    if (ratio < need) {
      const key = style.color + "|" + bg + "|" + text.slice(0, 24);
      if (seen.has(key)) return;
      seen.add(key);
      bad.push({
        text: text.slice(0, 46),
        color: style.color,
        background: bg,
        ratio: Math.round(ratio * 100) / 100,
        need: need,
        size: size,
        tag: el.tagName
      });
    }
  });
  return bad;
})()
"""

OVERFLOW_JS = r"""
(() => {
  const vw = document.documentElement.clientWidth;
  const bad = [];
  function clipped(el) {
    // Content inside a scroller or a clipping box is not an overflow bug:
    // the marquee, for instance, is wider than the viewport on purpose.
    let node = el.parentElement;
    while (node && node.nodeType === 1) {
      const s = getComputedStyle(node);
      if (s.overflowX === "hidden" || s.overflowX === "clip" ||
          s.overflow === "hidden" || s.overflow === "clip") return true;
      node = node.parentElement;
    }
    return false;
  }
  document.querySelectorAll("body *").forEach(el => {
    const r = el.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) return;
    if (r.right > vw + 2) {
      const style = getComputedStyle(el);
      if (style.position === "absolute" || style.position === "fixed") return;
      if (clipped(el)) return;
      bad.push({
        tag: el.tagName,
        cls: (el.className || "").toString().slice(0, 60),
        right: Math.round(r.right),
        viewport: vw,
        text: (el.innerText || "").trim().slice(0, 34)
      });
    }
  });
  return bad.slice(0, 12);
})()
"""

ZERO_JS = r"""
(() => {
  // A widget inside an inactive tab, or one that is hidden on purpose, is
  // legitimately zero-sized.  Only flag widgets that are visible on screen.
  function hidden(el) {
    let node = el;
    while (node && node.nodeType === 1) {
      const s = getComputedStyle(node);
      if (s.display === "none" || s.visibility === "hidden") return true;
      if (node.getAttribute && node.getAttribute("aria-hidden") === "true") return true;
      node = node.parentElement;
    }
    return false;
  }
  const bad = [];
  document.querySelectorAll('[data-testid="stButton"] button, [data-testid="stSelectbox"] button').forEach(el => {
    if (hidden(el)) return;
    const r = el.getBoundingClientRect();
    if (r.width < 4 || r.height < 4) {
      bad.push({tag: el.tagName, text: (el.innerText || "").trim().slice(0, 30), w: Math.round(r.width), h: Math.round(r.height)});
    }
  });
  return bad.slice(0, 10);
})()
"""


def audit(page, label: str) -> list[str]:
    findings = []
    body = page.inner_text("body")
    for marker in ("Traceback", "StreamlitAPIException", "StreamlitDuplicateElementId",
                   "KeyError", "TypeError", "ValueError", "AttributeError"):
        if marker in body:
            findings.append(f"  [{label}] exception marker in page: {marker}")
    for block in page.locator('[data-testid="stException"]').all():
        findings.append(f"  [{label}] Streamlit exception: {block.inner_text()[:180]}")

    contrast = page.evaluate(CONTRAST_JS)
    for item in contrast:
        findings.append(
            f"  [{label}] low contrast {item['ratio']} (need {item['need']}) "
            f"{item['color']} on {item['background']} "
            f"<{item['tag']}> {item['text']!r}"
        )
    for item in page.evaluate(OVERFLOW_JS):
        findings.append(
            f"  [{label}] overflows viewport: <{item['tag']}> right={item['right']} "
            f"vw={item['viewport']} {item['text']!r} class={item['cls']!r}"
        )
    for item in page.evaluate(ZERO_JS):
        findings.append(
            f"  [{label}] zero-size widget: <{item['tag']}> {item['text']!r} "
            f"{item['w']}x{item['h']}"
        )
    return findings


def main() -> int:
    base = sys.argv[1] if len(sys.argv) > 1 else "http://192.168.1.3:8501"
    findings: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1680, "height": 1150})
        console_errors: list[str] = []
        page.on("console", lambda m: console_errors.append(m.text)
                if m.type == "error" else None)
        page.on("pageerror", lambda e: console_errors.append(f"PAGEERROR {e}"))

        page.goto(base, wait_until="networkidle", timeout=90_000)
        page.wait_for_timeout(14_000)

        for theme in ("Dark", "Light"):
            # Switch the theme through the popover.  It may already be open
            # after the previous choice, so only click the trigger when it
            # is closed.
            trigger = page.locator(".st-key-tp_theme_popover button").first
            if trigger.get_attribute("aria-expanded") != "true":
                trigger.click()
                page.wait_for_timeout(2200)
            page.locator(f'.st-key-tp_theme_{theme} button').first.click()
            page.wait_for_timeout(4500)
            body_bg = page.evaluate(
                "getComputedStyle(document.body).backgroundColor")
            print(f"--- theme {theme}: body {body_bg}")

            for tab in TABS:
                try:
                    page.get_by_role("tab", name=tab).first.click()
                    page.wait_for_timeout(2600)
                except Exception as exc:  # noqa: BLE001
                    findings.append(f"  [{theme}/{tab}] tab click failed: {exc}")
                    continue
                now_bg = page.evaluate(
                    "getComputedStyle(document.body).backgroundColor")
                print(f"    tab {tab}: body {now_bg}")
                findings.extend(audit(page, f"{theme}/{tab}"))

        for err in console_errors[:20]:
            findings.append(f"  [console] {err[:180]}")

        browser.close()

    print("\n=== FINDINGS ===")
    if not findings:
        print("  none")
    else:
        for line in findings:
            print(line)
    print(f"\n{len(findings)} finding(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
