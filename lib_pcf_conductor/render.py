"""HTML for the Conductor tab. Plain HTML and inline styles that read on
light and dark themes (gradio 3.41 and 4.x, Lobe Theme)."""

from __future__ import annotations

from html import escape

LEVEL = {"red": ("#e5484d", "Conflict"), "amber": ("#f5a524", "Possible"), "info": ("#8b8d98", "Note")}
ON = "rgba(79, 124, 255, .80)"
OFF = "rgba(128, 128, 128, .14)"
BAR = "rgba(255, 140, 60, .85)"
BAR_RANGE = "rgba(255, 140, 60, .30)"


def _e(x):
    return escape(str(x))


def _fmt(x):
    return f"{x:.0f}" if abs(x - round(x)) < 0.05 else f"{x:.1f}"


def timeline(rows, lo, hi, measured=None, title=""):
    """rows: [(label, [bool per step])]; lo/hi: passes per step (estimate);
    measured: passes per step from a run, or None."""
    n = max([len(lo)] + [len(r[1]) for r in rows]) if (rows or lo) else 0
    if n == 0:
        return ""
    cols = f"150px repeat({n}, minmax(2px, 1fr))"
    out = [f'<div class="pcf-tl" style="display:grid;grid-template-columns:{cols};gap:2px 1px;'
           'align-items:center;font-size:12px;margin:6px 0 2px">']
    # step numbers, about 10 labels whatever n is
    every = max(1, round(n / 10))
    out.append('<div style="opacity:.7">step</div>')
    for i in range(n):
        out.append(f'<div style="text-align:center;opacity:.6;font-size:10px">{i + 1 if (i % every == 0 or i == n - 1) else ""}</div>')
    for label, active in rows:
        out.append(f'<div style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis" title="{_e(label)}">{_e(label)}</div>')
        for i in range(n):
            on = i < len(active) and active[i]
            out.append(f'<div style="height:12px;border-radius:2px;background:{ON if on else OFF}"></div>')
    # passes per step
    values = measured if measured is not None else hi
    top = max([1.0] + list(hi) + list(values or []))
    out.append('<div style="white-space:nowrap">Model passes / step</div>')
    for i in range(n):
        if measured is not None:
            v = measured[i] if i < len(measured) else 0
            h = max(2, round(28 * v / top))
            tip = f"step {i + 1}: {_fmt(v)} passes measured"
            if i < len(lo):
                tip += f" (estimate {_fmt(lo[i])}" + (f"-{_fmt(hi[i])}" if hi[i] != lo[i] else "") + ")"
            out.append(f'<div title="{_e(tip)}" style="height:30px;display:flex;align-items:flex-end">'
                       f'<div style="width:100%;height:{h}px;background:{BAR};border-radius:2px 2px 0 0"></div></div>')
        else:
            a, b = lo[i], hi[i]
            ha, hb = max(2, round(28 * a / top)), max(2, round(28 * b / top))
            tip = f"step {i + 1}: {_fmt(a)}" + (f" to {_fmt(b)}" if b != a else "") + " passes"
            out.append(f'<div title="{_e(tip)}" style="height:30px;display:flex;flex-direction:column;justify-content:flex-end">'
                       f'<div style="width:100%;height:{hb - ha}px;background:{BAR_RANGE}"></div>'
                       f'<div style="width:100%;height:{ha}px;background:{BAR};border-radius:0 0 0 0"></div></div>')
    out.append("</div>")
    head = f'<div style="font-weight:600;margin-top:10px">{_e(title)}</div>' if title else ""
    return head + "".join(out)


def conflicts(items):
    if not items:
        return ('<div style="margin:8px 0;padding:6px 10px;border-radius:6px;background:rgba(48,164,108,.15)">'
                "No conflicts among what the Conductor knows about.</div>")
    order = {"red": 0, "amber": 1, "info": 2}
    rows = []
    for level, pair, text, basis in sorted(items, key=lambda x: order.get(x[0], 3)):
        color, word = LEVEL.get(level, LEVEL["info"])
        rows.append(
            f'<tr><td style="padding:4px 8px;white-space:nowrap"><span style="display:inline-block;width:9px;height:9px;'
            f'border-radius:50%;background:{color};margin-right:6px"></span>{word}</td>'
            f'<td style="padding:4px 8px;font-weight:600">{_e(pair)}</td>'
            f'<td style="padding:4px 8px">{_e(text)}</td>'
            f'<td style="padding:4px 8px;opacity:.7;white-space:nowrap">{_e(basis)}</td></tr>')
    return ('<table style="width:100%;border-collapse:collapse;font-size:12.5px;margin:6px 0">'
            '<tr style="opacity:.7;text-align:left"><th style="padding:4px 8px">Level</th><th style="padding:4px 8px">Pair</th>'
            '<th style="padding:4px 8px">What happens</th><th style="padding:4px 8px">Basis</th></tr>'
            + "".join(rows) + "</table>")


def _names(items):
    return ", ".join(_e(o["name"]) for o in items) if items else '<span style="opacity:.6">none</span>'


def hook_chain(chain, log):
    if not chain:
        return '<div style="opacity:.7">The hook chain of this pass was not read.</div>'
    rows = [
        ("CFG function (one slot)", " → ".join(_e(o["name"]) for o in chain.get("cfg", []))
         or '<span style="opacity:.6">WebUI default CFG</span>'),
        ("Pre-CFG, in run order", _names(chain.get("pre", []))),
        ("Post-CFG, in run order", _names(chain.get("post", []))),
        ("Model call wrapper", " → ".join(_e(o["name"]) for o in chain.get("wrapper", []))
         or '<span style="opacity:.6">none</span>'),
    ]
    if chain.get("calc_batch"):
        rows.append(("Cond/uncond batch runner", " → ".join(_e(o["name"]) for o in chain["calc_batch"])))
    if chain.get("modifiers"):
        rows.append(("Conditioning modifiers", _names(chain["modifiers"])))
    patched = []
    for name, owners_ in (chain.get("patches") or {}).items():
        if owners_:
            patched.append(f"{_e(name)}: {_names(owners_)}")
    for name, table in (chain.get("replace") or {}).items():
        if table:
            who = sorted({o['name'] for _, o in table})
            patched.append(f"{_e(name)} (replaces {len(table)} blocks): {', '.join(_e(w) for w in who)}")
    rows.append(("Attention / UNet block patches", "<br>".join(patched) or '<span style="opacity:.6">none</span>'))
    if chain.get("cfg1_off"):
        rows.append(("CFG 1 optimisation", "off (the negative pass always runs)"))
    html = ['<table style="width:100%;border-collapse:collapse;font-size:12.5px;margin:6px 0">']
    for k, v in rows:
        html.append(f'<tr><td style="padding:3px 8px;opacity:.75;white-space:nowrap;vertical-align:top;width:190px">{k}</td>'
                    f'<td style="padding:3px 8px">{v}</td></tr>')
    html.append("</table>")
    if log:
        items = []
        for r in log:
            what = r["method"].replace("set_model_", "").replace("sampler_", "")
            items.append(f"<li>{_e(r['name'])}: <code>{_e(what)}</code>"
                         + (f' <span style="opacity:.6">({_e(r["fn"]["label"])})</span>' if r.get("fn") else "")
                         + "</li>")
        html.append('<details style="margin:4px 0"><summary style="cursor:pointer;opacity:.8">'
                    f"Hook install order ({len(log)} calls)</summary><ol style=\"margin:4px 0 4px 18px;font-size:12px\">"
                    + "".join(items) + "</ol></details>")
    return "".join(html)


def summary(lines):
    return ('<div style="display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;margin:4px 0 6px">'
            + "".join(f"<div>{line}</div>" for line in lines) + "</div>")


def note(text):
    return f'<div style="opacity:.75;font-size:12px;margin:4px 0">{text}</div>'
