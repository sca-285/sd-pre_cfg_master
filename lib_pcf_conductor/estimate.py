"""What a generation will cost and where extensions clash, from the settings.

Costs are model passes per step: one pass is one forward of the diffusion
model over the image batch (cond and uncond together count as 2). Numbers
for Steer follow its own code (lib_steer/guidance.py); for extensions whose
settings this can't read, only their presence is known.
"""

from __future__ import annotations

import math

STEER_EXTRA = ("pag", "seg", "sag", "tpg", "swg")       # one extra cond pass each (SWG: per window)
STEER_CFG = ("fdg", "apg", "chg", "ag")                  # live in the single CFG function slot
STEER_NAMES = {"fdg": "FDG", "apg": "APG", "pag": "PAG", "seg": "SEG", "sag": "SAG", "nag": "NAG",
               "ag": "AG", "tpg": "TPG", "chg": "CHG", "swg": "SWG"}
LATENT_FACTOR = 8

RED, AMBER, INFO = "red", "amber", "info"


# ------------------------------------------------------------------ schedule
def karras_sigmas(n, sigma_min=0.0292, sigma_max=14.6146, rho=7.0):
    """The Karras schedule, used to place Pre-CFG's sigma windows on steps
    before a run (after a run the real sigmas are used)."""
    if n <= 1:
        return [sigma_max]
    lo, hi = sigma_min ** (1 / rho), sigma_max ** (1 / rho)
    return [(hi + i / (n - 1) * (lo - hi)) ** rho for i in range(n)]


def in_sigma_window(sigma, start, end):
    hi, lo = (start, end) if start >= end else (end, start)
    return sigma is not None and hi >= sigma > lo


def steer_progress(step, total):
    return min(max(step / max(total - 1, 1), 0.0), 1.0)


def _steer_on(s, module, step, total):
    p = s.get(module, {})
    if "start" not in p:
        return True
    return float(p["start"]) <= steer_progress(step, total) <= float(p["end"])


def _window_starts(length, window, stride):
    if window >= length:
        return [0]
    stride = max(1, stride)
    starts = list(range(0, length - window + 1, stride))
    if starts[-1] != length - window:
        starts.append(length - window)
    return starts


def swg_windows(s, width, height):
    p = s["swg"]
    h, w = max(1, int(height) // LATENT_FACTOR), max(1, int(width) // LATENT_FACTOR)
    wh = min(max(1, int(p["window_height"]) // LATENT_FACTOR), h)
    ww = min(max(1, int(p["window_width"]) // LATENT_FACTOR), w)
    if wh >= h and ww >= w:
        return 0                      # Steer skips SWG when the window covers the image
    overlap = min(int(p["overlap"]) // LATENT_FACTOR, wh - 1, ww - 1)
    return len(_window_starts(h, wh, wh - overlap)) * len(_window_starts(w, ww, ww - overlap))


# ------------------------------------------------------------------ rows of the timeline
def pcf_rows(pcf, sigmas):
    """(label, [active per step]) for each Pre-CFG module that is on."""
    if not pcf:
        return []
    n = len(sigmas)
    rows = []
    if pcf["en_color"] and any((pcf["col_r"], pcf["col_g"], pcf["col_b"])):
        rows.append(("Latent Color", [in_sigma_window(s, pcf["col_start"], pcf["col_end"]) for s in sigmas]))
    if pcf["en_var"]:
        rows.append(("Variable Scale", [True] * n))
    if pcf["sharp_mode"] != "Disabled":
        rows.append((f"Sharpening ({pcf['sharp_mode']})",
                     [in_sigma_window(s, pcf["sharp_start"], pcf["sharp_end"]) for s in sigmas]))
    if pcf["en_mean_pre"] or pcf["en_mean_post"]:
        which = "+".join(x for x, on in (("pre", pcf["en_mean_pre"]), ("post", pcf["en_mean_post"])) if on)
        rows.append((f"Mean ({which})", [in_sigma_window(s, pcf["mean_start"], pcf["mean_end"]) for s in sigmas]))
    return rows


def steer_active(s, cfg, unet=True, flow=False):
    """Steer modules that will really run, by Steer's own rules (guidance.install)."""
    if not s or not s.get("general", {}).get("enabled"):
        return []
    on = [m for m in STEER_NAMES if s.get(m, {}).get("enabled")]
    out = []
    for m in on:
        if m in ("chg", "ag", "sag") and cfg <= 1.0:
            continue
        if m == "chg" and flow:
            continue
        if m in ("sag", "pag", "seg", "tpg", "nag") and not unet:
            continue
        out.append(m)
    return out


def steer_rows(s, active, total):
    rows = []
    for m in active:
        if m == "ag":
            start = float(s["ag"]["start"])
            rows.append(("Steer AG", [steer_progress(i, total) >= start for i in range(total)]))
        elif m == "nag":
            rows.append(("Steer NAG", [True] * total))
        else:
            rows.append((f"Steer {STEER_NAMES[m]}", [_steer_on(s, m, i, total) for i in range(total)]))
    return rows


def passes(cfg, total, steer=None, active=(), width=512, height=512, cfg1_off=False):
    """Per step (low, high) model passes, and a note per module that adds some."""
    base = 2 if (cfg > 1.0 or cfg1_off or "sag" in active) else 1
    lo, hi = [float(base)] * total, [float(base)] * total
    notes = []
    for m in active:
        if m in ("pag", "seg", "tpg", "sag"):
            add, label = 1, "+1"
        elif m == "swg":
            add = swg_windows(steer, width, height)
            label = f"+{add} ({add} windows)" if add else "0 (window covers the image, Steer skips it)"
        elif m == "chg":
            add, label = None, f"+1 to +{int(steer['chg']['max_iter']) * 2}, depending on convergence"
        elif m == "ag":
            add, label = None, "-1 once the two prompts agree"
        else:
            continue
        for i in range(total):
            if m == "ag":
                if steer_progress(i, total) >= float(steer["ag"]["start"]):
                    lo[i] -= 1
                continue
            if not _steer_on(steer, m, i, total):
                continue
            if m == "chg":
                lo[i] += 1
                hi[i] += int(steer["chg"]["max_iter"]) * 2
            else:
                lo[i] += add
                hi[i] += add
        notes.append((f"Steer {STEER_NAMES[m]}", label))
    lo = [max(1.0, v) for v in lo]
    return lo, hi, base, notes


# ------------------------------------------------------------------ conflicts
def _has(roles, role):
    return role in roles


def settings_conflicts(ctx):
    """Clashes that the settings and the installed extensions predict.
    ctx: host, cfg, flow, unet, roles (installed), steer (settings or None),
    steer_active (list), pcf (cfg dict or None)."""
    out = []
    roles, active, host = ctx["roles"], ctx["steer_active"], ctx["host"]
    live = ctx.get("live", False)
    known_on = ctx.get("known_on", set())
    role_of = {"Latent Modifier": "latent_modifier", "Dynamic Thresholding": "dynthres", "Speed Cache": "speed_cache",
               "Spectrum": "spectrum", "Skimmed CFG": "skimmed"}

    def if_on(name, rest):
        if live or role_of.get(name) in known_on:
            return rest[0].upper() + rest[1:]
        return f"If {name} is on, {rest}"

    cfg_group = [STEER_NAMES[m] for m in active if m in STEER_CFG]
    extras = [STEER_NAMES[m] for m in active if m in STEER_EXTRA]

    if cfg_group and _has(roles, "latent_modifier"):
        out.append((RED, "Latent Modifier + Steer",
                    if_on("Latent Modifier", f"{', '.join(cfg_group)} silently stop working: "
                          "Latent Modifier installs its CFG function after Steer and replaces Steer's."), "tested"))
    if cfg_group and _has(roles, "dynthres"):
        out.append((RED, "Dynamic Thresholding + Steer",
                    if_on("Dynamic Thresholding", "Dynamic Thresholding stops working: Steer installs its CFG function later and replaces it."),
                    "tested"))
    if _has(roles, "speed_cache"):
        # Speed Cache served a guidance extension's extra pass from its cache
        # until 23 Dec 2026 (sd-webui-speed-cache 5b999ed, Session.claim); the
        # fixed build runs every repeat call in a step in full.
        fixed = ctx.get("speed_cache_fixed")
        passes = [m for m in extras] + (["Lewd Anatomy"] if _has(roles, "sega") else [])
        if fixed is False:
            if "PAG" in extras:
                out.append((RED, "Speed Cache + Steer PAG",
                            if_on("Speed Cache", "PAG's extra pass is served from the cache, so PAG has no effect, "
                                  "at CFG 1 or when the positive and negative prompts differ in length. "
                                  "Update Speed Cache (fixed 23 Dec 2026)."), "tested"))
            rest = [m for m in passes if m != "PAG"]
            if rest:
                out.append((AMBER, f"Speed Cache + {', '.join(rest)}",
                            "May be hit like PAG: the extra passes are served from the cache. "
                            "Update Speed Cache (fixed 23 Dec 2026).", "from code"))
        elif fixed is None and passes:
            out.append((AMBER, f"Speed Cache + {', '.join(passes)}",
                        "Speed Cache builds before 23 Dec 2026 serve guidance extra passes from the cache, so "
                        "PAG and similar have no effect. This build could not be checked; update it if unsure.",
                        "tested on the old build"))
    if extras and _has(roles, "spectrum"):
        out.append((RED, f"Spectrum + Steer {', '.join(extras)}",
                    if_on("Spectrum", "Spectrum counts the extra passes as steps; its result is off by 3.6 to 4.5 times "
                          "compared with Spectrum alone."), "tested"))
    if _has(roles, "skimmed") and host == "neo":
        out.append((RED, "Skimmed CFG on Neo",
                    if_on("Skimmed CFG", "the Skimmed CFG build for reForge raises TypeError when sampling on Neo."), "tested"))
    if _has(roles, "sega") and ("APG" in cfg_group or _has(roles, "rescale")):
        out.append((AMBER, "Lewd Anatomy anti-burn + " + ("APG" if "APG" in cfg_group else "Rescale CFG"),
                    "If anti-burn is on, burn is countered twice and the image can look washed out.", "from code"))

    steer, cfg = ctx.get("steer"), ctx["cfg"]
    if steer and steer.get("general", {}).get("enabled"):
        on = [m for m in STEER_NAMES if steer.get(m, {}).get("enabled")]
        skipped_cfg = [STEER_NAMES[m] for m in on if m in ("chg", "ag", "sag") and cfg <= 1.0]
        if skipped_cfg:
            out.append((INFO, "Steer at CFG 1", f"{', '.join(skipped_cfg)} need CFG above 1; Steer skips them.",
                        "Steer's code"))
        if not ctx["unet"]:
            no_unet = [STEER_NAMES[m] for m in on if m in ("sag", "pag", "seg", "tpg", "nag")]
            if no_unet:
                out.append((INFO, "Steer on a non-UNet model",
                            f"{', '.join(no_unet)} only run on SD 1.x, 2.x, SDXL.", "Steer's code"))
        if ctx["flow"] and "chg" in on:
            out.append((INFO, "Steer CHG on Flux", "CHG does not run on flow models.", "Steer's code"))
        if ctx["flow"] and cfg <= 1.0:
            flux_cfg = [STEER_NAMES[m] for m in on if m in ("fdg", "apg")]
            if flux_cfg:
                out.append((INFO, "Flux at CFG 1",
                            f"{', '.join(flux_cfg)} only work with real CFG above 1 (Distilled CFG does not count).",
                            "Steer's code"))

    pcf = ctx.get("pcf")
    if pcf:
        if pcf["en_var"] and cfg <= 1.0:
            out.append((INFO, "Pre-CFG Variable Scale at CFG 1", "No effect without a negative pass.",
                        "code"))
        if pcf["en_color"] and any((pcf["col_r"], pcf["col_g"], pcf["col_b"])) and ctx.get("channels") not in (None, 4):
            out.append((INFO, "Pre-CFG Latent Color", "Needs a 4-channel latent (SD 1.x, SDXL); skipped on this model.",
                        "code"))
    return out


def run_conflicts(passes_report, log, steer_settings, cfg):
    """Clashes seen in a finished pass: from the install log and the hook chain
    that was really on the model, and from passes measured vs expected."""
    out = []
    chain = passes_report.get("chain") or {}
    final_cfg = [c["folder"] for c in chain.get("cfg", [])]
    setters = [r for r in log if r["method"] == "set_model_sampler_cfg_function"]
    lost = []
    for r in setters:
        folder = r["folder"] or r["fn"].get("folder")
        if folder and folder not in final_cfg and folder not in lost:
            lost.append(folder)
            winner = chain.get("cfg", [{}])[0].get("name", "the default CFG") if chain.get("cfg") else "WebUI"
            out.append((RED, f"{r['name']} overwritten",
                        f"{r['name']} installed a CFG function, but at sampling the CFG function belongs to {winner}, "
                        f"so {r['name']}'s CFG part does not run.", "measured"))
    owners_now = chain.get("cfg", [])
    if len(owners_now) > 1:
        names = " → ".join(o["name"] for o in owners_now)
        out.append((INFO, "Chained CFG function", f"The CFG function is wrapped in the order {names}; every part runs.",
                    "measured"))
    wrapper = [o["name"] for o in chain.get("wrapper", [])]
    if wrapper:
        out.append((INFO, "Model call wrapper", f"{', '.join(wrapper)} wraps every model call "
                    "(cache, tiling...). The measured passes include its effect.", "measured"))
    if passes_report.get("error"):
        out.append((AMBER, "Conductor", f"Could not read the hook chain: {passes_report['error']}", "measured"))
    return out


def expected_vs_measured(expected_lo, steps):
    """Steps where fewer passes ran than the settings need: something skipped them."""
    short = []
    for i, s in enumerate(steps):
        if i < len(expected_lo) and s["evals"] == 1 and s["passes"] + 0.01 < expected_lo[i]:
            short.append(s["step"])
    return short
