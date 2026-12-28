"""Glue between the WebUI, the observers and the HTML."""

from __future__ import annotations

import sys

from . import estimate as E, observe, owners, render

PCF_FOLDER_FRAGMENT = "pre_cfg_master"


# ------------------------------------------------------------------ environment
def host_name():
    for module in ("comfy.samplers", "ldm_patched.modules.samplers"):
        if module.startswith("comfy") and _importable("backend.sampling.sampling_function"):
            continue
        if _importable(module):
            return "reforge"
    if _importable("modules_forge.packages.k_diffusion.sampling"):
        return "neo"
    return "forge"


def _importable(name):
    try:
        __import__(name)
        return True
    except Exception:
        return False


def installed():
    """[(folder, name, role)] of the enabled extensions."""
    try:
        from modules import extensions
        items = [e for e in extensions.active()]
    except Exception:
        return []
    out = []
    for e in items:
        folder = getattr(e, "name", None) or ""
        name, role = owners.describe_folder(folder)
        out.append((folder, name, role))
    return out


def model_info(sd_model=None):
    """unet / flow / channels / sigma range of the loaded model (defaults when unknown)."""
    info = {"unet": True, "flow": False, "channels": None, "sigma_min": 0.0292, "sigma_max": 14.6146, "kind": "?"}
    try:
        if sd_model is None:
            from modules import shared
            sd_model = shared.sd_model
        unet = sd_model.forge_objects.unet
        model = unet.model
        dm = getattr(model, "diffusion_model", None)
        info["unet"] = dm is not None and hasattr(dm, "middle_block") and hasattr(dm, "output_blocks")
        for candidate in (getattr(model, "predictor", None), getattr(model, "model_sampling", None)):
            if candidate is None:
                continue
            if getattr(candidate, "prediction_type", None) == "const" or any(
                    c.__name__ == "CONST" for c in type(candidate).__mro__):
                info["flow"] = True
            for k in ("sigma_min", "sigma_max"):
                try:
                    info[k] = float(getattr(candidate, k))
                except Exception:
                    pass
        info["channels"] = getattr(dm, "in_channels", None)
        for attr in ("is_sdxl", "is_flux", "is_sd1", "is_sd2", "is_sd3"):
            if getattr(sd_model, attr, False):
                info["kind"] = attr[3:].upper()
        if info["kind"] == "?" and info["flow"]:
            info["kind"] = "flow"
    except Exception:
        pass
    return info


def speed_cache_fixed():
    """True when the loaded Speed Cache runs repeat calls in a step in full
    (sd-webui-speed-cache 5b999ed, 23 Dec 2026), False for an older build,
    None when Speed Cache's code isn't loaded."""
    core = sys.modules.get("lib_speedcache.core")
    if core is None:
        return None
    session = getattr(core, "Session", None)
    return bool(getattr(core, "BYPASS", None) or (session is not None and hasattr(session, "claim")))


# ------------------------------------------------------------------ Steer's settings
def steer_settings_module():
    return sys.modules.get("lib_steer.settings")


def steer_script(runner):
    for script in getattr(runner, "alwayson_scripts", []) or []:
        try:
            if script.title() == "Steer":
                return script
        except Exception:
            continue
    return None


def steer_settings_from_args(args):
    S = steer_settings_module()
    if S is None or args is None:
        return None
    try:
        return S.from_args(list(args))
    except Exception:
        return None




WATCHED_ROLES = ("latent_modifier", "dynthres", "speed_cache", "spectrum", "skimmed", "sega", "rescale")


def switch_controls(runner):
    """[(role, control)]: the enable checkbox (first control) of each other
    alwayson script whose clashes the Conductor knows."""
    out = []
    for script in getattr(runner, "alwayson_scripts", []) or []:
        folder = owners.folder_of(getattr(script, "filename", "") or "")[1]
        if not folder:
            continue
        role = owners.describe_folder(folder)[1]
        controls = getattr(script, "controls", None) or []
        if role not in WATCHED_ROLES or not controls:
            continue
        first = controls[0]
        if type(first).__name__ in ("Checkbox", "InputAccordionImpl", "InputAccordion") or \
                any(c.__name__ == "Checkbox" for c in type(first).__mro__):
            out.append((role, first))
    return out


# ------------------------------------------------------------------ before a run
def estimate_html(tab, steps, cfg, width, height, pcf, steer, switches=None):
    """switches: {role: bool} read from other extensions' enable controls, where known."""
    host = host_name()
    info = model_info()
    steps = max(1, int(steps or 20))
    cfg = float(cfg or 1.0)
    active = E.steer_active(steer, cfg, info["unet"], info["flow"]) if steer else []
    lo, hi, base, notes = E.passes(cfg, steps, steer, active, width or 1024, height or 1024)
    sigmas = E.karras_sigmas(steps, info["sigma_min"], info["sigma_max"])
    rows = E.pcf_rows(pcf, sigmas) + (E.steer_rows(steer, active, steps) if steer else [])
    exts = installed()
    switches = switches or {}
    known_off = {r for r, on in switches.items() if not on}
    known_on = {r for r, on in switches.items() if on}
    roles = {r for _, _, r in exts} - known_off
    ctx = dict(host=host, cfg=cfg, flow=info["flow"], unet=info["unet"], roles=roles, steer=steer,
               steer_active=active, pcf=pcf, channels=info["channels"], known_on=known_on,
               speed_cache_fixed=speed_cache_fixed())
    found = E.settings_conflicts(ctx)

    plain = steps * base
    total_lo, total_hi = sum(lo), sum(hi)
    ratio = f"x{total_lo / plain:.2f}" + (f" to x{total_hi / plain:.2f}" if total_hi != total_lo else "")
    if info["kind"] != "?":
        kind = f"model {info['kind']}"
    else:
        kind = "no model loaded" if info["channels"] is None else "unknown model type"
    lines = [f"<b>{render._e(host)}</b>, {render._e(kind)}",
             f"{steps} steps, CFG {cfg:g}",
             f"≈ {render._fmt(total_lo)}" + (f"–{render._fmt(total_hi)}" if total_hi != total_lo else "")
             + f" model passes ({ratio} vs {plain} with nothing extra on)"]
    html = [render.summary(lines)]
    if notes:
        html.append(render.note("Extra passes: " + "; ".join(f"{render._e(a)} {render._e(b)}" for a, b in notes)))
    html.append(render.timeline(rows, lo, hi, title="Estimate"))
    html.append(render.note("Pre-CFG's sigma windows are placed on steps with a Karras schedule; after a run the "
                            "real sigmas are used. Extensions whose settings can't be read only show up after a run."))
    html.append('<div style="font-weight:600;margin-top:10px">Conflicts</div>')
    html.append(render.conflicts(found))
    if tab == "img2img":
        html.append(render.note("img2img: the real step count is Steps × Denoising strength (unless the option to run all steps is on)."))
    return "".join(html)


# ------------------------------------------------------------------ during a run
class Generation:
    def __init__(self, tab, p, pcf, steer):
        self.tab = tab
        self.pcf = pcf
        self.steer = steer
        self.cfg = float(getattr(p, "cfg_scale", 1.0) or 1.0)
        self.hr_cfg = float(getattr(p, "hr_cfg", self.cfg) or self.cfg)
        self.width = int(getattr(p, "width", 1024) or 1024)
        self.height = int(getattr(p, "height", 1024) or 1024)
        self.passes = []
        self.pcf_trace = {}       # pass index -> {step: set of PCF modules applied}
        self.host = host_name()
        self.info = model_info(getattr(p, "sd_model", None))

    def new_pass(self, p):
        if self.passes:
            self.passes[-1].finish()
        hires = bool(getattr(p, "is_hr_pass", False))
        obs = observe.PassObserver(hires, getattr(p, "batch_size", 1))
        self.passes.append(obs)
        return obs

    def finish(self):
        for obs in self.passes:
            obs.finish()

    def html(self):
        if not self.passes:
            return render.note("The last run did not reach sampling.")
        full_log = getattr(self, "log", None)
        if full_log is None:
            full_log = list(observe.LOG)
        reports = [obs.report() for obs in self.passes]
        # Batch count > 1 repeats the passes; show the last image's (base + hires).
        first = max([i for i, r in enumerate(reports) if not r["hires"]] or [0])
        out = []
        if len(self.passes) > 2 and first > 0:
            out.append(render.note(f"{first} earlier pass(es) with the same settings (batch count) are not shown."))
        prev_upto = reports[first - 1]["log_upto"] if first > 0 else 0
        for i in range(first, len(reports)):
            rep = reports[i]
            log = [r for r in full_log if prev_upto < r["seq"] <= rep["log_upto"]]
            prev_upto = rep["log_upto"]
            out.append(self._pass_html(i, rep, log))
        return "".join(out)

    def _pass_html(self, index, rep, log):
        steps = rep["steps"]
        n = max(1, len(steps))
        cfg = self.hr_cfg if rep["hires"] else self.cfg
        cfg1_off = bool((rep["chain"] or {}).get("cfg1_off"))
        active = E.steer_active(self.steer, cfg, self.info["unet"], self.info["flow"]) if self.steer else []
        lo, hi, base, notes = E.passes(cfg, n, self.steer, active, self.width, self.height, cfg1_off)
        measured = [s["passes"] for s in steps]
        sigmas = [s["sigma"] for s in steps]
        rows = E.pcf_rows(self.pcf, sigmas) if self.pcf else []
        trace = self.pcf_trace.get(index)
        if trace is not None and self.pcf:
            # what Pre-CFG really did on each step (its engine records it)
            rows = [(label, [label in trace.get(s["step"], ()) for s in steps]) for label, _ in rows]
        chain = rep["chain"] or {}
        steer_rows = E.steer_rows(self.steer, active, n) if self.steer else []
        if chain and any(m in E.STEER_CFG for m in active) and \
                "steer" not in {o.get("role") for o in chain.get("cfg", [])}:
            # Steer's CFG function is not on the model: its CFG modules did not run
            lost = {f"Steer {E.STEER_NAMES[m]}" for m in active if m in E.STEER_CFG}
            steer_rows = [(f"{label} (not running)", [False] * n) if label in lost else (label, on)
                          for label, on in steer_rows]
        rows += steer_rows

        live_roles = {r["role"] for r in log}
        for key in ("cfg", "pre", "post", "wrapper", "calc_batch", "modifiers"):
            live_roles |= {o.get("role") for o in chain.get(key, []) or []}
        for owners_ in (chain.get("patches") or {}).values():
            live_roles |= {o.get("role") for o in owners_}
        for table in (chain.get("replace") or {}).values():
            live_roles |= {o.get("role") for _, o in table}
        ctx = dict(host=self.host, cfg=cfg, flow=self.info["flow"], unet=self.info["unet"], roles=live_roles,
                   steer=self.steer, steer_active=active, pcf=self.pcf, channels=self.info["channels"], live=True,
                   speed_cache_fixed=speed_cache_fixed())
        found = E.settings_conflicts(ctx) + E.run_conflicts(rep, log, self.steer, cfg)
        short = E.expected_vs_measured(lo, steps)
        if short and active:
            found.append((E.AMBER, "Missing extra passes",
                          f"{len(short)} step(s) ran fewer model passes than the settings need (e.g. step {short[0] + 1}). "
                          "An extension skipped the guidance's extra passes or served them from a cache.", "measured"))

        total = sum(measured)
        evals = sum(s["evals"] for s in steps)
        title = "Hires fix pass" if rep["hires"] else "Last run"
        lines = [f"{n} steps" + (f", {evals} denoiser calls" if evals != n else ""),
                 f"measured {render._fmt(total)} model passes (estimate {render._fmt(sum(lo))}"
                 + (f"–{render._fmt(sum(hi))}" if sum(hi) != sum(lo) else "") + ")"]
        if rep["seconds"]:
            lines.append(f"{rep['seconds']:.1f} s sampling")
        html = [f'<div style="font-weight:600;margin-top:12px;font-size:14px">{title}</div>', render.summary(lines),
                render.timeline(rows, lo, hi, measured=measured),
                '<div style="font-weight:600;margin-top:8px">Conflicts</div>', render.conflicts(found),
                '<div style="font-weight:600;margin-top:8px">Hook chain on the model at sampling</div>',
                render.hook_chain(chain, log)]
        return "".join(html)


CURRENT = {}   # tab -> Generation in progress or last finished


def tab_of(p):
    return "img2img" if "Img2Img" in type(p).__name__ else "txt2img"


def last_run_html(tab):
    gen = observe.LAST.get(tab)
    if gen is None:
        return render.note("No run since the WebUI started. Generate, then press Refresh.")
    try:
        return gen.html()
    except Exception as e:
        return render.note(f"Could not build the report: {render._e(type(e).__name__)}: {render._e(e)}")
