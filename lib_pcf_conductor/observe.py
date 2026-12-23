"""Watching a generation without changing it.

Two sources:
  * the install log: every ModelPatcher.set_model_* call, with the extension
    that made it, in the order they happen (so an overwritten CFG function
    shows even though only the last one is left on the model);
  * a pass observer: at the first CFG of a sampling pass it reads the hook
    chain that is really on the model, and for every step it counts the
    diffusion model's forward calls and the rows they carry.

Everything installed here returns its input unchanged.
"""

from __future__ import annotations

import time

from . import owners

RECORDED_METHODS = (
    "set_model_sampler_cfg_function",
    "set_model_sampler_pre_cfg_function",
    "set_model_sampler_post_cfg_function",
    "set_model_sampler_calc_cond_batch_function",
    "set_model_unet_function_wrapper",
    "set_model_patch",
    "set_model_patch_replace",
    "set_model_attn1_patch",
    "set_model_attn2_patch",
    "set_model_attn1_replace",
    "set_model_attn2_replace",
    "set_model_attn1_output_patch",
    "set_model_attn2_output_patch",
    "set_model_input_block_patch",
    "set_model_output_block_patch",
    "set_model_denoise_mask_function",
)

LOG = []          # install records of the current generation
_SEQ = [0]
ACTIVE = [None]   # the PassObserver of the sampling pass in progress
LAST = {}         # tab -> report of the last generation (see Generation.report)


def _patcher_classes():
    classes = []
    for module, name in (("backend.patcher.base", "ModelPatcher"),
                         ("ldm_patched.modules.model_patcher", "ModelPatcher"),
                         ("comfy.model_patcher", "ModelPatcher")):
        try:
            mod = __import__(module, fromlist=[name])
            cls = getattr(mod, name, None)
        except Exception:
            continue
        if cls is not None and cls not in classes:
            classes.append(cls)
    return classes


def _record(method, fn, extra):
    if getattr(fn, "_pcf_conductor", False):
        return
    _SEQ[0] += 1
    folder = owners.caller_folder()
    who = owners.describe_folder(folder) if folder else ("WebUI", "webui")
    LOG.append({"seq": _SEQ[0], "method": method, "folder": folder, "name": who[0], "role": who[1],
                "fn": owners.owner(fn), "extra": extra})


def install_recorders():
    """Wrap the patcher's set_model_* methods so each call is logged. Once per class."""
    for cls in _patcher_classes():
        for method in RECORDED_METHODS:
            original = getattr(cls, method, None)
            if original is None or getattr(original, "_pcf_conductor", False):
                continue

            def make(original=original, method=method):
                def recorded(self, fn, *args, **kwargs):
                    try:
                        _record(method, fn, [a for a in args if isinstance(a, (str, int))])
                    except Exception:
                        pass
                    return original(self, fn, *args, **kwargs)

                recorded._pcf_conductor = True
                recorded.__wrapped__ = original
                recorded.__name__ = getattr(original, "__name__", method)
                recorded.__qualname__ = getattr(original, "__qualname__", method)
                recorded.__doc__ = getattr(original, "__doc__", None)
                return recorded

            setattr(cls, method, make())


def reset_log():
    LOG.clear()


# ------------------------------------------------------------------ pass observer
def _identity_post_cfg(args):
    observer = ACTIVE[0]
    if observer is not None:
        observer.on_post_cfg(args)
    return args["denoised"]


_identity_post_cfg._pcf_conductor = True


def _rows(args, kwargs):
    x = kwargs.get("x") if kwargs else None
    if x is None and args:
        x = args[0]
    shape = getattr(x, "shape", None)
    return int(shape[0]) if shape else 0


def snapshot(model_options):
    """The hook chain on the model, as owners."""
    mo = model_options or {}
    to = mo.get("transformer_options", {}) or {}
    snap = {
        "cfg": owners.chain(mo["sampler_cfg_function"]) if mo.get("sampler_cfg_function") else [],
        "pre": [owners.owner(f) for f in mo.get("sampler_pre_cfg_function", []) or []
                if not getattr(f, "_pcf_conductor", False)],
        "post": [owners.owner(f) for f in mo.get("sampler_post_cfg_function", []) or []
                 if not getattr(f, "_pcf_conductor", False)],
        "wrapper": owners.chain(mo["model_function_wrapper"]) if mo.get("model_function_wrapper") else [],
        "calc_batch": owners.chain(mo["sampler_calc_cond_batch_function"])
        if mo.get("sampler_calc_cond_batch_function") else [],
        "modifiers": [owners.owner(f) for f in mo.get("conditioning_modifiers", []) or []],
        "patches": {},
        "replace": {},
        "cfg1_off": bool(mo.get("disable_cfg1_optimization", False)),
    }
    for name, fns in (to.get("patches", {}) or {}).items():
        snap["patches"][name] = [owners.owner(f) for f in (fns or [])]
    for name, table in (to.get("patches_replace", {}) or {}).items():
        snap["replace"][name] = [(str(key), owners.owner(f)) for key, f in (table or {}).items()]
    return snap


class PassObserver:
    def __init__(self, hires, batch_size):
        self.hires = hires
        self.batch_size = max(1, int(batch_size or 1))
        self.chain = None
        self.steps = {}         # sampling_step -> {"evals", "calls", "rows", "sigma"}
        self.step = -1
        self.total_steps = 0
        self.handle = None
        self.started = time.perf_counter()
        self.seconds = None
        self.log_upto = None     # last install record made before this pass started sampling
        self.error = None

    # forward calls of the diffusion model, attributed to the current step
    def _forward(self, module, args, kwargs):
        entry = self.steps.get(self.step)
        if entry is not None:
            entry["calls"] += 1
            entry["rows"] += _rows(args, kwargs)
        return None

    def attach(self, unet):
        """Called on a clone of the UNet patcher that this pass will sample with."""
        unet.set_model_sampler_post_cfg_function(_identity_post_cfg)
        dm = getattr(getattr(unet, "model", None), "diffusion_model", None)
        if dm is not None and hasattr(dm, "register_forward_pre_hook"):
            try:
                self.handle = dm.register_forward_pre_hook(self._forward, with_kwargs=True)
            except TypeError:  # torch < 2.0
                self.handle = dm.register_forward_pre_hook(lambda m, a: self._forward(m, a, {}))
        ACTIVE[0] = self

    def on_cfg_denoiser(self, params):
        step = int(getattr(params, "sampling_step", 0) or 0)
        self.total_steps = int(getattr(params, "total_sampling_steps", 0) or 0)
        entry = self.steps.get(step)
        if entry is None:
            sigma = getattr(params, "sigma", None)
            try:
                sigma = float(sigma.reshape(-1)[0]) if sigma is not None else None
            except Exception:
                sigma = None
            x = getattr(params, "x", None)
            if x is not None and getattr(x, "shape", None):
                self.batch_size = max(1, int(x.shape[0]))
            entry = self.steps[step] = {"evals": 0, "calls": 0, "rows": 0, "sigma": sigma}
        entry["evals"] += 1
        self.step = step
        if self.log_upto is None:
            self.log_upto = _SEQ[0]

    def on_post_cfg(self, args):
        if self.chain is None:
            try:
                self.chain = snapshot(args.get("model_options"))
            except Exception as e:  # never let observing break sampling
                self.chain = {}
                self.error = f"{type(e).__name__}: {e}"

    def finish(self):
        if self.handle is not None:
            try:
                self.handle.remove()
            except Exception:
                pass
            self.handle = None
        if self.seconds is None:
            self.seconds = time.perf_counter() - self.started
        if ACTIVE[0] is self:
            ACTIVE[0] = None

    def report(self):
        steps = [dict(step=k, **v) for k, v in sorted(self.steps.items())]
        for s in steps:
            s["passes"] = s["rows"] / self.batch_size
        return {"hires": self.hires, "batch_size": self.batch_size, "chain": self.chain or {},
                "steps": steps, "total_steps": self.total_steps or len(steps),
                "log_upto": self.log_upto if self.log_upto is not None else _SEQ[0],
                "seconds": self.seconds, "error": self.error}


def on_cfg_denoiser(params):
    observer = ACTIVE[0]
    if observer is not None:
        try:
            observer.on_cfg_denoiser(params)
        except Exception:
            pass
