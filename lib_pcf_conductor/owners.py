"""Which extension a hook function belongs to, from the file its code lives in."""

from __future__ import annotations

import functools
import os
import sys

# Folder-name fragments (lower case) -> display name and role. Folder names
# differ between forks and downloads (…-main, …-neo), so match on fragments.
KNOWN = [
    ("pre_cfg_master", "Pre-CFG Master", "pcf"),
    ("steer", "Steer", "steer"),
    ("lewd-anatomy", "Lewd Anatomy (SEGA)", "sega"),
    ("lewd_anatomy", "Lewd Anatomy (SEGA)", "sega"),
    ("speed-cache", "Speed Cache", "speed_cache"),
    ("speed_cache", "Speed Cache", "speed_cache"),
    ("spectrum", "Spectrum", "spectrum"),
    ("latent_modifier", "Latent Modifier", "latent_modifier"),
    ("latent-modifier", "Latent Modifier", "latent_modifier"),
    ("dynamic-thresholding", "Dynamic Thresholding", "dynthres"),
    ("dynamic_thresholding", "Dynamic Thresholding", "dynthres"),
    ("skimmed", "Skimmed CFG", "skimmed"),
    ("detail-daemon", "Detail Daemon", "detail_daemon"),
    ("detail_daemon", "Detail Daemon", "detail_daemon"),
    ("multidiffusion", "MultiDiffusion", "multidiffusion"),
    ("rescale_cfg", "Rescale CFG", "rescale"),
    ("rescalecfg", "Rescale CFG", "rescale"),
    ("controlnet", "ControlNet", "controlnet"),
    ("freeu", "FreeU", "freeu"),
    ("perturbed", "Perturbed Attention", "pag_builtin"),
    ("selfattentionguidance", "Self Attention Guidance", "sag_builtin"),
    ("_sag", "Self Attention Guidance", "sag_builtin"),
]

HERE = os.path.dirname(os.path.abspath(__file__))


@functools.lru_cache(maxsize=None)
def folder_of(path: str):
    """('extensions' | 'extensions-builtin' | None, folder name) for a source file."""
    parts = os.path.normpath(os.path.abspath(path)).split(os.sep)
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] in ("extensions", "extensions-builtin") and i + 1 < len(parts) - 1:
            return parts[i], parts[i + 1]
    return None, None


@functools.lru_cache(maxsize=None)
def describe_folder(folder: str):
    """(display name, role) for an extension folder."""
    low = folder.lower()
    for fragment, name, role in KNOWN:
        if fragment in low:
            return name, role
    return folder, "other"


def _code_file(fn):
    code = getattr(fn, "__code__", None)
    if code is not None:
        return code.co_filename
    mod = sys.modules.get(getattr(fn, "__module__", "") or "")
    return getattr(mod, "__file__", None)


def unwrap(fn, depth=0):
    """The callables that do the work behind fn: partials, bound methods,
    callable objects, and functions captured in a closure (the lambda Neo
    puts around 3-argument cfg functions, or a wrapper chaining the previous
    cfg function)."""
    if fn is None or depth > 4:
        return []
    if isinstance(fn, functools.partial):
        return unwrap(fn.func, depth + 1)
    inner = getattr(fn, "__func__", None)
    if inner is not None:
        return [fn] + unwrap(inner, depth + 1)
    if not hasattr(fn, "__code__") and callable(fn):
        call = getattr(type(fn), "__call__", None)
        return [fn] + (unwrap(call, depth + 1) if call is not None else [])
    out = [fn]
    for cell in getattr(fn, "__closure__", None) or ():
        try:
            value = cell.cell_contents
        except ValueError:
            continue
        if callable(value) and not isinstance(value, type):
            out += unwrap(value, depth + 1)
    return out


def owner(fn):
    """{'folder', 'name', 'role', 'label'} of the extension that wrote fn
    (the first callable behind it that comes from an extension)."""
    for candidate in unwrap(fn):
        path = _code_file(candidate)
        if not path:
            continue
        kind, folder = folder_of(path)
        if folder:
            name, role = describe_folder(folder)
            return {"folder": folder, "name": name, "role": role, "builtin": kind == "extensions-builtin",
                    "label": label(candidate)}
    return {"folder": None, "name": "WebUI", "role": "webui", "builtin": True, "label": label(fn)}


def chain(fn):
    """Owners of every extension found behind fn, outermost first, without
    repeats: a cfg function that wraps another one shows both."""
    seen, out = set(), []
    for candidate in unwrap(fn):
        path = _code_file(candidate)
        kind, folder = folder_of(path) if path else (None, None)
        if folder and folder not in seen:
            seen.add(folder)
            name, role = describe_folder(folder)
            out.append({"folder": folder, "name": name, "role": role, "label": label(candidate)})
    return out


def label(fn):
    name = getattr(fn, "__qualname__", None) or getattr(type(fn), "__qualname__", None) or repr(fn)
    return str(name).replace(".<locals>", "")


def caller_folder(skip_files=()):
    """The extension folder of the nearest caller on the stack, skipping this package."""
    frame = sys._getframe(2)
    while frame is not None:
        path = frame.f_code.co_filename
        if not path.startswith(HERE) and path not in skip_files:
            kind, folder = folder_of(path)
            if folder:
                return folder
        frame = frame.f_back
    return None
