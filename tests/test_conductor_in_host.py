"""Guidance Conductor inside a real WebUI (Forge Neo), no GPU, no checkpoint.

    cd <neo root>; <neo python> extensions/sd-pre_cfg_master/tests/test_conductor_in_host.py

Needs this extension and Steer (sd-steer-cfg-attention-guidance) in the
WebUI's extensions folder, plus tests/fake_latent_modifier copied there as
extensions/sd_forge_latent_modifier_fake (a stand-in that installs a CFG
function, as Latent Modifier does). Builds a small UNet with the WebUI's own
class (random weights), wraps it in the WebUI's patcher, and runs the
WebUI's own sampling_function step by step, calling the scripts' hooks in
Neo's order (folder names). Checks that watching changes no result bit,
that model passes are counted right, and that the hook chain and an
overwritten CFG function are reported.
"""
import importlib.util
import pathlib
import sys
import types
import warnings

warnings.filterwarnings("ignore")
WEBUI = pathlib.Path.cwd()
EXT = WEBUI / "extensions"
sys.path.insert(0, str(WEBUI))
sys.argv = ["webui.py", "--skip-prepare-environment", "--skip-install", "--cpu"]

from modules import initialize  # noqa: E402
if hasattr(initialize, "shush"):
    initialize.shush()
from modules_forge.initialization import initialize_forge  # noqa: E402
initialize_forge()
initialize.imports()
initialize.initialize()

import torch  # noqa: E402

torch.set_num_threads(1)
PCF_DIR = next(EXT.glob("sd-pre_cfg_master*"))
STEER_DIR = next(EXT.glob("sd-steer*"))
LM_DIR = EXT / "sd_forge_latent_modifier_fake"
for d in (PCF_DIR, STEER_DIR, LM_DIR):
    sys.path.insert(0, str(d))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pcf_mod = load(PCF_DIR / "scripts/pre_cfg_master.py", "pre_cfg_master_under_test")
steer_mod = load(STEER_DIR / "scripts/steer.py", "steer_under_test")
lm_mod = load(LM_DIR / "scripts/fake_lm.py", "fake_lm_under_test")
from lib_pcf_conductor import conductor, estimate as E, observe  # noqa: E402
from lib_steer import guidance, settings as S  # noqa: E402
from backend.nn.unet import IntegratedUNet2DConditionModel  # noqa: E402
from backend.patcher.unet import UnetPatcher  # noqa: E402
from backend.sampling.condition import compile_conditions  # noqa: E402
from backend.sampling import sampling_function as sf  # noqa: E402

fails = []


def ok(name, cond, extra=""):
    print(("PASS  " if cond else "FAIL  ") + name + (f"   {extra}" if extra != "" else ""))
    if not cond:
        fails.append(name)


torch.manual_seed(0)
CTX = 32
dm = IntegratedUNet2DConditionModel(
    in_channels=4, model_channels=32, out_channels=4, num_res_blocks=1, channel_mult=(1, 2),
    num_head_channels=16, use_spatial_transformer=True, transformer_depth=[1, 1],
    transformer_depth_output=[1, 1, 1, 1], transformer_depth_middle=1, context_dim=CTX,
    use_linear_in_transformer=True)
for n_, prm in dm.named_parameters():
    torch.nn.init.normal_(prm, std=1.0 if ("to_q" in n_ or "to_k" in n_) else 0.4 if ("attn" in n_ or "proj" in n_) else 0.08)
dm.eval()


class FakeModel(torch.nn.Module):
    def __init__(self, diffusion_model):
        super().__init__()
        self.diffusion_model = diffusion_model

    def apply_model(self, x, t, c_crossattn=None, transformer_options={}, **kwargs):
        return x - 0.5 * self.diffusion_model(x, timesteps=t, context=c_crossattn, transformer_options=transformer_options)

    def memory_required(self, shape, **kwargs):
        return 0


model = FakeModel(dm)
base = UnetPatcher(model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"),
                   current_device=torch.device("cpu"))
B, N = 2, 6
x0 = torch.randn(B, 4, 16, 12) * 2.0
pos = torch.randn(B, 7, CTX)
neg = torch.randn(B, 9, CTX)
SIGMAS = E.karras_sigmas(N, 0.03, 14.6)


class StableDiffusionProcessingTxt2Img(types.SimpleNamespace):
    pass


steer_script = steer_mod.Steer()
steer_script.title = lambda: "Steer"
pcf_script = pcf_mod.MasterPreCFGScript()
lm_script = lm_mod.FakeLatentModifier()
PCF_DEFAULT = dict(apply_hr=True, en_color=False, color_target="both", col_r=0.0, col_g=0.0, col_b=0.0,
                   col_start=15.0, col_end=0.0, en_var=False, var_prop="sigma", var_start=1.5, var_end=1.0,
                   sharp_mode="Disabled", sharp_target="both", sharp_scale=0.15, exp_scale=1.05,
                   sharp_start=15.0, sharp_end=1.0, en_mean_pre=False, en_mean_post=False,
                   mean_per_channel=False, mean_start=15.0, mean_end=0.0, conductor_watch=True)


def pcf_args(**kw):
    d = dict(PCF_DEFAULT, **kw)
    return [d[k] for k in pcf_mod.ARG_NAMES]


def steer_args(*modules, **params):
    s = S.defaults()
    s["general"]["enabled"] = bool(modules)
    for m in modules:
        s[m]["enabled"] = True
    for key, value in params.items():
        module, name = key.split("__")
        s[module][name] = value
    return [s[f.key.split(".")[0]][f.key.split(".")[1]] for f in S.SPEC]


def generate(cfg=5.0, pcf=None, steer=(), steer_params=None, lm=False, watch=True):
    """One txt2img pass of N steps through the WebUI's sampling function, the
    scripts called in Neo's order. Returns (final x, Generation)."""
    pa = pcf_args(**dict(pcf or {}, conductor_watch=watch))
    sa = steer_args(*steer, **(steer_params or {}))
    args = pa + sa + [lm]
    runner = types.SimpleNamespace(alwayson_scripts=[pcf_script, steer_script])
    pcf_script.args_from, pcf_script.args_to = 0, len(pa)
    steer_script.args_from, steer_script.args_to = len(pa), len(pa) + len(sa)
    p = StableDiffusionProcessingTxt2Img(
        sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=base)),
        cfg_scale=cfg, batch_size=B, is_hr_pass=False, width=96, height=128, steps=N,
        init_images=None, extra_generation_params={}, scripts=runner, script_args=args, seeds=[0])
    guidance.finish()
    pcf_script.before_process(p, *pa)
    pcf_script.process(p, *pa)
    # Neo runs process_before_every_sampling in folder-name order
    pcf_script.process_before_every_sampling(p, *pa)
    steer_script.process_before_every_sampling(p, *sa)
    lm_script.process_before_every_sampling(p, lm)
    unet = p.sd_model.forge_objects.unet
    x = x0.clone()
    with torch.no_grad():
        for k in range(N):
            sig = torch.tensor([SIGMAS[k]] * B)
            params = types.SimpleNamespace(sampling_step=k, total_sampling_steps=N, x=x, sigma=sig, text_uncond=neg)
            observe.on_cfg_denoiser(params)
            guidance.STATE.on_cfg_denoiser(params)
            den = sf.sampling_function_inner(unet.model, x, sig, compile_conditions(neg), compile_conditions(pos),
                                             cfg, unet.model_options, 0)
            nxt = SIGMAS[k + 1] if k + 1 < N else 0.0
            x = den + (x - den) * (nxt / SIGMAS[k])           # Euler step
    pcf_script.postprocess(p, None, *pa)
    steer_script.postprocess(p, None, *sa)
    return x, observe.LAST.get("txt2img") if watch else None


def measured(gen):
    return [s["passes"] for s in gen.passes[-1].report()["steps"]]


# ------------------------------------------------------------ watching changes nothing
cases = {
    "plain CFG 5": dict(),
    "CFG 1": dict(cfg=1.0),
    "Pre-CFG color + sharpen + mean": dict(pcf=dict(en_color=True, col_r=0.4, sharp_mode="Difference",
                                                    en_mean_pre=True, en_mean_post=True)),
    "Steer FDG + APG + PAG": dict(steer=("fdg", "apg", "pag")),
    "Steer PAG at CFG 1": dict(cfg=1.0, steer=("pag",)),
    "Pre-CFG + Steer SWG + CHG": dict(pcf=dict(en_var=True), steer=("swg", "chg"),
                                       steer_params=dict(swg__window_width=64, swg__window_height=64, swg__overlap=16,
                                                         chg__max_iter=3)),
}
gens = {}
for name, kw in cases.items():
    a, gen = generate(watch=True, **kw)
    b, _ = generate(watch=False, **kw)
    ok(f"watching changes no bit: {name}", torch.equal(a, b), f"max diff {(a - b).abs().max().item():.1e}")
    gens[name] = gen

# ------------------------------------------------------------ pass counts
ok("plain CFG 5: 2 passes per step", measured(gens["plain CFG 5"]) == [2.0] * N, measured(gens["plain CFG 5"]))
ok("CFG 1: 1 pass per step", measured(gens["CFG 1"]) == [1.0] * N, measured(gens["CFG 1"]))
ok("PAG: 3 passes per step", measured(gens["Steer FDG + APG + PAG"]) == [3.0] * N, measured(gens["Steer FDG + APG + PAG"]))
ok("PAG at CFG 1: 2 passes per step", measured(gens["Steer PAG at CFG 1"]) == [2.0] * N, measured(gens["Steer PAG at CFG 1"]))
g = gens["Pre-CFG + Steer SWG + CHG"]
steer_s = g.steer
lo, hi, base_, notes = E.passes(5.0, N, steer_s, E.steer_active(steer_s, 5.0), 96, 128)
m = measured(g)
ok("SWG + CHG: measured passes within the estimate", all(lo[i] <= m[i] <= hi[i] for i in range(N)),
   f"measured {m}, estimate {list(zip(lo, hi))}")
ok("SWG windows from Steer's rule", E.swg_windows(steer_s, 96, 128) > 0, E.swg_windows(steer_s, 96, 128))

# ------------------------------------------------------------ hook chain
chain = gens["Steer FDG + APG + PAG"].passes[-1].report()["chain"]
ok("chain: Steer holds the CFG function", [o["name"] for o in chain["cfg"]] == ["Steer"], chain["cfg"])
ok("chain: Steer's PAG is a post-CFG function", "Steer" in [o["name"] for o in chain["post"]], chain["post"])
chain = gens["Pre-CFG + Steer SWG + CHG"].passes[-1].report()["chain"]
ok("chain: Pre-CFG wraps Steer's CFG function on Neo", [o["name"] for o in chain["cfg"]] == ["Pre-CFG Master", "Steer"],
   [o["name"] for o in chain["cfg"]])
ok("chain: Pre-CFG's pre-CFG hook is listed", "Pre-CFG Master" in [o["name"] for o in chain["pre"]], chain["pre"])

# ------------------------------------------------------------ overwritten CFG function
a, gen = generate(steer=("fdg", "apg"), lm=True)
html = gen.html()
rep = gen.passes[-1].report()
ok("overwrite: final CFG owner is the fake Latent Modifier", [o["name"] for o in rep["chain"]["cfg"]] == ["Latent Modifier"],
   rep["chain"]["cfg"])
ok("overwrite: reported as Steer overwritten", "Steer overwritten" in html)
ok("overwrite: the Latent Modifier + Steer rule fires live", "Latent Modifier + Steer" in html)
ok("overwrite: timeline marks the lost Steer modules", "Steer FDG (not running)" in html)
ok("install log names both extensions", [r["name"] for r in gen.log if r["method"] == "set_model_sampler_cfg_function"]
   == ["Steer", "Latent Modifier"], [(r["name"], r["method"]) for r in gen.log])

# ------------------------------------------------------------ Pre-CFG trace
gen = gens["Pre-CFG color + sharpen + mean"]
trace = gen.pcf_trace[0]
ok("Pre-CFG trace: Difference skips the first step", "Sharpening (Difference)" not in trace.get(0, set())
   and "Sharpening (Difference)" in trace.get(1, set()), {k: sorted(v) for k, v in trace.items()})
ok("Pre-CFG trace: colour on every step inside its window", all("Latent Color" in trace.get(k, set()) for k in range(N - 1)))

# ------------------------------------------------------------ HTML and estimate
for name, gen in gens.items():
    try:
        gen.html()
        good = True
    except Exception as e:
        good = repr(e)
    ok(f"report renders: {name}", good is True, good)
est = conductor.estimate_html("txt2img", N, 5.0, 96, 128, None, gens["Steer FDG + APG + PAG"].steer)
ok("estimate: PAG run is 3 passes x steps", f"≈ {3 * N} model passes" in est)
ok("estimate: no conflicts claimed without other extensions", "No conflicts" in est or "Latent Modifier" in est)

# ------------------------------------------------------------ Speed Cache warning follows its version
pag_s = gens["Steer FDG + APG + PAG"].steer
base_ctx = dict(host="neo", cfg=5.0, flow=False, unet=True, roles={"speed_cache", "steer"}, steer=pag_s,
                steer_active=E.steer_active(pag_s, 5.0), pcf=None, channels=4, live=True)
pairs = lambda fixed: [c[1] for c in E.settings_conflicts(dict(base_ctx, speed_cache_fixed=fixed))]
ok("Speed Cache fixed build: no PAG warning", not any("Speed Cache" in p for p in pairs(True)), pairs(True))
ok("Speed Cache old build: PAG flagged", "Speed Cache + Steer PAG" in pairs(False), pairs(False))
ok("Speed Cache build unknown: one caution", sum("Speed Cache" in p for p in pairs(None)) == 1, pairs(None))
fake_core = types.ModuleType("lib_speedcache.core")
sys.modules["lib_speedcache.core"] = fake_core
ok("old Speed Cache code detected as old", conductor.speed_cache_fixed() is False)
fake_core.BYPASS = "speed_cache_bypass"
ok("fixed Speed Cache code detected as fixed", conductor.speed_cache_fixed() is True)
del sys.modules["lib_speedcache.core"]

import os  # noqa: E402
dump = os.environ.get("PCF_DUMP_HTML")
if dump:
    pathlib.Path(dump).mkdir(parents=True, exist_ok=True)
    (pathlib.Path(dump) / "overwrite.html").write_text(html, encoding="utf8")
    (pathlib.Path(dump) / "pcf_steer.html").write_text(gens["Pre-CFG + Steer SWG + CHG"].html(), encoding="utf8")
    (pathlib.Path(dump) / "estimate.html").write_text(est, encoding="utf8")

print("\nALL PASS" if not fails else f"\n{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
