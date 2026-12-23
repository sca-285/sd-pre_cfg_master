# Tests

`test_conductor_in_host.py` runs inside a Forge Neo checkout, on CPU, without a checkpoint:

```
cd <neo root>
# extensions/: this extension, Steer (sd-steer-cfg-attention-guidance),
# and tests/fake_latent_modifier copied as sd_forge_latent_modifier_fake
OMP_NUM_THREADS=1 <neo python> extensions/sd-pre_cfg_master/tests/test_conductor_in_host.py
```
Remove `sd_forge_latent_modifier_fake` from `extensions/` before starting the WebUI itself.
