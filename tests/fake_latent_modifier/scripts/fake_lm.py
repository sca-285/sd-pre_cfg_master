"""Test stand-in for Latent Modifier: installs its own CFG function last,
which replaces whatever was there (the clash the Conductor must report)."""


class FakeLatentModifier:
    def process_before_every_sampling(self, p, enabled, *args, **kwargs):
        if not enabled:
            return
        unet = p.sd_model.forge_objects.unet.clone()

        def latent_modifier_cfg(args):
            return args["uncond"] + (args["cond"] - args["uncond"]) * args["cond_scale"]

        unet.set_model_sampler_cfg_function(latent_modifier_cfg)
        p.sd_model.forge_objects.unet = unet
