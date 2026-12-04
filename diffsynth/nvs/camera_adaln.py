"""SEVA-style camera modulation: every DiT block's AdaLN also reads each visual token's camera rays.

Stable Virtual Camera (SEVA) uses its Plucker rays twice: concatenated to the UNet input, and inside every
ResBlock as a per-pixel scale and shift of the normalized features, ``h * (1 + scale) + shift``, with
``scale, shift`` a 1x1 convolution of the rays at the latent resolution (one ray per 8 px), no gate. The
"adaln" camera encoding keeps the additive per-pixel rays of the "rays" encoding as the input path and adds
the second one. A visual token's features are the mean Plucker ray of each of its 2x2 latent cells (H3 latents
are 16 px, the counterpart of SEVA's latent rays) and a presence flag; every block maps them through its own
linear layer to offsets of its attention and MLP shift/scale, added to the timestep's modulation. Text and
padding rows have zero features and are not modulated. The layers start at zero, so a new adapter starts
exactly as the "rays" encoding.

H3's own AdaLN reads only the timestep, so the two modulations add up without any camera-by-noise interaction.
With ``knots`` > 1 every block learns one camera map per noise level ``sigma`` = 0, 1/(knots-1), ..., 1 and
uses their linear interpolation at each token's sigma (hat functions, which sum to one): the block's layer
reads the features weighted by each knot's hat, ``knots * CAMERA_ADALN_DIM`` inputs. Equal maps reproduce the
single-map modulation exactly; one knot is that modulation.

With ``gates`` the layers also offset the residual gates of attention and MLP (all six AdaLN terms, as in DiT's
adaLN-Zero, where the gate was the decisive part), ``x + (gate + camera gate) * h``; zero offsets keep every
result exact.

With ``density`` > 1 the features hold ``density x density`` mean rays per latent cell instead of one (2: one
ray per 8 px, SEVA's density), ``camera_adaln_dim(density)`` inputs per knot.

With ``hidden`` > 0 every block's map is nonlinear, ``Linear -> SiLU -> Linear`` through ``hidden`` units
(``CameraAdaLNMLP``), instead of linear in the rays. The first layer has no bias, so text and padding rows still
get zero offsets (the presence flag is the visual tokens' bias), and the second starts at zero.
"""

import torch
from torch import nn

CAMERA_ADALN_CELLS = 4                        # latent cells per H3 visual token (2x2 patch)
CAMERA_ADALN_DIM = 6 * CAMERA_ADALN_CELLS + 1  # one Plucker ray per cell and the presence flag
CAMERA_ADALN_TARGETS = ("shift_msa", "scale_msa", "shift_mlp", "scale_mlp")
# With gates: H3's own order of the six AdaLN terms (MiniMaxH3DiTBlock), which the block's chunking relies on.
CAMERA_ADALN_GATE_TARGETS = ("shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp")


def camera_adaln_targets(gates=False):
    return CAMERA_ADALN_GATE_TARGETS if gates else CAMERA_ADALN_TARGETS


def camera_adaln_dim(density=1):
    """Features per token with ``density x density`` rays per latent cell, and the presence flag."""
    return 6 * _density(density) ** 2 * CAMERA_ADALN_CELLS + 1


def camera_adaln_spec(knots=1, gates=False, hidden=0, density=1):
    """Adapter metadata fixing the camera AdaLN inputs, the modulation terms they offset and the map's hidden layer.

    One knot (the original, noise-independent modulation), no gates, a linear map and one ray per latent cell
    keep the record of adapters from before these options.
    """
    spec = dict(features="cell_mean_plucker", cells=CAMERA_ADALN_CELLS, dim=camera_adaln_dim(density),
                targets=list(camera_adaln_targets(gates)))
    if density > 1:
        spec.update(rays_per_cell=density ** 2)
    if _knots(knots) > 1:
        spec.update(noise_knots=knots, noise_basis="hat_sigma")
    if _hidden(hidden):
        spec.update(hidden=hidden, activation="silu")
    return spec


def camera_adaln_knots(spec):
    """Noise knots of a stored camera AdaLN spec (one for adapters from before knots)."""
    return 1 if spec is None else _knots(spec.get("noise_knots", 1))


def camera_adaln_gates(spec):
    """Whether a stored camera AdaLN spec offsets the residual gates."""
    return spec is not None and "gate_msa" in spec.get("targets", ())


def camera_adaln_density(spec):
    """Rays per latent-cell side of a stored camera AdaLN spec (1 for adapters from before the option)."""
    return 1 if spec is None else _density(round(spec.get("rays_per_cell", 1) ** 0.5))


def _density(density):
    if type(density) is not int or density < 1:
        raise ValueError("Camera AdaLN ray density must be a positive integer")
    return density


def camera_adaln_hidden(spec):
    """Hidden units of a stored camera AdaLN spec's map (0: linear, as before the option)."""
    return 0 if spec is None else _hidden(spec.get("hidden", 0))


def _hidden(hidden):
    if type(hidden) is not int or hidden < 0:
        raise ValueError("Camera AdaLN hidden units must be a non-negative integer")
    return hidden


def _knots(knots):
    if type(knots) is not int or knots < 1:
        raise ValueError("Camera AdaLN noise knots must be a positive integer")
    return knots


def camera_adaln_noise_features(features, sigma, knots):
    """``[tokens, knots * CAMERA_ADALN_DIM]``: each token's features weighted by the hats of its noise level.

    ``sigma`` holds every token's noise level (0 clean, 1 pure noise; clamped to [0, 1]). Input block ``k`` of a
    camera AdaLN layer is the map at knot ``k / (knots - 1)``. One knot returns ``features`` unchanged.
    """
    if _knots(knots) == 1:
        return features
    if sigma.shape != features.shape[:1]:
        raise ValueError("Give one noise level per camera AdaLN feature row")
    position = sigma.to(features.device, torch.float32).clamp(0, 1)[:, None] * (knots - 1)
    hats = (1 - (position - torch.arange(knots, device=features.device)).abs()).clamp_min(0)
    return (hats[:, :, None] * features.float()[:, None, :]).flatten(1)


def camera_adaln_features(rays, downsample, density=1):
    """``[tokens, camera_adaln_dim(density)]`` float32 features from the ray columns of the NVS condition.

    ``rays`` holds those columns for every visual token: channels ``k * s * s + dy * s + dx`` (Plucker
    component ``k`` of pixel ``(dy, dx)`` in a latent cell of ``s = downsample`` px), each spanning the token's
    four cells (``patchify_video``). Averaging a cell's pixels gives its rays at the latent resolution; with
    ``density`` d, averaging each of its d x d blocks of ``s / d`` px gives d x d rays per cell (cell-major, then
    block rows, block columns, Plucker component; one cell's rays and the flag for d = 1).
    """
    count = 6 * downsample ** 2 * CAMERA_ADALN_CELLS
    if rays.ndim != 2 or rays.shape[1] != count:
        raise ValueError(f"Camera AdaLN needs {count} ray columns per visual token")
    if downsample % _density(density):
        raise ValueError(f"Camera AdaLN ray density must divide the {downsample} px latent cell")
    if density == 1:   # one mean over the cell's pixels, the original reduction bit for bit
        blocks = rays.float().view(len(rays), 6, 1, 1, downsample ** 2, CAMERA_ADALN_CELLS).mean(4)
    else:
        size = downsample // density
        blocks = rays.float().view(len(rays), 6, density, size, density, size, CAMERA_ADALN_CELLS).mean((3, 5))
    presence = blocks.new_ones(len(rays), 1)
    return torch.cat((blocks.permute(0, 4, 2, 3, 1).reshape(len(rays), -1), presence), dim=1)


class CameraAdaLNMLP(nn.Module):
    """Nonlinear camera AdaLN map ``Linear -> SiLU -> Linear``; zero features give zero offsets.

    The first layer (no bias) starts at He-normal weights drawn from its own generator seeded with ``seed``, the
    global random state untouched; the second starts at zero.
    """

    def __init__(self, in_features, hidden_features, out_features, *, seed, device=None, dtype=None):
        super().__init__()
        self.in_features, self.hidden_features, self.out_features = in_features, hidden_features, out_features
        self.hidden = nn.utils.skip_init(nn.Linear, in_features, hidden_features, bias=False, device=device,
                                         dtype=dtype)
        self.out = nn.utils.skip_init(nn.Linear, hidden_features, out_features, bias=False, device=device,
                                      dtype=dtype)
        weight = torch.randn(hidden_features, in_features, generator=torch.Generator().manual_seed(seed))
        with torch.no_grad():
            self.hidden.weight.copy_(weight * (2 / in_features) ** 0.5)
            self.out.weight.zero_()

    def forward(self, rows):
        return self.out(nn.functional.silu(self.hidden(rows)))


def enable_camera_adaln(dit, *, knots=1, gates=False, hidden=0, density=1, device=None, dtype=None):
    """Attach a zero-initialized ``camera_adaln`` layer with ``knots`` noise knots to every DiT block.

    Idempotent for the same knots, gates, hidden units and ray density; other settings replace the layers.
    Returns the layers and whether they were created here. Creating them draws no global random numbers, so a
    run with them gets the same LoRA initialization and training draws as the same run with the "rays" encoding.
    ``hidden`` > 0 makes each a ``CameraAdaLNMLP`` (block ``i`` seeded with ``i``). The DiT records the ray
    density as ``camera_adaln_density`` for the features it is given.
    """
    inputs = _knots(knots) * camera_adaln_dim(density)
    outputs = len(camera_adaln_targets(gates)) * dit.hidden_size
    existing = getattr(dit.blocks[0], "camera_adaln", None)
    created = existing is None or getattr(dit, "camera_adaln_density", 1) != density or (
        (existing.in_features, existing.out_features, getattr(existing, "hidden_features", 0))
        != (inputs, outputs, _hidden(hidden)))
    dit.camera_adaln_density = density
    if created:
        parameter = next(dit.parameters())
        device, dtype = device or parameter.device, dtype or parameter.dtype
        for index, block in enumerate(dit.blocks):
            if hidden:
                layer = CameraAdaLNMLP(inputs, hidden, outputs, seed=index, device=device, dtype=dtype)
            else:
                layer = nn.utils.skip_init(nn.Linear, inputs, outputs, bias=False, device=device, dtype=dtype)
                nn.init.zeros_(layer.weight)
            block.camera_adaln = layer
    return [block.camera_adaln for block in dit.blocks], created


def disable_camera_adaln(dit):
    for block in dit.blocks:
        if hasattr(block, "camera_adaln"):
            del block.camera_adaln
    if hasattr(dit, "camera_adaln_density"):
        del dit.camera_adaln_density
