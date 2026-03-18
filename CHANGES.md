# Face-Editing-by-GANs: Changes in `external/`

Modifications to `external/hyperstyle/` only.

---

## Changes

### `options/test_options.py`

Added `--factor` CLI argument for single-factor (controlled) edits.

```python
self.parser.add_argument('--factor', type=float, default=None,
    help='single factor for controlled edit (overrides factor_range)')
```

Enables controlled mode: run with one signed factor (e.g. +3 or -3) instead of a factor range sweep.

### `editing/inference_face_editing.py`

Branch on `opts.factor` vs `factor_range` in `run_on_batch()`.

- If `opts.factor is not None`: call `apply_interfacegan(..., factor=opts.factor)`
- Else: call `apply_interfacegan(..., factor_range=(-opts.factor_range, opts.factor_range))`

Switches between sweep (range) and controlled (single factor) modes.

---

## Fixes

### `editing/face_editor.py`

Fix latent shape in `_latents_to_image()` for single-factor path.

```python
if sample_latents.ndim == 2:
    sample_latents = sample_latents.unsqueeze(0)
```

**Bug:** In single-factor mode, `edit_latents` had shape `(1, 18, 512)`. `enumerate(all_latents)` yielded `sample_latents` of shape `(18, 512)` instead of `(1, 18, 512)`. The StyleGAN generator interpreted `(18, 512)` as batch=18 and tried to generate 18 images, causing CUDA OOM.

**Fix:** Add batch dimension with `unsqueeze(0)` when `ndim == 2`.

### `editing/styleclip/edit.py`

**1. StyleGAN checkpoint loading**

```python
checkpoint = torch.load(args.stylegan_weights, map_location='cpu')
state = checkpoint['g_ema'] if 'g_ema' in checkpoint else checkpoint
stylegan_model.load_state_dict(state, strict=False)
```

- `map_location='cpu'` avoids loading to GPU when not needed
- Handle both `checkpoint['g_ema']` and raw checkpoint formats
- `strict=False` tolerates missing/extra keys across checkpoint variants

**2. torchvision API**

`save_image(..., range=(-1, 1), ...)` → `value_range=(-1, 1)` (deprecated parameter renamed in newer torchvision).

### `scripts/inference.py`

**Weight deltas save**

`result_deltas[i][-1]` is a list of arrays with different shapes. Saving directly with `np.save` fails or produces invalid files. Wrap in `np.array(..., dtype=object)` so `np.load(allow_pickle=True)` works correctly.
