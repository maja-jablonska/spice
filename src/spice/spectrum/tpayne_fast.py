"""A fused forward pass for TransformerPayne intensity bundles.

The emulator cost of a spectrum (and of its gradient) is a stack of small matmuls
per wavelength point: six cross-attention + feed-forward layers of width 192 for the
``TPayne-spice-harps`` bundle, about 4.5 MFLOP per point. XLA runs each layer as
separate GEMMs with the (n_points, 192) activations round-tripping through HBM,
and the skinny shapes keep it well below the fp32 peak. This module

* extracts the bundle's weights into plain arrays (``extract_weights``),
* re-implements the forward pass in plain JAX (``reference_forward``), which
  must match the toolkit's own apply to float32 round-off, and
* runs the per-point layer stack as one Pallas kernel per block of wavelengths
  (``fused_forward``), keeping the activations on chip. Its backward pass is
  the autodiff of ``reference_forward`` (``custom_vjp``), so gradients with
  respect to the wavelengths (hence Doppler shifts), ``mu`` and the parameters
  are exact and only the forward is fused.

The node-constant part (parameter embedding, the per-layer key/value projections
of the eight parameter tokens) is computed once in plain JAX outside the kernel.
Attention over the eight tokens is done with broadcast multiplies, the big
matmuls with ``dot`` at HIGHEST precision (no TF32), and the feed-forward hidden
layer in column chunks so the per-block working set stays small.

``make_intensity_fn(emu)`` returns a drop-in replacement for
``emu.intensity(log_wavelengths, mu, parameters)``.
"""
import functools
import math
from typing import Callable, Dict, Optional

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl

HIGHEST = jax.lax.Precision.HIGHEST


def _bundle_model_params(emulator) -> Dict:
    """Model hyperparameters recorded on a loaded aemu bundle."""
    cfg = getattr(emulator, "cfg", None)
    model = getattr(cfg, "model", None)
    params = getattr(model, "params", None)
    return dict(params) if isinstance(params, dict) else {}


# ---------------------------------------------------------------------------
# weights
# ---------------------------------------------------------------------------
def extract_weights(emu) -> Dict[str, jnp.ndarray]:
    """Plain-array weights and scalings of an ``IntensityPretrainedAemuSpectrumEmulator``."""
    from spice.spectrum.aemu_spectrum_emulator import _affine_reference_scaling
    e = emu.emulator
    p = e.params["core_model"] if "core_model" in e.params else e.params
    n_layers = len(p["attn_layers"])
    f32 = jnp.float32

    def stack(path, name):
        return jnp.stack([jnp.asarray(p[path][str(i)][name][...] if name else p[path][str(i)][...], f32) for i in range(n_layers)])

    def leaf(x):
        return jnp.asarray(x[...] if hasattr(x, "__getitem__") and not isinstance(x, jnp.ndarray) else x, f32)

    W = dict(
        wq=stack("attn_layers", "wq"), wk=stack("attn_layers", "wk"), wv=stack("attn_layers", "wv"), wo=stack("attn_layers", "wo"),
        w_in=jnp.stack([leaf(p["ff_layers"][str(i)]["in_proj"]["w"]) for i in range(n_layers)]),
        w_out=jnp.stack([leaf(p["ff_layers"][str(i)]["out_proj"]["w"]) for i in range(n_layers)]),
        w0=leaf(p["param_embedding"]["w0"]), w1=leaf(p["param_embedding"]["w1"]),
        p0=leaf(p["head"]["proj0"]["w"]), p1=leaf(p["head"]["proj1"]["w"]),
    )
    dim = W["wq"].shape[1]; W["n_tokens"] = W["w1"].shape[1] // dim
    model_params = _bundle_model_params(e)
    min_period = float(model_params.get("min_period", 1e-6))
    max_period = float(model_params.get("max_period", 1.0))
    W["periods"] = jnp.logspace(math.log10(min_period), math.log10(max_period), num=dim, dtype=jnp.float64)
    reference_depth = model_params.get("reference_depth")
    n_layers = int(model_params.get("no_layers", n_layers))
    if reference_depth is None:
        W["residual_scaling"] = 1.0
    else:
        W["residual_scaling"] = (n_layers / float(reference_depth)) ** (-1.0)
    ref_in, ref_out = emu.ref, _affine_reference_scaling(e, "outputs")
    W["in_lo"] = jnp.asarray(ref_in["min_tree"]["parameters"], f32); W["in_hi"] = jnp.asarray(ref_in["max_tree"]["parameters"], f32)
    W["wl_lo"] = float(ref_in["min_tree"]["wavelengths"]); W["wl_hi"] = float(ref_in["max_tree"]["wavelengths"])
    W["out_lo"] = jnp.asarray(ref_out["min_tree"][emu._output_leaf], f32); W["out_hi"] = jnp.asarray(ref_out["max_tree"][emu._output_leaf], f32)
    W["mu_pos"] = int(emu._mu_pos)
    return W


# ---------------------------------------------------------------------------
# reference forward (plain JAX)
# ---------------------------------------------------------------------------
def _rms(x):
    return x * jax.lax.rsqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + 1e-6)


def _f32(x):
    return jnp.asarray(x, dtype=jnp.float32)


def _rms_f32(x):
    x = _f32(x)
    eps = jnp.float32(1e-6)
    return x * jax.lax.rsqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + eps)


def _gelu_f32(x):
    """GELU that stays float32 when x64 is enabled.

    ``jax.nn.gelu`` multiplies by Python floats, which become float64 under x64
    and cannot run on accelerators without float64.
    """
    x = _f32(x)
    half = jnp.float32(0.5)
    one = jnp.float32(1.0)
    scale = jnp.float32(0.7978845608028654)
    cubic = jnp.float32(0.044715)
    return half * x * (one + jnp.tanh(scale * (x + cubic * x * x * x)))


def _softmax_f32(x):
    x = _f32(x)
    shifted = x - jnp.max(x, axis=-1, keepdims=True)
    exp = jnp.exp(shifted)
    return exp / jnp.sum(exp, axis=-1, keepdims=True)


def _encode_wavelengths(W, log_wl):
    """Float64 frequency encoding, cast to float32 for the network."""
    w_s = (jnp.asarray(log_wl, jnp.float64) - W["wl_lo"]) / (W["wl_hi"] - W["wl_lo"])
    return jnp.sin(2.0 * jnp.pi * w_s[:, None] / W["periods"][None, :]).astype(jnp.float32)


def _encode_parameters(W, mu, parameters, *, float32_safe=False):
    """Parameter tokens and per-layer keys/values, in float32."""
    params = jnp.asarray(parameters).reshape(-1)
    full = jnp.concatenate([params[: W["mu_pos"]], jnp.reshape(jnp.asarray(mu), (1,)), params[W["mu_pos"]:]])
    if float32_safe:
        full = _f32(full)
        x = (full - _f32(W["in_lo"])) / (_f32(W["in_hi"]) - _f32(W["in_lo"]))
        tok = _gelu_f32(x @ _f32(W["w0"])) @ _f32(W["w1"])
        enc_p = _rms_f32(tok.reshape(W["n_tokens"], -1))
        k = jnp.einsum("ti,lihd->lthd", enc_p, _f32(W["wk"]), precision=HIGHEST)
        v = jnp.einsum("ti,lihd->lthd", enc_p, _f32(W["wv"]), precision=HIGHEST)
        return k, v
    x = ((full - W["in_lo"]) / (W["in_hi"] - W["in_lo"])).astype(jnp.float32)
    tok = jax.nn.gelu(x @ W["w0"]) @ W["w1"]
    enc_p = _rms(tok.reshape(W["n_tokens"], -1))                                   # (T, dim)
    k = jnp.einsum("ti,lihd->lthd", enc_p, W["wk"], precision=HIGHEST)
    v = jnp.einsum("ti,lihd->lthd", enc_p, W["wv"], precision=HIGHEST)
    return k, v


def _encode(W, log_wl, mu, parameters):
    """Node constants: wavelength encoding (n, dim), parameter tokens (T, dim), per-layer keys/values (L, T, H, D)."""
    enc_w = _encode_wavelengths(W, log_wl)
    k, v = _encode_parameters(W, mu, parameters)
    return enc_w, k, v


def _put_tree(tree, device):
    if device is None:
        return tree
    return jax.tree.map(lambda x: jax.device_put(x, device) if hasattr(x, "dtype") else x, tree)


def hybrid_reference_forward(W, log_wl, mu, parameters):
    """``reference_forward`` with optional CPU wavelength encoding.

    When hybrid precision offloads wavelengths, the float64 encoding runs on
    the CPU and the float32 network runs on the accelerator. The result is
    returned on the accelerator.
    """
    from spice.utils.dtypes import (
        cpu_device,
        float32_accelerator,
        wavelength_offload_enabled,
    )

    if not wavelength_offload_enabled():
        return reference_forward(W, log_wl, mu, parameters)

    cpu = cpu_device()
    accelerator = float32_accelerator()
    log_wl_cpu = jax.device_put(jnp.asarray(log_wl, dtype=jnp.float64), cpu)
    periods = jax.device_put(W["periods"], cpu)
    enc_w = _encode_wavelengths({**W, "periods": periods}, log_wl_cpu)

    W_acc = _put_tree(W, accelerator)
    enc_w = jax.device_put(_f32(enc_w), accelerator)
    k, v = _encode_parameters(
        W_acc,
        jax.device_put(jnp.asarray(mu, dtype=jnp.float32), accelerator),
        jax.device_put(jnp.asarray(parameters, dtype=jnp.float32), accelerator),
        float32_safe=True,
    )
    return _finish(
        W_acc,
        _layers_reference(W_acc, enc_w, k, v, float32_safe=True),
        float32_safe=True,
    )


def _layers_reference(W, enc_w, k, v, *, float32_safe=False):
    h = _f32(enc_w) if float32_safe else enc_w
    rs = _f32(W["residual_scaling"]) if float32_safe else W["residual_scaling"]
    scale2 = (jnp.float32(1.0) / jnp.float32(W["wq"].shape[-1])
              if float32_safe else 1.0 / W["wq"].shape[-1])
    rms = _rms_f32 if float32_safe else _rms
    gelu = _gelu_f32 if float32_safe else jax.nn.gelu
    softmax = (lambda s: _softmax_f32(s)) if float32_safe else (lambda s: jax.nn.softmax(s, axis=-1))
    weight = _f32 if float32_safe else (lambda x: x)
    for l in range(W["wq"].shape[0]):
        x = rms(h)
        q = jnp.einsum("ni,ihd->nhd", x, weight(W["wq"][l]), precision=HIGHEST)
        s = jnp.einsum("nhd,thd->nht", q, weight(k[l]), precision=HIGHEST) * scale2
        a = softmax(s)
        ctx = jnp.einsum("nht,thd->nhd", a, weight(v[l]), precision=HIGHEST)
        h = h + rs * jnp.einsum("nhd,hdm->nm", ctx, weight(W["wo"][l]), precision=HIGHEST)
        x = rms(h)
        h = h + rs * jnp.dot(gelu(jnp.dot(x, weight(W["w_in"][l]), precision=HIGHEST)),
                             weight(W["w_out"][l]), precision=HIGHEST)
    x = rms(h)
    return jnp.dot(gelu(jnp.dot(x, weight(W["p0"]), precision=HIGHEST)),
                   weight(W["p1"]), precision=HIGHEST)   # (n, 2)


def _finish(W, y_scaled, *, float32_safe=False):
    if float32_safe:
        y_scaled = _f32(y_scaled)
        lo = _f32(W["out_lo"])
        hi = _f32(W["out_hi"])
        return jnp.power(jnp.float32(10.0), lo + y_scaled * (hi - lo))
    return jnp.power(10.0, W["out_lo"] + y_scaled * (W["out_hi"] - W["out_lo"]))


def reference_forward(W, log_wl, mu, parameters):
    """``(n_w, 2)`` linear intensity, same semantics as ``emu.intensity``."""
    enc_w, k, v = _encode(W, log_wl, mu, parameters)
    return _finish(W, _layers_reference(W, enc_w, k, v))


# ---------------------------------------------------------------------------
# fused forward (Pallas)
# ---------------------------------------------------------------------------
def _rms_true(x, dim_true):
    """RMS norm over the first ``dim_true`` entries; the padded entries beyond are zero."""
    return x * jax.lax.rsqrt(jnp.sum(jnp.square(x), axis=-1, keepdims=True) * (1.0 / dim_true) + 1e-6)


def _layers_kernel(n_layers, n_heads, dim_head, ff_chunk, rs, scale2, dim_true,
                   encw_ref, k_ref, v_ref, wq_ref, wo_ref, win_ref, wout_ref, p0_ref, p1_ref, out_ref):
    h = encw_ref[...]                                                              # (B, dim_pad)
    for l in range(n_layers):
        x = _rms_true(h, dim_true)
        attn = jnp.zeros_like(h)
        for hh in range(n_heads):                                                  # per-head projections: Triton
            qh = jnp.dot(x, wq_ref[l, :, hh * dim_head:(hh + 1) * dim_head], precision=HIGHEST)   # (B, D); ref slices only
            kh = k_ref[l, :, hh, :]                                                # (T, D)
            vh = v_ref[l, :, hh, :]                                                # (T, D)
            s = jnp.sum(qh[:, None, :] * kh[None, :, :], axis=-1) * scale2         # (B, T)
            s = s - jnp.max(s, axis=-1, keepdims=True)
            e = jnp.exp(s); a = e / jnp.sum(e, axis=-1, keepdims=True)
            ctx = jnp.sum(a[:, :, None] * vh[None, :, :], axis=1)                  # (B, D)
            attn = attn + jnp.dot(ctx, wo_ref[l, hh], precision=HIGHEST)           # (B, dim)
        h = h + rs * attn
        x = _rms_true(h, dim_true)
        ff = jnp.zeros_like(h)
        n_hidden = win_ref.shape[2]
        for c in range(0, n_hidden, ff_chunk):
            hid = jax.nn.gelu(jnp.dot(x, win_ref[l, :, c:c + ff_chunk], precision=HIGHEST))
            ff = ff + jnp.dot(hid, wout_ref[l, c:c + ff_chunk, :], precision=HIGHEST)
        h = h + rs * ff
    x = _rms_true(h, dim_true)
    out_ref[...] = jnp.dot(jax.nn.gelu(jnp.dot(x, p0_ref[...], precision=HIGHEST)), p1_ref[...], precision=HIGHEST)


def _pow2(n):
    return 1 << max(0, int(math.ceil(math.log2(n))))


def _pad_to(a, shape):
    return jnp.pad(a, [(0, t - s) for s, t in zip(a.shape, shape)])


def _compiler_params(backend):
    """GPU backend selection. JAX >= 0.8 lowers ``pallas_call`` on GPU through Mosaic GPU by default, which
    stages every operand block in shared memory; the whole-weight blocks used here (12 MB) do not fit the
    164 KB of an A100, and Mosaic GPU needs sm_90. ``backend="triton"`` keeps the weights in global memory
    and loads only the slices the kernel reads. ``None`` leaves the default."""
    if backend is None or backend == "default":
        return None
    if backend == "triton":
        from jax.experimental.pallas import triton as plt
        return plt.CompilerParams()
    if backend == "mosaic":
        from jax.experimental.pallas import mosaic_gpu as plgpu
        return plgpu.CompilerParams()
    raise ValueError(f"unknown Pallas backend {backend!r}; use 'triton', 'mosaic' or None")


def _layers_fused(W, enc_w, k, v, *, block=128, ff_chunk=256, interpret=False, backend=None):
    """Triton needs power-of-two block shapes: the width (192) and the feed-forward hidden size (768)
    are zero-padded to 256 and 1024. Zero weights keep the padded activations exactly zero, and the
    RMS norm divides by the true width, so the result is identical to the unpadded network."""
    n, dim = enc_w.shape
    L, _, H, D = W["wq"].shape
    dim_p, hd_p = _pow2(dim), _pow2(H * D)
    hidden = W["w_in"].shape[2]; hid_p = _pow2(hidden)
    n_pad = -(-n // block) * block
    encw = _pad_to(enc_w, (n_pad, dim_p))
    wq = _pad_to(W["wq"].reshape(L, dim, H * D), (L, dim_p, hd_p))
    wo = _pad_to(W["wo"], (L, H, D, dim_p))
    w_in = _pad_to(W["w_in"], (L, dim_p, hid_p)); w_out = _pad_to(W["w_out"], (L, hid_p, dim_p))
    p0 = _pad_to(W["p0"], (dim_p, dim_p))
    n_out = W["p1"].shape[1]; n_out_pad = max(16, _pow2(n_out)); p1 = _pad_to(W["p1"], (dim_p, n_out_pad))
    kern = functools.partial(_layers_kernel, L, H, D, ff_chunk, float(W["residual_scaling"]), 1.0 / D, dim)
    full = lambda shape: pl.BlockSpec(shape, lambda i: (0,) * len(shape))
    out = pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((n_pad, n_out_pad), jnp.float32),
        grid=(n_pad // block,),
        in_specs=[pl.BlockSpec((block, dim_p), lambda i: (i, 0)),
                  full(k.shape), full(v.shape), full(wq.shape), full(wo.shape), full(w_in.shape), full(w_out.shape),
                  full(p0.shape), full(p1.shape)],
        out_specs=pl.BlockSpec((block, n_out_pad), lambda i: (i, 0)),
        interpret=interpret,
        **({} if interpret or _compiler_params(backend) is None else dict(compiler_params=_compiler_params(backend))),
    )(encw, k, v, wq, wo, w_in, w_out, p0, p1)
    return out[:n, :n_out]


def make_fused_forward(W, *, block=128, ff_chunk=256, interpret=False, backend=None):
    """``(log_wl, mu, parameters) -> (n_w, 2)`` with the fused forward and exact (reference) gradients."""

    @jax.custom_vjp
    def f(log_wl, mu, parameters):
        enc_w, k, v = _encode(W, log_wl, mu, parameters)
        return _finish(W, _layers_fused(W, enc_w, k, v, block=block, ff_chunk=ff_chunk, interpret=interpret, backend=backend))

    def fwd(log_wl, mu, parameters):
        return f(log_wl, mu, parameters), (log_wl, mu, parameters)

    def bwd(res, g):
        # All three cotangents: the wavelength one carries every Doppler-shift
        # (radial and rotational velocity) gradient, which returning None for
        # ``log_wl`` silently zeroed.
        log_wl, mu, parameters = res
        _, vjp = jax.vjp(lambda w, m, p: reference_forward(W, w, m, p), log_wl, mu, parameters)
        return vjp(g)

    f.defvjp(fwd, bwd)
    return f


def make_intensity_fn(emu, *, fused=True, block=128, ff_chunk=256, interpret=False, backend=None) -> Callable:
    """Drop-in replacement for ``emu.intensity`` (same signature and output).

    When hybrid wavelength offload is on, the returned function uses
    :func:`hybrid_reference_forward` so float64 encoding stays on the CPU and
    the float32 network runs on the accelerator. The fused Pallas kernel is
    used only when that offload is off.
    """
    W = extract_weights(emu)
    fused_fn = None if not fused else make_fused_forward(
        W, block=block, ff_chunk=ff_chunk, interpret=interpret, backend=backend
    )

    def intensity(log_wl, mu, parameters):
        from spice.utils.dtypes import wavelength_offload_enabled
        if wavelength_offload_enabled():
            return hybrid_reference_forward(W, log_wl, mu, parameters)
        if fused_fn is None:
            return reference_forward(W, log_wl, mu, parameters)
        return fused_fn(log_wl, mu, parameters)

    return intensity


def random_weights(key, *, dim=192, n_layers=6, n_tokens=8, n_heads=6, dim_head=32, ff_mult=4, n_params=11, n_out=2):
    """Synthetic weights with the bundle's shapes, for tests without the bundle."""
    ks = jax.random.split(key, 12)
    s = lambda k, shape, scale: (jax.random.normal(k, shape, jnp.float32) * scale)
    W = dict(
        wq=s(ks[0], (n_layers, dim, n_heads, dim_head), dim ** -0.5), wk=s(ks[1], (n_layers, dim, n_heads, dim_head), dim ** -0.5),
        wv=s(ks[2], (n_layers, dim, n_heads, dim_head), dim ** -0.5), wo=s(ks[3], (n_layers, n_heads, dim_head, dim), (n_heads * dim_head) ** -0.5),
        w_in=s(ks[4], (n_layers, dim, ff_mult * dim), dim ** -0.5), w_out=s(ks[5], (n_layers, ff_mult * dim, dim), (ff_mult * dim) ** -0.5),
        w0=s(ks[6], (n_params, dim), n_params ** -0.5), w1=s(ks[7], (dim, n_tokens * dim), dim ** -0.5),
        p0=s(ks[8], (dim, dim), dim ** -0.5), p1=s(ks[9], (dim, n_out), dim ** -0.5),
        n_tokens=n_tokens, periods=jnp.logspace(-6, 0, num=dim, dtype=jnp.float64), residual_scaling=1.0,
        in_lo=jnp.zeros(n_params, jnp.float32), in_hi=jnp.ones(n_params, jnp.float32), wl_lo=3.5, wl_hi=3.9,
        out_lo=jnp.zeros(n_out, jnp.float32), out_hi=jnp.ones(n_out, jnp.float32), mu_pos=n_params - 1,
    )
    return W
