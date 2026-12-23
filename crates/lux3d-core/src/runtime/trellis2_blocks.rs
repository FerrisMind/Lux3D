//! TRELLIS.2 transformer machinery shared by the dense sparse-structure flow
//! DiT (T3) and the sparse SLAT flow DiTs (T4).
//!
//! Reference: `trellis2/modules/attention/rope.py`
//! (`RotaryPositionEmbedder`), `trellis2/models/sparse_structure_flow.py`
//! (`TimestepEmbedder`), `trellis2/modules/transformer/modulated.py`
//! (`ModulatedTransformerBlock` / `ModulatedTransformerCrossBlock`) and
//! `trellis2/modules/attention/modules.py` (`MultiHeadAttention` +
//! `MultiHeadRMSNorm`).
//!
//! Exact math (locked decision 6):
//! - 3D RoPE: `head_dim = 128`, `freq_dim = head_dim/2/3 = 21`,
//!   `freqs[i] = 1 / 10000^(i/21)`. For an integer coordinate `(x, y, z)` the
//!   phase angles are `coord[axis] * freqs[i]` (63 values), zero-padded with
//!   angle 0 (unit complex phase) to `head_dim/2 = 64`. The last dim of q/k is
//!   interpreted as 64 interleaved complex pairs and rotated per pair; phases
//!   are shared across heads.
//! - q/k RMS norm: `F.normalize(x.float(), dim=-1) * gamma[head, head_dim] *
//!   sqrt(head_dim)` (torch `F.normalize` eps 1e-12), computed in F32.
//! - adaLN (`share_mod = true`): a global `t_emb = adaLN(t_emb)` with
//!   `adaLN = SiLU -> Linear(hidden, 6*hidden)`; each block computes
//!   `(block.modulation + t_emb).chunk(6)` = shift_msa, scale_msa, gate_msa,
//!   shift_mlp, scale_mlp, gate_mlp.
//! - Block norms are `LayerNorm32(eps=1e-6)`: `norm1`/`norm3` are
//!   non-affine, `norm2` (before cross attention) is affine.
//! - FFN: `Linear(hidden, hidden*mlp_ratio) -> GELU(tanh) -> Linear(..,
//!   hidden)` (the reference uses `nn.GELU(approximate="tanh")`).
//! - Attention: full SDPA, scale `1/sqrt(head_dim)`, output projection
//!   biased.
//!
//! Compute runs in F32 by default; dense DiT stages loaded on GPU (CUDA,
//! Vulkan, WGPU) keep weights in F16 to halve weight/activation VRAM. Native
//! F16 block math is used when the device exposes it (CUDA, Vulkan
//! `shaderFloat16`, WGPU `SHADER_F16`); otherwise the block runs in F32 while
//! each linear still keeps F16 weight storage and casts per layer. Ops that
//! need extra precision (q/k RMS norm, LayerNorm) compute internally in F32
//! and cast back to the activation dtype, matching the reference's
//! `x.float()` norms while keeping the matrix math in the weight dtype.

use std::sync::Mutex;

use candle_core::{DType, Result as CandleResult, Tensor, D};

use super::attention_math::exact_query_chunked_sdpa_kt;
use super::nn_blocks::{linear, Linear};
use crate::weights::VarBuilder;

/// Clone `xs` when it already has `dtype`, otherwise cast it.
fn cast_like(xs: &Tensor, dtype: DType) -> CandleResult<Tensor> {
    if xs.dtype() == dtype {
        Ok(xs.clone())
    } else {
        xs.to_dtype(dtype)
    }
}

/// Backends that take the chunked row paths. CPU and WGPU keep their previous
/// unchunked/old-threshold behavior for compatibility; only CUDA/Vulkan use
/// the preallocated `slice_set` writer.
fn supports_row_chunking(device: &candle_core::Device) -> bool {
    device.is_cuda() || device.is_vulkan()
}

/// Default row-element budget for chunked GPU row kernels: 8M elements is
/// 32 MiB in F32 / 16 MiB in F16 per intermediate tensor.
const ROW_CHUNK_ELEMS_DEFAULT: usize = 1 << 23;

/// `LUX3D_TRELLIS2_ROW_CHUNK_ELEMS` overrides the row-element budget for
/// tests; invalid/zero values fall back to the default. Read per call so
/// sequential test cases can change the knob in one process.
fn row_chunk_elems() -> usize {
    std::env::var("LUX3D_TRELLIS2_ROW_CHUNK_ELEMS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(ROW_CHUNK_ELEMS_DEFAULT)
}

/// Validate a contiguous `[len, cols]` chunk against the preallocated
/// `[rows, cols]` destination. `slice_set` requires both tensors contiguous,
/// same dtype/device/rank, and matching shapes on every dim except row 0.
fn check_row_chunk(
    chunk: &Tensor,
    len: usize,
    cols: usize,
    dtype: DType,
    device: &candle_core::Device,
) -> CandleResult<()> {
    if chunk.dims() != &[len, cols] {
        candle_core::bail!(
            "row chunk shape {:?} does not match expected [{len}, {cols}]",
            chunk.dims()
        );
    }
    if !chunk.is_contiguous() {
        candle_core::bail!("row chunk [{len}, {cols}] is not contiguous; refusing slice_set");
    }
    if chunk.dtype() != dtype {
        candle_core::bail!(
            "row chunk dtype {:?} does not match output dtype {dtype:?}",
            chunk.dtype()
        );
    }
    if chunk.device().location() != device.location() {
        candle_core::bail!(
            "row chunk device {:?} does not match output device {:?}",
            chunk.device().location(),
            device.location()
        );
    }
    Ok(())
}

/// Materialize row chunks into a contiguous `[rows, cols]` output.
///
/// CUDA/Vulkan allocate the full output once and write each contiguous chunk
/// with `Tensor::slice_set` (a `copy2d`), avoiding the chunk-list +
/// `Tensor::cat` duplicate output peak. The slice path is taken only after
/// checking contiguity/shape/dtype/device; it never silently falls back to a
/// wrong writer on those backends. CPU/WGPU keep `Tensor::cat` so their
/// existing copy behavior/perf is untouched.
fn materialize_row_chunks<F>(
    rows: usize,
    cols: usize,
    chunk_rows: usize,
    device: &candle_core::Device,
    mut chunk_fn: F,
) -> CandleResult<Tensor>
where
    F: FnMut(usize, usize) -> CandleResult<Tensor>,
{
    let chunk_rows = chunk_rows.max(1);
    if rows <= chunk_rows {
        let chunk = chunk_fn(0, rows)?;
        if chunk.dims() != &[rows, cols] {
            candle_core::bail!(
                "row chunk shape {:?} does not match expected [{rows}, {cols}]",
                chunk.dims()
            );
        }
        return Ok(chunk);
    }
    if supports_row_chunking(device) {
        let first_len = chunk_rows.min(rows);
        let first = chunk_fn(0, first_len)?;
        if first.dims() != &[first_len, cols] {
            candle_core::bail!(
                "row chunk shape {:?} does not match expected [{first_len}, {cols}]",
                first.dims()
            );
        }
        if !first.is_contiguous() {
            candle_core::bail!("first row chunk [{first_len}, {cols}] is not contiguous");
        }
        if first.device().location() != device.location() {
            candle_core::bail!(
                "row chunk device {:?} does not match output device {:?}",
                first.device().location(),
                device.location()
            );
        }
        // Full contiguous output allocated once; both source and destination
        // satisfy slice_set's contiguous + same-rank/dtype/device preconditions.
        // Every row is written by `first` plus the loop below before the output
        // is returned, so skip the full-size zero fill.
        // SAFETY: all elements are overwritten before any read on success; on
        // an error path the uninitialized tensor is dropped unread.
        let out = unsafe { Tensor::empty((rows, cols), first.dtype(), device)? };
        let dtype = out.dtype();
        out.slice_set(&first, 0, 0)?;
        let mut start = first_len;
        while start < rows {
            let len = chunk_rows.min(rows - start);
            let chunk = chunk_fn(start, len)?;
            check_row_chunk(&chunk, len, cols, dtype, device)?;
            out.slice_set(&chunk, 0, start)?;
            start += len;
        }
        Ok(out)
    } else {
        let mut chunks = Vec::with_capacity(rows.div_ceil(chunk_rows));
        let mut start = 0usize;
        while start < rows {
            let len = chunk_rows.min(rows - start);
            let chunk = chunk_fn(start, len)?;
            if chunk.dims() != &[len, cols] {
                candle_core::bail!(
                    "row chunk shape {:?} does not match expected [{len}, {cols}]",
                    chunk.dims()
                );
            }
            chunks.push(chunk);
            start += len;
        }
        let refs: Vec<&Tensor> = chunks.iter().collect();
        Tensor::cat(&refs, 0)
    }
}

/// Collect contiguous segments covering flattened leading rows
/// `[start, start + len)` of `xs`, keeping the last `keep_tail` dimensions
/// (1 for `[..., C]`, 2 for `[..., H, D]`) as the row width. Narrow views are
/// taken before `.contiguous()`, so only the requested chunk is copied.
fn collect_row_chunks_view(
    xs: &Tensor,
    start: usize,
    len: usize,
    keep_tail: usize,
    out: &mut Vec<Tensor>,
) -> CandleResult<()> {
    let rank = xs.rank();
    if rank == keep_tail + 1 {
        out.push(xs.narrow(0, start, len)?.contiguous()?);
        return Ok(());
    }
    if rank <= keep_tail {
        candle_core::bail!(
            "row range view requires rank > {keep_tail}, got {rank} for shape {:?}",
            xs.dims()
        );
    }
    let d0 = xs.dim(0)?;
    if d0 == 1 {
        return collect_row_chunks_view(&xs.squeeze(0)?, start, len, keep_tail, out);
    }
    let inner_rows = xs.dims()[1..rank - keep_tail]
        .iter()
        .product::<usize>()
        .max(1);
    let mut remaining = len;
    let mut offset = start;
    while remaining > 0 {
        let index = offset / inner_rows;
        let local = offset % inner_rows;
        let take = (inner_rows - local).min(remaining);
        let sub = xs.narrow(0, index, 1)?.squeeze(0)?;
        collect_row_chunks_view(&sub, local, take, keep_tail, out)?;
        offset += take;
        remaining -= take;
    }
    Ok(())
}

/// Extract a contiguous `[len, cols]` view of flattened leading rows
/// `[start, start + len)` without materializing a full-tensor contiguous copy.
fn row_range_view(
    xs: &Tensor,
    start: usize,
    len: usize,
    cols: usize,
    keep_tail: usize,
) -> CandleResult<Tensor> {
    let mut parts = Vec::new();
    collect_row_chunks_view(xs, start, len, keep_tail, &mut parts)?;
    if parts.len() == 1 {
        return parts.pop().expect("one row segment").reshape((len, cols));
    }
    let refs: Vec<&Tensor> = parts.iter().collect();
    Tensor::cat(&refs, 0)?.reshape((len, cols))
}

/// Default self-attention query chunk for the 4096-token dense SS DiT
/// (`LUX3D_TRELLIS2_ATTN_CHUNK` override). Bounds the [heads, q, k] scores
/// buffer (12 x 1024 x 4096 x 4 B = 201 MiB per chunk at the default).
/// Positive `LUX3D_TRELLIS2_ATTN_CHUNK` override, cached once. Invalid/empty
/// values are treated as unset so the Vulkan F32 large-sequence memory cap
/// still applies.
fn attn_chunk_override() -> Option<usize> {
    static OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("LUX3D_TRELLIS2_ATTN_CHUNK")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|value| *value > 0)
    })
}

fn attn_chunk_size() -> usize {
    attn_chunk_override().unwrap_or(1024)
}

/// Query chunk actually used for a dense attention call (`q` is
/// `[B, H, Q, D]`). F32-math Vulkan adapters (no `shaderFloat16`, e.g. RX 570)
/// cap large 1024-stage sequences (`Q > 4096`) at 128 queries so the F32
/// scores chunk (~`H * Q_chunk * K * 4`, 119.5 MiB at Q=K=20400) and its
/// softmax stay small enough to fit 8 GiB alongside Q/K/V and the output
/// accumulation buffer. The 512-stage sequence (Q=4096) keeps the default
/// chunk to preserve its byte-identical output. F16/BF16 keeps the default
/// 1024-query chunk on every stage: the 1536-stage 29240-token HR cascade's
/// 12 GiB Vulkan peak is fixed by head-chunking (4 heads per chunk) inside
/// `exact_query_chunked_sdpa_kt`, not by shrinking the query chunk to 256
/// (which shrank the GEMM M dim and reread K/V 4x). An explicit
/// `LUX3D_TRELLIS2_ATTN_CHUNK` override still wins.
fn attention_query_chunk(q: &Tensor) -> usize {
    let configured = attn_chunk_size();
    if attn_chunk_override().is_some() {
        return configured;
    }
    let large_sequence = q.dim(2).map(|q_seq| q_seq > 4096).unwrap_or(false);
    if q.device().is_vulkan() && q.dtype() == DType::F32 && large_sequence {
        configured.min(128)
    } else {
        configured
    }
}

/// Per-axis RoPE frequencies `1 / base^(i/freq_dim)` for
/// `i in 0..freq_dim`, computed in F32 exactly like
/// `RotaryPositionEmbedder.__init__`.
fn rope_axis_frequencies(head_dim: usize, rope_base: f32) -> CandleResult<Vec<f32>> {
    if head_dim % 2 != 0 {
        candle_core::bail!("TRELLIS.2 RoPE head dim must be divisible by 2, got {head_dim}");
    }
    // `freq_dim = head_dim // 2 // dim` (integer division). For head_dim 128
    // this is 21: 3 * 21 = 63 rotated pairs, and the remaining pair
    // (64 - 63 = 1) is padded with unit phases (angle 0, identity) exactly
    // like `RotaryPositionEmbedder.forward`.
    let freq_dim = head_dim / 2 / 3;
    if freq_dim == 0 {
        candle_core::bail!("TRELLIS.2 head_dim {head_dim} is too small for 3-axis RoPE");
    }
    Ok((0..freq_dim)
        .map(|i| {
            let exponent = i as f32 / freq_dim as f32;
            1.0 / rope_base.powf(exponent)
        })
        .collect())
}

/// 3D rotary position embedding (`RotaryPositionEmbedder`, head_dim 128,
/// rope_freq `(1.0, 10000.0)`).
///
/// Phases are represented as `(cos, sin)` tables of shape `[L, head_dim/2]`
/// (one complex entry per rotated pair, axis-major: `[axis * freq_dim + i]`),
/// matching `phases = polar(1, outer(indices, freqs)).reshape(L, -1)` padded
/// with unit phases to `head_dim/2`.
#[derive(Debug, Clone)]
pub struct Trellis2Rope3d {
    head_dim: usize,
    rope_base: f32,
}

impl Trellis2Rope3d {
    pub fn new(head_dim: usize) -> Self {
        Self {
            head_dim,
            rope_base: 10000.0,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Angle table for integer coordinates `coords: [L, 3]` (axis order
    /// `(x, y, z)`; for dense SS grids the token order is row-major
    /// `x*res^2 + y*res + z`). Returns `(cos, sin)`, each `[L, head_dim/2]`
    /// F32.
    pub fn cos_sin(
        &self,
        coords: &[i64],
        device: &candle_core::Device,
    ) -> CandleResult<(Tensor, Tensor)> {
        if coords.len() % 3 != 0 {
            candle_core::bail!(
                "TRELLIS.2 RoPE coords must be [L, 3] flattened, got {} values",
                coords.len()
            );
        }
        let tokens = coords.len() / 3;
        let freqs = rope_axis_frequencies(self.head_dim, self.rope_base)?;
        let freq_dim = freqs.len();
        let half = self.head_dim / 2;
        let mut angles = vec![0.0_f32; tokens * half];
        for (token, coord) in coords.chunks_exact(3).enumerate() {
            let row = &mut angles[token * half..(token + 1) * half];
            // Axis-major layout: [x freqs | y freqs | z freqs | zero pad].
            for (axis, &value) in coord.iter().take(3).enumerate() {
                let value = value as f32;
                for (i, &frequency) in freqs.iter().enumerate() {
                    row[axis * freq_dim + i] = value * frequency;
                }
            }
        }
        let angles = Tensor::from_vec(angles, (tokens, half), device)?;
        Ok((angles.cos()?, angles.sin()?))
    }

    /// Rotate `x: [B, L, H, head_dim]` by the phase tables
    /// `(cos, sin): [L, head_dim/2]` (complex multiply per interleaved pair;
    /// the trailing pad pair has angle 0 and leaves its channels untouched).
    pub fn apply(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> CandleResult<Tensor> {
        let (batch, tokens, heads, head_dim) = x.dims4()?;
        let half = head_dim / 2;
        if cos.dims() != &[tokens, half] || sin.dims() != &[tokens, half] {
            candle_core::bail!(
                "RoPE tables must be [{tokens}, {half}], got cos {:?} sin {:?}",
                cos.dims(),
                sin.dims()
            );
        }
        let dtype = x.dtype();
        if !supports_row_chunking(x.device()) {
            return apply_rope_unchunked(x, cos, sin, batch, tokens, heads, head_dim, half);
        }
        // CUDA/Vulkan: flatten `[B, L, H, D]` to token rows and chunk over the
        // token axis (the row budget), slicing/repeating cos/sin per chunk.
        let cols = heads * head_dim;
        let rows = batch * tokens;
        let chunk_rows = (row_chunk_elems() / cols.max(1)).max(1);
        if rows <= chunk_rows {
            return apply_rope_unchunked(x, cos, sin, batch, tokens, heads, head_dim, half);
        }
        let out = materialize_row_chunks(rows, cols, chunk_rows, x.device(), |start, len| {
            let chunk = row_range_view(x, start, len, cols, 2)?;
            // Split the last dim into interleaved (re, im) pairs.
            let pairs = chunk.reshape((1, len, heads, half, 2))?;
            let re = pairs.narrow(4, 0, 1)?.squeeze(4)?;
            let im = pairs.narrow(4, 1, 1)?.squeeze(4)?;
            let cos_chunk = rope_table_chunk(cos, tokens, start, len)?;
            let sin_chunk = rope_table_chunk(sin, tokens, start, len)?;
            let cos_chunk = cast_like(&cos_chunk, dtype)?.reshape((1, len, 1, half))?;
            let sin_chunk = cast_like(&sin_chunk, dtype)?.reshape((1, len, 1, half))?;
            let out_re = {
                let re_cos = re.broadcast_mul(&cos_chunk)?;
                let im_sin = im.broadcast_mul(&sin_chunk)?;
                re_cos.sub(&im_sin)?
            };
            let out_im = {
                let re_sin = re.broadcast_mul(&sin_chunk)?;
                let im_cos = im.broadcast_mul(&cos_chunk)?;
                re_sin.add(&im_cos)?
            };
            drop(cos_chunk);
            drop(sin_chunk);
            // Interleave back: complex view_as_real -> flat last dim.
            let rotated = Tensor::stack(&[&out_re, &out_im], 4)?;
            drop(out_re);
            drop(out_im);
            rotated.reshape((len, cols))
        })?;
        out.reshape((batch, tokens, heads, head_dim))
    }
}

/// CPU/unchunked RoPE path (`Trellis2Rope3d::apply` before GPU row chunking).
fn apply_rope_unchunked(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    batch: usize,
    tokens: usize,
    heads: usize,
    head_dim: usize,
    half: usize,
) -> CandleResult<Tensor> {
    // Split the last dim into interleaved (re, im) pairs.
    let dtype = x.dtype();
    let pairs = x.reshape((batch, tokens, heads, half, 2))?;
    let re = pairs.narrow(4, 0, 1)?.squeeze(4)?;
    let im = pairs.narrow(4, 1, 1)?.squeeze(4)?;
    let cos = cast_like(cos, dtype)?.reshape((1, tokens, 1, half))?;
    let sin = cast_like(sin, dtype)?.reshape((1, tokens, 1, half))?;
    let out_re = {
        let re_cos = re.broadcast_mul(&cos)?;
        let im_sin = im.broadcast_mul(&sin)?;
        re_cos.sub(&im_sin)?
    };
    let out_im = {
        let re_sin = re.broadcast_mul(&sin)?;
        let im_cos = im.broadcast_mul(&cos)?;
        re_sin.add(&im_cos)?
    };
    drop(cos);
    drop(sin);
    drop(re);
    drop(im);
    drop(pairs);
    // Interleave back: complex view_as_real -> flat last dim.
    let rotated = Tensor::stack(&[&out_re, &out_im], 4)?;
    drop(out_re);
    drop(out_im);
    rotated.reshape((batch, tokens, heads, head_dim))
}

/// Slice the token phase table rows needed by a flattened batch-token chunk.
/// `start`/`len` are in flattened `[B*L]` token-row order, so chunks crossing
/// a batch boundary cycle back to token 0 of the table.
fn rope_table_chunk(
    table: &Tensor,
    tokens: usize,
    start: usize,
    len: usize,
) -> CandleResult<Tensor> {
    if len == 0 {
        return table.narrow(0, 0, 0);
    }
    let mut parts = Vec::new();
    let mut token = start % tokens;
    let mut remaining = len;
    while remaining > 0 {
        let take = (tokens - token).min(remaining);
        parts.push(table.narrow(0, token, take)?);
        remaining -= take;
        token = 0;
    }
    if parts.len() == 1 {
        return Ok(parts.pop().expect("one table segment"));
    }
    let refs: Vec<&Tensor> = parts.iter().collect();
    Tensor::cat(&refs, 0)
}

/// Dense-grid token coordinates for a cubic resolution:
/// row-major `index = x * res^2 + y * res + z` with coords `(x, y, z)`
/// (`torch.meshgrid(arange(res), arange(res), arange(res), indexing="ij")`).
pub fn cubic_token_coords(resolution: usize) -> Vec<i64> {
    let mut coords = Vec::with_capacity(resolution * resolution * resolution * 3);
    for x in 0..resolution {
        for y in 0..resolution {
            for z in 0..resolution {
                coords.push(x as i64);
                coords.push(y as i64);
                coords.push(z as i64);
            }
        }
    }
    coords
}

/// Sinusoidal timestep embedding (`TimestepEmbedder.timestep_embedding`,
/// `dim = 256`, `max_period = 10000`): `freqs = exp(-ln(10000) *
/// arange(half)/half)`, `embedding = [cos(t*freqs), sin(t*freqs)]`.
/// Returns `[dim]` F32 on `device`.
pub fn timestep_embedding(
    t: f32,
    dim: usize,
    device: &candle_core::Device,
) -> CandleResult<Tensor> {
    let half = dim / 2;
    let neg_log_period = -(10000.0_f64.ln()) as f32;
    let freqs: Vec<f32> = (0..half)
        .map(|i| neg_log_period * (i as f32) / half as f32)
        .map(f32::exp)
        .collect();
    let freqs = Tensor::from_vec(freqs, (half,), device)?;
    let args = freqs.affine(t as f64, 0.0)?;
    let embedding = Tensor::cat(&[&args.cos()?, &args.sin()?], D::Minus1)?;
    if dim % 2 != 0 {
        // The reference pads odd dims with zeros; unused by TRELLIS.2.
        let zero = Tensor::zeros(1, DType::F32, device)?;
        return Tensor::cat(&[&embedding, &zero], D::Minus1);
    }
    Ok(embedding)
}

/// `TimestepEmbedder`: `[cos, sin]` table (256) -> MLP
/// `Linear(256, hidden) -> SiLU -> Linear(hidden, hidden)`.
#[derive(Debug)]
pub struct Trellis2TimestepEmbedder {
    fc1: Linear,
    fc2: Linear,
    frequency_embedding_size: usize,
}

impl Trellis2TimestepEmbedder {
    pub fn load(vb: VarBuilder, hidden_size: usize) -> CandleResult<Self> {
        let frequency_embedding_size = 256;
        let mlp = vb.pp("mlp");
        Ok(Self {
            fc1: linear(mlp.pp("0"), frequency_embedding_size, hidden_size, true)?,
            fc2: linear(mlp.pp("2"), hidden_size, hidden_size, true)?,
            frequency_embedding_size,
        })
    }

    /// Scalar flow time already scaled by the sampler (`1000 * t`).
    /// Returns `[1, hidden_size]` on the embedder's device.
    pub fn forward(&self, t_model: f32) -> CandleResult<Tensor> {
        self.forward_with_dtype(t_model, self.fc1.dtype())
    }

    /// [`Self::forward`] targeting an explicit activation dtype. The
    /// sinusoidal table is always computed in F32 and cast at the MLP input
    /// boundary.
    pub(crate) fn forward_with_dtype(&self, t_model: f32, dtype: DType) -> CandleResult<Tensor> {
        let device = self
            .fc1
            .bias()
            .map(|bias| bias.device().clone())
            .unwrap_or(candle_core::Device::Cpu);
        let table = timestep_embedding(t_model, self.frequency_embedding_size, &device)?;
        let table = cast_like(&table, dtype)?.unsqueeze(0)?;
        let hidden = cast_like(&self.fc1.forward(&table)?.silu()?, dtype)?;
        cast_like(&self.fc2.forward(&hidden)?, dtype)
    }
}

/// Shared adaLN modulation `SiLU -> Linear(hidden, 6*hidden)`
/// (`SparseStructureFlowModel.adaLN_modulation`, `share_mod = true`).
#[derive(Debug)]
pub struct Trellis2AdaLn {
    linear: Linear,
}

impl Trellis2AdaLn {
    pub fn load(vb: VarBuilder, hidden_size: usize) -> CandleResult<Self> {
        // nn.Sequential(SiLU(), Linear(..)) -> the Linear is submodule "1".
        Ok(Self {
            linear: linear(vb.pp("1"), hidden_size, 6 * hidden_size, true)?,
        })
    }

    /// `t_emb [B, hidden]` -> `[B, 6*hidden]`.
    pub fn forward(&self, t_emb: &Tensor) -> CandleResult<Tensor> {
        self.linear.forward(&t_emb.silu()?)
    }
}

/// Chunk a `[B, 6C]` modulation vector into the six adaLN pieces
/// `(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)`, each
/// broadcastable `[B, 1, C]`.
pub fn chunk_modulation(mod_vec: &Tensor) -> CandleResult<[Tensor; 6]> {
    let parts = mod_vec.chunk(6, D::Minus1)?;
    let [a, b, c, d, e, f]: [Tensor; 6] = parts
        .try_into()
        .map_err(|_| candle_core::Error::Msg("adaLN modulation must chunk into 6".into()))?;
    Ok([
        a.unsqueeze(1)?,
        b.unsqueeze(1)?,
        c.unsqueeze(1)?,
        d.unsqueeze(1)?,
        e.unsqueeze(1)?,
        f.unsqueeze(1)?,
    ])
}

/// Largest rank-2 tensor normalized in one dispatch. Larger activations are
/// processed in row chunks so the F32 mean/centered/variance/result
/// temporaries stay bounded during the VAE decode (~1.9M x 64 final norm).
const LAYER_NORM_CHUNK_ELEMS: usize = 1 << 25;

/// Non-affine `F.layer_norm(x, (C,), eps)` over the last dim.
///
/// Non-F32 activations compute in F32 internally and cast the result back to
/// the activation dtype, matching the reference `LayerNorm32`.
pub(crate) fn layer_norm_no_affine(xs: &Tensor, eps: f64) -> CandleResult<Tensor> {
    let dtype = xs.dtype();
    if !supports_row_chunking(xs.device()) {
        if xs.rank() == 2 && xs.elem_count() > LAYER_NORM_CHUNK_ELEMS {
            let (rows, cols) = xs.dims2()?;
            let chunk_rows = (LAYER_NORM_CHUNK_ELEMS / cols.max(1)).max(1);
            let mut chunks = Vec::with_capacity(rows.div_ceil(chunk_rows));
            let mut start = 0usize;
            while start < rows {
                let len = (rows - start).min(chunk_rows);
                let x = xs.narrow(0, start, len)?;
                let x_f32 = if dtype == DType::F32 {
                    x
                } else {
                    x.to_dtype(DType::F32)?
                };
                let out = layer_norm_no_affine_f32(&x_f32, eps)?;
                drop(x_f32);
                let out = if dtype == DType::F32 {
                    out
                } else {
                    let cast = out.to_dtype(dtype)?;
                    drop(out);
                    cast
                };
                chunks.push(out);
                start += len;
            }
            let refs: Vec<&Tensor> = chunks.iter().collect();
            return Tensor::cat(&refs, 0);
        }
        if dtype == DType::F32 {
            return layer_norm_no_affine_f32(xs, eps);
        }
        let xs_f32 = xs.to_dtype(DType::F32)?;
        let out = layer_norm_no_affine_f32(&xs_f32, eps)?;
        drop(xs_f32);
        return if dtype == DType::F32 {
            Ok(out)
        } else {
            let cast = out.to_dtype(dtype)?;
            drop(out);
            Ok(cast)
        };
    }
    // CUDA/Vulkan: flatten all leading dims to rows and chunk by the
    // row-element budget; internally still F32 and cast back to activation dtype.
    let dims = xs.dims().to_vec();
    if dims.is_empty() {
        candle_core::bail!("TRELLIS.2 layer_norm_no_affine requires rank >= 1");
    }
    let cols = dims[dims.len() - 1];
    let rows = dims[..dims.len() - 1].iter().product::<usize>();
    let chunk_rows = (row_chunk_elems() / cols.max(1)).max(1);
    if rows <= chunk_rows {
        return layer_norm_no_affine_chunk(xs, dtype, eps);
    }
    let out = materialize_row_chunks(rows, cols, chunk_rows, xs.device(), |start, len| {
        let chunk = row_range_view(xs, start, len, cols, 1)?;
        layer_norm_no_affine_chunk(&chunk, dtype, eps)
    })?;
    out.reshape(dims)
}

fn layer_norm_no_affine_chunk(x: &Tensor, dtype: DType, eps: f64) -> CandleResult<Tensor> {
    let x_f32 = if dtype == DType::F32 {
        x.clone()
    } else {
        x.to_dtype(DType::F32)?
    };
    let out = layer_norm_no_affine_f32(&x_f32, eps)?;
    drop(x_f32);
    if dtype == DType::F32 {
        Ok(out)
    } else {
        let cast = out.to_dtype(dtype)?;
        drop(out);
        Ok(cast)
    }
}

fn layer_norm_no_affine_f32(xs: &Tensor, eps: f64) -> CandleResult<Tensor> {
    let mean = xs.mean_keepdim(D::Minus1)?;
    let centered = xs.broadcast_sub(&mean)?;
    drop(mean);
    let sqr = centered.sqr()?;
    let var = sqr.mean_keepdim(D::Minus1)?;
    drop(sqr);
    let scaled = var.affine(1.0, eps)?;
    drop(var);
    let denom = scaled.sqrt()?;
    drop(scaled);
    let out = centered.broadcast_div(&denom)?;
    drop(denom);
    drop(centered);
    Ok(out)
}

/// Affine `F.layer_norm(x, (C,), weight, bias, eps)` with F32-internal math
/// (weights loaded as F32) and the result cast back to the activation dtype.
pub(crate) fn layer_norm_affine(
    xs: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f64,
) -> CandleResult<Tensor> {
    let dtype = xs.dtype();
    if !supports_row_chunking(xs.device()) {
        let xs_f32 = if dtype == DType::F32 {
            xs.clone()
        } else {
            xs.to_dtype(DType::F32)?
        };
        let xs_f32 = xs_f32.contiguous()?;
        let weight_f32 = cast_like(weight, DType::F32)?;
        let bias_f32 = cast_like(bias, DType::F32)?;
        let out = candle_nn::ops::layer_norm(&xs_f32, &weight_f32, &bias_f32, eps as f32)?;
        drop(xs_f32);
        drop(weight_f32);
        drop(bias_f32);
        return if dtype == DType::F32 {
            Ok(out)
        } else {
            let cast = out.to_dtype(dtype)?;
            drop(out);
            Ok(cast)
        };
    }
    // CUDA/Vulkan: flatten leading dims to rows and chunk by the row-element
    // budget, keeping the F32 internal fused LayerNorm and casting back to `dtype`.
    let dims = xs.dims().to_vec();
    if dims.is_empty() {
        candle_core::bail!("TRELLIS.2 layer_norm_affine requires rank >= 1");
    }
    let cols = dims[dims.len() - 1];
    let rows = dims[..dims.len() - 1].iter().product::<usize>();
    let weight_f32 = cast_like(weight, DType::F32)?;
    let bias_f32 = cast_like(bias, DType::F32)?;
    let chunk_fn = |x: &Tensor| -> CandleResult<Tensor> {
        let xs_f32_raw = if dtype == DType::F32 {
            x.clone()
        } else {
            x.to_dtype(DType::F32)?
        };
        let xs_f32 = xs_f32_raw.contiguous()?;
        drop(xs_f32_raw);
        let out = candle_nn::ops::layer_norm(&xs_f32, &weight_f32, &bias_f32, eps as f32)?;
        drop(xs_f32);
        if dtype == DType::F32 {
            Ok(out)
        } else {
            let cast = out.to_dtype(dtype)?;
            drop(out);
            Ok(cast)
        }
    };
    let chunk_rows = (row_chunk_elems() / cols.max(1)).max(1);
    if rows <= chunk_rows {
        return chunk_fn(xs);
    }
    let out = materialize_row_chunks(rows, cols, chunk_rows, xs.device(), |start, len| {
        let x = row_range_view(xs, start, len, cols, 1)?;
        chunk_fn(&x)
    })?;
    out.reshape(dims)
}

/// `MultiHeadRMSNorm`: `F.normalize(x.float(), dim=-1) * gamma *
/// sqrt(head_dim)` per head, computed in F32.
#[derive(Debug)]
pub struct Trellis2QkRmsNorm {
    gamma: Tensor,
    scale: f32,
}

impl Trellis2QkRmsNorm {
    pub fn load(vb: VarBuilder, heads: usize, head_dim: usize) -> CandleResult<Self> {
        Ok(Self {
            gamma: load_f32(vb, (heads, head_dim), "gamma")?,
            scale: (head_dim as f32).sqrt(),
        })
    }

    /// `x: [B, L, H, head_dim]` -> normalized `[B, L, H, head_dim]` in the
    /// input dtype (the normalization itself always runs in F32).
    pub fn forward(&self, xs: &Tensor) -> CandleResult<Tensor> {
        let dtype = xs.dtype();
        if !supports_row_chunking(xs.device()) || xs.rank() < 3 {
            return self.forward_full(xs);
        }
        // CUDA/Vulkan: flatten `[B, L, H, D]` (and any leading dims) to token
        // rows `[B*L, H, D]` and chunk by the row-element budget; norm/gamma/
        // scale stay F32 and the result is cast back to the activation dtype.
        let dims = xs.dims().to_vec();
        let rank = dims.len();
        let head_dim = dims[rank - 1];
        let heads = dims[rank - 2];
        let gamma_dims = self.gamma.dims();
        if gamma_dims.len() != 2 || gamma_dims[0] != heads || gamma_dims[1] != head_dim {
            candle_core::bail!(
                "TRELLIS.2 q/k RMS norm gamma {:?} does not match input heads/head_dim ({heads}, {head_dim})",
                gamma_dims
            );
        }
        let cols = heads * head_dim;
        let rows = dims[..rank - 2].iter().product::<usize>();
        let chunk_rows = (row_chunk_elems() / cols.max(1)).max(1);
        if rows <= chunk_rows {
            // Single chunk: compute on the original view, no full contiguity copy.
            let mut gamma_shape = vec![1usize; rank];
            gamma_shape[rank - 2] = heads;
            gamma_shape[rank - 1] = head_dim;
            let gamma = self.gamma.reshape(gamma_shape)?;
            return qk_rms_norm_apply(xs, &gamma, dtype, self.scale);
        }
        let gamma = self.gamma.reshape((1, heads, head_dim))?;
        let out = materialize_row_chunks(rows, cols, chunk_rows, xs.device(), |start, len| {
            let chunk = row_range_view(xs, start, len, cols, 2)?;
            let x3 = chunk.reshape((len, heads, head_dim))?;
            let out = qk_rms_norm_apply(&x3, &gamma, dtype, self.scale)?;
            out.reshape((len, cols))
        })?;
        out.reshape(dims)
    }

    fn forward_full(&self, xs: &Tensor) -> CandleResult<Tensor> {
        let dtype = xs.dtype();
        let xs_f32 = if dtype == DType::F32 {
            xs.clone()
        } else {
            xs.to_dtype(DType::F32)?
        };
        let sqr = xs_f32.sqr()?;
        let sum = sqr.sum_keepdim(D::Minus1)?;
        drop(sqr);
        let norm = sum
            .sqrt()?
            .clamp(1e-12_f32, 1.0e30_f32)?;
        drop(sum);
        let normalized = xs_f32.broadcast_div(&norm)?;
        drop(norm);
        drop(xs_f32);
        let gamma = self
            .gamma
            .reshape((1, 1, self.gamma.dim(0)?, self.gamma.dim(1)?))?;
        let scaled = normalized.broadcast_mul(&gamma)?;
        drop(normalized);
        drop(gamma);
        let out = scaled.affine(self.scale as f64, 0.0)?;
        drop(scaled);
        if dtype == DType::F32 {
            Ok(out)
        } else {
            out.to_dtype(dtype)
        }
    }
}

/// Shared `MultiHeadRMSNorm` math: `F.normalize(x.float(), -1) * gamma *
/// sqrt(head_dim)` in F32, cast back to the activation dtype.
fn qk_rms_norm_apply(
    xs: &Tensor,
    gamma: &Tensor,
    dtype: DType,
    scale: f32,
) -> CandleResult<Tensor> {
    let xs_f32 = if dtype == DType::F32 {
        xs.clone()
    } else {
        xs.to_dtype(DType::F32)?
    };
    let sqr = xs_f32.sqr()?;
    let sum = sqr.sum_keepdim(D::Minus1)?;
    drop(sqr);
    let sqrt = sum.sqrt()?;
    drop(sum);
    let norm = sqrt.clamp(1e-12_f32, 1.0e30_f32)?;
    drop(sqrt);
    let normalized = xs_f32.broadcast_div(&norm)?;
    drop(norm);
    drop(xs_f32);
    let scaled = normalized.broadcast_mul(gamma)?;
    drop(normalized);
    let out = scaled.affine(scale as f64, 0.0)?;
    drop(scaled);
    if dtype == DType::F32 {
        Ok(out)
    } else {
        out.to_dtype(dtype)
    }
}

fn load_f32(
    vb: VarBuilder,
    shape: impl Into<candle_core::Shape>,
    name: &str,
) -> CandleResult<Tensor> {
    let tensor = vb.get(shape, name)?;
    if tensor.dtype() == DType::F32 {
        Ok(tensor)
    } else {
        tensor.to_dtype(DType::F32)
    }
}

/// Dense multi-head self attention with optional q/k RMS norm and RoPE
/// (`MultiHeadAttention(type="self", attn_mode="full")`).
///
/// `to_qkv: Linear(C, 3C)` -> `[B, L, 3, H, head_dim]` unbind; RMS norm and
/// RoPE are applied to q/k (RMS first, matching the reference order); SDPA
/// with scale `1/sqrt(head_dim)`; `to_out: Linear(C, C)` biased.
#[derive(Debug)]
pub struct Trellis2SelfAttention {
    to_qkv: Linear,
    to_out: Linear,
    q_rms_norm: Option<Trellis2QkRmsNorm>,
    k_rms_norm: Option<Trellis2QkRmsNorm>,
    rope: Trellis2Rope3d,
    heads: usize,
    head_dim: usize,
}

impl Trellis2SelfAttention {
    pub fn load(
        vb: VarBuilder,
        channels: usize,
        heads: usize,
        qk_rms_norm: bool,
        use_rope: bool,
    ) -> CandleResult<Self> {
        let head_dim = channels / heads;
        if head_dim * heads != channels {
            candle_core::bail!("channels {channels} not divisible by heads {heads}");
        }
        let rope = Trellis2Rope3d::new(head_dim);
        if !use_rope {
            candle_core::bail!("TRELLIS.2 flow models always use RoPE (pe_mode=\"rope\")");
        }
        Ok(Self {
            to_qkv: linear(vb.pp("to_qkv"), channels, channels * 3, true)?,
            to_out: linear(vb.pp("to_out"), channels, channels, true)?,
            q_rms_norm: if qk_rms_norm {
                Some(Trellis2QkRmsNorm::load(
                    vb.pp("q_rms_norm"),
                    heads,
                    head_dim,
                )?)
            } else {
                None
            },
            k_rms_norm: if qk_rms_norm {
                Some(Trellis2QkRmsNorm::load(
                    vb.pp("k_rms_norm"),
                    heads,
                    head_dim,
                )?)
            } else {
                None
            },
            rope,
            heads,
            head_dim,
        })
    }

    /// Split a fused q/k/v projection `[B, L, 3*C]` into three
    /// `[B, L, H, head_dim]` tensors (reshape `[B, L, 3, H, hd]`, unbind 2).
    pub(crate) fn split_heads(
        qkv: &Tensor,
        batch: usize,
        tokens: usize,
        heads: usize,
        head_dim: usize,
    ) -> CandleResult<(Tensor, Tensor, Tensor)> {
        let qkv = qkv.reshape((batch, tokens, 3, heads, head_dim))?;
        let q = qkv.narrow(2, 0, 1)?.squeeze(2)?;
        let k = qkv.narrow(2, 1, 1)?.squeeze(2)?;
        let v = qkv.narrow(2, 2, 1)?.squeeze(2)?;
        Ok((q, k, v))
    }

    /// `x: [B, L, C]` with RoPE tables `cos/sin: [L, head_dim/2]` ->
    /// `[B, L, C]`.
    pub fn forward(&self, xs: &Tensor, cos: &Tensor, sin: &Tensor) -> CandleResult<Tensor> {
        self.forward_owned(xs.clone(), cos, sin)
    }

    /// Owned-input variant used by the dense/sparse blocks so the previous
    /// `[B, L, C]` activation can be released as soon as `to_qkv` finishes
    /// instead of staying alive through norm/RoPE/SDPA.
    pub(crate) fn forward_owned(
        &self,
        xs: Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> CandleResult<Tensor> {
        let (batch, tokens, _) = xs.dims3()?;
        // The fused `to_qkv` output `[B, L, 3C]` is released as soon as all
        // three projections exist. When the layer supports it, split the
        // output rows into q/k/v GEMMs so a single `[B, L, 3C]` destination is
        // never allocated at once (the Vulkan RX570 failure is exactly that
        // 376 MB allocation for 20400 tokens). Slices are contiguous columns,
        // matching `split_heads`' `[B, L, 3, H, hd]` split order; each part
        // keeps the same F16 cast and F32 restore as `Linear::forward`.
        let (q, k, v, qkv) = match self.to_qkv.forward_split_out(&xs, 3)? {
            Some(parts) => {
                drop(xs);
                let mut parts = parts.into_iter();
                let missing = || candle_core::Error::Msg("to_qkv split returned <3 parts".into());
                let q = parts.next().ok_or_else(missing)?;
                let k = parts.next().ok_or_else(missing)?;
                let v = parts.next().ok_or_else(missing)?;
                let q = q.reshape((batch, tokens, self.heads, self.head_dim))?;
                let k = k.reshape((batch, tokens, self.heads, self.head_dim))?;
                let v = v.reshape((batch, tokens, self.heads, self.head_dim))?;
                (q, k, v, None)
            }
            None => {
                let qkv = self.to_qkv.forward(&xs)?;
                drop(xs);
                let (q, k, v) =
                    Self::split_heads(&qkv, batch, tokens, self.heads, self.head_dim)?;
                (q, k, v, Some(qkv))
            }
        };
        // Same order as the original attention helper: q norm, k norm, then
        // q RoPE, k RoPE.
        let q = match &self.q_rms_norm {
            Some(norm) => {
                let normed = norm.forward(&q)?;
                drop(q);
                normed
            }
            None => q,
        };
        let k = match &self.k_rms_norm {
            Some(norm) => {
                let normed = norm.forward(&k)?;
                drop(k);
                normed
            }
            None => k,
        };
        // The fused qkv buffer stays alive as long as any of q/k/v aliases it.
        // Copy/permute v to physical contiguous `[B, H, D, L]` storage now
        // (the Vulkan matmul backend's AV RHS transpose is then contiguous and
        // zero-copy), then release every old alias and the full `[B, L, 3C]`
        // buffer before attention chunk temporaries are allocated.
        let v_phys = v.permute((0, 2, 3, 1))?.contiguous()?;
        drop(v);
        // Shadowed bindings above stay alive until scope end unless dropped
        // explicitly; release `qkv` and the normed q/k as soon as each is no
        // longer needed so the fused `[B, L, 3C]` buffer actually frees.
        drop(qkv);
        let q_rope = self.rope.apply(&q, cos, sin)?;
        drop(q);
        let k_rope = self.rope.apply(&k, cos, sin)?;
        drop(k);
        let (batch, tokens, heads, head_dim) = q_rope.dims4()?;
        let q = q_rope.permute((0, 2, 1, 3))?;
        drop(q_rope);
        // K physical `[B, H, L, D]`, passed as the logical transposed
        // `[B, H, D, L]` view; the backend's QK RHS transpose is then already
        // contiguous, so each query chunk multiplies without a K copy.
        let k_phys = k_rope.permute((0, 2, 1, 3))?.contiguous()?;
        drop(k_rope);
        let k_t = k_phys.transpose(2, 3)?;
        drop(k_phys);
        let v_view = v_phys.transpose(2, 3)?;
        drop(v_phys);
        let scale = 1.0 / (head_dim as f32).sqrt();
        let out = exact_query_chunked_sdpa_kt(
            &q,
            &k_t,
            &v_view,
            scale,
            attention_query_chunk(&q),
        )?;
        // q/k/v views are only needed by SDPA; release them before to_out.
        drop(q);
        drop(k_t);
        drop(v_view);
        let out = out
            .reshape((batch, heads, tokens, head_dim))?
            .permute((0, 2, 1, 3))?;
        self.to_out.forward(&out.flatten_from(D::Minus2)?)
    }
}

/// Dense multi-head cross attention
/// (`MultiHeadAttention(type="cross")`): `to_q: Linear(C, C)` on the tokens,
/// `to_kv: Linear(cond_channels, 2C)` on the conditioning context, q/k RMS
/// norm, no RoPE, full SDPA, biased `to_out`.
#[derive(Debug)]
pub struct Trellis2CrossAttention {
    to_q: Linear,
    to_kv: Linear,
    to_out: Linear,
    q_rms_norm: Option<Trellis2QkRmsNorm>,
    k_rms_norm: Option<Trellis2QkRmsNorm>,
    heads: usize,
    head_dim: usize,
}

impl Trellis2CrossAttention {
    pub fn load(
        vb: VarBuilder,
        channels: usize,
        cond_channels: usize,
        heads: usize,
        qk_rms_norm: bool,
    ) -> CandleResult<Self> {
        let head_dim = channels / heads;
        Ok(Self {
            to_q: linear(vb.pp("to_q"), channels, channels, true)?,
            to_kv: linear(vb.pp("to_kv"), cond_channels, channels * 2, true)?,
            to_out: linear(vb.pp("to_out"), channels, channels, true)?,
            q_rms_norm: if qk_rms_norm {
                Some(Trellis2QkRmsNorm::load(
                    vb.pp("q_rms_norm"),
                    heads,
                    head_dim,
                )?)
            } else {
                None
            },
            k_rms_norm: if qk_rms_norm {
                Some(Trellis2QkRmsNorm::load(
                    vb.pp("k_rms_norm"),
                    heads,
                    head_dim,
                )?)
            } else {
                None
            },
            heads,
            head_dim,
        })
    }

    /// `x: [B, L, C]`, `context: [B, Lkv, cond_channels]` -> `[B, L, C]`.
    pub fn forward(&self, xs: &Tensor, context: &Tensor) -> CandleResult<Tensor> {
        self.forward_owned(xs.clone(), context)
    }

    /// Owned-input variant: releases the `[B, L, C]` query input as soon as
    /// `to_q` finishes, before the K/V projections and SDPA temporaries.
    pub(crate) fn forward_owned(
        &self,
        xs: Tensor,
        context: &Tensor,
    ) -> CandleResult<Tensor> {
        let (batch, tokens, _) = xs.dims3()?;
        let kv_tokens = context.dim(1)?;
        let q = self
            .to_q
            .forward(&xs)?
            .reshape((batch, tokens, self.heads, self.head_dim))?;
        drop(xs);
        let kv = self.to_kv.forward(context)?.reshape((
            batch,
            kv_tokens,
            2,
            self.heads,
            self.head_dim,
        ))?;
        let k = kv.narrow(2, 0, 1)?.squeeze(2)?;
        let v = kv.narrow(2, 1, 1)?.squeeze(2)?;
        let q = match &self.q_rms_norm {
            Some(norm) => {
                let normed = norm.forward(&q)?;
                drop(q);
                normed
            }
            None => q,
        };
        let k = match &self.k_rms_norm {
            Some(norm) => {
                let normed = norm.forward(&k)?;
                drop(k);
                normed
            }
            None => k,
        };
        // Copy/permute v out of the fused kv buffer to physical
        // `[B, H, D, L]`, then release every old alias before SDPA chunk
        // temporaries.
        let v_phys = v.permute((0, 2, 3, 1))?.contiguous()?;
        drop(v);
        drop(kv);
        let q = q.permute((0, 2, 1, 3))?;
        // K physical `[B, H, L, D]`, passed as the logical transposed view so
        // the QK RHS transpose is contiguous for every query chunk.
        let k_phys = k.permute((0, 2, 1, 3))?.contiguous()?;
        drop(k);
        let k_t = k_phys.transpose(2, 3)?;
        drop(k_phys);
        let v_view = v_phys.transpose(2, 3)?;
        drop(v_phys);
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let out = exact_query_chunked_sdpa_kt(
            &q,
            &k_t,
            &v_view,
            scale,
            attention_query_chunk(&q),
        )?;
        // q/k/v views are only needed by SDPA; release them before to_out.
        drop(q);
        drop(k_t);
        drop(v_view);
        let out = out
            .reshape((batch, self.heads, tokens, self.head_dim))?
            .permute((0, 2, 1, 3))?
            .reshape((batch, tokens, self.heads * self.head_dim))?;
        self.to_out.forward(&out)
    }
}

/// TRELLIS.2 FFN: `Linear(C, hidden) -> GELU(tanh) -> Linear(hidden, C)`
/// (`FeedForwardNet`, `nn.GELU(approximate="tanh")`).
#[derive(Debug)]
pub struct Trellis2FeedForward {
    fc1: Linear,
    fc2: Linear,
}

/// Default hidden-buffer byte budget for chunked FFN rows: 64 MiB
/// (16M F32 or 32M F16 hidden elements).
const FFN_HIDDEN_BYTES_DEFAULT: usize = 64 * 1024 * 1024;

/// `LUX3D_TRELLIS2_FFN_BYTES` overrides the FFN hidden-buffer budget for
/// tests; invalid/zero values fall back to the default. Read per call so
/// sequential test cases can change the knob in one process.
fn ffn_hidden_budget_bytes() -> usize {
    std::env::var("LUX3D_TRELLIS2_FFN_BYTES")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(FFN_HIDDEN_BYTES_DEFAULT)
}

/// Apply the elementwise tanh GELU in place over the flattened leading rows of
/// `xs` (`[rows, cols]`), writing each bounded row chunk back with
/// `Tensor::slice_set` on CUDA/Vulkan.
///
/// This changes neither the GEMM shapes nor the GELU elementwise math: every
/// element goes through the same `Tensor::gelu()` op and the full tensor keeps
/// its original dims/dtype/device. It only avoids a second full-size activation
/// buffer (~474 MiB for the 1536-stage F16 FFN hidden `[29240, 8192]`), since
/// the chunk result overwrites the fc1 output storage in place. CPU/WGPU, rank
/// < 2, non-contiguous tensors, and tensors no larger than one chunk keep the
/// existing full `.gelu()` call unchanged.
fn gelu_inplace_row_chunks(xs: Tensor, cols: usize) -> CandleResult<Tensor> {
    let dims = xs.dims().to_vec();
    let device = xs.device().clone();
    if cols == 0
        || xs.rank() < 2
        || !supports_row_chunking(&device)
        || !xs.is_contiguous()
    {
        return xs.gelu();
    }
    let elements = xs.elem_count();
    if elements % cols != 0 {
        candle_core::bail!(
            "in-place GELU row width {cols} does not divide {elements} elements (shape {:?})",
            dims
        );
    }
    let rows = elements / cols;
    let chunk_rows = (row_chunk_elems() / cols).max(1);
    if rows <= chunk_rows {
        return xs.gelu();
    }
    let dtype = xs.dtype();
    let flat = xs.reshape((rows, cols))?;
    let mut start = 0usize;
    while start < rows {
        let len = chunk_rows.min(rows - start);
        // Bounded chunk-only temporaries; `slice_set` copies into `flat`'s
        // existing storage, so no second full-size activation is allocated.
        let activated = flat.narrow(0, start, len)?.contiguous()?.gelu()?;
        check_row_chunk(&activated, len, cols, dtype, &device)?;
        flat.slice_set(&activated, 0, start)?;
        start += len;
    }
    flat.reshape(dims)
}

impl Trellis2FeedForward {
    pub fn load(vb: VarBuilder, channels: usize, hidden: usize) -> CandleResult<Self> {
        // nn.Sequential(Linear, GELU, Linear) -> submodules "0" and "2".
        Ok(Self {
            fc1: linear(vb.pp("mlp").pp("0"), channels, hidden, true)?,
            fc2: linear(vb.pp("mlp").pp("2"), hidden, channels, true)?,
        })
    }

    pub fn forward(&self, xs: &Tensor) -> CandleResult<Tensor> {
        // nn.GELU(approximate="tanh") == candle Tensor::gelu (tanh based).
        if !supports_row_chunking(xs.device()) {
            return self.fc2.forward(&self.fc1.forward(xs)?.gelu()?);
        }
        // CUDA/Vulkan: flatten leading dims to rows and chunk so the `hidden`
        // activation buffer stays within the byte budget; fc1/GELU/fc2 calls
        // and output dtype stay identical, with chunks written into one
        // preallocated output.
        let dims = xs.dims().to_vec();
        if dims.is_empty() {
            candle_core::bail!("TRELLIS.2 FFN requires rank >= 1");
        }
        let channels = dims[dims.len() - 1];
        let rows = dims[..dims.len() - 1].iter().product::<usize>();
        let hidden = self.fc1.out_dim();
        let hidden_bytes = hidden
            .saturating_mul(xs.dtype().size_in_bytes())
            .max(1);
        let budget = ffn_hidden_budget_bytes();
        let chunk_rows = (budget / hidden_bytes).max(1);
        // A 512-grid DiT has 4096 rows: on F32-math adapters (Vulkan without
        // shaderFloat16) the 64 MiB budget splits it into two chunks, doubling
        // every FFN's `fc1`/`fc2` launches for only ~134 MiB of hidden-buffer
        // savings and costing ~7% wall on RX570. Keep that shape on the
        // single-pass path with the default budget.
        // Native F16/BF16 GEMMs change kernel/tiling with the row count, so a
        // row chunk split changes accumulation order: at 1024 (12751 rows)
        // that ~1e-7 per-op difference drifted downstream latents past
        // quality parity, and at 1536 (29240 rows) it changed the HR shape
        // latent and coord count relative to the official baseline. Keep all
        // F16/BF16 default-budget shapes single-pass at every row count; the
        // head-chunked SDPA path now bounds activation memory, so FFN row
        // chunking does not reduce the peak. Only F32-math Vulkan sequences
        // larger than the 4096-row SS shape still chunk with the default
        // budget (needed to fit RX570 8 GiB). Explicit test budgets always
        // chunk.
        let single_pass_rows = 4096usize;
        let default_budget = budget == FFN_HIDDEN_BYTES_DEFAULT;
        let single_pass_default = default_budget
            && (rows <= single_pass_rows || xs.dtype() != DType::F32);
        if rows <= chunk_rows || single_pass_default {
            // Keep fc1/fc2 on the full unchanged shape (row-chunking F16 GEMMs
            // changes tiling/accumulation order, see the comment above), but
            // apply GELU in bounded row chunks written back into the fc1 output
            // buffer with `slice_set`. GELU is elementwise and bit-identical;
            // this removes the duplicate full-size activation (~474 MiB at
            // 1536 F16) that otherwise coexists with the fc1 output during fc2.
            let hidden_tensor = self.fc1.forward(xs)?;
            let activated = gelu_inplace_row_chunks(hidden_tensor, hidden)?;
            let out = self.fc2.forward(&activated)?;
            return out.reshape(dims);
        }
        let out = materialize_row_chunks(rows, channels, chunk_rows, xs.device(), |start, len| {
            let chunk = row_range_view(xs, start, len, channels, 1)?;
            let hidden_chunk = self.fc1.forward(&chunk)?;
            drop(chunk);
            let activated = hidden_chunk.gelu()?;
            drop(hidden_chunk);
            self.fc2.forward(&activated)
        })?;
        out.reshape(dims)
    }
}

/// `LUX3D_TRELLIS2_ZERO_NEG_FASTPATH=0` disables the zero-context negative
/// branch shortcut (A/B parity knob). Read per call so sequential test cases
/// can toggle it; any value other than false-like enables it.
fn zero_neg_fastpath_enabled() -> bool {
    match std::env::var("LUX3D_TRELLIS2_ZERO_NEG_FASTPATH") {
        Ok(value) => {
            let value = value.trim();
            !(value.eq_ignore_ascii_case("0")
                || value.eq_ignore_ascii_case("false")
                || value.eq_ignore_ascii_case("off")
                || value.eq_ignore_ascii_case("no"))
        }
        Err(_) => true,
    }
}

/// Cache key for the constant cross-attention contribution of a known-zero
/// context. The contribution is only valid for the same activation/context
/// geometry and dtypes.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ZeroCtxCacheKey {
    batch: usize,
    cond_batch: usize,
    kv_tokens: usize,
    cond_channels: usize,
    activation_dtype: DType,
    context_dtype: DType,
}

#[derive(Debug)]
struct ZeroCtxCacheEntry {
    key: ZeroCtxCacheKey,
    /// Cross-attention contribution row `[1, 1, C]`, constant across tokens.
    contribution: Tensor,
}

/// Dense modulated transformer cross block
/// (`ModulatedTransformerCrossBlock`, `share_mod = true`): adaLN self
/// attention, plain (affine-norm) cross attention, adaLN FFN.
#[derive(Debug)]
pub struct Trellis2DenseBlock {
    norm2_weight: Tensor,
    norm2_bias: Tensor,
    self_attn: Trellis2SelfAttention,
    cross_attn: Trellis2CrossAttention,
    mlp: Trellis2FeedForward,
    modulation: Tensor,
    zero_ctx_cache: Mutex<Option<ZeroCtxCacheEntry>>,
}

impl Trellis2DenseBlock {
    pub fn load(
        vb: VarBuilder,
        channels: usize,
        cond_channels: usize,
        heads: usize,
        mlp_hidden: usize,
        qk_rms_norm: bool,
        qk_rms_norm_cross: bool,
    ) -> CandleResult<Self> {
        Ok(Self {
            // LayerNorm32 computes internally in F32 regardless of the
            // activation dtype the block runs in.
            norm2_weight: load_f32(vb.pp("norm2"), channels, "weight")?,
            norm2_bias: load_f32(vb.pp("norm2"), channels, "bias")?,
            self_attn: Trellis2SelfAttention::load(
                vb.pp("self_attn"),
                channels,
                heads,
                qk_rms_norm,
                true,
            )?,
            cross_attn: Trellis2CrossAttention::load(
                vb.pp("cross_attn"),
                channels,
                cond_channels,
                heads,
                qk_rms_norm_cross,
            )?,
            mlp: Trellis2FeedForward::load(vb.pp("mlp"), channels, mlp_hidden)?,
            modulation: load_f32(vb, 6 * channels, "modulation")?,
            zero_ctx_cache: Mutex::new(None),
        })
    }

    /// `x: [B, L, C]`, `t_emb: [B, 6C]` (already adaLN-projected),
    /// `context: [B, Lkv, cond_channels]`, `cos/sin: [L, head_dim/2]`.
    pub fn forward(
        &self,
        xs: &Tensor,
        t_emb: &Tensor,
        context: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> CandleResult<Tensor> {
        // The activation dtype is the F16/weight dtype selected at load time;
        // modulation params stay F32 and are narrowed to it at use.
        let dtype = xs.dtype();
        let t_emb = cast_like(t_emb, dtype)?;
        let modulation = cast_like(&self.modulation, dtype)?;
        let mod_vec = modulation.unsqueeze(0)?.broadcast_add(&t_emb)?;
        let [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp] =
            chunk_modulation(&mod_vec)?;
        let context = cast_like(context, dtype)?;

        let xs = self.self_attention_residual(
            xs, &shift_msa, &scale_msa, &gate_msa, cos, sin,
        )?;

        let normed = layer_norm_affine(&xs, &self.norm2_weight, &self.norm2_bias, 1e-6)?;
        let h = self.cross_attn.forward_owned(normed, &context)?;
        let residual = xs.add(&h)?;
        drop(xs);
        drop(h);

        self.mlp_residual(&residual, &shift_mlp, &scale_mlp, &gate_mlp)
    }

    /// Explicit negative-branch path: the caller guarantees `zero_context`
    /// is all zeros (product of the official `neg_cond = zeros_like(cond)`
    /// construction; never inferred by scanning values). With zero context,
    /// all K/V rows are identical, so cross-attention produces one constant
    /// `[1, 1, C]` vector for every query token and independent of `xs`.
    ///
    /// The first call computes the ordinary exact cross-attention pass and
    /// caches that row; later calls with the same key skip norm2 and cross
    /// attention and broadcast-add the cached row. Only `batch == 1` uses the
    /// cache; all other shapes/inputs fall back to [`Self::forward`].
    pub fn forward_zero_context(
        &self,
        xs: &Tensor,
        t_emb: &Tensor,
        zero_context: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> CandleResult<Tensor> {
        let (batch, _tokens, _channels) = xs.dims3()?;
        let use_fastpath = batch == 1 && zero_neg_fastpath_enabled();
        if !use_fastpath {
            return self.forward(xs, t_emb, zero_context, cos, sin);
        }
        let (cond_batch, kv_tokens, cond_channels) = match zero_context.dims3() {
            Ok(dims) => dims,
            Err(_) => return self.forward(xs, t_emb, zero_context, cos, sin),
        };
        if !zero_context.device().same_device(xs.device()) {
            return self.forward(xs, t_emb, zero_context, cos, sin);
        }
        let key = ZeroCtxCacheKey {
            batch,
            cond_batch,
            kv_tokens,
            cond_channels,
            activation_dtype: xs.dtype(),
            context_dtype: zero_context.dtype(),
        };
        // Hit: reuse the constant contribution computed on the first exact
        // negative pass.
        let cached = self.zero_ctx_cache.lock().ok().and_then(|guard| {
            guard.as_ref().and_then(|entry| {
                (entry.key == key && entry.contribution.device().same_device(xs.device()))
                    .then(|| entry.contribution.clone())
            })
        });
        if let Some(contribution) = cached {
            let dtype = xs.dtype();
            let t_emb = cast_like(t_emb, dtype)?;
            let modulation = cast_like(&self.modulation, dtype)?;
            let mod_vec = modulation.unsqueeze(0)?.broadcast_add(&t_emb)?;
            let [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp] =
                chunk_modulation(&mod_vec)?;
            let xs = self.self_attention_residual(
                xs, &shift_msa, &scale_msa, &gate_msa, cos, sin,
            )?;
            let residual = xs.broadcast_add(&contribution)?;
            drop(xs);
            return self.mlp_residual(&residual, &shift_mlp, &scale_mlp, &gate_mlp);
        }
        // Miss: ordinary exact block path, also extracting row 0 of the
        // cross-attention contribution.
        let dtype = xs.dtype();
        let t_emb = cast_like(t_emb, dtype)?;
        let modulation = cast_like(&self.modulation, dtype)?;
        let mod_vec = modulation.unsqueeze(0)?.broadcast_add(&t_emb)?;
        let [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp] =
            chunk_modulation(&mod_vec)?;
        let context = cast_like(zero_context, dtype)?;

        let xs = self.self_attention_residual(
            xs, &shift_msa, &scale_msa, &gate_msa, cos, sin,
        )?;
        let normed = layer_norm_affine(&xs, &self.norm2_weight, &self.norm2_bias, 1e-6)?;
        let h = self.cross_attn.forward_owned(normed, &context)?;
        let contribution = h.narrow(1, 0, 1)?.contiguous()?;
        let residual = xs.add(&h)?;
        drop(xs);
        drop(h);
        let out = self.mlp_residual(&residual, &shift_mlp, &scale_mlp, &gate_mlp)?;
        if let Ok(mut guard) = self.zero_ctx_cache.lock() {
            *guard = Some(ZeroCtxCacheEntry { key, contribution });
        }
        Ok(out)
    }

    fn self_attention_residual(
        &self,
        xs: &Tensor,
        shift_msa: &Tensor,
        scale_msa: &Tensor,
        gate_msa: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> CandleResult<Tensor> {
        let normed = layer_norm_no_affine(xs, 1e-6)?;
        let scaled = normed.broadcast_mul(&scale_msa.affine(1.0, 1.0)?)?;
        drop(normed);
        let shifted = scaled.broadcast_add(shift_msa)?;
        drop(scaled);
        let attn = self.self_attn.forward_owned(shifted, cos, sin)?;
        let gated = attn.broadcast_mul(gate_msa)?;
        drop(attn);
        let out = xs.add(&gated)?;
        drop(gated);
        Ok(out)
    }

    fn mlp_residual(
        &self,
        xs: &Tensor,
        shift_mlp: &Tensor,
        scale_mlp: &Tensor,
        gate_mlp: &Tensor,
    ) -> CandleResult<Tensor> {
        let normed = layer_norm_no_affine(xs, 1e-6)?;
        let scaled = normed.broadcast_mul(&scale_mlp.affine(1.0, 1.0)?)?;
        drop(normed);
        let shifted = scaled.broadcast_add(shift_mlp)?;
        drop(scaled);
        let mlp_out = self.mlp.forward(&shifted)?;
        drop(shifted);
        let gated = mlp_out.broadcast_mul(gate_mlp)?;
        drop(mlp_out);
        let out = xs.add(&gated)?;
        drop(gated);
        Ok(out)
    }
}

/// Sparse modulated transformer block (`ModulatedSparseTransformerBlock`,
/// self attention + FFN only), kept generic over a `[N, C]` token feature
/// tensor so the sparse SLAT DiT (T4) can reuse it: sparse full attention in
/// the reference is block-diagonal over batch elements and TRELLIS.2 samples
/// one batch element at a time, so the attention math is identical to the
/// dense path with `B = 1`.
#[derive(Debug)]
pub struct Trellis2SparseBlock {
    self_attn: Trellis2SelfAttention,
    mlp: Trellis2FeedForward,
    modulation: Tensor,
}

impl Trellis2SparseBlock {
    pub fn load(
        vb: VarBuilder,
        channels: usize,
        heads: usize,
        mlp_hidden: usize,
        qk_rms_norm: bool,
    ) -> CandleResult<Self> {
        Ok(Self {
            self_attn: Trellis2SelfAttention::load(
                vb.pp("self_attn"),
                channels,
                heads,
                qk_rms_norm,
                true,
            )?,
            mlp: Trellis2FeedForward::load(vb.pp("mlp"), channels, mlp_hidden)?,
            modulation: load_f32(vb, 6 * channels, "modulation")?,
        })
    }

    /// `feats: [N, C]`, `t_emb: [1, 6C]` (adaLN-projected),
    /// `cos/sin: [N, head_dim/2]` from `coords[:, 1:]` (batch dim dropped).
    pub fn forward(
        &self,
        feats: &Tensor,
        t_emb: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> CandleResult<Tensor> {
        let xs = feats.unsqueeze(0)?; // [1, N, C]
        let dtype = xs.dtype();
        let t_emb = cast_like(t_emb, dtype)?;
        let modulation = cast_like(&self.modulation, dtype)?;
        let mod_vec = modulation.unsqueeze(0)?.broadcast_add(&t_emb)?;
        let [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp] =
            chunk_modulation(&mod_vec)?;

        let normed = layer_norm_no_affine(&xs, 1e-6)?;
        let scaled = normed.broadcast_mul(&scale_msa.affine(1.0, 1.0)?)?;
        drop(normed);
        let shifted = scaled.broadcast_add(&shift_msa)?;
        drop(scaled);
        let attn = self.self_attn.forward_owned(shifted, cos, sin)?;
        let gated = attn.broadcast_mul(&gate_msa)?;
        drop(attn);
        let residual = xs.add(&gated)?;
        drop(gated);
        drop(xs);

        let normed = layer_norm_no_affine(&residual, 1e-6)?;
        let scaled = normed.broadcast_mul(&scale_mlp.affine(1.0, 1.0)?)?;
        drop(normed);
        let shifted = scaled.broadcast_add(&shift_mlp)?;
        drop(scaled);
        let mlp_out = self.mlp.forward(&shifted)?;
        drop(shifted);
        let gated = mlp_out.broadcast_mul(&gate_mlp)?;
        drop(mlp_out);
        let out = residual.add(&gated)?;
        drop(gated);
        drop(residual);
        out.squeeze(0)
    }
}
