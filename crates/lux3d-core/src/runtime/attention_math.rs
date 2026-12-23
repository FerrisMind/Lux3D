use candle_core::{D, DType, Device, IndexOp, Result as CandleResult, Tensor};
use candle_nn::Module;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Rope2d {
    base: f32,
}

impl Rope2d {
    pub(crate) fn new(base: f32) -> Self {
        Self { base }
    }

    pub(crate) fn embeddings(
        &self,
        positions: &Tensor,
        token_dim: usize,
    ) -> CandleResult<RopeEmbeddings> {
        let positions = positions.to_dtype(DType::U32)?;
        let half = token_dim / 2;
        if half % 2 != 0 {
            candle_core::bail!("rope token_dim must be divisible by 4, got {token_dim}");
        }
        // `positions` is always a (..., 2) integer grid, so every coordinate is
        // smaller than the number of position pairs. Sizing the table from the
        // shape avoids a device->host `max()` readback per attention layer
        // (measured 40 syncs of 18 bytes per Pi3X decode, each costing a WDDM
        // scheduling quantum on Vulkan). A slightly larger table is harmless:
        // rows are gathered by index and the extra rows are never read.
        let max_position = positions.elem_count() / 2 + 1;

        let (cos, sin) = self.cos_sin(half, max_position, positions.device())?;
        let pos_y = positions.i((.., .., 0))?;
        let pos_x = positions.i((.., .., 1))?;
        let cos_y = self.apply_embedding(&pos_y, &cos)?;
        let sin_y = self.apply_embedding(&pos_y, &sin)?;
        let cos_x = self.apply_embedding(&pos_x, &cos)?;
        let sin_x = self.apply_embedding(&pos_x, &sin)?;
        let quarter = half / 2;
        // Sign-flipped sin tables fold the rotate_half negation into the
        // precomputed tables (exact in IEEE: -(t*s) == t*(-s)).
        let sin_alt_y = Tensor::cat(
            &[
                &sin_y.i((.., .., .., ..quarter))?.affine(-1.0, 0.0)?,
                &sin_y.i((.., .., .., quarter..))?,
            ],
            D::Minus1,
        )?;
        let sin_alt_x = Tensor::cat(
            &[
                &sin_x.i((.., .., .., ..quarter))?.affine(-1.0, 0.0)?,
                &sin_x.i((.., .., .., quarter..))?,
            ],
            D::Minus1,
        )?;
        // The fused rope kernels index the tables with flat (b, n) rows, so
        // both must be contiguous; sin_alt_full comes back non-contiguous
        // from the cat/affine chain on GPU backends (the old broadcast path
        // never cared).
        Ok(RopeEmbeddings {
            cos_full: Tensor::cat(&[&cos_y, &cos_x], D::Minus1)?.contiguous()?,
            sin_alt_full: Tensor::cat(&[&sin_alt_y, &sin_alt_x], D::Minus1)?.contiguous()?,
        })
    }

    fn cos_sin(
        &self,
        dim: usize,
        seq_len: usize,
        device: &candle_core::Device,
    ) -> CandleResult<(Tensor, Tensor)> {
        let mut inv_freq = Vec::with_capacity(dim);
        for i in (0..dim).step_by(2) {
            let freq = 1.0f32 / self.base.powf(i as f32 / dim as f32);
            inv_freq.push(freq);
        }
        let inv_freq = Tensor::from_vec(inv_freq, (dim / 2,), device)?;
        let t = Tensor::arange(0u32, seq_len as u32, device)?.to_dtype(DType::F32)?;
        let freqs = t.unsqueeze(1)?.matmul(&inv_freq.unsqueeze(0)?)?;
        let freqs = Tensor::cat(&[&freqs, &freqs], D::Minus1)?;
        Ok((freqs.cos()?, freqs.sin()?))
    }

    fn apply_embedding(&self, positions: &Tensor, table: &Tensor) -> CandleResult<Tensor> {
        let (batch, seq_len) = positions.dims2()?;
        let pos = positions.to_dtype(DType::U32)?.flatten_all()?;
        table
            .embedding(&pos)?
            .reshape((batch, seq_len, table.dim(D::Minus1)?))?
            .unsqueeze(1)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct RopeEmbeddings {
    /// cos tables for both halves concatenated: (b, 1, n, token_dim).
    cos_full: Tensor,
    /// sin tables for both halves with the rotate_half negation baked in:
    /// [-sin_y2, sin_y1, -sin_x2, sin_x1], (b, 1, n, token_dim).
    sin_alt_full: Tensor,
}

/// Whole-tensor form of the per-half rope
/// (`out = cat(rotate_half_pair(y)*sin + y*cos, rotate_half_pair(x)*sin + x*cos)`).
///
/// `pairs_rot` gathers the rotated partners `[y2, y1, x2, x1]` and
/// `sin_alt_full` carries the negations, so this is bit-identical to the
/// old path in 8 dispatches instead of ~17. Rope runs per attention per
/// layer, so the saved dispatches cut straight into the WDDM submission tax.
fn rope_apply(tokens: &Tensor, embeddings: &RopeEmbeddings) -> CandleResult<Tensor> {
    let d = tokens.dim(D::Minus1)?;
    let half = d / 2;
    let quarter = half / 2;
    let y2 = tokens.i((.., .., .., quarter..half))?;
    let y1 = tokens.i((.., .., .., ..quarter))?;
    let x2 = tokens.i((.., .., .., (half + quarter)..))?;
    let x1 = tokens.i((.., .., .., half..(half + quarter)))?;
    let pairs_rot = Tensor::cat(&[&y2, &y1, &x2, &x1], D::Minus1)?;
    // Tables are built in F32; the fused path is F32-only, so the composed
    // path also serves F16/BF16 activations by casting the tables.
    let cos = embeddings.cos_full.to_dtype(tokens.dtype())?;
    let sin = embeddings.sin_alt_full.to_dtype(tokens.dtype())?;
    tokens.broadcast_mul(&cos)? + pairs_rot.broadcast_mul(&sin)?
}

/// LayerNorm(+affine) -> rope in ONE dispatch on vulkan/wgpu
/// (candle_nn::ops::layernorm_rope_fused): the fused kernel reads the
/// (possibly strided) qkv head view directly, so the norm's slow tensor-op
/// path, both surrounding .contiguous() copies, and the 8-op rope chain all
/// collapse into a single kernel. Output is contiguous (b, h, n, head_dim).
/// Everything else (cpu/cuda, other head dims) keeps the composed path,
/// which is exactly the previous op sequence.
pub(crate) fn apply_layernorm_rope(
    q: &Tensor,
    q_norm: &candle_nn::LayerNorm,
    embeddings: &RopeEmbeddings,
) -> CandleResult<Tensor> {
    let fused_ok = (q.device().is_vulkan() || q.device().is_wgpu())
        && q.rank() == 4
        && q.dim(3)? == 64
        && q.stride()[3] == 1
        && q.dtype() == DType::F32
        && q_norm.bias().is_some();
    if fused_ok {
        return candle_nn::ops::layernorm_rope_fused(
            q,
            q_norm.weight(),
            q_norm.bias().unwrap(),
            q_norm.eps() as f32,
            &embeddings.cos_full,
            &embeddings.sin_alt_full,
        );
    }
    let q = q_norm.forward(q)?.contiguous()?;
    rope_apply(&q, embeddings)
}

/// RoPE-only fused variant (no norm), same single kernel with apply_norm=0.
/// Accepts strided head views (last dim contiguous), so call sites can drop
/// the leading .contiguous() too. Output is contiguous.
pub(crate) fn apply_rope(tokens: &Tensor, embeddings: &RopeEmbeddings) -> CandleResult<Tensor> {
    let fused_ok = (tokens.device().is_vulkan() || tokens.device().is_wgpu())
        && tokens.rank() == 4
        && tokens.dim(3)? == 64
        && tokens.stride()[3] == 1
        && tokens.dtype() == DType::F32;
    if fused_ok {
        return candle_nn::ops::rope_fused(tokens, &embeddings.cos_full, &embeddings.sin_alt_full);
    }
    rope_apply(tokens, embeddings)
}

pub(crate) fn position_getter(
    batch: usize,
    h: usize,
    w: usize,
    device: &candle_core::Device,
) -> CandleResult<Tensor> {
    let mut positions = Vec::with_capacity(batch * h * w * 2);
    for _ in 0..batch {
        for y in 0..h {
            for x in 0..w {
                positions.push((y + 1) as i64);
                positions.push((x + 1) as i64);
            }
        }
    }
    Tensor::from_vec(positions, (batch, h * w, 2), device)
}

/// Peak bytes allowed for one attention scores buffer. A pi3 decoder odd-block
/// single-shot scores tensor (heads × 8244² × f32) is ~4 GiB; allocating it
/// fragments the CUDA memory pool (+4 GiB reserved step) and OOMs wgpu on
/// 12 GiB cards. Override with LUX3D_MAX_SDPA_SCORES_BYTES.
///
/// WGPU defaults to a smaller budget than CUDA/Vulkan: the dense dequantized
/// weight path (`LUX3D_WGPU_DEQUANT_WEIGHTS=f16`) already holds several GiB of
/// weights, and the TripoSG surface encoder's cross-attention against a
/// 204800-point cloud otherwise asks for a ~760 MiB scores chunk plus softmax
/// temporaries, which OOMs a 12 GiB card during VAE encode.
fn max_sdpa_scores_bytes(device: &Device) -> usize {
    static BUDGET: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    match *BUDGET.get_or_init(|| {
        std::env::var("LUX3D_MAX_SDPA_SCORES_BYTES")
            .ok()
            .and_then(|v| v.parse().ok())
    }) {
        Some(bytes) => bytes,
        None if device.is_wgpu() => 128 * 1024 * 1024,
        None => 768 * 1024 * 1024,
    }
}

pub(crate) fn exact_query_chunked_sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    chunk_size: usize,
) -> CandleResult<Tensor> {
    if q.device().is_cpu() {
        // The CPU gemm reads arbitrary trailing strides directly and has no
        // RHS-transpose copy, so keep the zero-extra-copy logical layouts.
        let k_t = k.transpose(2, 3)?.contiguous()?;
        return exact_query_chunked_sdpa_kt(q, &k_t, v, scale, chunk_size);
    }
    // Present K as a logical `[B, H, D, L]` view over contiguous physical
    // `[B, H, L, D]`, and V as a logical `[B, H, L, D]` view over contiguous
    // physical `[B, H, D, L]`. That is the layout the Vulkan matmul backend
    // checks for its zero-copy RHS-transpose contract (both QK and AV).
    let k_phys = k.contiguous()?;
    let k_t = k_phys.transpose(2, 3)?;
    let v_phys = v.transpose(2, 3)?.contiguous()?;
    let v_view = v_phys.transpose(2, 3)?;
    exact_query_chunked_sdpa_kt(q, &k_t, &v_view, scale, chunk_size)
}

/// [`exact_query_chunked_sdpa`] with the key already transposed to a logical
/// `[b, h, head_dim, seq]` view. Callers that serve many query chunks from one
/// fixed kv tensor (the TripoSG VAE SDF decode: hundreds of chunks share one
/// cross-attention K/V projection) hoist the per-chunk transpose out of the
/// chunk loop this way. Values are identical to the non-`kt` variant.
///
/// Preferred physical layouts: K contiguous `[b, h, seq, head_dim]` behind the
/// logical transposed view, and V contiguous `[b, h, head_dim, seq]` behind a
/// logical `[b, h, seq, head_dim]` view (see [`exact_query_chunked_sdpa`]).
/// The Vulkan matmul backend then accepts both RHS operands without the
/// per-query-chunk full-tensor transpose copy. Other physical layouts still
/// work, but the backend materializes its transposed RHS copy for each call.
///
/// Vulkan F16/BF16 calls with `q_seq > 16384` (e.g. the 1536-stage 29240-token
/// HR cascade) split the head dim into chunks of 4 before calling
/// [`exact_query_chunked_sdpa_kt_impl`]: score/softmax buffers shrink from `h`
/// to 4 heads while each per-head GEMM keeps its full query chunk (M) and
/// unchanged K/V traffic per head. All other devices/dtypes/sequences use the
/// implementation directly.
pub(crate) fn exact_query_chunked_sdpa_kt(
    q: &Tensor,
    k_t: &Tensor,
    v: &Tensor,
    scale: f32,
    chunk_size: usize,
) -> CandleResult<Tensor> {
    if q.rank() == 4
        && q.device().is_vulkan()
        && matches!(q.dtype(), DType::F16 | DType::BF16)
        && q.dim(2)? > 16384
        && q.dim(1)? > 4
    {
        const HEADS_PER_CHUNK: usize = 4;
        let (batch, heads, q_seq, head_dim) = (q.dim(0)?, q.dim(1)?, q.dim(2)?, q.dim(3)?);
        // SAFETY: every element of `[batch, heads, q_seq, head_dim]` is
        // overwritten exactly once by the slice_set loop below before the
        // tensor is returned; on any earlier error it is dropped unread.
        let out_dst = unsafe {
            Tensor::empty((batch, heads, q_seq, head_dim), q.dtype(), q.device())?
        };
        let mut h0 = 0usize;
        while h0 < heads {
            let hn = (heads - h0).min(HEADS_PER_CHUNK);
            // Contiguous per-head slices in the preferred physical layouts:
            // Q `[b, hn, q, d]`, K logical `[b, hn, d, seq]` over contiguous
            // `[b, hn, seq, d]`, V logical `[b, hn, seq, d]` over contiguous
            // `[b, hn, d, seq]`. `force_contiguous` (not `contiguous`) is
            // required: a `batch == 1` narrow head slice can already be
            // contiguous with a nonzero storage offset, while the Vulkan
            // copy-free RHS path requires offset zero and this physical layout.
            let q_chunk = q.narrow(1, h0, hn)?.force_contiguous()?;
            let k_chunk_t = k_t
                .transpose(2, 3)?
                .narrow(1, h0, hn)?
                .force_contiguous()?
                .transpose(2, 3)?;
            let v_chunk = v
                .transpose(2, 3)?
                .narrow(1, h0, hn)?
                .force_contiguous()?
                .transpose(2, 3)?;
            let chunk_out = exact_query_chunked_sdpa_kt_impl(
                &q_chunk,
                &k_chunk_t,
                &v_chunk,
                scale,
                chunk_size,
            )?;
            if !out_dst.is_contiguous() {
                candle_core::bail!("head chunk slice_set destination must be contiguous");
            }
            let chunk_out = if chunk_out.is_contiguous() {
                chunk_out
            } else {
                chunk_out.contiguous()?
            };
            if chunk_out.dtype() != out_dst.dtype()
                || chunk_out.device().location() != out_dst.device().location()
                || chunk_out.dims() != &[batch, hn, q_seq, head_dim][..]
            {
                candle_core::bail!(
                    "head chunk slice_set mismatch: dst [{batch}, {heads}, {q_seq}, {head_dim}] dtype {:?}, chunk {:?} dtype {:?} at head offset {h0}",
                    out_dst.dtype(),
                    chunk_out.dims(),
                    chunk_out.dtype()
                );
            }
            out_dst.slice_set(&chunk_out, 1, h0)?;
            h0 += hn;
        }
        return Ok(out_dst);
    }
    exact_query_chunked_sdpa_kt_impl(q, k_t, v, scale, chunk_size)
}

fn exact_query_chunked_sdpa_kt_impl(
    q: &Tensor,
    k_t: &Tensor,
    v: &Tensor,
    scale: f32,
    chunk_size: usize,
) -> CandleResult<Tensor> {
    let q_seq = q.dim(2)?;
    let v_cvt;
    let v = match v.transpose(2, 3) {
        Ok(v_t) if v_t.is_contiguous() => v,
        _ if v.device().is_cpu() => {
            // CPU gemm handles trailing strides directly; keep the old
            // once-per-call logical materialization without an extra T copy.
            v_cvt = v.contiguous()?;
            &v_cvt
        }
        _ => {
            // Non-conforming physical orientation: materialize the backend's
            // preferred contiguous `[b, h, d, seq]` storage once instead of
            // letting every query chunk transpose/copy the whole V tensor.
            v_cvt = v.transpose(2, 3)?.contiguous()?.transpose(2, 3)?;
            &v_cvt
        }
    };
    // Softmax over the last dim is row-independent, so chunking only trades
    // peak score-buffer memory for more kernel launches; a single shot keeps
    // the GEMMs big (much faster on every GPU backend) — but only while the
    // scores buffer fits the budget, otherwise the memory pools fragment or
    // OOM (see max_sdpa_scores_bytes).
    let kv_len = k_t.dim(D::Minus1)?;
    let scores_elem_bytes = if q.dtype() == DType::F32 { 4 } else { 2 };
    let scores_bytes_per_row = q.dim(0)? * q.dim(1)? * kv_len * scores_elem_bytes;
    let budget_chunk = (max_sdpa_scores_bytes(q.device()) / scores_bytes_per_row.max(1)).max(1);
    let effective_chunk = chunk_size.min(budget_chunk).min(q_seq).max(1);
    if effective_chunk >= q_seq {
        let q_scaled = q.affine(scale as f64, 0.0)?;
        let scores = q_scaled.matmul(&k_t)?;
        drop(q_scaled);
        let attn = candle_nn::ops::softmax_last_dim_inplace(scores)?;
        let out = attn.matmul(&v)?;
        drop(attn);
        return Ok(out);
    }

    // Scale each contiguous query chunk instead of materializing a full
    // `[B, H, Q, D]` scaled copy of Q. Per-element multiplication and the
    // contiguous layout seen by `matmul` are identical to the previous
    // full-tensor `q.affine`; only the peak allocation drops by one Q tensor.
    //
    // On CUDA/Vulkan also allocate the `[B, H, Q, D]` output once and write
    // each chunk with `slice_set` (the sparse-conv pattern), avoiding the
    // chunk-list + `Tensor::cat` duplicate output peak. CPU/WGPU keep the
    // chunk-list + `cat` path.
    let write_slice_set = q.device().is_cuda() || q.device().is_vulkan();
    let out_dst = if write_slice_set {
        let (batch, heads, head_dim) = (q.dim(0)?, q.dim(1)?, q.dim(3)?);
        // SAFETY: every element of `[batch, heads, q_seq, head_dim]` is
        // overwritten exactly once by the slice_set loop below before the
        // tensor is returned; on any earlier error it is dropped unread.
        Some(unsafe { Tensor::empty((batch, heads, q_seq, head_dim), q.dtype(), q.device())? })
    } else {
        None
    };
    let mut outputs: Vec<Tensor> = if write_slice_set {
        Vec::new()
    } else {
        Vec::with_capacity(q_seq.div_ceil(effective_chunk))
    };

    let mut start = 0usize;
    while start < q_seq {
        let len = (q_seq - start).min(effective_chunk);
        let q_chunk = q.narrow(2, start, len)?.contiguous()?;
        let q_scaled = q_chunk.affine(scale as f64, 0.0)?;
        drop(q_chunk);
        let scores = q_scaled.matmul(k_t)?;
        drop(q_scaled);
        let attn = candle_nn::ops::softmax_last_dim_inplace(scores)?;
        let chunk_out = attn.matmul(&v)?;
        drop(attn);
        if let Some(dst) = &out_dst {
            // `slice_set` preconditions: contiguous destination and chunk,
            // identical dtype/device, matching non-sliced dims, and bounds
            // on the sliced dim 2.
            if !dst.is_contiguous() {
                candle_core::bail!("query chunk slice_set destination must be contiguous");
            }
            let chunk_out = if chunk_out.is_contiguous() {
                chunk_out
            } else {
                chunk_out.contiguous()?
            };
            if chunk_out.dtype() != dst.dtype()
                || chunk_out.device().location() != dst.device().location()
                || chunk_out.dims() != &[q.dim(0)?, q.dim(1)?, len, q.dim(3)?][..]
                || start + len > q_seq
            {
                candle_core::bail!(
                    "query chunk slice_set mismatch: dst [{}, {}, {q_seq}, {}] dtype {:?}, chunk {:?} dtype {:?} at seq offset {start}",
                    q.dim(0)?,
                    q.dim(1)?,
                    q.dim(3)?,
                    dst.dtype(),
                    chunk_out.dims(),
                    chunk_out.dtype()
                );
            }
            dst.slice_set(&chunk_out, 2, start)?;
        } else {
            outputs.push(chunk_out);
        }
        start += len;
    }

    match out_dst {
        Some(dst) => Ok(dst),
        None => {
            let output_refs = outputs.iter().collect::<Vec<_>>();
            Tensor::cat(&output_refs, 2)
        }
    }
}

/// TRELLIS.2-local exact head-chunked variant of [`exact_sdpa_heads`].
///
/// Slices the attention head dimension (`dim(1)`) into chunks of at most
/// `heads_per_chunk` heads and runs the same F32 cast / `q @ k^T` /
/// `softmax_last_dim_scaled(scores, scale)` / `attn @ v` / cast-back sequence
/// per head chunk. Each head keeps the exact `[Q, D] x [D, K]` and
/// `[Q, K] x [K, D]` GEMM shapes and softmax rows of the full call, so output
/// values match [`exact_sdpa_heads`] while the F32 score/softmax buffers shrink
/// by the number of chunks.
///
/// Query-axis chunking (splitting `dim(2)`) was rejected for DINO: it changes
/// the M dimension of the `q @ k^T` GEMM, which changes accumulation order and
/// drifted the downstream 1024 conditioning latents past quality parity.
/// A chunk covering all heads uses the single-shot path verbatim.
pub(crate) fn exact_sdpa_heads_head_chunked(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    heads_per_chunk: usize,
) -> CandleResult<Tensor> {
    let in_dtype = q.dtype();
    let q = q.to_dtype(DType::F32)?.contiguous()?;
    let k = k.to_dtype(DType::F32)?.contiguous()?;
    let v = v.to_dtype(DType::F32)?.contiguous()?;
    let heads = q.dim(1)?;
    let chunk = heads_per_chunk.max(1).min(heads);
    let k_t = k.transpose(2, 3)?.contiguous()?;
    if chunk >= heads {
        let scores = q.matmul(&k_t)?;
        let attn = candle_nn::ops::softmax_last_dim_scaled(&scores, scale as f64)?;
        drop(scores);
        let out = attn.matmul(&v)?;
        drop(attn);
        return out.to_dtype(in_dtype);
    }
    let mut outputs = Vec::new();
    let mut start = 0usize;
    while start < heads {
        let len = (heads - start).min(chunk);
        let q_chunk = q.narrow(1, start, len)?.contiguous()?;
        let k_chunk_t = k_t.narrow(1, start, len)?.contiguous()?;
        let v_chunk = v.narrow(1, start, len)?.contiguous()?;
        let scores = q_chunk.matmul(&k_chunk_t)?;
        drop(q_chunk);
        drop(k_chunk_t);
        let attn = candle_nn::ops::softmax_last_dim_scaled(&scores, scale as f64)?;
        drop(scores);
        let out_chunk = attn.matmul(&v_chunk)?;
        drop(attn);
        drop(v_chunk);
        outputs.push(out_chunk);
        start += len;
    }
    let output_refs = outputs.iter().collect::<Vec<_>>();
    Tensor::cat(&output_refs, 1)?.to_dtype(in_dtype)
}

pub(crate) fn exact_sdpa_heads(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
) -> CandleResult<Tensor> {
    let in_dtype = q.dtype();
    let q = q.to_dtype(DType::F32)?.contiguous()?;
    let k = k.to_dtype(DType::F32)?.contiguous()?;
    let v = v.to_dtype(DType::F32)?.contiguous()?;
    let k_t = k.transpose(2, 3)?.contiguous()?;
    let scores = q.matmul(&k_t)?;
    drop(q);
    drop(k_t);
    let attn = candle_nn::ops::softmax_last_dim_scaled(&scores, scale as f64)?;
    drop(scores);
    let out = attn.matmul(&v)?;
    drop(attn);
    drop(v);
    out.to_dtype(in_dtype)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random values in [-1, 1) as F32, then cast to the
    /// requested dtype on device. Avoids any host RNG dependency and stays
    /// reproducible.
    fn synthetic(
        shape: (usize, usize, usize, usize),
        device: &Device,
        seed: u64,
        dtype: DType,
    ) -> CandleResult<Tensor> {
        let n: usize = shape.0 * shape.1 * shape.2 * shape.3;
        let mut state = seed;
        let mut vals = Vec::with_capacity(n);
        for _ in 0..n {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let bits = (state >> 33) as u32;
            let unit = (bits as f32) / (u32::MAX as f32 / 2.0);
            vals.push(unit - 1.0);
        }
        Tensor::from_vec(vals, shape, device)?.to_dtype(dtype)
    }

    fn head_chunk_case(device: &Device, dtype: DType) -> CandleResult<()> {
        let (b, h, q_seq, d) = (1usize, 12usize, 29240usize, 128usize);
        let chunk_size = 1024usize;
        let scale = 1.0f32 / (d as f32).sqrt();

        // Mirror production physical layouts: Q contiguous [b,h,q,d], K logical
        // [b,h,d,seq] over contiguous [b,h,seq,d], V logical [b,h,seq,d] over
        // contiguous [b,h,d,seq].
        let q = synthetic((b, h, q_seq, d), device, 1, dtype)?;
        let k_phys = synthetic((b, h, q_seq, d), device, 2, dtype)?;
        let k_t = k_phys.transpose(2, 3)?;
        let v_phys = synthetic((b, h, d, q_seq), device, 3, dtype)?;
        let v = v_phys.transpose(2, 3)?;

        let start = std::time::Instant::now();
        let expected = exact_query_chunked_sdpa_kt_impl(&q, &k_t, &v, scale, chunk_size)?;
        let actual = exact_query_chunked_sdpa_kt(&q, &k_t, &v, scale, chunk_size)?;
        let elapsed = start.elapsed();

        assert_eq!(actual.dims(), &[b, h, q_seq, d]);
        let e = expected.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let a = actual.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        drop(expected);
        drop(actual);
        drop(v);
        drop(v_phys);
        drop(k_t);
        drop(k_phys);
        drop(q);
        assert_eq!(e.len(), a.len());
        let mut max_abs = 0.0f32;
        let mut max_rel = 0.0f32;
        let mut differing = 0usize;
        for (ev, av) in e.iter().zip(a.iter()) {
            if ev.to_bits() != av.to_bits() {
                differing += 1;
            }
            let abs = (ev - av).abs();
            max_abs = max_abs.max(abs);
            max_rel = max_rel.max(abs / ev.abs().max(1e-6));
        }
        let bit_identical = differing == 0;
        println!(
            "vulkan_large_seq_head_chunk dtype={dtype:?} shape=({b},{h},{q_seq},{d}) chunk={chunk_size} elems={} bit_identical={} differing={} max_abs={:.6e} max_rel={:.6e} elapsed_ms={}",
            e.len(),
            bit_identical,
            differing,
            max_abs,
            max_rel,
            elapsed.as_millis()
        );
        assert!(
            max_abs <= 0.01,
            "head-chunk wrapper diverged from unchunked impl ({dtype:?}): max_abs={max_abs:e} max_rel={max_rel:e} differing={differing}"
        );
        Ok(())
    }

    #[test]
    fn vulkan_large_seq_head_chunk() -> CandleResult<()> {
        let device = match Device::new_vulkan(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("SKIP vulkan_large_seq_head_chunk: Device::new_vulkan(0) failed: {e}");
                return Ok(());
            }
        };
        for dtype in [DType::F16, DType::BF16] {
            if let Err(e) = head_chunk_case(&device, dtype) {
                if dtype == DType::BF16 {
                    println!("SKIP vulkan_large_seq_head_chunk dtype=BF16: {e}");
                    continue;
                }
                return Err(e);
            }
        }
        Ok(())
    }
}
