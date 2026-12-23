//! TRELLIS.2 shape sparse VAE decoder (`FlexiDualGridVaeDecoder` /
//! `SparseUnetVaeDecoder`, checkpoint `shape_dec_next_dc_f16c32_fp16`, 292
//! stage tensors in the canonical package under `shape_dec.`).
//!
//! Reference: `trellis2/models/sc_vaes/fdg_vae.py` + `sparse_unet_vae.py`.
//!
//! Architecture (decoder config `shape_vae_next_dc_f16c32_fp16_ft_512.json`):
//!
//! - `from_latent` SparseLinear(32, 1024) (+ bias).
//! - Stages 0..3 (`num_blocks [4, 16, 8, 4]`): `num_blocks[s]` x
//!   `SparseConvNeXtBlock3d` then one `SparseResBlockC2S3d` (the C2S up block
//!   doubles the grid and halves the channels 1024 -> 512 -> 256 -> 128 -> 64).
//!   Stage 4 has 0 blocks (channels stay 64 at full resolution).
//! - `SparseConvNeXtBlock3d`: submanifold conv3x3x3 FIRST, then affine
//!   LayerNorm32 (eps 1e-6), then MLP Linear(C, 4C) -> SiLU -> Linear(4C, C);
//!   output `h + x`.
//! - `SparseResBlockC2S3d`: `subdiv = to_subdiv(x)` (Linear(C, 8) + bias);
//!   `h = norm1(x)` (affine, eps 1e-6) -> SiLU -> conv1(C -> 8 * Cout) ->
//!   C2S(h, subdiv); `x = C2S(x, subdiv)`; `h = norm2(h)` (NON-affine,
//!   eps 1e-6) -> SiLU -> conv2(Cout -> Cout); `h += skip` with
//!   `skip = C2S(x, subdiv)` channels repeated
//!   `repeat_interleave(out_channels // (channels // 8), dim=1)`.
//! - Final: non-affine `F.layer_norm(feats, eps 1e-5)`, then `output_layer`
//!   SparseLinear(64, 7).
//! - Dual-grid head: `dual = 3 * sigmoid(feats[0:3]) - 0.5`
//!   (`voxel_margin = 0.5`), `intersected = feats[3:6] > 0`,
//!   `split_weight = softplus(feats[6])`.
//!
//! GPU decoding follows the reference mixed-precision policy: `from_latent`
//! and `output_layer` run in F32, LayerNorm computes in F32 internally
//! (`LayerNorm32`), and the ConvNeXt/C2S torso (sparse convs, MLP and
//! `to_subdiv` Linears, activations) runs in F16 on backends with native F16
//! math ([`preferred_vae_torso_dtype`]). CPU and backends without native F16
//! math keep the F32 torso. Large conv/MLP/norm intermediates are row-chunked
//! to bound VRAM. Sparse conv and C2S come from [`super::trellis2_sparse`]
//! (T4); nothing is duplicated here.
//!
//! The texture decoder shares the same block set with `out_channels 6`
//! and `pred_subdiv = false`: its C2S blocks take the raw `to_subdiv` logits
//! captured from the shape decoder (`guide_subs`, one `[N_parents, 8]` tensor
//! per C2S stage, in stage order) instead of predicting subdivision
//! themselves — no `to_subdiv` weights exist in the `tex_dec.` checkpoint
//! (284 stage tensors = 292 - 4 x 2). See [`super::trellis2_tex`].

use candle_core::{DType, Device, Result as CandleResult, Tensor};

use super::nn_blocks::{linear, Linear};
use super::trellis2_blocks::layer_norm_no_affine;
use super::trellis2_mesh::{flexible_dual_grid_to_mesh, DualGridFields, DualGridMesh};
use super::trellis2_sparse::{
    add_repeated_channels, channel_to_spatial_pair, SparseConv3d, SparseConvIndices,
};
use crate::weights::VarBuilder;

/// Shape/texture sparse VAE decoder architecture parameters
/// (`shape_vae_next_dc_f16c32_fp16_ft_512.json` decoder args; the texture
/// checkpoint `tex_dec_next_dc_f16c32_fp16.json` shares the topology with
/// `out_channels 6` and `pred_subdiv false`).
#[derive(Debug, Clone, PartialEq)]
pub struct Trellis2ShapeVaeConfig {
    /// Channel pyramid in decoder order ([1024, 512, 256, 128, 64]).
    pub model_channels: Vec<usize>,
    /// ConvNeXt blocks per stage ([4, 16, 8, 4, 0]; a C2S block follows each
    /// stage except the last).
    pub num_blocks: Vec<usize>,
    /// Latent input channels (32).
    pub latent_channels: usize,
    /// Decoded output channels (7 for shape: 3 dual + 3 intersected logits +
    /// 1 split weight; 6 for texture: base_color 3 + metallic + roughness +
    /// alpha).
    pub out_channels: usize,
    /// ConvNeXt MLP ratio (4.0).
    pub mlp_ratio: f64,
    /// When true (shape decoder) each C2S block carries a `to_subdiv`
    /// Linear(C, 8) and returns the raw logits; when false (texture decoder)
    /// the C2S blocks consume external guide logits.
    pub pred_subdiv: bool,
}

impl Trellis2ShapeVaeConfig {
    /// `FlexiDualGridVaeDecoder` shape checkpoint args (resolution 512
    /// finetune; the resolution only affects mesh extraction, not weights).
    pub fn flexi_dual_shape() -> Self {
        Self {
            model_channels: vec![1024, 512, 256, 128, 64],
            num_blocks: vec![4, 16, 8, 4, 0],
            latent_channels: 32,
            out_channels: 7,
            mlp_ratio: 4.0,
            pred_subdiv: true,
        }
    }

    /// `SparseUnetVaeDecoder` texture checkpoint args
    /// (`tex_dec_next_dc_f16c32_fp16.json`): identical channel ladder and
    /// block counts, 6 output channels, `pred_subdiv = false` (the C2S
    /// blocks take the shape decoder's guide logits).
    pub fn tex_decoder() -> Self {
        Self {
            out_channels: 6,
            pred_subdiv: false,
            ..Self::flexi_dual_shape()
        }
    }

    /// Number of C2S up blocks (= one per stage except the last).
    pub fn c2s_stage_count(&self) -> usize {
        self.num_blocks.len().saturating_sub(1)
    }

    fn stage_has_c2s(&self, stage: usize) -> bool {
        stage + 1 < self.num_blocks.len()
    }

    /// Channels entering stage `stage` (= `model_channels[stage]`; the C2S
    /// block of the previous stage outputs `model_channels[stage]`).
    fn stage_in_channels(&self, stage: usize) -> usize {
        self.model_channels[stage]
    }

    /// The exact tensor names this decoder consumes below its prefix
    /// (292 for the shape checkpoint: 2 + 2 top-level plus
    /// `sum(num_blocks[s] * 8 + 8)` for stages 0..3; 284 for the texture
    /// checkpoint, which drops the four `to_subdiv` weight/bias pairs).
    pub fn expected_tensor_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        names.push("from_latent.weight".to_string());
        names.push("from_latent.bias".to_string());
        names.push("output_layer.weight".to_string());
        names.push("output_layer.bias".to_string());
        for (stage, &count) in self.num_blocks.iter().enumerate() {
            for block in 0..count {
                let base = format!("blocks.{stage}.{block}.");
                names.push(format!("{base}conv.weight"));
                names.push(format!("{base}conv.bias"));
                names.push(format!("{base}norm.weight"));
                names.push(format!("{base}norm.bias"));
                names.push(format!("{base}mlp.0.weight"));
                names.push(format!("{base}mlp.0.bias"));
                names.push(format!("{base}mlp.2.weight"));
                names.push(format!("{base}mlp.2.bias"));
            }
            if self.stage_has_c2s(stage) {
                let channels = self.stage_in_channels(stage);
                let out_channels = self.model_channels[stage + 1];
                let base = format!("blocks.{stage}.{count}.");
                names.push(format!("{base}conv1.weight"));
                names.push(format!("{base}conv1.bias"));
                names.push(format!("{base}conv2.weight"));
                names.push(format!("{base}conv2.bias"));
                names.push(format!("{base}norm1.weight"));
                names.push(format!("{base}norm1.bias"));
                if self.pred_subdiv {
                    names.push(format!("{base}to_subdiv.weight"));
                    names.push(format!("{base}to_subdiv.bias"));
                }
                debug_assert_eq!(channels % 8, 0);
                debug_assert_eq!(out_channels * 8 % channels, 0);
            }
        }
        names
    }
}

/// Preferred torso dtype for the sparse VAE decoders on `device`.
///
/// Official TRELLIS.2 runs the VAE torso in F16 (`use_fp16`) with F32 norms
/// and F32 `from_latent`/`output_layer`. Match that where the backend supports
/// native F16 dense math (CUDA, Vulkan with `shaderFloat16`, WGPU with
/// `SHADER_F16`); keep the F32 torso on CPU and as the fallback.
pub(crate) fn preferred_vae_torso_dtype(device: &candle_core::Device) -> DType {
    if let Ok(raw) = std::env::var("LUX3D_TRELLIS2_VAE_TORSO") {
        match raw.trim().to_ascii_lowercase().as_str() {
            "f16" | "16" => return DType::F16,
            "f32" | "32" => return DType::F32,
            _ => {}
        }
    }
    if super::nn_blocks::device_prefers_f16_compute(device) {
        DType::F16
    } else {
        DType::F32
    }
}

/// Row-chunk element budget for VAE LayerNorm/MLP intermediates: 16M elements
/// is 64 MiB in F32 / 32 MiB in F16 per tensor.
const VAE_ROW_CHUNK_ELEMS: usize = 1 << 24;
const VAE_NORM_CHUNK_ELEMS: usize = 1 << 25;

/// Only CUDA/Vulkan use the preallocated `slice_set` (copy2d) output writer;
/// CPU/WGPU keep the existing chunk-vector + `Tensor::cat` materialization.
fn vae_supports_slice_set(device: &Device) -> bool {
    matches!(device, Device::Cuda(_) | Device::Vulkan(_))
}

/// Materialize `[rows, cols]` row chunks from `chunk_fn(start, len)`.
///
/// A single chunk (`rows <= chunk_rows`) is returned directly with no extra
/// full-size allocation or copy. For multiple chunks on CUDA/Vulkan the
/// contiguous output is allocated once and every chunk is written in place
/// with `Tensor::slice_set`, avoiding the duplicate output peak of collecting
/// chunks and `Tensor::cat`. CPU/WGPU keep the existing chunk-vector +
/// `Tensor::cat` path.
fn materialize_row_chunks<F>(
    rows: usize,
    cols: usize,
    chunk_rows: usize,
    dtype: DType,
    device: &Device,
    mut chunk_fn: F,
) -> CandleResult<Tensor>
where
    F: FnMut(usize, usize) -> CandleResult<Tensor>,
{
    let chunk_rows = chunk_rows.max(1);
    if rows <= chunk_rows {
        return chunk_fn(0, rows);
    }
    if vae_supports_slice_set(device) {
        // SAFETY: the loop below writes every row chunk into `out` before
        // returning it; on error the tensor is dropped unread.
        let out = unsafe { Tensor::empty((rows, cols), dtype, device)? };
        let mut start = 0usize;
        while start < rows {
            let len = (rows - start).min(chunk_rows);
            let chunk = chunk_fn(start, len)?;
            // `slice_set` preconditions: contiguous destination and chunk,
            // identical dtype/device/rank, and matching shapes on every dim
            // except the sliced row dim with `start + len <= rows`.
            if !out.is_contiguous() || !chunk.is_contiguous() {
                candle_core::bail!("row chunk slice_set requires contiguous dst and chunk");
            }
            if chunk.dims() != &[len, cols][..]
                || chunk.dtype() != dtype
                || chunk.device().location() != device.location()
                || start + len > rows
            {
                candle_core::bail!(
                    "row chunk slice_set mismatch: dst [{rows}, {cols}] dtype {dtype:?}, chunk {:?} dtype {:?} at row offset {start}",
                    chunk.dims(),
                    chunk.dtype()
                );
            }
            out.slice_set(&chunk, 0, start)?;
            start += len;
        }
        Ok(out)
    } else {
        let mut chunks = Vec::with_capacity(rows.div_ceil(chunk_rows));
        let mut start = 0usize;
        while start < rows {
            let len = (rows - start).min(chunk_rows);
            chunks.push(chunk_fn(start, len)?);
            start += len;
        }
        let refs: Vec<&Tensor> = chunks.iter().collect();
        Tensor::cat(&refs, 0)
    }
}

/// Vulkan F32 GEMM tiles 64 output rows per Y workgroup and dispatches
/// `ceil(rows / 64)` Y groups. On NVIDIA's Vulkan driver a count above
/// `maxComputeWorkGroupCount.y` (65535) wraps modulo 65536 (RTX 3060:
/// `129236 -> 63700`, leaving rows `>= 63700 * 64 = 4_076_800` unwritten),
/// which silently corrupted the 1536 texture/shape decoder tail. The 1024
/// decoder (3,885,289 rows) stays below the limit and keeps its single launch;
/// above 4M rows the final norm + output projection run in row chunks.
const VAE_VULKAN_FINAL_DIRECT_MAX_ROWS: usize = 4_000_000;
const VAE_VULKAN_FINAL_CHUNK_ROWS: usize = 1 << 17;

/// Final non-affine LayerNorm (eps 1e-5) followed by the F32 `output_layer`,
/// row-chunked on Vulkan for outputs above the safe single-dispatch row count.
/// Both ops are row-local, so each chunk is bit-identical to the single-pass
/// path while avoiding the driver's wrapped Y dispatch.
fn final_output_layer_forward(h_final: Tensor, output_layer: &Linear) -> CandleResult<Tensor> {
    if matches!(h_final.device(), Device::Vulkan(_))
        && h_final.rank() == 2
        && h_final.dtype() == DType::F32
        && output_layer.dtype() == DType::F32
    {
        let (rows, _cols) = h_final.dims2()?;
        if rows > VAE_VULKAN_FINAL_DIRECT_MAX_ROWS {
            let out_dim = output_layer.out_dim();
            let device = h_final.device().clone();
            let feats = materialize_row_chunks(
                rows,
                out_dim,
                VAE_VULKAN_FINAL_CHUNK_ROWS,
                DType::F32,
                &device,
                |start, len| {
                    let h_chunk = h_final.narrow(0, start, len)?;
                    let normed = layer_norm_no_affine(&h_chunk, 1e-5)?;
                    drop(h_chunk);
                    let projected = output_layer.forward(&normed)?;
                    drop(normed);
                    Ok(projected)
                },
            )?;
            drop(h_final);
            return Ok(feats);
        }
    }
    let normed = layer_norm_no_affine(&h_final, 1e-5)?;
    drop(h_final);
    let feats = output_layer.forward(&normed)?;
    drop(normed);
    Ok(feats)
}

/// Affine LayerNorm over the channel dim of `[N, C]` (`LayerNorm32` on sparse
/// features, biased variance, per-channel weight/bias). Shared with the shape
/// SLAT encoder (`super::trellis2_shape_enc`), whose blocks use the same norm.
///
/// The fused kernel runs in F32 internally and the result is cast back to the
/// activation dtype, matching the reference `LayerNorm32` (weight/bias stay
/// F32). Large 2-D activations are row-chunked.
pub(crate) fn channel_layer_norm_affine(
    xs: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f64,
) -> CandleResult<Tensor> {
    let dtype = xs.dtype();
    let weight_f32 = if weight.dtype() == DType::F32 {
        weight.clone()
    } else {
        weight.to_dtype(DType::F32)?
    };
    let bias_f32 = if bias.dtype() == DType::F32 {
        bias.clone()
    } else {
        bias.to_dtype(DType::F32)?
    };
    let norm_chunk = |x: &Tensor| -> CandleResult<Tensor> {
        let x_f32_raw = if dtype == DType::F32 {
            x.clone()
        } else {
            x.to_dtype(DType::F32)?
        };
        let x_f32 = x_f32_raw.contiguous()?;
        drop(x_f32_raw);
        let out = candle_nn::ops::layer_norm(&x_f32, &weight_f32, &bias_f32, eps as f32)?;
        drop(x_f32);
        if dtype == DType::F32 {
            Ok(out)
        } else {
            let cast = out.to_dtype(dtype)?;
            drop(out);
            Ok(cast)
        }
    };
    if xs.rank() == 2 && xs.elem_count() > VAE_NORM_CHUNK_ELEMS {
        let (rows, cols) = xs.dims2()?;
        let chunk_rows = (VAE_NORM_CHUNK_ELEMS / cols.max(1)).max(1);
        return materialize_row_chunks(rows, cols, chunk_rows, dtype, xs.device(), |start, len| {
            norm_chunk(&xs.narrow(0, start, len)?)
        });
    }
    norm_chunk(xs)
}

/// `SparseConvNeXtBlock3d`: conv -> affine LN(eps 1e-6) -> MLP -> residual.
/// Shared with the shape SLAT encoder (`super::trellis2_shape_enc`), whose
/// torso uses the identical block with the identical tensor layout.
#[derive(Debug)]
pub(crate) struct ConvNeXtBlock {
    conv: SparseConv3d,
    norm_weight: Tensor,
    norm_bias: Tensor,
    mlp0: Linear,
    mlp2: Linear,
}

impl ConvNeXtBlock {
    pub(crate) fn load(vb: VarBuilder, channels: usize, mlp_ratio: f64) -> CandleResult<Self> {
        let mlp_hidden = (channels as f64 * mlp_ratio) as usize;
        Ok(Self {
            conv: SparseConv3d::load(vb.pp("conv"), channels, channels, true)?,
            norm_weight: vb.get(channels, "norm.weight")?.to_dtype(DType::F32)?,
            norm_bias: vb.get(channels, "norm.bias")?.to_dtype(DType::F32)?,
            mlp0: linear(vb.pp("mlp").pp("0"), channels, mlp_hidden, true)?,
            mlp2: linear(vb.pp("mlp").pp("2"), mlp_hidden, channels, true)?,
        })
    }

    /// `coords`/`feats`: `[N, C]` in, `[N, C]` out on the same coordinates.
    /// Reference `_forward`: `h = conv(x); h = norm(h); h = mlp(h)` with
    /// `mlp = Linear -> SiLU -> Linear`; residual `h + x`. No activation
    /// between the norm and the first MLP linear.
    /// Same block with precomputed neighbor rows. VAE stages pass one
    /// [`SparseConvIndices`] to every block on the same coords.
    pub(crate) fn forward_with_indices(
        &self,
        feats: &Tensor,
        indices: &SparseConvIndices,
    ) -> CandleResult<Tensor> {
        let conv = self.conv.forward_with_indices(feats, indices)?;
        let normed = channel_layer_norm_affine(&conv, &self.norm_weight, &self.norm_bias, 1e-6)?;
        drop(conv);
        let mlp_out = self.mlp_forward_rows(&normed)?;
        drop(normed);
        mlp_out.add(feats)
    }

    /// MLP with the hidden `[N, 4C]` tensor processed in row chunks so its
    /// F16/F32 intermediate and SiLU output stay bounded for the full-
    /// resolution VAE stage (~437k x 512 hidden).
    fn mlp_forward_rows(&self, h: &Tensor) -> CandleResult<Tensor> {
        let (rows, _channels) = h.dims2()?;
        let hidden = self.mlp0.out_dim();
        let chunk_rows = if rows.saturating_mul(hidden) <= VAE_ROW_CHUNK_ELEMS {
            rows
        } else {
            (VAE_ROW_CHUNK_ELEMS / hidden.max(1)).max(1)
        };
        if chunk_rows >= rows {
            return self.mlp_forward_chunk(h);
        }
        materialize_row_chunks(
            rows,
            _channels,
            chunk_rows,
            h.dtype(),
            h.device(),
            |start, len| self.mlp_forward_chunk(&h.narrow(0, start, len)?),
        )
    }

    fn mlp_forward_chunk(&self, h: &Tensor) -> CandleResult<Tensor> {
        let projected = self.mlp0.forward(h)?;
        let activated = projected.silu()?;
        drop(projected);
        let out = self.mlp2.forward(&activated)?;
        drop(activated);
        Ok(out)
    }
}

/// `SparseResBlockC2S3d`: the C2S up block. With `pred_subdiv` the block
/// owns a `to_subdiv` Linear(C, 8) and emits the raw logits; otherwise
/// (`pred_subdiv = false`, the texture decoder) the caller supplies the
/// guide logits captured from the shape decoder at the same stage — the
/// block math is otherwise identical (shared implementation, no fork).
#[derive(Debug)]
struct C2SResBlock {
    norm1_weight: Tensor,
    norm1_bias: Tensor,
    conv1: SparseConv3d,
    conv2: SparseConv3d,
    to_subdiv: Option<Linear>,
    channels: usize,
    out_channels: usize,
}

impl C2SResBlock {
    fn load(
        vb: VarBuilder,
        channels: usize,
        out_channels: usize,
        pred_subdiv: bool,
    ) -> CandleResult<Self> {
        if channels % 8 != 0 {
            candle_core::bail!("C2S block channels must be divisible by 8, got {channels}");
        }
        let to_subdiv = if pred_subdiv {
            Some(linear(vb.pp("to_subdiv"), channels, 8, true)?)
        } else {
            None
        };
        Ok(Self {
            norm1_weight: vb.get(channels, "norm1.weight")?.to_dtype(DType::F32)?,
            norm1_bias: vb.get(channels, "norm1.bias")?.to_dtype(DType::F32)?,
            conv1: SparseConv3d::load(vb.pp("conv1"), channels, out_channels * 8, true)?,
            conv2: SparseConv3d::load(vb.pp("conv2"), out_channels, out_channels, true)?,
            to_subdiv,
            channels,
            out_channels,
        })
    }

    /// Shared block body given the raw `[N, 8]` subdivision logits (rows
    /// aligned with `coords`). Returns `(child coords, child feats
    /// [M, out_channels])`.
    fn forward_with_logits(
        &self,
        coords: &[[i32; 3]],
        feats: &Tensor,
        subdiv_logits: &Tensor,
        parent_indices: SparseConvIndices,
    ) -> CandleResult<(Vec<[i32; 3]>, Tensor)> {
        let rows = feats.dim(0)?;
        if rows != coords.len() {
            candle_core::bail!(
                "C2S block coords/feats mismatch: {} coords vs {rows} rows",
                coords.len()
            );
        }
        // h = silu(norm1(x)) -> conv1 (on the parent coords) -> C2S.
        let normed = channel_layer_norm_affine(feats, &self.norm1_weight, &self.norm1_bias, 1e-6)?;
        let pre_conv1 = normed.silu()?;
        drop(normed);
        let conv1_out = self
            .conv1
            .forward_with_indices(&pre_conv1, &parent_indices)?; // [N, out*8]
        drop(pre_conv1);
        // Parent index tables are only used by `conv1`; drop them before the
        // child feature/coordinate buffers and child index tables exist.
        drop(parent_indices);
        let (h_c2s, x_c2s) = channel_to_spatial_pair(coords, &conv1_out, feats, subdiv_logits)?;
        drop(conv1_out);
        // Keep only the selected skip features from the residual branch; its
        // duplicate coords/sub_binary are unused.
        let skip_feats = x_c2s.feats;
        drop(x_c2s.coords);
        drop(x_c2s.sub_binary);
        let h_feats = h_c2s.feats;
        let child_coords = h_c2s.coords;
        drop(h_c2s.sub_binary);
        // h = silu(norm2(h)) (non-affine) -> conv2.
        let normed = layer_norm_no_affine(&h_feats, 1e-6)?;
        let pre_conv2 = normed.silu()?;
        drop(normed);
        drop(h_feats);
        let child_indices = SparseConvIndices::new(&child_coords, pre_conv2.device())?;
        let conv2_out = self
            .conv2
            .forward_with_indices(&pre_conv2, &child_indices)?; // [M, out]
        drop(pre_conv2);
        drop(child_indices);
        // skip = repeat_interleave(C2S(x), out // (channels // 8)).
        let repeats = self.out_channels / (self.channels / 8);
        let out = add_repeated_channels(&conv2_out, &skip_feats, repeats)?;
        drop(skip_feats);
        Ok((child_coords, out))
    }

    /// pred_subdiv path: predict the logits from `feats`, then run the
    /// shared body. Returns the raw logits too.
    /// Predicted-subdivision body with cached parent neighbor rows.
    fn forward_with_indices(
        &self,
        coords: &[[i32; 3]],
        feats: &Tensor,
        parent_indices: SparseConvIndices,
    ) -> CandleResult<(Vec<[i32; 3]>, Tensor, Tensor)> {
        let subdiv_logits = match &self.to_subdiv {
            Some(to_subdiv) => to_subdiv.forward(feats)?,
            None => candle_core::bail!(
                "C2S block was loaded without to_subdiv (pred_subdiv = false); \
                 supply guide logits through forward_guided"
            ),
        };
        let (child_coords, out) =
            self.forward_with_logits(coords, feats, &subdiv_logits, parent_indices)?;
        Ok((child_coords, out, subdiv_logits))
    }

    /// Guided path (texture decoder): run the identical block body with
    /// externally supplied raw subdivision logits `[N, 8]` (the shape
    /// decoder's `to_subdiv` output at the same stage; `logits > 0`
    /// binarized inside C2S exactly like the reference `guide_subs`).
    fn forward_guided_with_indices(
        &self,
        coords: &[[i32; 3]],
        feats: &Tensor,
        guide_logits: &Tensor,
        parent_indices: SparseConvIndices,
    ) -> CandleResult<(Vec<[i32; 3]>, Tensor)> {
        self.forward_with_logits(coords, feats, guide_logits, parent_indices)
    }
}

#[derive(Debug)]
enum VaeStageBlock {
    ConvNeXt(ConvNeXtBlock),
    C2S(C2SResBlock),
}

/// Consume the stage's parent `SparseConvIndices` for a C2S block.
///
/// The loader appends C2S last in every stage (it changes the coordinate set
/// to children, so the parent gather tables cannot be reused by later blocks).
/// Taking the tables by value lets the C2S block drop them right after
/// `conv1`, before child feature/coordinate buffers and child tables exist.
/// A layout with blocks after C2S is rejected explicitly instead of silently
/// retaining duplicate parent/child tables.
fn take_c2s_stage_indices(
    stage_indices: &mut Option<SparseConvIndices>,
    block_index: usize,
    block_count: usize,
) -> CandleResult<SparseConvIndices> {
    if block_index + 1 != block_count {
        candle_core::bail!(
            "C2S block at stage position {block_index}/{block_count} is not the last block; \
             parent SparseConvIndices cannot be reused after child coords are created"
        );
    }
    match stage_indices.take() {
        Some(indices) => Ok(indices),
        None => candle_core::bail!(
            "stage indices already consumed before C2S block {block_index}/{block_count}"
        ),
    }
}

/// One captured block output (parity-trace support).
#[derive(Debug, Clone)]
pub struct ShapeVaeBlockTrace {
    /// Stage index.
    pub stage: usize,
    /// Block index within the stage.
    pub block: usize,
    /// Output coordinates (parent coords for ConvNeXt, child coords for C2S).
    pub coords: Vec<[i32; 3]>,
    /// Output features `[N, C]`.
    pub feats: Tensor,
    /// Raw subdivision logits `[N, 8]` for C2S blocks.
    pub subdiv: Option<Tensor>,
}

/// Shape VAE decode output.
#[derive(Debug, Clone)]
pub struct ShapeVaeDecodeOutput {
    /// Final active voxel coordinates (children of the last C2S stage).
    pub coords: Vec<[i32; 3]>,
    /// Decoded 7-channel features `[N, out_channels]` (after
    /// `output_layer`; the dual-grid head splits these).
    pub feats: Tensor,
    /// Raw subdivision logits per C2S stage, in stage order (texture-decoder
    /// `guide_subs` for the texture decode).
    pub subdiv_logits: Vec<Tensor>,
    /// Per-block outputs when the decode was run with tracing enabled.
    pub trace: Vec<ShapeVaeBlockTrace>,
}

/// Sparse shape VAE decoder (`FlexiDualGridVaeDecoder`). Loads the 292
/// `shape_dec.` tensors from a VarBuilder rooted at the stage.
#[derive(Debug)]
pub struct Trellis2ShapeVaeDecoder {
    config: Trellis2ShapeVaeConfig,
    from_latent: Linear,
    output_layer: Linear,
    torso_dtype: DType,
    stages: Vec<Vec<VaeStageBlock>>,
}

impl Trellis2ShapeVaeDecoder {
    /// Load from a VarBuilder rooted at the decoder tensors (canonical
    /// package: `vb.pp("shape_dec")`). Fails if any expected tensor is
    /// missing. Keeps the F32 torso for CPU/reference parity tests; use
    /// [`Self::load_with_torso_dtype`] for the GPU mixed-precision path.
    pub fn load(vb: VarBuilder, config: &Trellis2ShapeVaeConfig) -> CandleResult<Self> {
        Self::load_with_torso_dtype(vb, config, DType::F32)
    }

    /// Load with an explicit torso compute dtype (`F32` or `F16`).
    ///
    /// Mirrors the reference `SparseUnetVaeDecoder`: `from_latent` and
    /// `output_layer` are always F32, norms load F32 and compute F32
    /// internally, while the ConvNeXt/C2S blocks load their Linears in
    /// `torso_dtype` and run their activations in that dtype (`F16` on
    /// official GPU inference).
    pub fn load_with_torso_dtype(
        vb: VarBuilder,
        config: &Trellis2ShapeVaeConfig,
        torso_dtype: DType,
    ) -> CandleResult<Self> {
        if !matches!(torso_dtype, DType::F32 | DType::F16) {
            candle_core::bail!("VAE torso dtype must be F32 or F16, got {torso_dtype:?}");
        }
        if config.model_channels.len() != config.num_blocks.len() {
            candle_core::bail!(
                "VAE config model_channels ({}) and num_blocks ({}) lengths differ",
                config.model_channels.len(),
                config.num_blocks.len()
            );
        }
        let head_vb = vb.clone().set_dtype(DType::F32);
        let block_vb = vb.clone().set_dtype(torso_dtype);
        let profile = std::env::var_os("LUX3D_STAGE_TIME").is_some();
        let mut load_mark = std::time::Instant::now();
        let from_latent = linear(
            head_vb.pp("from_latent"),
            config.latent_channels,
            config.model_channels[0],
            true,
        )?;
        let output_layer = linear(
            head_vb.pp("output_layer"),
            *config.model_channels.last().expect("non-empty channels"),
            config.out_channels,
            true,
        )?;
        if profile {
            eprintln!(
                "[stage] trellis2 shape vae load head: {:.2}s",
                load_mark.elapsed().as_secs_f64()
            );
            load_mark = std::time::Instant::now();
        }
        let mut stages = Vec::with_capacity(config.num_blocks.len());
        for (stage, &count) in config.num_blocks.iter().enumerate() {
            let channels = config.stage_in_channels(stage);
            let mut blocks = Vec::with_capacity(count + 1);
            for block in 0..count {
                blocks.push(VaeStageBlock::ConvNeXt(ConvNeXtBlock::load(
                    block_vb
                        .pp("blocks")
                        .pp(stage.to_string())
                        .pp(block.to_string()),
                    channels,
                    config.mlp_ratio,
                )?));
            }
            if config.stage_has_c2s(stage) {
                let out_channels = config.model_channels[stage + 1];
                blocks.push(VaeStageBlock::C2S(C2SResBlock::load(
                    block_vb
                        .pp("blocks")
                        .pp(stage.to_string())
                        .pp(count.to_string()),
                    channels,
                    out_channels,
                    config.pred_subdiv,
                )?));
            }
            super::drain_upload_staging(vb.device())?;
            stages.push(blocks);
            if profile {
                eprintln!(
                    "[stage] trellis2 shape vae load stage {stage}: {:.2}s",
                    load_mark.elapsed().as_secs_f64()
                );
                load_mark = std::time::Instant::now();
            }
        }
        Ok(Self {
            config: config.clone(),
            from_latent,
            output_layer,
            torso_dtype,
            stages,
        })
    }

    pub fn config(&self) -> &Trellis2ShapeVaeConfig {
        &self.config
    }

    /// Decode latent features on the given coordinates.
    ///
    /// `coords`: `[N]` active voxel coords; `latent`: `[N, latent_channels]`
    /// F32 (the de-normalized shape SLAT). `collect_trace` captures every
    /// block output for parity tests (memory-heavy; off in production).
    pub fn decode(
        &self,
        coords: &[[i32; 3]],
        latent: &Tensor,
        collect_trace: bool,
    ) -> CandleResult<ShapeVaeDecodeOutput> {
        self.decode_inner(coords, latent, None, collect_trace)
    }

    /// Guided decode (texture decoder, `pred_subdiv = false`): identical
    /// block walk, but each C2S stage consumes the raw subdivision logits
    /// captured from the shape decoder at the same stage (`guide_subs`,
    /// stage order, one `[N_parents_stage, 8]` F32 tensor each — rows
    /// aligned with the stage's parent coords). The reference passes them
    /// as `guide_subs` to `SparseUnetVaeDecoder.forward`
    /// (`sparse_unet_vae.py:495`).
    pub fn decode_with_guides(
        &self,
        coords: &[[i32; 3]],
        latent: &Tensor,
        guide_subs: &[Tensor],
        collect_trace: bool,
    ) -> CandleResult<ShapeVaeDecodeOutput> {
        if guide_subs.len() != self.config.c2s_stage_count() {
            candle_core::bail!(
                "guide_subs must carry one logits tensor per C2S stage ({}), got {}",
                self.config.c2s_stage_count(),
                guide_subs.len()
            );
        }
        self.decode_inner(coords, latent, Some(guide_subs), collect_trace)
    }

    fn decode_inner(
        &self,
        coords: &[[i32; 3]],
        latent: &Tensor,
        guide_subs: Option<&[Tensor]>,
        collect_trace: bool,
    ) -> CandleResult<ShapeVaeDecodeOutput> {
        let rows = latent.dim(0)?;
        if rows != coords.len() {
            candle_core::bail!(
                "VAE decode coords/latent mismatch: {} coords vs {rows} rows",
                coords.len()
            );
        }
        let mut subdiv_logits = Vec::new();
        let mut guide_index = 0usize;
        let mut trace = Vec::new();
        let h0 = self.from_latent.forward(latent)?;
        let mut h = if h0.dtype() == self.torso_dtype {
            h0
        } else {
            let cast = h0.to_dtype(self.torso_dtype)?;
            drop(h0);
            cast
        };
        let mut coords = coords.to_vec();
        let profile = std::env::var_os("LUX3D_STAGE_TIME").is_some();
        let mut mark = std::time::Instant::now();
        for (stage, blocks) in self.stages.iter().enumerate() {
            // Every block until the C2S up-block runs on the same coords, so
            // build the 27 neighbor row sets once for the whole stage.
            // The final stage has no blocks (only the norm/output layer), so
            // skip its indices: for 2M voxels the unused 27-offset tables
            // alone cost the stage ~20 s and ~450 MB.
            if blocks.is_empty() {
                if profile {
                    eprintln!(
                        "[stage] trellis2 shape vae stage {stage}: {:.2}s ({} voxels, 0 blocks)",
                        mark.elapsed().as_secs_f64(),
                        coords.len()
                    );
                    mark = std::time::Instant::now();
                }
                continue;
            }
            let mut stage_indices = Some(SparseConvIndices::new(&coords, h.device())?);
            for (block_index, block) in blocks.iter().enumerate() {
                let block_mark = std::time::Instant::now();
                let subdiv;
                let kind;
                match block {
                    VaeStageBlock::ConvNeXt(conv_next) => {
                        let indices = match stage_indices.as_ref() {
                            Some(indices) => indices,
                            None => candle_core::bail!(
                                "ConvNeXt block {block_index} in stage {stage} follows a C2S block; \
                                 parent SparseConvIndices were already consumed"
                            ),
                        };
                        h = conv_next.forward_with_indices(&h, indices)?;
                        subdiv = None;
                        kind = "convnext";
                    }
                    VaeStageBlock::C2S(c2s) => {
                        kind = "c2s";
                        let guided = guide_subs.map(|guides| {
                            let logits = &guides[guide_index];
                            guide_index += 1;
                            logits.clone()
                        });
                        let parent_indices =
                            take_c2s_stage_indices(&mut stage_indices, block_index, blocks.len())?;
                        match guided {
                            Some(logits) => {
                                let (child_coords, child_feats) = c2s.forward_guided_with_indices(
                                    &coords,
                                    &h,
                                    &logits,
                                    parent_indices,
                                )?;
                                subdiv_logits.push(logits.clone());
                                coords = child_coords;
                                h = child_feats;
                                subdiv = Some(logits);
                            }
                            None => {
                                let (child_coords, child_feats, sub) =
                                    c2s.forward_with_indices(&coords, &h, parent_indices)?;
                                subdiv_logits.push(sub.clone());
                                coords = child_coords;
                                h = child_feats;
                                subdiv = Some(sub);
                            }
                        }
                    }
                }
                if profile {
                    eprintln!(
                        "[stage] trellis2 shape vae stage {stage} block {block_index} ({kind}): {:.2}s ({} voxels)",
                        block_mark.elapsed().as_secs_f64(),
                        coords.len()
                    );
                }
                if collect_trace {
                    trace.push(ShapeVaeBlockTrace {
                        stage,
                        block: block_index,
                        coords: coords.clone(),
                        feats: h.clone(),
                        subdiv: subdiv.clone(),
                    });
                }
            }
            if profile {
                eprintln!(
                    "[stage] trellis2 shape vae stage {stage}: {:.2}s ({} voxels, {} blocks)",
                    mark.elapsed().as_secs_f64(),
                    coords.len(),
                    blocks.len()
                );
                mark = std::time::Instant::now();
            }
        }
        // Reference decoder casts back to the input dtype before the F32
        // final non-affine F.layer_norm (eps 1e-5) and output_layer.
        let h_final = if h.dtype() == latent.dtype() {
            h
        } else {
            let cast = h.to_dtype(latent.dtype())?;
            drop(h);
            cast
        };
        let feats = final_output_layer_forward(h_final, &self.output_layer)?;
        Ok(ShapeVaeDecodeOutput {
            coords,
            feats,
            subdiv_logits,
            trace,
        })
    }

    /// Reference `SparseUnetVaeDecoder.upsample(x, upsample_times)`
    /// (`sparse_unet_vae.py:509`): run `from_latent` and the stages
    /// `0..upsample_times` exactly like [`Self::decode`] (the same
    /// ConvNeXt/C2S block objects and forward calls), then return the
    /// coordinate rows the moment stage `upsample_times` is reached — its
    /// blocks (and the final norm/output layer) are never run.
    ///
    /// For the shape checkpoint (`upsample_times = 4`, 5 stages) this yields
    /// the children of the stage-3 C2S block: the active coords on the
    /// `resolution` grid (32^3 parents -> 512 grid after four doublings).
    /// The returned rows are grouped by parent in parent order, children
    /// ascending in `subidx = dx + 2*dy + 4*dz` — the C2S row order.
    ///
    /// `coords`: `[N]` parent coords; `latent`: `[N, latent_channels]` F32
    /// (the de-normalized shape SLAT, identical layout to [`Self::decode`]).
    /// The batch dim the reference keeps in `h.coords` is dropped here.
    pub fn upsample_coords(
        &self,
        coords: &[[i32; 3]],
        latent: &Tensor,
        upsample_times: usize,
    ) -> CandleResult<Vec<[i32; 3]>> {
        let rows = latent.dim(0)?;
        if rows != coords.len() {
            candle_core::bail!(
                "VAE upsample coords/latent mismatch: {} coords vs {rows} rows",
                coords.len()
            );
        }
        if upsample_times >= self.stages.len() {
            candle_core::bail!(
                "upsample_times {upsample_times} must be below the stage count {} \
                 (the reference returns `h.coords` when stage `upsample_times` is reached)",
                self.stages.len()
            );
        }
        let h0 = self.from_latent.forward(latent)?;
        let mut h = if h0.dtype() == self.torso_dtype {
            h0
        } else {
            let cast = h0.to_dtype(self.torso_dtype)?;
            drop(h0);
            cast
        };
        let mut coords = coords.to_vec();
        for (stage, blocks) in self.stages.iter().enumerate() {
            if stage == upsample_times {
                return Ok(coords);
            }
            let mut stage_indices = Some(SparseConvIndices::new(&coords, h.device())?);
            for (block_index, block) in blocks.iter().enumerate() {
                match block {
                    VaeStageBlock::ConvNeXt(conv_next) => {
                        let indices = match stage_indices.as_ref() {
                            Some(indices) => indices,
                            None => candle_core::bail!(
                                "ConvNeXt block {block_index} in stage {stage} follows a C2S block; \
                                 parent SparseConvIndices were already consumed"
                            ),
                        };
                        h = conv_next.forward_with_indices(&h, indices)?;
                    }
                    VaeStageBlock::C2S(c2s) => {
                        let parent_indices =
                            take_c2s_stage_indices(&mut stage_indices, block_index, blocks.len())?;
                        let (child_coords, child_feats, _subdiv) =
                            c2s.forward_with_indices(&coords, &h, parent_indices)?;
                        coords = child_coords;
                        h = child_feats;
                    }
                }
            }
        }
        unreachable!("upsample_times < stages.len() returns inside the loop");
    }
}

/// Numerically safe logistic sigmoid (F32).
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Split the decoded 7-channel features into the dual-grid head fields
/// (`FlexiDualGridVaeDecoder.forward` inference branch):
/// `dual = (1 + 2 * margin) * sigmoid(feats[0:3]) - margin`,
/// `intersected = feats[3:6] > 0`, `split_weight = softplus(feats[6])`.
///
/// Computed on the host in f32 (the arrays feed the mesh extractor, which is
/// host-side; `feats` may live on any device).
pub fn dual_grid_fields(feats: &Tensor, voxel_margin: f32) -> CandleResult<DualGridFields> {
    let (rows, channels) = feats.dims2()?;
    if channels != 7 {
        candle_core::bail!("dual-grid head expects 7 decoded channels, got {channels}");
    }
    let values = feats
        .to_device(&candle_core::Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let scale = 1.0 + 2.0 * voxel_margin;
    let mut dual = Vec::with_capacity(rows);
    let mut intersected = Vec::with_capacity(rows);
    let mut split_weight = Vec::with_capacity(rows);
    for row in 0..rows {
        let base = row * 7;
        dual.push([
            scale * sigmoid(values[base]) - voxel_margin,
            scale * sigmoid(values[base + 1]) - voxel_margin,
            scale * sigmoid(values[base + 2]) - voxel_margin,
        ]);
        intersected.push([
            values[base + 3] > 0.0,
            values[base + 4] > 0.0,
            values[base + 5] > 0.0,
        ]);
        split_weight.push(super::trellis2_mesh::softplus_stable(values[base + 6]));
    }
    Ok(DualGridFields {
        dual,
        intersected,
        split_weight,
    })
}

/// One-shot shape decode -> mesh: decode the latent, split the head fields
/// and run the flexible dual-grid extraction.
pub fn decode_shape_mesh(
    decoder: &Trellis2ShapeVaeDecoder,
    coords: &[[i32; 3]],
    latent: &Tensor,
    resolution: usize,
    voxel_margin: f32,
) -> CandleResult<(ShapeVaeDecodeOutput, DualGridMesh)> {
    let profile = std::env::var_os("LUX3D_STAGE_TIME").is_some();
    let mut mark = std::time::Instant::now();
    let decoded = decoder.decode(coords, latent, false)?;
    if profile {
        eprintln!(
            "[stage] trellis2 shape vae decode: {:.2}s ({} voxels)",
            mark.elapsed().as_secs_f64(),
            decoded.coords.len()
        );
        mark = std::time::Instant::now();
    }
    let fields = dual_grid_fields(&decoded.feats, voxel_margin)?;
    if profile {
        eprintln!(
            "[stage] trellis2 shape vae fields: {:.2}s",
            mark.elapsed().as_secs_f64()
        );
        mark = std::time::Instant::now();
    }
    let mesh = flexible_dual_grid_to_mesh(
        &decoded.coords,
        &fields.dual,
        &fields.intersected,
        &fields.split_weight,
        [resolution, resolution, resolution],
        [[-0.5_f32; 3], [0.5_f32; 3]],
    );
    if profile {
        eprintln!(
            "[stage] trellis2 shape vae extract: {:.2}s",
            mark.elapsed().as_secs_f64()
        );
    }
    Ok((decoded, mesh))
}
