//! Independent chunk-parity tests for the TRELLIS.2 memory-fit changes.
//!
//! Synthetic, deterministic, small-shape tensors only (no real weights).
//! Every scenario runs in a fresh child process of this test binary. The
//! runtime chunk budgets are re-read per call (`LUX3D_TRELLIS2_FFN_BYTES`,
//! `LUX3D_TRELLIS2_ROW_CHUNK_ELEMS`, `LUX3D_TRELLIS2_SPARSE_CHUNK_ELEMS`,
//! `LUX3D_TRELLIS2_DINO_ATTN_CHUNK`); only the pre-existing
//! `LUX3D_TRELLIS2_ATTN_CHUNK` stays `OnceLock`-cached, so fresh child
//! processes keep every scenario isolated. Run sequentially:
//!
//! ```text
//! cargo test --release -p lux3d-core --test trellis2_chunk_parity -- \
//!     --nocapture --test-threads 1
//! ```
//!
//! CPU-reachable parity cases (DINO head chunking, sparse-conv row chunking,
//! tiny VAE decode with chunked sparse conv + fused repeated-channel residual)
//! run unconditionally. The FFN / LayerNorm / QkRmsNorm / RoPE row-chunk code
//! paths are GPU-only in production (`is_gpu_device` keeps the existing CPU
//! single-pass behavior), so those cases additionally require a GPU build
//! (`--features cuda` or `vulkan`) on a GPU host and are gated by
//! `LUX3D_TRELLIS2_RUN_CHUNK_PARITY_GPU=1`; they skip cleanly otherwise.
//!
//! Row-local operations (RoPE, QkRmsNorm rows) must be bit-identical; GEMM
//! paths (DINO attention, FFN, dense block, sparse conv, VAE decode) must stay
//! within `1e-5` absolute/relative and record max diffs.

use std::collections::HashMap;
use std::process::Command;

use candle_core::{DType, Device, Tensor};
use lux3d_core::runtime::{
    SparseConv3d, Trellis2DenseBlock, Trellis2Dino, Trellis2DinoConfig, Trellis2FeedForward,
    Trellis2QkRmsNorm, Trellis2Rope3d, Trellis2ShapeVaeConfig, Trellis2ShapeVaeDecoder,
};

const CLEARED_ENVS: [&str; 5] = [
    "LUX3D_TRELLIS2_DINO_ATTN_CHUNK",
    "LUX3D_TRELLIS2_FFN_BYTES",
    "LUX3D_TRELLIS2_ROW_CHUNK_ELEMS",
    "LUX3D_TRELLIS2_SPARSE_CHUNK_ELEMS",
    "LUX3D_TRELLIS2_ATTN_CHUNK",
];

const SMALL_CHUNK: &str = "1";
const HUGE_BUDGET: &str = "4294967296"; // 4 GiB budget: one chunk for these shapes.

// ---------------------------------------------------------------------------
// Child-process result protocol
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct ParsedTensor {
    shape: Vec<usize>,
    dtype: String,
    values: Vec<f32>,
}

enum ChildOutcome {
    Skipped(String),
    Tensor(ParsedTensor),
}

fn parse_result_line(rest: &str) -> ParsedTensor {
    let mut shape = None;
    let mut dtype = None;
    let mut bits = None;
    for token in rest.split_whitespace() {
        if let Some(value) = token.strip_prefix("shape=") {
            shape = Some(
                value
                    .split('x')
                    .filter(|part| !part.is_empty())
                    .map(|part| part.parse::<usize>().expect("shape dim"))
                    .collect::<Vec<_>>(),
            );
        } else if let Some(value) = token.strip_prefix("dtype=") {
            dtype = Some(value.to_string());
        } else if let Some(value) = token.strip_prefix("bits=") {
            bits = Some(
                value
                    .split(',')
                    .filter(|part| !part.is_empty())
                    .map(|part| {
                        u32::from_str_radix(part, 16).expect("f32 bits hex")
                    })
                    .map(f32::from_bits)
                    .collect::<Vec<_>>(),
            );
        }
    }
    ParsedTensor {
        shape: shape.expect("PARITY_RESULT shape"),
        dtype: dtype.expect("PARITY_RESULT dtype"),
        values: bits.expect("PARITY_RESULT bits"),
    }
}

fn emit_tensor(t: &Tensor) {
    let dtype = t.dtype();
    let shape = t
        .dims()
        .iter()
        .map(|dim| dim.to_string())
        .collect::<Vec<_>>()
        .join("x");
    let values = t
        .to_device(&Device::Cpu)
        .and_then(|t| t.to_dtype(DType::F32))
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .expect("tensor to flat f32");
    let bits = values
        .iter()
        .map(|value| format!("{:08x}", value.to_bits()))
        .collect::<Vec<_>>()
        .join(",");
    println!("PARITY_RESULT shape={shape} dtype={dtype:?} bits={bits}");
}

fn run_child(scenario: &str, envs: &[(&str, &str)]) -> ChildOutcome {
    let exe = std::env::current_exe().expect("current test executable");
    let mut command = Command::new(exe);
    command.args([
        "--exact",
        "chunk_parity_child_runner",
        "--nocapture",
        "--test-threads",
        "1",
    ]);
    for key in CLEARED_ENVS {
        command.env_remove(key);
    }
    command.env("LUX3D_CHUNK_PARITY_CHILD", scenario);
    for (key, value) in envs {
        command.env(key, value);
    }
    let output = command
        .output()
        .unwrap_or_else(|error| panic!("failed to spawn child scenario `{scenario}`: {error}"));
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    if !output.status.success() {
        panic!(
            "child scenario `{scenario}` failed with status {:?}\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
            output.status.code()
        );
    }
    let mut result = None;
    let mut skipped = None;
    for line in stdout.lines() {
        // The libtest harness may prefix the captured print on the same line
        // (`test chunk_parity_child_runner ... PARITY_RESULT ...`).
        if let Some(pos) = line.find("PARITY_RESULT ") {
            result = Some(parse_result_line(&line[pos + "PARITY_RESULT ".len()..]));
        } else if let Some(pos) = line.find("PARITY_SKIP ") {
            skipped = Some(line[pos + "PARITY_SKIP ".len()..].trim().to_string());
        }
    }
    if let Some(reason) = skipped {
        assert!(
            result.is_none(),
            "child scenario `{scenario}` printed both skip and result"
        );
        return ChildOutcome::Skipped(reason);
    }
    match result {
        Some(parsed) => ChildOutcome::Tensor(parsed),
        None => panic!(
            "child scenario `{scenario}` produced no PARITY_RESULT/PARITY_SKIP\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}"
        ),
    }
}

fn run_pair(
    label: &str,
    scenario_a: &str,
    env_a: &[(&str, &str)],
    scenario_b: &str,
    env_b: &[(&str, &str)],
) -> Option<(ParsedTensor, ParsedTensor)> {
    let a = match run_child(scenario_a, env_a) {
        ChildOutcome::Skipped(reason) => {
            eprintln!("SKIP: {label}: {reason}");
            return None;
        }
        ChildOutcome::Tensor(tensor) => tensor,
    };
    let b = match run_child(scenario_b, env_b) {
        ChildOutcome::Skipped(reason) => {
            eprintln!("SKIP: {label}: {reason}");
            return None;
        }
        ChildOutcome::Tensor(tensor) => tensor,
    };
    Some((a, b))
}

fn assert_same_layout(label: &str, a: &ParsedTensor, b: &ParsedTensor) {
    assert_eq!(a.shape, b.shape, "{label}: output shape changed");
    assert_eq!(a.dtype, b.dtype, "{label}: output dtype changed");
    assert_eq!(a.values.len(), b.values.len(), "{label}: value count changed");
}

fn assert_exact(label: &str, a: &ParsedTensor, b: &ParsedTensor) {
    assert_same_layout(label, a, b);
    let bit_identical = a
        .values
        .iter()
        .zip(b.values.iter())
        .all(|(x, y)| x.to_bits() == y.to_bits());
    let max_abs = a
        .values
        .iter()
        .zip(b.values.iter())
        .map(|(x, y)| (*x as f64 - *y as f64).abs())
        .fold(0.0_f64, f64::max);
    println!(
        "{label}: shape={:?} dtype={} values={} bit_identical={bit_identical} max_abs={max_abs:.3e}",
        a.shape,
        a.dtype,
        a.values.len()
    );
    assert!(
        bit_identical,
        "{label}: row-local op must be bit-identical (max_abs={max_abs:.3e})"
    );
}

fn assert_close(label: &str, a: &ParsedTensor, b: &ParsedTensor, tolerance: f64) {
    assert_same_layout(label, a, b);
    let bit_identical = a
        .values
        .iter()
        .zip(b.values.iter())
        .all(|(x, y)| x.to_bits() == y.to_bits());
    let mut max_abs = 0.0_f64;
    let mut max_abs_b = 0.0_f64;
    for (&x, &y) in a.values.iter().zip(b.values.iter()) {
        assert!(x.is_finite(), "{label}: non-finite value in chunked output");
        assert!(y.is_finite(), "{label}: non-finite value in reference output");
        let diff = (x as f64 - y as f64).abs();
        max_abs = max_abs.max(diff);
        max_abs_b = max_abs_b.max(y.abs() as f64);
    }
    let rel = if max_abs_b > 0.0 {
        max_abs / max_abs_b
    } else {
        max_abs
    };
    println!(
        "{label}: shape={:?} dtype={} values={} bit_identical={bit_identical} max_abs={max_abs:.3e} rel_vs_max={rel:.3e} tolerance={tolerance:.3e}",
        a.shape,
        a.dtype,
        a.values.len()
    );
    assert!(
        max_abs <= tolerance && rel <= tolerance,
        "{label}: parity exceeded tolerance {tolerance:.3e}: max_abs={max_abs:.3e}, rel_vs_max={rel:.3e}"
    );
}

// ---------------------------------------------------------------------------
// Deterministic synthetic tensor / model fixtures
// ---------------------------------------------------------------------------

fn pattern_value(i: usize, seed: usize) -> f32 {
    (((i * 7 + seed * 3) % 23) as f32 - 11.0) * 0.05
}

fn pattern_tensor(shape: &[usize], seed: usize, device: &Device) -> Tensor {
    let len: usize = shape.iter().product();
    let values: Vec<f32> = (0..len).map(|i| pattern_value(i, seed)).collect();
    Tensor::from_vec(values, shape.to_vec(), device).expect("pattern tensor")
}

fn const_tensor(shape: &[usize], value: f32, device: &Device) -> Tensor {
    let len: usize = shape.iter().product();
    Tensor::from_vec(vec![value; len], shape.to_vec(), device).expect("const tensor")
}

fn alternating_bias(size: usize, device: &Device) -> Tensor {
    let values: Vec<f32> = (0..size)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    Tensor::from_vec(values, (size,), device).expect("alternating bias")
}

fn tensor_map(
    entries: Vec<(String, Tensor)>,
    device: &Device,
) -> candle_nn::VarBuilder<'static> {
    let map: HashMap<String, Tensor> = entries.into_iter().collect();
    candle_nn::VarBuilder::from_tensors(map, DType::F32, device)
}

fn entry(map: &mut Vec<(String, Tensor)>, name: &str, tensor: Tensor) {
    map.push((name.to_string(), tensor));
}

fn gpu_device() -> Result<Device, String> {
    let preferred = std::env::var("LUX3D_CHUNK_PARITY_DEVICE").ok();
    if preferred.as_deref() != Some("vulkan") {
        #[cfg(feature = "cuda")]
        {
            if let Ok(device) = Device::new_cuda(0) {
                return Ok(device);
            }
        }
    }
    if preferred.as_deref() != Some("cuda") {
        #[cfg(feature = "vulkan")]
        {
            if let Ok(device) = Device::new_vulkan(0) {
                return Ok(device);
            }
        }
    }
    Err(
        "no CUDA/Vulkan device available (compile with --features cuda or vulkan and run on a GPU host)"
            .to_string(),
    )
}

fn require_env(name: &str) -> String {
    std::env::var(name)
        .unwrap_or_else(|_| panic!("missing test override env {name} (expected the parent test to set it)"))
}

fn scenario_dino(device: &Device) -> Tensor {
    // Use a 46x46 patch grid (92x92 pixels, patch 2) so the sequence is
    // 1 CLS + 2 registers + 46^2 = 2119 tokens, crossing the DINO
    // `DINO_ATTN_CHUNK_MIN_SEQ = 2048` gate and exercising the head-chunked
    // path on CPU. Four heads with the default two heads per chunk split into
    // two chunks (a two-head fixture would hit the full-head single-shot path).
    const PATCH: usize = 2;
    const GRID: usize = 46;
    const RES: usize = PATCH * GRID;
    const PATCHES: usize = GRID * GRID;
    let config = Trellis2DinoConfig {
        hidden_size: 16,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        intermediate_size: 32,
        patch_size: PATCH,
        num_register_tokens: 2,
        layer_norm_eps: 1e-5,
        rope_theta: 100.0,
    };
    let hidden = config.hidden_size;
    let heads = config.num_attention_heads;
    let head_dim = config.head_dim();
    let inter = config.intermediate_size;
    let registers = config.num_register_tokens;
    let mut entries = Vec::new();
    entry(
        &mut entries,
        "embeddings.cls_token",
        pattern_tensor(&[1, 1, hidden], 1, device),
    );
    entry(
        &mut entries,
        "embeddings.register_tokens",
        pattern_tensor(&[1, registers, hidden], 2, device),
    );
    entry(
        &mut entries,
        "embeddings.patch_embeddings.weight",
        pattern_tensor(&[hidden, 3, PATCH, PATCH], 3, device),
    );
    entry(
        &mut entries,
        "embeddings.patch_embeddings.bias",
        const_tensor(&[hidden], 0.01, device),
    );
    entry(
        &mut entries,
        "layer.0.norm1.weight",
        const_tensor(&[hidden], 1.0, device),
    );
    entry(
        &mut entries,
        "layer.0.norm1.bias",
        const_tensor(&[hidden], 0.0, device),
    );
    entry(
        &mut entries,
        "layer.0.attention.q_proj.weight",
        pattern_tensor(&[hidden, hidden], 4, device),
    );
    entry(
        &mut entries,
        "layer.0.attention.q_proj.bias",
        const_tensor(&[hidden], 0.01, device),
    );
    entry(
        &mut entries,
        "layer.0.attention.k_proj.weight",
        pattern_tensor(&[hidden, hidden], 5, device),
    );
    entry(
        &mut entries,
        "layer.0.attention.v_proj.weight",
        pattern_tensor(&[hidden, hidden], 6, device),
    );
    entry(
        &mut entries,
        "layer.0.attention.v_proj.bias",
        const_tensor(&[hidden], 0.0, device),
    );
    entry(
        &mut entries,
        "layer.0.attention.o_proj.weight",
        pattern_tensor(&[hidden, hidden], 7, device),
    );
    entry(
        &mut entries,
        "layer.0.attention.o_proj.bias",
        const_tensor(&[hidden], 0.0, device),
    );
    entry(
        &mut entries,
        "layer.0.layer_scale1.lambda1",
        const_tensor(&[hidden], 1.0, device),
    );
    entry(
        &mut entries,
        "layer.0.norm2.weight",
        const_tensor(&[hidden], 1.0, device),
    );
    entry(
        &mut entries,
        "layer.0.norm2.bias",
        const_tensor(&[hidden], 0.0, device),
    );
    entry(
        &mut entries,
        "layer.0.mlp.up_proj.weight",
        pattern_tensor(&[inter, hidden], 8, device),
    );
    entry(
        &mut entries,
        "layer.0.mlp.up_proj.bias",
        const_tensor(&[inter], 0.0, device),
    );
    entry(
        &mut entries,
        "layer.0.mlp.down_proj.weight",
        pattern_tensor(&[hidden, inter], 9, device),
    );
    entry(
        &mut entries,
        "layer.0.mlp.down_proj.bias",
        const_tensor(&[hidden], 0.0, device),
    );
    entry(
        &mut entries,
        "layer.0.layer_scale2.lambda1",
        const_tensor(&[hidden], 1.0, device),
    );
    let dino = Trellis2Dino::load(tensor_map(entries, device), &config).expect("tiny dino load");
    // 46x46 patch grid: 1 CLS + 2 registers + 2116 patch tokens = 2119 tokens.
    let pixel_values = pattern_tensor(&[1, 3, RES, RES], 20, device);
    let out = dino.forward(&pixel_values).expect("tiny dino forward");
    assert_eq!(out.dims(), &[1, 1 + registers + PATCHES, hidden]);
    assert_eq!(out.dtype(), DType::F32);
    let _ = (heads, head_dim);
    out
}

fn scenario_dino_large(device: &Device) -> Tensor {
    // Real DINOv3 attention geometry: 16 heads x 64 head_dim, sequence 4101
    // (1 CLS + 4 registers + 64x64 patches with patch_size 1) at hidden 1024.
    // This reproduces the 1024-conditioning full scores shape on GPU. The MLP
    // width is reduced to keep the synthetic fixture small.
    const HIDDEN: usize = 1024;
    const HEADS: usize = 16;
    const HEAD_DIM: usize = 64;
    const INTER: usize = 64;
    const PATCH: usize = 1;
    const GRID: usize = 64;
    const RES: usize = PATCH * GRID;
    const REGISTERS: usize = 4;
    let config = Trellis2DinoConfig {
        hidden_size: HIDDEN,
        num_hidden_layers: 1,
        num_attention_heads: HEADS,
        intermediate_size: INTER,
        patch_size: PATCH,
        num_register_tokens: REGISTERS,
        layer_norm_eps: 1e-5,
        rope_theta: 100.0,
    };
    let mut entries = Vec::new();
    entry(
        &mut entries,
        "embeddings.cls_token",
        pattern_tensor(&[1, 1, HIDDEN], 1, device),
    );
    entry(
        &mut entries,
        "embeddings.register_tokens",
        pattern_tensor(&[1, REGISTERS, HIDDEN], 2, device),
    );
    entry(
        &mut entries,
        "embeddings.patch_embeddings.weight",
        pattern_tensor(&[HIDDEN, 3, PATCH, PATCH], 3, device),
    );
    entry(
        &mut entries,
        "embeddings.patch_embeddings.bias",
        const_tensor(&[HIDDEN], 0.01, device),
    );
    entry(
        &mut entries,
        "layer.0.norm1.weight",
        const_tensor(&[HIDDEN], 1.0, device),
    );
    entry(
        &mut entries,
        "layer.0.norm1.bias",
        const_tensor(&[HIDDEN], 0.0, device),
    );
    entry(
        &mut entries,
        "layer.0.attention.q_proj.weight",
        pattern_tensor(&[HIDDEN, HIDDEN], 4, device),
    );
    entry(
        &mut entries,
        "layer.0.attention.q_proj.bias",
        const_tensor(&[HIDDEN], 0.01, device),
    );
    entry(
        &mut entries,
        "layer.0.attention.k_proj.weight",
        pattern_tensor(&[HIDDEN, HIDDEN], 5, device),
    );
    entry(
        &mut entries,
        "layer.0.attention.v_proj.weight",
        pattern_tensor(&[HIDDEN, HIDDEN], 6, device),
    );
    entry(
        &mut entries,
        "layer.0.attention.v_proj.bias",
        const_tensor(&[HIDDEN], 0.0, device),
    );
    entry(
        &mut entries,
        "layer.0.attention.o_proj.weight",
        pattern_tensor(&[HIDDEN, HIDDEN], 7, device),
    );
    entry(
        &mut entries,
        "layer.0.attention.o_proj.bias",
        const_tensor(&[HIDDEN], 0.0, device),
    );
    entry(
        &mut entries,
        "layer.0.layer_scale1.lambda1",
        const_tensor(&[HIDDEN], 1.0, device),
    );
    entry(
        &mut entries,
        "layer.0.norm2.weight",
        const_tensor(&[HIDDEN], 1.0, device),
    );
    entry(
        &mut entries,
        "layer.0.norm2.bias",
        const_tensor(&[HIDDEN], 0.0, device),
    );
    entry(
        &mut entries,
        "layer.0.mlp.up_proj.weight",
        pattern_tensor(&[INTER, HIDDEN], 8, device),
    );
    entry(
        &mut entries,
        "layer.0.mlp.up_proj.bias",
        const_tensor(&[INTER], 0.0, device),
    );
    entry(
        &mut entries,
        "layer.0.mlp.down_proj.weight",
        pattern_tensor(&[HIDDEN, INTER], 9, device),
    );
    entry(
        &mut entries,
        "layer.0.mlp.down_proj.bias",
        const_tensor(&[HIDDEN], 0.0, device),
    );
    entry(
        &mut entries,
        "layer.0.layer_scale2.lambda1",
        const_tensor(&[HIDDEN], 1.0, device),
    );
    let dino = Trellis2Dino::load(tensor_map(entries, device), &config).expect("large dino load");
    let pixel_values = pattern_tensor(&[1, 3, RES, RES], 20, device);
    let out = dino.forward(&pixel_values).expect("large dino forward");
    assert_eq!(out.dims(), &[1, 1 + REGISTERS + GRID * GRID, HIDDEN]);
    assert_eq!(out.dtype(), DType::F32);
    let _ = (HEADS, HEAD_DIM);
    out
}

fn scenario_ffn(device: &Device) -> Tensor {
    const CHANNELS: usize = 12;
    const HIDDEN: usize = 24;
    let mut entries = Vec::new();
    entry(
        &mut entries,
        "mlp.0.weight",
        pattern_tensor(&[HIDDEN, CHANNELS], 1, device),
    );
    entry(
        &mut entries,
        "mlp.0.bias",
        const_tensor(&[HIDDEN], 0.01, device),
    );
    entry(
        &mut entries,
        "mlp.2.weight",
        pattern_tensor(&[CHANNELS, HIDDEN], 2, device),
    );
    entry(
        &mut entries,
        "mlp.2.bias",
        const_tensor(&[CHANNELS], -0.01, device),
    );
    let ffn = Trellis2FeedForward::load(tensor_map(entries, device), CHANNELS, HIDDEN)
        .expect("ffn load");
    let xs = pattern_tensor(&[2, 5, CHANNELS], 3, device);
    let out = ffn.forward(&xs).expect("ffn forward");
    assert_eq!(out.dims(), &[2, 5, CHANNELS]);
    out
}

fn scenario_qk_norm(device: &Device) -> Tensor {
    const HEADS: usize = 2;
    const HEAD_DIM: usize = 8;
    let mut entries = Vec::new();
    entry(
        &mut entries,
        "gamma",
        pattern_tensor(&[HEADS, HEAD_DIM], 4, device),
    );
    let norm = Trellis2QkRmsNorm::load(tensor_map(entries, device), HEADS, HEAD_DIM)
        .expect("qk rms norm load");
    let xs = pattern_tensor(&[1, 5, HEADS, HEAD_DIM], 5, device);
    let out = norm.forward(&xs).expect("qk rms norm forward");
    assert_eq!(out.dims(), &[1, 5, HEADS, HEAD_DIM]);
    out
}

fn scenario_rope(device: &Device) -> Tensor {
    const TOKENS: usize = 5;
    const HEADS: usize = 2;
    const HEAD_DIM: usize = 8;
    let rope = Trellis2Rope3d::new(HEAD_DIM);
    let coords: Vec<i64> = (0..TOKENS as i64)
        .flat_map(|i| vec![i, 2 * i, 3 * i])
        .collect();
    let (cos, sin) = rope.cos_sin(&coords, device).expect("rope tables");
    assert_eq!(cos.dims(), &[TOKENS, HEAD_DIM / 2]);
    // Batch 2 x tokens 5 flattened: tiny row chunk crosses the batch boundary
    // and must cycle the per-token table back to token 0.
    let xs = pattern_tensor(&[2, TOKENS, HEADS, HEAD_DIM], 6, device);
    let out = rope.apply(&xs, &cos, &sin).expect("rope apply");
    assert_eq!(out.dims(), &[2, TOKENS, HEADS, HEAD_DIM]);
    out
}

fn scenario_dense_block(device: &Device) -> Tensor {
    const CHANNELS: usize = 12;
    const HEADS: usize = 2;
    const COND_CHANNELS: usize = 8;
    const MLP_HIDDEN: usize = 24;
    const TOKENS: usize = 5;
    let mut entries = Vec::new();
    entry(
        &mut entries,
        "norm2.weight",
        const_tensor(&[CHANNELS], 1.0, device),
    );
    entry(
        &mut entries,
        "norm2.bias",
        const_tensor(&[CHANNELS], 0.0, device),
    );
    entry(
        &mut entries,
        "modulation",
        pattern_tensor(&[6 * CHANNELS], 7, device),
    );
    entry(
        &mut entries,
        "self_attn.to_qkv.weight",
        pattern_tensor(&[3 * CHANNELS, CHANNELS], 8, device),
    );
    entry(
        &mut entries,
        "self_attn.to_qkv.bias",
        const_tensor(&[3 * CHANNELS], 0.0, device),
    );
    entry(
        &mut entries,
        "self_attn.to_out.weight",
        pattern_tensor(&[CHANNELS, CHANNELS], 9, device),
    );
    entry(
        &mut entries,
        "self_attn.to_out.bias",
        const_tensor(&[CHANNELS], 0.0, device),
    );
    entry(
        &mut entries,
        "self_attn.q_rms_norm.gamma",
        const_tensor(&[HEADS, CHANNELS / HEADS], 1.0, device),
    );
    entry(
        &mut entries,
        "self_attn.k_rms_norm.gamma",
        const_tensor(&[HEADS, CHANNELS / HEADS], 1.0, device),
    );
    entry(
        &mut entries,
        "cross_attn.to_q.weight",
        pattern_tensor(&[CHANNELS, CHANNELS], 10, device),
    );
    entry(
        &mut entries,
        "cross_attn.to_q.bias",
        const_tensor(&[CHANNELS], 0.0, device),
    );
    entry(
        &mut entries,
        "cross_attn.to_kv.weight",
        pattern_tensor(&[2 * CHANNELS, COND_CHANNELS], 11, device),
    );
    entry(
        &mut entries,
        "cross_attn.to_kv.bias",
        const_tensor(&[2 * CHANNELS], 0.0, device),
    );
    entry(
        &mut entries,
        "cross_attn.to_out.weight",
        pattern_tensor(&[CHANNELS, CHANNELS], 12, device),
    );
    entry(
        &mut entries,
        "cross_attn.to_out.bias",
        const_tensor(&[CHANNELS], 0.0, device),
    );
    entry(
        &mut entries,
        "cross_attn.q_rms_norm.gamma",
        const_tensor(&[HEADS, CHANNELS / HEADS], 1.0, device),
    );
    entry(
        &mut entries,
        "cross_attn.k_rms_norm.gamma",
        const_tensor(&[HEADS, CHANNELS / HEADS], 1.0, device),
    );
    entry(
        &mut entries,
        "mlp.mlp.0.weight",
        pattern_tensor(&[MLP_HIDDEN, CHANNELS], 13, device),
    );
    entry(
        &mut entries,
        "mlp.mlp.0.bias",
        const_tensor(&[MLP_HIDDEN], 0.0, device),
    );
    entry(
        &mut entries,
        "mlp.mlp.2.weight",
        pattern_tensor(&[CHANNELS, MLP_HIDDEN], 14, device),
    );
    entry(
        &mut entries,
        "mlp.mlp.2.bias",
        const_tensor(&[CHANNELS], 0.0, device),
    );
    let block = Trellis2DenseBlock::load(
        tensor_map(entries, device),
        CHANNELS,
        COND_CHANNELS,
        HEADS,
        MLP_HIDDEN,
        true,
        true,
    )
    .expect("dense block load");
    let xs = pattern_tensor(&[1, TOKENS, CHANNELS], 15, device);
    let t_emb = pattern_tensor(&[1, 6 * CHANNELS], 16, device);
    let context = pattern_tensor(&[1, 4, COND_CHANNELS], 17, device);
    let rope = Trellis2Rope3d::new(CHANNELS / HEADS);
    let coords: Vec<i64> = (0..TOKENS as i64)
        .flat_map(|i| vec![i, 2 * i, 3 * i])
        .collect();
    let (cos, sin) = rope.cos_sin(&coords, device).expect("rope tables");
    let out = block
        .forward(&xs, &t_emb, &context, &cos, &sin)
        .expect("dense block forward");
    assert_eq!(out.dims(), &[1, TOKENS, CHANNELS]);
    out
}

fn scenario_sparse_conv(device: &Device) -> Tensor {
    const CIN: usize = 3;
    const COUT: usize = 5;
    const RES: i32 = 4;
    let mut coords = Vec::new();
    for x in 0..RES {
        for y in 0..RES {
            for z in 0..RES {
                let cell = (x * RES * RES + y * RES + z) as usize;
                if cell % 5 != 0 {
                    coords.push([x, y, z]);
                }
            }
        }
    }
    assert_eq!(coords.len(), 51);
    let weight = pattern_tensor(&[COUT, 3, 3, 3, CIN], 21, device);
    let bias = pattern_tensor(&[COUT], 22, device);
    let mut entries = Vec::new();
    entry(&mut entries, "weight", weight);
    entry(&mut entries, "bias", bias);
    let conv = SparseConv3d::load(tensor_map(entries, device), CIN, COUT, true)
        .expect("sparse conv load");
    let feats = pattern_tensor(&[coords.len(), CIN], 23, device);
    let out = conv.forward(&coords, &feats).expect("sparse conv forward");
    assert_eq!(out.dims(), &[coords.len(), COUT]);
    out
}

fn scenario_tiny_vae(device: &Device) -> Tensor {
    const CHANNELS: usize = 8;
    const LATENT: usize = 4;
    const OUT: usize = 7;
    let config = Trellis2ShapeVaeConfig {
        model_channels: vec![CHANNELS, CHANNELS, CHANNELS, CHANNELS, CHANNELS],
        num_blocks: vec![1, 0, 0, 0, 0],
        latent_channels: LATENT,
        out_channels: OUT,
        mlp_ratio: 2.0,
        pred_subdiv: true,
    };
    let mut entries = Vec::new();
    entry(
        &mut entries,
        "from_latent.weight",
        pattern_tensor(&[CHANNELS, LATENT], 31, device),
    );
    entry(
        &mut entries,
        "from_latent.bias",
        const_tensor(&[CHANNELS], 0.01, device),
    );
    entry(
        &mut entries,
        "output_layer.weight",
        pattern_tensor(&[OUT, CHANNELS], 32, device),
    );
    entry(
        &mut entries,
        "output_layer.bias",
        const_tensor(&[OUT], 0.0, device),
    );
    // Stage 0: one ConvNeXt block (8ch) then C2S (8ch -> 8ch).
    let base = "blocks.0.0.";
    entry(
        &mut entries,
        &format!("{base}conv.weight"),
        pattern_tensor(&[CHANNELS, 3, 3, 3, CHANNELS], 33, device),
    );
    entry(
        &mut entries,
        &format!("{base}conv.bias"),
        const_tensor(&[CHANNELS], 0.0, device),
    );
    entry(
        &mut entries,
        &format!("{base}norm.weight"),
        const_tensor(&[CHANNELS], 1.0, device),
    );
    entry(
        &mut entries,
        &format!("{base}norm.bias"),
        const_tensor(&[CHANNELS], 0.0, device),
    );
    entry(
        &mut entries,
        &format!("{base}mlp.0.weight"),
        pattern_tensor(&[2 * CHANNELS, CHANNELS], 34, device),
    );
    entry(
        &mut entries,
        &format!("{base}mlp.0.bias"),
        const_tensor(&[2 * CHANNELS], 0.0, device),
    );
    entry(
        &mut entries,
        &format!("{base}mlp.2.weight"),
        pattern_tensor(&[CHANNELS, 2 * CHANNELS], 35, device),
    );
    entry(
        &mut entries,
        &format!("{base}mlp.2.bias"),
        const_tensor(&[CHANNELS], 0.0, device),
    );

    let c2s_base = "blocks.0.1.";
    entry(
        &mut entries,
        &format!("{c2s_base}conv1.weight"),
        pattern_tensor(&[CHANNELS * 8, 3, 3, 3, CHANNELS], 36, device),
    );
    entry(
        &mut entries,
        &format!("{c2s_base}conv1.bias"),
        const_tensor(&[CHANNELS * 8], 0.0, device),
    );
    entry(
        &mut entries,
        &format!("{c2s_base}conv2.weight"),
        pattern_tensor(&[CHANNELS, 3, 3, 3, CHANNELS], 37, device),
    );
    entry(
        &mut entries,
        &format!("{c2s_base}conv2.bias"),
        const_tensor(&[CHANNELS], 0.0, device),
    );
    entry(
        &mut entries,
        &format!("{c2s_base}norm1.weight"),
        const_tensor(&[CHANNELS], 1.0, device),
    );
    entry(
        &mut entries,
        &format!("{c2s_base}norm1.bias"),
        const_tensor(&[CHANNELS], 0.0, device),
    );
    entry(
        &mut entries,
        &format!("{c2s_base}to_subdiv.weight"),
        const_tensor(&[8, CHANNELS], 0.0, device),
    );
    entry(
        &mut entries,
        &format!("{c2s_base}to_subdiv.bias"),
        alternating_bias(8, device),
    );

    // Stages 1..3: C2S only (8ch -> 8ch), fixed alternating leaves.
    for stage in 1..4usize {
        let base = format!("blocks.{stage}.0.");
        entry(
            &mut entries,
            &format!("{base}conv1.weight"),
            pattern_tensor(&[CHANNELS * 8, 3, 3, 3, CHANNELS], 40 + stage, device),
        );
        entry(
            &mut entries,
            &format!("{base}conv1.bias"),
            const_tensor(&[CHANNELS * 8], 0.0, device),
        );
        entry(
            &mut entries,
            &format!("{base}conv2.weight"),
            pattern_tensor(&[CHANNELS, 3, 3, 3, CHANNELS], 50 + stage, device),
        );
        entry(
            &mut entries,
            &format!("{base}conv2.bias"),
            const_tensor(&[CHANNELS], 0.0, device),
        );
        entry(
            &mut entries,
            &format!("{base}norm1.weight"),
            const_tensor(&[CHANNELS], 1.0, device),
        );
        entry(
            &mut entries,
            &format!("{base}norm1.bias"),
            const_tensor(&[CHANNELS], 0.0, device),
        );
        entry(
            &mut entries,
            &format!("{base}to_subdiv.weight"),
            const_tensor(&[8, CHANNELS], 0.0, device),
        );
        entry(
            &mut entries,
            &format!("{base}to_subdiv.bias"),
            alternating_bias(8, device),
        );
    }

    let decoder =
        Trellis2ShapeVaeDecoder::load(tensor_map(entries, device), &config).expect("vae load");
    let coords = vec![[0i32, 0, 0]];
    let latent = pattern_tensor(&[1, LATENT], 60, device);
    let decoded = decoder
        .decode(&coords, &latent, false)
        .expect("vae decode");
    // Four C2S doublings of the four even-subidx children: 1 -> 4 -> 16 -> 64 -> 256.
    assert_eq!(decoded.coords.len(), 256);
    assert_eq!(decoded.feats.dims(), &[256, OUT]);
    decoded.feats
}

// ---------------------------------------------------------------------------
// Child scenario runner (only active when spawned with LUX3D_CHUNK_PARITY_CHILD)
// ---------------------------------------------------------------------------

#[test]
fn chunk_parity_child_runner() {
    let scenario = match std::env::var("LUX3D_CHUNK_PARITY_CHILD") {
        Ok(scenario) => scenario,
        Err(_) => return,
    };
    match scenario.as_str() {
        "dino_chunk0" => {
            assert_eq!(require_env("LUX3D_TRELLIS2_DINO_ATTN_CHUNK"), "0");
            let out = scenario_dino(&Device::Cpu);
            emit_tensor(&out);
        }
        "dino_default" => {
            assert!(std::env::var("LUX3D_TRELLIS2_DINO_ATTN_CHUNK").is_err());
            let out = scenario_dino(&Device::Cpu);
            emit_tensor(&out);
        }
        "dino_chunk2" => {
            assert_eq!(require_env("LUX3D_TRELLIS2_DINO_ATTN_CHUNK"), "2");
            let out = scenario_dino(&Device::Cpu);
            emit_tensor(&out);
        }
        "dino_gpu_chunk0" | "dino_gpu_default" | "dino_gpu_chunk2" => {
            let device = match gpu_device() {
                Ok(device) => device,
                Err(reason) => {
                    println!("PARITY_SKIP {reason}");
                    return;
                }
            };
            match scenario.as_str() {
                "dino_gpu_chunk0" => {
                    assert_eq!(require_env("LUX3D_TRELLIS2_DINO_ATTN_CHUNK"), "0");
                }
                "dino_gpu_default" => {
                    assert!(std::env::var("LUX3D_TRELLIS2_DINO_ATTN_CHUNK").is_err());
                }
                "dino_gpu_chunk2" => {
                    assert_eq!(require_env("LUX3D_TRELLIS2_DINO_ATTN_CHUNK"), "2");
                }
                _ => unreachable!(),
            }
            emit_tensor(&scenario_dino_large(&device));
        }
        "sparse_tiny" => {
            assert_eq!(require_env("LUX3D_TRELLIS2_SPARSE_CHUNK_ELEMS"), SMALL_CHUNK);
            let out = scenario_sparse_conv(&Device::Cpu);
            emit_tensor(&out);
        }
        "sparse_full" => {
            assert_eq!(
                require_env("LUX3D_TRELLIS2_SPARSE_CHUNK_ELEMS"),
                HUGE_BUDGET
            );
            let out = scenario_sparse_conv(&Device::Cpu);
            emit_tensor(&out);
        }
        "vae_tiny" => {
            assert_eq!(require_env("LUX3D_TRELLIS2_SPARSE_CHUNK_ELEMS"), SMALL_CHUNK);
            let out = scenario_tiny_vae(&Device::Cpu);
            emit_tensor(&out);
        }
        "vae_full" => {
            assert_eq!(
                require_env("LUX3D_TRELLIS2_SPARSE_CHUNK_ELEMS"),
                HUGE_BUDGET
            );
            let out = scenario_tiny_vae(&Device::Cpu);
            emit_tensor(&out);
        }
        "ffn_tiny" | "ffn_full" | "qk_tiny" | "qk_full" | "rope_tiny" | "rope_full"
        | "dense_tiny" | "dense_full" => {
            let device = match gpu_device() {
                Ok(device) => device,
                Err(reason) => {
                    println!("PARITY_SKIP {reason}");
                    return;
                }
            };
            match scenario.as_str() {
                "ffn_tiny" => {
                    assert_eq!(require_env("LUX3D_TRELLIS2_FFN_BYTES"), SMALL_CHUNK);
                    emit_tensor(&scenario_ffn(&device));
                }
                "ffn_full" => {
                    assert_eq!(require_env("LUX3D_TRELLIS2_FFN_BYTES"), HUGE_BUDGET);
                    emit_tensor(&scenario_ffn(&device));
                }
                "qk_tiny" => {
                    assert_eq!(
                        require_env("LUX3D_TRELLIS2_ROW_CHUNK_ELEMS"),
                        SMALL_CHUNK
                    );
                    emit_tensor(&scenario_qk_norm(&device));
                }
                "qk_full" => {
                    assert_eq!(
                        require_env("LUX3D_TRELLIS2_ROW_CHUNK_ELEMS"),
                        HUGE_BUDGET
                    );
                    emit_tensor(&scenario_qk_norm(&device));
                }
                "rope_tiny" => {
                    assert_eq!(
                        require_env("LUX3D_TRELLIS2_ROW_CHUNK_ELEMS"),
                        SMALL_CHUNK
                    );
                    emit_tensor(&scenario_rope(&device));
                }
                "rope_full" => {
                    assert_eq!(
                        require_env("LUX3D_TRELLIS2_ROW_CHUNK_ELEMS"),
                        HUGE_BUDGET
                    );
                    emit_tensor(&scenario_rope(&device));
                }
                "dense_tiny" => {
                    assert_eq!(
                        require_env("LUX3D_TRELLIS2_ROW_CHUNK_ELEMS"),
                        SMALL_CHUNK
                    );
                    assert_eq!(require_env("LUX3D_TRELLIS2_FFN_BYTES"), SMALL_CHUNK);
                    assert_eq!(require_env("LUX3D_TRELLIS2_ATTN_CHUNK"), SMALL_CHUNK);
                    emit_tensor(&scenario_dense_block(&device));
                }
                "dense_full" => {
                    assert_eq!(
                        require_env("LUX3D_TRELLIS2_ROW_CHUNK_ELEMS"),
                        HUGE_BUDGET
                    );
                    assert_eq!(require_env("LUX3D_TRELLIS2_FFN_BYTES"), HUGE_BUDGET);
                    assert_eq!(require_env("LUX3D_TRELLIS2_ATTN_CHUNK"), HUGE_BUDGET);
                    emit_tensor(&scenario_dense_block(&device));
                }
                other => unreachable!("handled scenario {other}"),
            }
        }
        other => panic!("unknown child scenario {other}"),
    }
}

// ---------------------------------------------------------------------------
// Parent parity tests
// ---------------------------------------------------------------------------

fn gpu_parity_gate(label: &str) -> bool {
    if std::env::var("LUX3D_TRELLIS2_RUN_CHUNK_PARITY_GPU").ok().as_deref() != Some("1") {
        eprintln!(
            "SKIP: {label}: set LUX3D_TRELLIS2_RUN_CHUNK_PARITY_GPU=1 with a GPU build/device to exercise the GPU-only row-chunk path"
        );
        return false;
    }
    true
}

#[test]
fn dino_attention_head_chunked_matches_single_shot() {
    let run = |scenario: &str, chunk_env: Option<&str>| {
        let envs: Vec<(&str, &str)> = chunk_env
            .map(|value| vec![("LUX3D_TRELLIS2_DINO_ATTN_CHUNK", value)])
            .unwrap_or_default();
        match run_child(scenario, &envs) {
            ChildOutcome::Tensor(tensor) => tensor,
            ChildOutcome::Skipped(reason) => panic!("DINO CPU scenario skipped: {reason}"),
        }
    };
    // Legacy single-shot reference, default (2 heads/chunk from the 4-head
    // fixture), and an explicit 2-head chunk.
    let single = run("dino_chunk0", Some("0"));
    let default = run("dino_default", None);
    let all_heads = run("dino_chunk2", Some("2"));
    assert_eq!(single.shape, vec![1, 2119, 16]);
    assert_eq!(default.shape, vec![1, 2119, 16]);
    assert_eq!(all_heads.shape, vec![1, 2119, 16]);
    // Both outputs are the synthetic 2119-token conditioning tensor.
    assert_close(
        "dino_default_head_chunk_vs_single_shot",
        &default,
        &single,
        1e-5,
    );
    assert_close(
        "dino_all_heads_chunk_vs_single_shot",
        &all_heads,
        &single,
        1e-5,
    );
}

#[test]
fn dino_head_chunk_gpu_matches_single_shot() {
    if !gpu_parity_gate("dino_head_chunk_gpu_matches_single_shot") {
        return;
    }
    let run = |scenario: &str, chunk_env: Option<&str>| {
        let envs: Vec<(&str, &str)> = chunk_env
            .map(|value| vec![("LUX3D_TRELLIS2_DINO_ATTN_CHUNK", value)])
            .unwrap_or_default();
        match run_child(scenario, &envs) {
            ChildOutcome::Tensor(tensor) => tensor,
            ChildOutcome::Skipped(reason) => panic!("DINO GPU scenario skipped: {reason}"),
        }
    };
    let single = run("dino_gpu_chunk0", Some("0"));
    let default = run("dino_gpu_default", None);
    let two_heads = run("dino_gpu_chunk2", Some("2"));
    assert_eq!(single.shape, vec![1, 4101, 1024]);
    assert_close(
        "dino_gpu_default_head_chunk_vs_single_shot",
        &default,
        &single,
        1e-5,
    );
    assert_close(
        "dino_gpu_two_head_chunk_vs_single_shot",
        &two_heads,
        &single,
        1e-5,
    );
    assert_exact("dino_gpu_default_matches_chunk2", &default, &two_heads);
}

#[test]
fn sparse_conv_row_chunk_matches_full_chunk_cpu() {
    let Some((full, tiny)) = run_pair(
        "sparse_conv_row_chunk_matches_full_chunk_cpu",
        "sparse_full",
        &[("LUX3D_TRELLIS2_SPARSE_CHUNK_ELEMS", HUGE_BUDGET)],
        "sparse_tiny",
        &[("LUX3D_TRELLIS2_SPARSE_CHUNK_ELEMS", SMALL_CHUNK)],
    ) else {
        return;
    };
    assert_eq!(tiny.shape, vec![51, 5]);
    assert_close(
        "sparse_conv_row_chunk_matches_full_chunk_cpu",
        &tiny,
        &full,
        1e-5,
    );
}

#[test]
fn tiny_vae_decode_row_chunk_matches_full_chunk_cpu() {
    let Some((full, tiny)) = run_pair(
        "tiny_vae_decode_row_chunk_matches_full_chunk_cpu",
        "vae_full",
        &[("LUX3D_TRELLIS2_SPARSE_CHUNK_ELEMS", HUGE_BUDGET)],
        "vae_tiny",
        &[("LUX3D_TRELLIS2_SPARSE_CHUNK_ELEMS", SMALL_CHUNK)],
    ) else {
        return;
    };
    assert_eq!(tiny.shape, vec![256, 7]);
    assert_close(
        "tiny_vae_decode_row_chunk_matches_full_chunk_cpu",
        &tiny,
        &full,
        1e-5,
    );
}

#[test]
fn ffn_chunked_matches_unchunked() {
    if !gpu_parity_gate("ffn_chunked_matches_unchunked") {
        return;
    }
    let Some((full, tiny)) = run_pair(
        "ffn_chunked_matches_unchunked",
        "ffn_full",
        &[("LUX3D_TRELLIS2_FFN_BYTES", HUGE_BUDGET)],
        "ffn_tiny",
        &[("LUX3D_TRELLIS2_FFN_BYTES", SMALL_CHUNK)],
    ) else {
        return;
    };
    assert_eq!(tiny.shape, vec![2, 5, 12]);
    assert_close("ffn_chunked_matches_unchunked", &tiny, &full, 1e-5);
}

#[test]
fn qk_rms_norm_chunked_matches_unchunked_exact() {
    if !gpu_parity_gate("qk_rms_norm_chunked_matches_unchunked_exact") {
        return;
    }
    let Some((full, tiny)) = run_pair(
        "qk_rms_norm_chunked_matches_unchunked_exact",
        "qk_full",
        &[("LUX3D_TRELLIS2_ROW_CHUNK_ELEMS", HUGE_BUDGET)],
        "qk_tiny",
        &[("LUX3D_TRELLIS2_ROW_CHUNK_ELEMS", SMALL_CHUNK)],
    ) else {
        return;
    };
    assert_eq!(tiny.shape, vec![1, 5, 2, 8]);
    assert_exact(
        "qk_rms_norm_chunked_matches_unchunked_exact",
        &tiny,
        &full,
    );
}

#[test]
fn rope_apply_chunked_matches_unchunked_exact() {
    if !gpu_parity_gate("rope_apply_chunked_matches_unchunked_exact") {
        return;
    }
    let Some((full, tiny)) = run_pair(
        "rope_apply_chunked_matches_unchunked_exact",
        "rope_full",
        &[("LUX3D_TRELLIS2_ROW_CHUNK_ELEMS", HUGE_BUDGET)],
        "rope_tiny",
        &[("LUX3D_TRELLIS2_ROW_CHUNK_ELEMS", SMALL_CHUNK)],
    ) else {
        return;
    };
    assert_eq!(tiny.shape, vec![2, 5, 2, 8]);
    assert_exact("rope_apply_chunked_matches_unchunked_exact", &tiny, &full);
}

#[test]
fn dense_block_row_chunk_matches_unchunked() {
    if !gpu_parity_gate("dense_block_row_chunk_matches_unchunked") {
        return;
    }
    let Some((full, tiny)) = run_pair(
        "dense_block_row_chunk_matches_unchunked",
        "dense_full",
        &[
            ("LUX3D_TRELLIS2_ROW_CHUNK_ELEMS", HUGE_BUDGET),
            ("LUX3D_TRELLIS2_FFN_BYTES", HUGE_BUDGET),
            ("LUX3D_TRELLIS2_ATTN_CHUNK", HUGE_BUDGET),
        ],
        "dense_tiny",
        &[
            ("LUX3D_TRELLIS2_ROW_CHUNK_ELEMS", SMALL_CHUNK),
            ("LUX3D_TRELLIS2_FFN_BYTES", SMALL_CHUNK),
            ("LUX3D_TRELLIS2_ATTN_CHUNK", SMALL_CHUNK),
        ],
    ) else {
        return;
    };
    assert_eq!(tiny.shape, vec![1, 5, 12]);
    assert_close(
        "dense_block_row_chunk_matches_unchunked",
        &tiny,
        &full,
        1e-5,
    );
}
