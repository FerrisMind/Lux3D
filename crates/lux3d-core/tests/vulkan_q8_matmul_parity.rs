#![cfg(feature = "vulkan")]

//! Gated Vulkan-vs-CPU Q8_0 quantized matmul parity regression for issue #3.
//!
//! Issue: <https://github.com/FerrisMind/Lux3D/issues/3> — TripoSR on an AMD
//! Radeon RX 570 (Vulkan, 64-wide subgroup) produced a non-finite mesh
//! (`mesh export rejected a non-finite vertex`) and a slow mesh stage. Prior
//! RX 570 evidence of the buggy raw-RHS Q8_0 matmul was parity `max_abs` ~3.2
//! / `rel_rms` ~0.95 against CPU.
//!
//! Root cause: the candle revision pinned by tag `b135`
//! (`bde164da9269619aeb16d5b18f8267e25d188fa4`) hardcoded `BLOCK_SIZE = 128`
//! in the raw-f32-activation Q8_0 matmul branch (`vulkan_backend.rs` /
//! `mul_mm.comp`). A 64x64 output tile needs a 2x2 warp grid (`BM/WM = BN/WN =
//! 2`), but 128 threads on a 64-wide subgroup give only two warps, both with
//! `warp_c == 0`; columns `[32, 64)` of every 64-column tile were never
//! written and kept the uninitialized `alloc_uninit` contents. After TripoSR's
//! density `exp()` that garbage became NaN/Inf and marching cubes rejected the
//! mesh.
//!
//! Fix: candle commit `50c3fc54dd05c7e4d884a9bd9989ee4e0086cf87` (an ancestor
//! of the current pin `be7d97eedce095de25ec9f9968bc66648ed41887`) scales the
//! raw-RHS `BLOCK_SIZE` with the subgroup (`subgroup * 4`), giving four warps
//! on 64-wide devices while keeping 128 on 32-wide ones.
//!
//! This test reproduces the failing Q8_0 matmul directly: on the b135 candle
//! rev it fails on the RX 570 (huge `max_abs` / non-finite output); on the
//! current pin it passes. The RX 570 Vulkan kernel rounds raw f32 activations
//! to f16 operands, so to isolate device kernel math from quantization-path
//! and f16-vs-f32 differences the weights are quantized once on CPU and
//! uploaded with `QTensor::quantize_onto`, and the CPU reference is a dense
//! f32 matmul against that same QTensor dequantized on the CPU.
//!
//! Gated by `LUX3D_VULKAN_Q8_PARITY=1`, requires the `vulkan` cargo feature,
//! and reads `CANDLE_VULKAN_DEVICE_NAME=570` to pin the RX 570. Run
//! single-threaded:
//! `LUX3D_VULKAN_Q8_PARITY=1 CANDLE_VULKAN_DEVICE_NAME=570 cargo test --release -p lux3d-core --features vulkan --test vulkan_q8_matmul_parity -- --nocapture --test-threads=1`

use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{DType, Device, Module, Tensor};
use lux3d_core::test_support::GpuTestLock;

fn to_vec_f32(t: &Tensor) -> Vec<f32> {
    t.to_device(&Device::Cpu)
        .expect("to cpu")
        .to_dtype(DType::F32)
        .expect("f32")
        .flatten_all()
        .expect("flatten")
        .to_vec1::<f32>()
        .expect("vec")
}

fn non_finite_count(values: &[f32]) -> usize {
    values.iter().filter(|v| !v.is_finite()).count()
}

struct ParityStats {
    max_abs: f64,
    rel_rms: f64,
}

fn parity_stats(actual: &[f32], reference: &[f32]) -> ParityStats {
    assert_eq!(actual.len(), reference.len());
    let n = actual.len().max(1) as f64;
    let mut max_abs = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut ref_sum_sq = 0.0_f64;
    for (a, r) in actual.iter().zip(reference.iter()) {
        let d = (*a as f64) - (*r as f64);
        max_abs = max_abs.max(d.abs());
        sum_sq += d * d;
        ref_sum_sq += (*r as f64) * (*r as f64);
    }
    let rms = (sum_sq / n).sqrt();
    let ref_rms = (ref_sum_sq / n).sqrt().max(1e-30);
    ParityStats {
        max_abs,
        rel_rms: rms / ref_rms,
    }
}

/// Deterministic sin-shaped Q8_0 matmul parity case for one `(rows, k, n)`.
fn parity_case(vulkan: &Device, rows: usize, k: usize, n: usize) {
    let xs: Vec<f32> = (0..rows * k).map(|i| (i as f32 * 0.001).sin()).collect();
    let w: Vec<f32> = (0..n * k)
        .map(|i| (i as f32 * 0.0137 + 0.3).sin() * 0.05)
        .collect();

    // CPU reference: the same Q8_0 bytes that Vulkan receives, dequantized on
    // the CPU, then a dense f32 matmul.
    let xs_cpu = Tensor::from_vec(xs.clone(), (rows, k), &Device::Cpu).expect("xs cpu");
    let w_cpu = Tensor::from_vec(w.clone(), (n, k), &Device::Cpu).expect("w cpu");
    let qt_cpu = QTensor::quantize(&w_cpu, GgmlDType::Q8_0).expect("cpu q8_0 quantize");
    let w_deq = qt_cpu.dequantize(&Device::Cpu).expect("cpu dequantize");
    let cpu = to_vec_f32(
        &xs_cpu
            .matmul(&w_deq.t().expect("w transpose"))
            .expect("dense cpu matmul"),
    );

    // Vulkan: upload the identical CPU-quantized Q8_0 weight and run the
    // raw-f32-activation Q8_0 matmul kernel on the device.
    let qt_vk =
        QTensor::quantize_onto(&w_cpu, GgmlDType::Q8_0, vulkan).expect("vulkan q8_0 upload");
    let mm = QMatMul::from_qtensor(qt_vk).expect("vulkan qmatmul");
    let xs_vk = xs_cpu.to_device(vulkan).expect("xs to vulkan");
    let vk = to_vec_f32(
        &mm.forward(&xs_vk)
            .expect("vulkan q8_0 matmul forward")
            .to_dtype(DType::F32)
            .expect("f32 output"),
    );

    assert_eq!(cpu.len(), rows * n);
    assert_eq!(vk.len(), rows * n);

    let cpu_non_finite = non_finite_count(&cpu);
    let vk_non_finite = non_finite_count(&vk);
    let stats = parity_stats(&vk, &cpu);
    println!(
        "q8_0 matmul rows={rows} k={k} n={n}: vulkan-vs-cpu max_abs {:.3e} rel_rms {:.3e} cpu_non_finite {cpu_non_finite} vk_non_finite {vk_non_finite}",
        stats.max_abs, stats.rel_rms
    );

    assert_eq!(
        cpu_non_finite, 0,
        "CPU reference produced non-finite outputs rows={rows} k={k} n={n}"
    );
    assert_eq!(
        vk_non_finite, 0,
        "Vulkan Q8_0 matmul rows={rows} k={k} n={n} produced non-finite outputs (uninitialized tile columns?)"
    );
    assert!(
        stats.rel_rms <= 1e-3,
        "Vulkan Q8_0 matmul rows={rows} k={k} n={n}: rel_rms {:.3e} > 1e-3",
        stats.rel_rms
    );
    assert!(
        stats.max_abs <= 1e-2,
        "Vulkan Q8_0 matmul rows={rows} k={k} n={n}: max_abs {:.3e} > 1e-2",
        stats.max_abs
    );
}

#[test]
fn vulkan_q8_matmul_parity() {
    if std::env::var("LUX3D_VULKAN_Q8_PARITY").as_deref() != Ok("1") {
        eprintln!(
            "SKIP: set LUX3D_VULKAN_Q8_PARITY=1 to run the Vulkan Q8_0 matmul parity regression"
        );
        return;
    }

    let device_name =
        std::env::var("CANDLE_VULKAN_DEVICE_NAME").unwrap_or_else(|_| "<unset>".to_string());
    let _guard = GpuTestLock::acquire().expect("gpu test lock");
    let vulkan = match Device::new_vulkan(0) {
        Ok(device) => device,
        Err(err) => {
            eprintln!("SKIP: no Vulkan device: {err}");
            return;
        }
    };
    println!("CANDLE_VULKAN_DEVICE_NAME={device_name}");
    println!("vulkan device: {vulkan:?}");

    // Repro scale from issue #3 plus a cheap shape.
    parity_case(&vulkan, 256, 512, 512);
    parity_case(&vulkan, 1024, 64, 64);
}
