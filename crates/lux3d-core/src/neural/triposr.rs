use candle_core::{Device, IndexOp, Tensor};

use crate::runtime::{TripoInferenceOutput, TripoPreparedInputs, TripoSrPipeline};
use crate::{
    Result,
    contracts::{ModelFamily, NeuralStage, TensorContract, TripoPreparedImage, TripoSceneCode},
};

/// Device-side ceiling for accumulated (not yet downloaded) chunk results in
/// the CPU gather helpers. A 256 MiB pending buffer + its `Tensor::cat` result
/// peak at ~512 MiB, far below an 8 GiB device budget, while still collapsing
/// thousands of per-chunk blocking D2H flushes into handfuls per grid.
const MAX_PENDING_DEVICE_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq)]
pub struct TripoDensityGridCpu {
    pub resolution: u32,
    pub threshold: f32,
    pub radius: f32,
    pub density_values: Vec<f32>,
}

pub type TripoSceneCodes = Tensor;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TripoNeuralStage;

impl NeuralStage<TripoPreparedImage, TripoSceneCode> for TripoNeuralStage {
    fn infer(&self, _input: &TripoPreparedImage) -> Result<TripoSceneCode> {
        Ok(TripoSceneCode {
            family: ModelFamily::TripoSr,
            image_tokenizer: "facebook/dino-vitb16",
            transformer_layers: 16,
            cross_attention_dim: 768,
            triplane: TensorContract::new("triposr.scene_codes", vec![1, 3, 40, 64, 64]),
            radius: 0.87,
            density_activation: "exp",
            density_bias: -1.0,
            samples_per_ray: 128,
            marching_cubes_threshold: 25.0,
        })
    }
}

impl TripoNeuralStage {
    pub fn infer_tensors(
        &self,
        pipeline: &TripoSrPipeline,
        prepared: &TripoPreparedInputs,
    ) -> Result<TripoInferenceOutput> {
        let (
            image_tokens,
            triplane_seed_tokens,
            backbone_tokens,
            detokenized_triplanes,
            scene_codes,
        ) = pipeline.scene_codes(&prepared.preprocessed_image)?;
        Ok(TripoInferenceOutput {
            preprocessed_image: prepared.preprocessed_image.clone(),
            image_tokens,
            triplane_seed_tokens,
            backbone_tokens,
            detokenized_triplanes,
            scene_codes,
            mesh: None,
        })
    }

    pub fn build_density_grid_cpu(
        &self,
        pipeline: &TripoSrPipeline,
        scene_codes: &TripoSceneCodes,
        resolution: u32,
        threshold: f32,
        chunk_size: usize,
    ) -> Result<TripoDensityGridCpu> {
        if resolution < 2 {
            return Err(crate::error::Lux3dError::InvalidInput(
                "TripoSR marching-cubes resolution must be at least 2",
            ));
        }
        let scene_code = scene_codes.i(0).map_err(|source| {
            crate::error::Lux3dError::CanonicalWeightsValidation {
                message: format!("failed to index TripoSR scene code batch: {source}"),
            }
        })?;
        let device = scene_code.device().clone();
        let total_positions = (resolution as usize).pow(3);
        let step = chunk_size.max(1);
        let planes = pipeline.prepare_triplanes(&scene_code)?;
        let mut density_values = Vec::with_capacity(total_positions);
        let mut density_chunks: Vec<Tensor> = Vec::new();
        let mut pending_values = 0usize;
        let mut query_positions = Vec::with_capacity(step * 3);
        let mut start = 0usize;
        while start < total_positions {
            let len = (total_positions - start).min(step);
            append_dense_query_grid_chunk_positions(
                &mut query_positions,
                start,
                len,
                resolution,
                0.87,
            );
            let query_chunk =
                Tensor::from_slice(&query_positions, (len, 3), &device).map_err(|source| {
                    crate::error::Lux3dError::CanonicalWeightsValidation {
                        message: format!("failed to materialize TripoSR query chunk: {source}"),
                    }
                })?;
            // Keep chunk results on the device and download with ONE blocking
            // D2H (`to_vec1`) per 256 MiB batch instead of one per chunk — each
            // per-chunk `to_vec1` forces a blocking fence wait (69 for a 128^3
            // grid), which serializes the GPU against the host during the whole
            // field sweep and cost ~40% of the TripoSR mesh stage on Vulkan.
            // Chunks are produced in ascending linear order, so appending the
            // downloaded batches reproduces the per-chunk `extend` exactly. The
            // pending buffer is flushed past `MAX_PENDING_DEVICE_BYTES` so a
            // 1024^3 grid (4 GiB of F32) never holds the full result on-device.
            density_chunks.push(pipeline.query_triplane_density_prepared(
                &planes,
                &query_chunk,
                len,
            )?);
            pending_values += len;
            if pending_values * std::mem::size_of::<f32>() > MAX_PENDING_DEVICE_BYTES {
                flush_triplane_chunks(
                    &mut density_chunks,
                    &mut density_values,
                    &mut pending_values,
                    "failed to gather TripoSR density grid on cpu",
                )?;
            }
            start += len;
        }
        flush_triplane_chunks(
            &mut density_chunks,
            &mut density_values,
            &mut pending_values,
            "failed to gather TripoSR density grid on cpu",
        )?;

        Ok(TripoDensityGridCpu {
            resolution,
            threshold,
            radius: 0.87,
            density_values,
        })
    }

    pub fn sample_vertex_colors_cpu(
        &self,
        pipeline: &TripoSrPipeline,
        scene_codes: &TripoSceneCodes,
        vertices: &[f32],
        chunk_size: usize,
    ) -> Result<Vec<f32>> {
        if vertices.is_empty() {
            return Ok(Vec::new());
        }

        let scene_code = scene_codes.i(0).map_err(|source| {
            crate::error::Lux3dError::CanonicalWeightsValidation {
                message: format!("failed to index TripoSR scene code batch: {source}"),
            }
        })?;
        let step = chunk_size.max(1);
        let planes = pipeline.prepare_triplanes(&scene_code)?;
        let vertex_count = vertices.len() / 3;
        let mut color_values = Vec::with_capacity(vertex_count * 3);
        let mut color_chunks: Vec<Tensor> = Vec::new();
        let mut pending_values = 0usize;
        let mut start = 0usize;
        while start < vertex_count {
            let len = (vertex_count - start).min(step);
            let offset = start * 3;
            let end = offset + len * 3;
            let vertex_tensor =
                Tensor::from_slice(&vertices[offset..end], (len, 3), scene_code.device()).map_err(
                    |source| crate::error::Lux3dError::CanonicalWeightsValidation {
                        message: format!(
                            "failed to materialize TripoSR vertex chunk for color query: {source}"
                        ),
                    },
                )?;
            // Same bounded pending + batched download strategy as the density
            // grid: the color pass runs over the final mesh bounds and does not
            // need a per-chunk blocking readback, and it emits 3 f32 per vertex.
            color_chunks.push(pipeline.query_triplane_color_prepared(
                &planes,
                &vertex_tensor,
                len,
            )?);
            pending_values += len * 3;
            if pending_values * std::mem::size_of::<f32>() > MAX_PENDING_DEVICE_BYTES {
                flush_triplane_chunks(
                    &mut color_chunks,
                    &mut color_values,
                    &mut pending_values,
                    "failed to gather TripoSR vertex colors on cpu",
                )?;
            }
            start += len;
        }
        flush_triplane_chunks(
            &mut color_chunks,
            &mut color_values,
            &mut pending_values,
            "failed to gather TripoSR vertex colors on cpu",
        )?;

        for value in &mut color_values {
            *value = ((*value).clamp(0.0, 1.0) * 255.0).round() / 255.0;
        }
        Ok(color_values)
    }
}

/// Concatenate pending chunk results (single-input fast path avoids the copy),
/// download them once to the host, and append to `out`. Clears the pending
/// tensors so their device memory is released before the next batch.
fn flush_triplane_chunks(
    chunks: &mut Vec<Tensor>,
    out: &mut Vec<f32>,
    pending_values: &mut usize,
    failure_context: &str,
) -> Result<()> {
    if chunks.is_empty() {
        return Ok(());
    }
    let chunk_refs = chunks.iter().collect::<Vec<_>>();
    let concatenated = if chunk_refs.len() == 1 {
        Ok(chunk_refs[0].clone())
    } else {
        Tensor::cat(&chunk_refs, 0)
    };
    let downloaded = concatenated
        .and_then(|tensor| tensor.to_device(&Device::Cpu))
        .and_then(|tensor| tensor.flatten_all())
        .and_then(|tensor| tensor.to_vec1::<f32>())
        .map_err(
            |source| crate::error::Lux3dError::CanonicalWeightsValidation {
                message: format!("{failure_context}: {source}"),
            },
        )?;
    out.extend(downloaded);
    chunks.clear();
    *pending_values = 0;
    Ok(())
}

fn append_dense_query_grid_chunk_positions(
    positions: &mut Vec<f32>,
    start: usize,
    len: usize,
    resolution: u32,
    radius: f32,
) {
    let resolution = resolution as usize;
    let plane = resolution * resolution;
    let denom = (resolution - 1) as f32;
    positions.clear();
    positions.reserve(len * 3);
    for index in start..start + len {
        let x = index / plane;
        let yz = index % plane;
        let y = yz / resolution;
        let z = yz % resolution;
        positions.push((x as f32 / denom) * 2.0 * radius - radius);
        positions.push((y as f32 / denom) * 2.0 * radius - radius);
        positions.push((z as f32 / denom) * 2.0 * radius - radius);
    }
}
