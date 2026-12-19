use std::{
    collections::HashMap,
    hash::{BuildHasherDefault, Hasher},
};

use candle_core::{Device, Tensor};
use lin_alg::f32::Vec3;
use mcubes::{MarchingCubes, MeshSide};

use crate::{
    Result,
    contracts::{GeometryStage, ModelFamily, TripoMesh, TripoSceneCode},
    neural::TripoDensityGridCpu,
    runtime::TripoMeshBuffers,
};

#[derive(Debug, Clone, PartialEq)]
pub struct TripoMeshCpu {
    pub resolution: u32,
    pub threshold: f32,
    pub vertices: Vec<f32>,
    pub faces: Vec<i64>,
    pub vertex_colors: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TripoGeometryStage;

/// FNV-1a hasher for the `[u32; 3]` vertex-position bit keys. The keys are
/// dense float bit patterns, so SipHash's DoS resistance is unnecessary.
struct VertexKeyHasher(u64);

impl Default for VertexKeyHasher {
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl Hasher for VertexKeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

impl GeometryStage<TripoSceneCode, TripoMesh> for TripoGeometryStage {
    fn assemble(&self, _scene: &TripoSceneCode) -> Result<TripoMesh> {
        Ok(TripoMesh {
            family: ModelFamily::TripoSr,
            surface_extractor: "marching_cubes",
            default_resolution: 256,
            vertex_color_mode: "vertex_colors",
            texture_baking_extension: false,
        })
    }
}

impl TripoGeometryStage {
    pub fn assemble_cpu(&self, grid: &TripoDensityGridCpu) -> Result<TripoMeshCpu> {
        self.assemble_cpu_owned(TripoDensityGridCpu {
            resolution: grid.resolution,
            threshold: grid.threshold,
            radius: grid.radius,
            density_values: grid.density_values.clone(),
        })
    }

    pub(crate) fn assemble_cpu_owned(&self, grid: TripoDensityGridCpu) -> Result<TripoMeshCpu> {
        let TripoDensityGridCpu {
            resolution,
            threshold,
            radius,
            density_values,
        } = grid;
        let mc = MarchingCubes::new(
            (resolution as usize, resolution as usize, resolution as usize),
            (1.0, 1.0, 1.0),
            (
                (resolution - 1) as f32,
                (resolution - 1) as f32,
                (resolution - 1) as f32,
            ),
            Vec3::new(0.0, 0.0, 0.0),
            density_values,
            threshold,
        )
        .map_err(|_| {
            crate::error::Lux3dError::InvalidInput("failed to initialize marching cubes")
        })?;
        let mesh = mc.generate(MeshSide::OutsideOnly);

        let mut unique_vertices = Vec::with_capacity(mesh.vertices.len().saturating_mul(3));
        let mut faces = Vec::with_capacity(mesh.indices.len());
        let mut index_map = HashMap::with_capacity_and_hasher(
            mesh.vertices.len(),
            BuildHasherDefault::<VertexKeyHasher>::default(),
        );
        for &idx in &mesh.indices {
            let vertex = &mesh.vertices[idx];
            // TripoSR `tsr/models/isosurface.py`: `v_pos = v_pos[..., [2, 1, 0]]`
            // before normalizing to [0, 1] / world radius. Without this axis
            // reorder, vertex colors (sampled after assemble) paint the mesh
            // as if the volume axes were swapped — same wrong look in every
            // viewer.
            let px = vertex.posit.z * 2.0 * radius - radius;
            let py = vertex.posit.y * 2.0 * radius - radius;
            let pz = vertex.posit.x * 2.0 * radius - radius;
            let key = [px.to_bits(), py.to_bits(), pz.to_bits()];
            let out_idx = *index_map.entry(key).or_insert_with(|| {
                let next = (unique_vertices.len() / 3) as i64;
                unique_vertices.extend([px, py, pz]);
                next
            });
            faces.push(out_idx);
        }

        Ok(TripoMeshCpu {
            resolution,
            threshold,
            vertices: unique_vertices,
            faces,
            vertex_colors: Vec::new(),
        })
    }

    pub fn attach_vertex_colors(
        &self,
        mut mesh: TripoMeshCpu,
        vertex_colors: Vec<f32>,
    ) -> TripoMeshCpu {
        mesh.vertex_colors = vertex_colors;
        mesh
    }

    pub fn materialize_buffers(
        &self,
        mesh: &TripoMeshCpu,
        device: &Device,
    ) -> Result<TripoMeshBuffers> {
        let vertex_tensor =
            Tensor::from_slice(&mesh.vertices, (mesh.vertices.len() / 3, 3), device).map_err(
                |source| crate::error::Lux3dError::CanonicalWeightsValidation {
                    message: format!("failed to materialize TripoSR vertices: {source}"),
                },
            )?;
        let face_tensor = Tensor::from_slice(&mesh.faces, (mesh.faces.len() / 3, 3), device)
            .map_err(|source| {
            crate::error::Lux3dError::CanonicalWeightsValidation {
                message: format!("failed to materialize TripoSR faces: {source}"),
            }
        })?;
        let vertex_colors = Tensor::from_slice(
            &mesh.vertex_colors,
            (mesh.vertex_colors.len() / 3, 3),
            device,
        )
        .map_err(
            |source| crate::error::Lux3dError::CanonicalWeightsValidation {
                message: format!("failed to materialize TripoSR vertex colors: {source}"),
            },
        )?;

        Ok(TripoMeshBuffers {
            vertices: vertex_tensor,
            faces: face_tensor,
            vertex_colors,
        })
    }

    pub fn cpu_from_buffers(&self, mesh: &TripoMeshBuffers) -> Result<TripoMeshCpu> {
        // Pack vertices and vertex colors into one f32 readback so the
        // device-to-host transfer happens once instead of twice.
        let vertices_flat = mesh.vertices.flatten_all().map_err(|_| {
            crate::error::Lux3dError::InvalidInput("failed to flatten TripoSR vertices")
        })?;
        let vertex_colors_flat = mesh.vertex_colors.flatten_all().map_err(|_| {
            crate::error::Lux3dError::InvalidInput("failed to flatten TripoSR colors")
        })?;
        let vertex_count = vertices_flat.elem_count();
        let combined = Tensor::cat(&[&vertices_flat, &vertex_colors_flat], 0)
            .map_err(|_| {
                crate::error::Lux3dError::InvalidInput(
                    "failed to concatenate TripoSR vertices and colors",
                )
            })?
            .to_device(&Device::Cpu)
            .map_err(|_| {
                crate::error::Lux3dError::InvalidInput(
                    "failed to move TripoSR vertices and colors to cpu",
                )
            })?
            .to_vec1::<f32>()
            .map_err(|_| {
                crate::error::Lux3dError::InvalidInput("failed to read TripoSR vertices and colors")
            })?;
        let mut vertices = combined;
        let vertex_colors = vertices.split_off(vertex_count);

        let faces = mesh
            .faces
            .to_device(&Device::Cpu)
            .map_err(|_| {
                crate::error::Lux3dError::InvalidInput("failed to move TripoSR faces to cpu")
            })?
            .flatten_all()
            .map_err(|_| crate::error::Lux3dError::InvalidInput("failed to flatten TripoSR faces"))?
            .to_vec1::<i64>()
            .map_err(|_| crate::error::Lux3dError::InvalidInput("failed to read TripoSR faces"))?;

        Ok(TripoMeshCpu {
            resolution: 0,
            threshold: 0.0,
            vertices,
            faces,
            vertex_colors,
        })
    }
}
