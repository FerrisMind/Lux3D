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
    neural::{TripoDensityGridCpu, TripoDensitySlabCpu},
    runtime::TripoMeshBuffers,
};

use super::marching_cubes_tables::{CUBE_CORNER_OFFSETS, EDGE_TABLE, EDGE_VERTEX_PAIRS, TRI_TABLE};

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
}

/// Streaming marching-cubes mesher for TripoSR density slabs.
///
/// Mirrors `mcubes::MarchingCubes::generate(MeshSide::OutsideOnly)` followed by
/// the exact axis reorder and `VertexKeyHasher` dedup performed by
/// `assemble_cpu_owned`, while consuming one original-z slab at a time.
pub(crate) struct TripoDensityMesher {
    resolution: u32,
    threshold: f32,
    radius: f32,
    scale: f32,
    next_plane: usize,
    vertices: Vec<f32>,
    faces: Vec<i64>,
    index_map: HashMap<[u32; 3], i64, BuildHasherDefault<VertexKeyHasher>>,
}

impl TripoDensityMesher {
    pub(crate) fn new(resolution: u32, threshold: f32) -> Result<Self> {
        if resolution < 2 {
            return Err(crate::error::Lux3dError::InvalidInput(
                "TripoSR marching-cubes resolution must be at least 2",
            ));
        }
        Ok(Self {
            resolution,
            threshold,
            radius: 0.87,
            scale: 1.0f32 / (resolution - 1) as f32,
            next_plane: 0,
            vertices: Vec::new(),
            faces: Vec::new(),
            index_map: HashMap::with_hasher(BuildHasherDefault::<VertexKeyHasher>::default()),
        })
    }

    pub(crate) fn push_slab(&mut self, slab: &TripoDensitySlabCpu) -> Result<()> {
        if slab.resolution != self.resolution {
            return Err(crate::error::Lux3dError::InvalidInput(
                "TripoSR density slab resolution does not match mesher resolution",
            ));
        }
        if slab.threshold.to_bits() != self.threshold.to_bits() {
            return Err(crate::error::Lux3dError::InvalidInput(
                "TripoSR density slab threshold mismatch",
            ));
        }
        if slab.radius.to_bits() != self.radius.to_bits() {
            return Err(crate::error::Lux3dError::InvalidInput(
                "TripoSR density slab radius mismatch",
            ));
        }
        if slab.cube_layers == 0 {
            return Err(crate::error::Lux3dError::InvalidInput(
                "TripoSR density slab must contain at least one cube layer",
            ));
        }
        let n = self.resolution as usize;
        let max_cubes = n - 1;
        if slab.start_plane > max_cubes || slab.cube_layers > max_cubes - slab.start_plane {
            return Err(crate::error::Lux3dError::InvalidInput(
                "TripoSR density slab plane range exceeds resolution",
            ));
        }
        if slab.start_plane != self.next_plane {
            return Err(crate::error::Lux3dError::InvalidInput(
                "TripoSR density slabs must be contiguous in original-z order",
            ));
        }
        let expected_len = (slab.cube_layers + 1)
            .checked_mul(n)
            .and_then(|count| count.checked_mul(n))
            .ok_or_else(|| {
                crate::error::Lux3dError::InvalidInput("TripoSR density slab dimensions overflow")
            })?;
        if slab.density_values.len() != expected_len {
            return Err(crate::error::Lux3dError::InvalidInput(
                "TripoSR density slab values length does not match cube layer count",
            ));
        }

        self.mesh_slab(slab);
        self.next_plane += slab.cube_layers;
        Ok(())
    }

    fn mesh_slab(&mut self, slab: &TripoDensitySlabCpu) {
        let n = self.resolution as usize;
        let n_minus_one = n - 1;
        let plane_stride = n * n;
        let scale = self.scale;
        let threshold = self.threshold;
        let radius = self.radius;
        let start_plane = slab.start_plane;
        let values = slab.density_values.as_slice();
        let vertices = &mut self.vertices;
        let faces = &mut self.faces;
        let index_map = &mut self.index_map;

        for local_x in 0..slab.cube_layers {
            let plane0 = local_x * plane_stride;
            let plane1 = plane0 + plane_stride;
            let global_x = start_plane + local_x;
            for y in 0..n_minus_one {
                let row0 = y * n;
                let row1 = row0 + n;
                for z in 0..n_minus_one {
                    let cube = [
                        values[plane0 + row0 + z],
                        values[plane1 + row0 + z],
                        values[plane1 + row1 + z],
                        values[plane0 + row1 + z],
                        values[plane0 + row0 + z + 1],
                        values[plane1 + row0 + z + 1],
                        values[plane1 + row1 + z + 1],
                        values[plane0 + row1 + z + 1],
                    ];
                    let mut cube_index = 0usize;
                    for i in 0..8 {
                        if cube[i] < threshold {
                            cube_index |= 1 << i;
                        }
                    }
                    let edge_bits = EDGE_TABLE[cube_index];
                    if edge_bits == 0 {
                        continue;
                    }

                    let mut pos_list = [[0.0f32; 3]; 12];
                    for i in 0..12 {
                        if (edge_bits & (1 << i)) == 0 {
                            continue;
                        }
                        let (a, b) = EDGE_VERTEX_PAIRS[i];
                        let (dxa, dya, dza) = CUBE_CORNER_OFFSETS[a];
                        let (dxb, dyb, dzb) = CUBE_CORNER_OFFSETS[b];
                        let pa_x = (global_x + dxa) as f32 * scale;
                        let pa_y = (y + dya) as f32 * scale;
                        let pa_z = (z + dza) as f32 * scale;
                        let pb_x = (global_x + dxb) as f32 * scale;
                        let pb_y = (y + dyb) as f32 * scale;
                        let pb_z = (z + dzb) as f32 * scale;
                        let va = cube[a];
                        let vb = cube[b];
                        let mu = (threshold - va) / (vb - va);
                        pos_list[i] = [
                            pa_x + (pb_x - pa_x) * mu,
                            pa_y + (pb_y - pa_y) * mu,
                            pa_z + (pb_z - pa_z) * mu,
                        ];
                    }

                    for tri in TRI_TABLE[cube_index].chunks(3) {
                        if tri[0] == -1 {
                            break;
                        }
                        let outside = [tri[1], tri[0], tri[2]];
                        for &edge_id in &outside {
                            let posit = pos_list[edge_id as usize];
                            // mcubes adds its zero `offset` to every vertex; keep
                            // the `+ 0.0` so negative zero normalizes identically.
                            let posit_x = posit[0] + 0.0;
                            let posit_y = posit[1] + 0.0;
                            let posit_z = posit[2] + 0.0;
                            let px = posit_z * 2.0 * radius - radius;
                            let py = posit_y * 2.0 * radius - radius;
                            let pz = posit_x * 2.0 * radius - radius;
                            let key = [px.to_bits(), py.to_bits(), pz.to_bits()];
                            let out_idx = *index_map.entry(key).or_insert_with(|| {
                                let next = (vertices.len() / 3) as i64;
                                vertices.extend([px, py, pz]);
                                next
                            });
                            faces.push(out_idx);
                        }
                    }
                }
            }
        }
    }

    pub(crate) fn finish(self) -> TripoMeshCpu {
        TripoMeshCpu {
            resolution: self.resolution,
            threshold: self.threshold,
            vertices: self.vertices,
            faces: self.faces,
            vertex_colors: Vec::new(),
        }
    }
}

impl TripoGeometryStage {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_grid(resolution: usize) -> Vec<f32> {
        let center = (resolution - 1) as f32 * 0.5;
        let mut values = Vec::with_capacity(resolution * resolution * resolution);
        for orig_x in 0..resolution {
            for orig_y in 0..resolution {
                for orig_z in 0..resolution {
                    let dx = orig_x as f32 - center;
                    let dy = orig_y as f32 - center;
                    let dz = orig_z as f32 - center;
                    let radius_squared = dx * dx + dy * dy + dz * dz;
                    let wave = ((orig_x * 5 + orig_y * 3 + orig_z * 7) % 11) as f32 * 0.13 - 0.7;
                    values.push(radius_squared * 0.17 + wave - 1.5);
                }
            }
        }
        values
    }

    fn slab_from_grid(
        resolution: usize,
        threshold: f32,
        grid: &[f32],
        start_plane: usize,
        cube_layers: usize,
        boundary: Option<&[f32]>,
    ) -> TripoDensitySlabCpu {
        let plane = resolution * resolution;
        let first_plane = if boundary.is_some() {
            start_plane + 1
        } else {
            start_plane
        };
        let mut density_values = Vec::with_capacity((cube_layers + 1) * plane);
        if let Some(boundary) = boundary {
            density_values.extend_from_slice(boundary);
        }
        for global_z in first_plane..=start_plane + cube_layers {
            for y in 0..resolution {
                for orig_x in 0..resolution {
                    density_values.push(grid[orig_x * plane + y * resolution + global_z]);
                }
            }
        }
        TripoDensitySlabCpu {
            resolution: resolution as u32,
            threshold,
            radius: 0.87,
            start_plane,
            cube_layers,
            density_values,
        }
    }

    fn stream_mesh(
        resolution: usize,
        threshold: f32,
        grid: &[f32],
        chunks: &[usize],
    ) -> TripoMeshCpu {
        let mut mesher = TripoDensityMesher::new(resolution as u32, threshold).unwrap();
        let mut boundary: Option<Vec<f32>> = None;
        let mut z_start = 0usize;
        for &cube_layers in chunks {
            assert!(cube_layers >= 1);
            let slab = slab_from_grid(
                resolution,
                threshold,
                grid,
                z_start,
                cube_layers,
                boundary.as_deref(),
            );
            mesher.push_slab(&slab).unwrap();
            boundary = Some(slab.last_plane_owned());
            z_start += cube_layers;
        }
        assert_eq!(z_start, resolution - 1);
        mesher.finish()
    }

    #[test]
    fn streaming_marching_cubes_matches_full_mesh_across_slab_splits() {
        let resolution = 9usize;
        let threshold = 0.75f32;
        let grid = synthetic_grid(resolution);
        assert!(grid.iter().any(|&value| value < threshold));
        assert!(grid.iter().any(|&value| value >= threshold));

        let expected_full = TripoDensityGridCpu {
            resolution: resolution as u32,
            threshold,
            radius: 0.87,
            density_values: grid.clone(),
        };
        let expected = TripoGeometryStage
            .assemble_cpu_owned(expected_full)
            .expect("full marching-cubes mesh");
        assert!(
            !expected.vertices.is_empty(),
            "synthetic grid has no surface"
        );
        assert!(!expected.faces.is_empty(), "synthetic grid has no faces");

        let layer_count = resolution - 1;
        let splits: Vec<(&str, Vec<usize>)> = vec![
            ("one cube layer per slab", vec![1; layer_count]),
            ("small slabs", vec![2, 2, 2, 2]),
            ("mid slabs", vec![3, 5]),
            ("full grid slab", vec![layer_count]),
        ];
        for (name, chunks) in splits {
            let streamed = stream_mesh(resolution, threshold, &grid, &chunks);
            assert_eq!(streamed.resolution, expected.resolution, "{name}");
            assert_eq!(
                streamed.threshold.to_bits(),
                expected.threshold.to_bits(),
                "{name}"
            );
            assert_eq!(streamed.faces, expected.faces, "{name}: faces mismatch");
            let streamed_bits: Vec<u32> = streamed.vertices.iter().map(|v| v.to_bits()).collect();
            let expected_bits: Vec<u32> = expected.vertices.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                streamed_bits, expected_bits,
                "{name}: vertex f32 bits mismatch"
            );
            assert!(streamed.vertex_colors.is_empty(), "{name}");
        }
    }

    #[test]
    fn streaming_marching_cubes_rejects_invalid_slabs() {
        let resolution = 4u32;
        let threshold = 0.5f32;
        let plane = (resolution as usize) * (resolution as usize);

        let mut mesher = TripoDensityMesher::new(resolution, threshold).unwrap();
        let short = TripoDensitySlabCpu {
            resolution,
            threshold,
            radius: 0.87,
            start_plane: 0,
            cube_layers: 1,
            density_values: vec![0.0; plane * 2 - 1],
        };
        assert!(mesher.push_slab(&short).is_err());

        let mut mesher = TripoDensityMesher::new(resolution, threshold).unwrap();
        let wrong_start = TripoDensitySlabCpu {
            resolution,
            threshold,
            radius: 0.87,
            start_plane: 1,
            cube_layers: 1,
            density_values: vec![0.0; plane * 2],
        };
        assert!(mesher.push_slab(&wrong_start).is_err());

        let mut mesher = TripoDensityMesher::new(resolution, threshold).unwrap();
        let wrong_resolution = TripoDensitySlabCpu {
            resolution: resolution + 1,
            threshold,
            radius: 0.87,
            start_plane: 0,
            cube_layers: 1,
            density_values: vec![0.0; plane * 2],
        };
        assert!(mesher.push_slab(&wrong_resolution).is_err());
    }
}
