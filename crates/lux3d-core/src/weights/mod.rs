mod auxiliary;
mod quantize;
pub mod shards;
pub use auxiliary::{
    AuxiliaryWeightSetPaths, AuxiliaryWeightsManifest, load_auxiliary_canonical_weights,
};
pub(crate) use candle_nn::VarBuilder;
pub use quantize::{
    QuantizeMergeSource, QuantizeOptions, QuantizeReport, QuantizeShardReport, dtype_from_name,
    dtype_name, quantize_auxiliary_checkpoint, quantize_checkpoint,
    quantize_checkpoint_with_merges, quantize_scribble_standalone, quantize_trellis2_shards,
    resolve_scribble_dit_source,
};
pub use shards::{
    GGUF_SHARD_OPTIONAL_KEY, GGUF_SHARD_PLAN_KEY, GGUF_SHARD_PREFIXES_KEY, GGUF_SHARD_ROLE_KEY,
    GGUF_SPLIT_COUNT_KEY, GGUF_SPLIT_NO_KEY, GGUF_SPLIT_TENSORS_COUNT_KEY, ShardSpec,
    TRELLIS2_DIT_PREFIXES, Trellis2ShardPlan, WeightShard, WeightShardSet, parse_shard_filename,
    shard_filename, top_level_prefix, validate_prefixes_disjoint,
};

use std::{
    collections::{BTreeMap, HashSet},
    fs,
    io::Read,
    path::{Path, PathBuf},
};

use candle_core::{DType, Device, quantized::gguf_file};
use hf_hub::api::sync::ApiBuilder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{Result, contracts::ModelFamily, error::Lux3dError};

pub(crate) const CANONICAL_FILENAME: &str = "model.safetensors";
pub(crate) const GGUF_FILENAME: &str = "model.gguf";
pub(crate) const GGUF_FAMILY_KEY: &str = "lux3d.family";
pub(crate) const GGUF_VARIANT_KEY: &str = "lux3d.variant";
pub(crate) const GGUF_RESOLVED_CONFIG_KEY: &str = "lux3d.resolved_config";
pub(crate) const TRIPOSG_SCRIBBLE_VARIANT: &str = "triposg-scribble";
pub(crate) const RESOLVED_CONFIG_FILENAME: &str = "resolved_config.json";
pub(crate) const MANIFEST_FILENAME: &str = "manifest.json";
pub(crate) const CHECKSUMS_FILENAME: &str = "checksums.json";
const REQUIRED_PACKAGE_FILES: [&str; 4] = [
    CANONICAL_FILENAME,
    RESOLVED_CONFIG_FILENAME,
    MANIFEST_FILENAME,
    CHECKSUMS_FILENAME,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RawWeightFormat {
    SafetensorsDirect,
    CheckpointFirst,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FutureWeightLoader {
    CandleMmapSafetensors,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonicalizationPlan {
    pub family: ModelFamily,
    pub raw_format: RawWeightFormat,
    pub raw_files: Box<[PathBuf]>,
    pub canonical_root: PathBuf,
    pub canonical_filename: String,
    pub future_loader: FutureWeightLoader,
    pub license_note: String,
}

pub type CanonicalWeightSet = CanonicalizationPlan;

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ModelAssetOptions {
    pub canonical_dir: Option<PathBuf>,
    pub cache_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CanonicalChecksumEntry {
    pub relative_path: String,
    pub sha256: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CanonicalChecksums {
    pub files: Vec<CanonicalChecksumEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CanonicalWeightsManifest {
    pub family: ModelFamily,
    /// Optional model variant inside a family (for example
    /// `triposg-scribble`). Absent for the original checkpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
    pub normalizer_version: u32,
    pub raw_files: Box<[String]>,
    pub canonical_file: String,
    pub resolved_config_file: String,
    pub tensor_count: usize,
    pub dtype_histogram: BTreeMap<String, usize>,
    pub source_checksums: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalWeightSetPaths {
    pub manifest: CanonicalWeightsManifest,
    pub canonical_file: PathBuf,
    pub resolved_config_file: PathBuf,
    pub manifest_file: PathBuf,
    pub checksums_file: PathBuf,
    /// `Some` for a standalone `model.gguf` that carries `resolved_config`
    /// in its metadata; `None` for safetensors packages.
    pub embedded_resolved_config: Option<serde_json::Value>,
    /// `Some` for a sharded GGUF weight set; `None` for safetensors packages
    /// and legacy monolithic `model.gguf` files.
    pub shards: Option<WeightShardSet>,
}

impl CanonicalWeightSetPaths {
    /// # Safety
    ///
    /// The returned builder is backed by a memory-mapped safetensors file.
    /// Callers must ensure the mapped file outlives every tensor/module created from the builder
    /// and that the file is not mutated while the mapping is in use.
    ///
    /// A sibling `model.gguf` takes precedence: GGUF containers are read
    /// lazily through [`VarBuilder::from_gguf`], which keeps quantized tensors
    /// packed for `get_quantized` and dequantizes the rest on demand. For a
    /// standalone package [`Self::canonical_file`] is the GGUF itself.
    pub unsafe fn var_builder(
        &self,
        dtype: DType,
        device: &Device,
    ) -> candle_core::Result<VarBuilder<'static>> {
        if let Some(shards) = &self.shards {
            return Err(candle_core::Error::Msg(format!(
                "sharded GGUF weight set ({} splits, first split `{}`) cannot be opened as one VarBuilder; \
                 route each stage prefix to its shard with `WeightShardSet::ensure_prefix_available` \
                 and `VarBuilder::from_gguf`",
                shards.split_count,
                shards.first_split_path().display()
            )));
        }
        let gguf_file = if is_gguf_path(&self.canonical_file) {
            self.canonical_file.clone()
        } else {
            self.canonical_file.with_file_name(GGUF_FILENAME)
        };
        if gguf_file.is_file() {
            return VarBuilder::from_gguf(&gguf_file, dtype, device);
        }
        unsafe {
            VarBuilder::from_mmaped_safetensors(
                std::slice::from_ref(&self.canonical_file),
                dtype,
                device,
            )
        }
    }

    pub fn read_resolved_config_json(&self) -> Result<serde_json::Value> {
        if let Some(config) = &self.embedded_resolved_config {
            return Ok(config.clone());
        }
        let body = fs::read_to_string(&self.resolved_config_file).map_err(|source| {
            Lux3dError::CanonicalManifestIo {
                path: self.resolved_config_file.clone(),
                source,
            }
        })?;
        serde_json::from_str(&body).map_err(|source| Lux3dError::CanonicalManifestJson {
            path: self.resolved_config_file.clone(),
            source,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightLocator {
    raw_model_dir: PathBuf,
    canonical_root: PathBuf,
}

impl WeightLocator {
    pub fn new(raw_model_dir: PathBuf, canonical_root: PathBuf) -> Self {
        Self {
            raw_model_dir,
            canonical_root,
        }
    }

    pub fn locate(&self, family: ModelFamily) -> Result<CanonicalizationPlan> {
        match family {
            ModelFamily::Pi3 => self.locate_pi3(),
            ModelFamily::Pi3x => self.locate_pi3x(),
            ModelFamily::TripoSr => self.locate_triposr(),
            ModelFamily::TripoSg => self.locate_triposg(),
            ModelFamily::Vggt => self.locate_vggt(),
            ModelFamily::Trellis2 => self.locate_trellis2(),
        }
    }

    fn locate_pi3(&self) -> Result<CanonicalizationPlan> {
        let raw = self.ensure_exists(self.raw_model_dir.join(CANONICAL_FILENAME))?;
        Ok(CanonicalizationPlan {
            family: ModelFamily::Pi3,
            raw_format: RawWeightFormat::SafetensorsDirect,
            raw_files: vec![raw].into_boxed_slice(),
            canonical_root: self.canonical_root.clone(),
            canonical_filename: CANONICAL_FILENAME.to_string(),
            future_loader: FutureWeightLoader::CandleMmapSafetensors,
            license_note: "Pi3 code is BSD-3-Clause; local weights remain non-commercial."
                .to_string(),
        })
    }

    fn locate_pi3x(&self) -> Result<CanonicalizationPlan> {
        let raw = self.ensure_exists(self.raw_model_dir.join(CANONICAL_FILENAME))?;
        let config = self.ensure_exists(self.raw_model_dir.join("config.json"))?;
        Ok(CanonicalizationPlan {
            family: ModelFamily::Pi3x,
            raw_format: RawWeightFormat::SafetensorsDirect,
            raw_files: vec![raw, config].into_boxed_slice(),
            canonical_root: self.canonical_root.clone(),
            canonical_filename: CANONICAL_FILENAME.to_string(),
            future_loader: FutureWeightLoader::CandleMmapSafetensors,
            license_note: "Pi3X code is BSD-3-Clause; local weights remain non-commercial."
                .to_string(),
        })
    }

    fn locate_triposr(&self) -> Result<CanonicalizationPlan> {
        let ckpt = self.ensure_exists(self.raw_model_dir.join("model.ckpt"))?;
        let config = self.ensure_exists(self.raw_model_dir.join("config.yaml"))?;

        Ok(CanonicalizationPlan {
            family: ModelFamily::TripoSr,
            raw_format: RawWeightFormat::CheckpointFirst,
            raw_files: vec![ckpt, config].into_boxed_slice(),
            canonical_root: self.canonical_root.clone(),
            canonical_filename: CANONICAL_FILENAME.to_string(),
            future_loader: FutureWeightLoader::CandleMmapSafetensors,
            license_note:
                "TripoSR code and weights are MIT; canonical safetensors stay outside vendor tree."
                    .to_string(),
        })
    }

    fn locate_vggt(&self) -> Result<CanonicalizationPlan> {
        let raw = self.ensure_exists(self.raw_model_dir.join(CANONICAL_FILENAME))?;
        let config = self.ensure_exists(self.raw_model_dir.join("config.json"))?;
        Ok(CanonicalizationPlan {
            family: ModelFamily::Vggt,
            raw_format: RawWeightFormat::SafetensorsDirect,
            raw_files: vec![raw, config].into_boxed_slice(),
            canonical_root: self.canonical_root.clone(),
            canonical_filename: CANONICAL_FILENAME.to_string(),
            future_loader: FutureWeightLoader::CandleMmapSafetensors,
            license_note: "VGGT code and original weights are CC-BY-NC-4.0 (non-commercial); the commercial checkpoint is distributed separately."
                .to_string(),
        })
    }

    /// TripoSG ships as a diffusers-style repo with three safetensors shards
    /// that share filenames across sibling directories. The raw file order
    /// below is the canonical merge order consumed by the Python normalizer.
    ///
    /// TripoSG-scribble adds a CLIP text encoder and tokenizer on top of the
    /// same layout, so a raw tree carrying `text_encoder/model.safetensors`
    /// selects the scribble plan automatically.
    fn locate_triposg(&self) -> Result<CanonicalizationPlan> {
        if self
            .raw_model_dir
            .join("text_encoder")
            .join("model.safetensors")
            .is_file()
        {
            return self.locate_triposg_scribble();
        }
        let transformer = self.ensure_exists(
            self.raw_model_dir
                .join("transformer")
                .join("diffusion_pytorch_model.safetensors"),
        )?;
        let vae = self.ensure_exists(
            self.raw_model_dir
                .join("vae")
                .join("diffusion_pytorch_model.safetensors"),
        )?;
        let image_encoder = self.ensure_exists(
            self.raw_model_dir
                .join("image_encoder_dinov2")
                .join("model.safetensors"),
        )?;
        let model_index = self.ensure_exists(self.raw_model_dir.join("model_index.json"))?;
        let preprocessor = self.ensure_exists(
            self.raw_model_dir
                .join("feature_extractor_dinov2")
                .join("preprocessor_config.json"),
        )?;
        let image_encoder_config = self.ensure_exists(
            self.raw_model_dir
                .join("image_encoder_dinov2")
                .join("config.json"),
        )?;
        let scheduler_config = self.ensure_exists(
            self.raw_model_dir
                .join("scheduler")
                .join("scheduler_config.json"),
        )?;
        let transformer_config =
            self.ensure_exists(self.raw_model_dir.join("transformer").join("config.json"))?;
        let vae_config = self.ensure_exists(self.raw_model_dir.join("vae").join("config.json"))?;

        Ok(CanonicalizationPlan {
            family: ModelFamily::TripoSg,
            raw_format: RawWeightFormat::SafetensorsDirect,
            raw_files: vec![
                transformer,
                vae,
                image_encoder,
                model_index,
                preprocessor,
                image_encoder_config,
                scheduler_config,
                transformer_config,
                vae_config,
            ]
            .into_boxed_slice(),
            canonical_root: self.canonical_root.clone(),
            canonical_filename: CANONICAL_FILENAME.to_string(),
            future_loader: FutureWeightLoader::CandleMmapSafetensors,
            license_note:
                "TripoSG code and weights are MIT; canonical safetensors stay outside vendor tree."
                    .to_string(),
        })
    }

    /// TripoSG-scribble raw layout: the regular TripoSG components plus a
    /// CLIP text encoder and its tokenizer. The order must stay in lockstep
    /// with `TRIPOSG_SCRIBBLE_RAW_FILES` in the Python normalizer.
    fn locate_triposg_scribble(&self) -> Result<CanonicalizationPlan> {
        let relative_files = [
            "transformer/diffusion_pytorch_model.safetensors",
            "vae/diffusion_pytorch_model.safetensors",
            "image_encoder_dinov2/model.safetensors",
            "text_encoder/model.safetensors",
            "model_index.json",
            "feature_extractor_dinov2/preprocessor_config.json",
            "image_encoder_dinov2/config.json",
            "scheduler/scheduler_config.json",
            "transformer/config.json",
            "vae/config.json",
            "text_encoder/config.json",
            "tokenizer/vocab.json",
            "tokenizer/merges.txt",
            "tokenizer/tokenizer_config.json",
            "tokenizer/special_tokens_map.json",
        ];
        let raw_files = relative_files
            .into_iter()
            .map(|relative| self.ensure_exists(self.raw_model_dir.join(relative)))
            .collect::<Result<Vec<_>>>()?;

        Ok(CanonicalizationPlan {
            family: ModelFamily::TripoSg,
            raw_format: RawWeightFormat::SafetensorsDirect,
            raw_files: raw_files.into_boxed_slice(),
            canonical_root: self.canonical_root.clone(),
            canonical_filename: CANONICAL_FILENAME.to_string(),
            future_loader: FutureWeightLoader::CandleMmapSafetensors,
            license_note:
                "TripoSG-scribble code and weights are MIT; canonical safetensors stay outside vendor tree."
                    .to_string(),
        })
    }

    /// TRELLIS.2-4B ships as a flat per-component layout: each stage is a
    /// `<name>.safetensors` + sibling `<name>.json` config pair under `ckpts/`,
    /// the dense sparse-structure decoder lives under `external/ss_dec/ckpts/`,
    /// and the DINOv3 conditioner under `external/dinov3/`. `pipeline.json`
    /// carries the sampler params, model table and normalization vectors.
    /// The raw file order below is the canonical merge order consumed by the
    /// Python normalizer (`tools/python_baseline/normalize_weights.py`).
    fn locate_trellis2(&self) -> Result<CanonicalizationPlan> {
        let ckpt_pairs = [
            "ss_flow_img_dit_1_3B_64_bf16",
            "slat_flow_img2shape_dit_1_3B_512_bf16",
            "slat_flow_img2shape_dit_1_3B_1024_bf16",
            "slat_flow_imgshape2tex_dit_1_3B_512_bf16",
            "slat_flow_imgshape2tex_dit_1_3B_1024_bf16",
            "shape_dec_next_dc_f16c32_fp16",
            "tex_dec_next_dc_f16c32_fp16",
        ];

        let mut raw_files = Vec::new();
        for stem in ckpt_pairs {
            raw_files.push(
                self.ensure_exists(
                    self.raw_model_dir
                        .join("ckpts")
                        .join(format!("{stem}.json")),
                )?,
            );
            raw_files.push(
                self.ensure_exists(
                    self.raw_model_dir
                        .join("ckpts")
                        .join(format!("{stem}.safetensors")),
                )?,
            );
        }
        raw_files.push(
            self.ensure_exists(
                self.raw_model_dir
                    .join("external")
                    .join("ss_dec")
                    .join("ckpts")
                    .join("ss_dec_conv3d_16l8_fp16.json"),
            )?,
        );
        raw_files.push(
            self.ensure_exists(
                self.raw_model_dir
                    .join("external")
                    .join("ss_dec")
                    .join("ckpts")
                    .join("ss_dec_conv3d_16l8_fp16.safetensors"),
            )?,
        );
        raw_files.push(
            self.ensure_exists(
                self.raw_model_dir
                    .join("external")
                    .join("dinov3")
                    .join("config.json"),
            )?,
        );
        raw_files.push(
            self.ensure_exists(
                self.raw_model_dir
                    .join("external")
                    .join("dinov3")
                    .join("model.safetensors"),
            )?,
        );
        raw_files.push(self.ensure_exists(self.raw_model_dir.join("pipeline.json"))?);

        Ok(CanonicalizationPlan {
            family: ModelFamily::Trellis2,
            raw_format: RawWeightFormat::SafetensorsDirect,
            raw_files: raw_files.into_boxed_slice(),
            canonical_root: self.canonical_root.clone(),
            canonical_filename: CANONICAL_FILENAME.to_string(),
            future_loader: FutureWeightLoader::CandleMmapSafetensors,
            license_note: "TRELLIS.2 code and the microsoft/TRELLIS.2-4B model card are MIT; the bundled DINOv3 encoder is a separately licensed gated Meta model; RMBG-2.0/BiRefNet ships as the separate `rmbg-2.0` package under CC-BY-NC-4.0."
                .to_string(),
        })
    }

    fn ensure_exists(&self, path: PathBuf) -> Result<PathBuf> {
        if path.is_file() {
            Ok(path)
        } else {
            Err(Lux3dError::MissingWeightFile { path })
        }
    }
}

pub fn ensure_canonical_weights(plan: &CanonicalizationPlan) -> Result<CanonicalWeightSetPaths> {
    load_canonical_package(plan.family, plan.canonical_root.clone(), Some(plan))
}

pub fn load_canonical_weights(
    family: ModelFamily,
    options: ModelAssetOptions,
) -> Result<CanonicalWeightSetPaths> {
    if let Some(path) = options.canonical_dir {
        if path.is_file() {
            if is_gguf_path(&path) {
                return load_gguf_file(family, path);
            }
            return Err(Lux3dError::CanonicalWeightsValidation {
                message: format!(
                    "`--model-path` file `{}` is not a GGUF; pass a package directory or a `.gguf` file",
                    path.display()
                ),
            });
        }
        return load_canonical_package(family, path, None);
    }

    let cache_root = cache_root(&options)?;
    let package_dir = package_dir(&cache_root, family);

    if let Ok(existing) = load_canonical_package(family, package_dir.clone(), None) {
        return Ok(existing);
    }

    download_canonical_package(family, &cache_root, &package_dir)?;
    load_canonical_package(family, package_dir, None)
}

fn cache_root(options: &ModelAssetOptions) -> Result<PathBuf> {
    if let Some(cache_dir) = &options.cache_dir {
        return Ok(cache_dir.clone());
    }

    // One model store for the whole install: `LUX3D_MODEL_CACHE` points the
    // default canonical-package root (and the HF download staging under it) at
    // the same tree the benchmark/e2e harnesses use, so a family is downloaded
    // once instead of once per cache location.
    if let Some(root) = std::env::var_os("LUX3D_MODEL_CACHE") {
        let root = PathBuf::from(root);
        if !root.as_os_str().is_empty() {
            return Ok(root);
        }
    }

    dirs::cache_dir()
        .map(|root| root.join("LuxRT").join("models"))
        .ok_or(Lux3dError::CacheDirUnavailable)
}

/// Drop the Hugging Face staging cache for `repo_id` after its files were
/// materialized into the package dir.
///
/// `copy_asset` copies every required file out of the hub cache, so keeping the
/// cache would store each model twice (13 GB + 11 GB of byte-identical blobs on
/// this checkout). The cache is only a download intermediate: a later
/// re-download simply fetches it again. Best-effort — a file still held open by
/// another process keeps the directory alive and the next run reuses it.
fn drop_hub_repo_cache(hub_cache: &Path, repo_id: &str) {
    let dir = hub_cache.join(format!("models--{}", repo_id.replace('/', "--")));
    let _ = fs::remove_dir_all(dir);
}

fn package_dir(cache_root: &Path, family: ModelFamily) -> PathBuf {
    cache_root.join(family.as_str())
}

fn download_canonical_package(
    family: ModelFamily,
    cache_root: &Path,
    package_dir: &Path,
) -> Result<()> {
    fs::create_dir_all(package_dir).map_err(|source| Lux3dError::ModelAssetIo {
        path: package_dir.to_path_buf(),
        source,
    })?;

    let hub_cache = cache_root.join("hf-hub");
    fs::create_dir_all(&hub_cache).map_err(|source| Lux3dError::ModelAssetIo {
        path: hub_cache.clone(),
        source,
    })?;

    let token = std::env::var("HF_TOKEN")
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());

    let api = ApiBuilder::from_env()
        .with_cache_dir(hub_cache.clone())
        .with_token(token)
        .with_user_agent("ferrismind", "LuxRT")
        .with_progress(false)
        .build()
        .map_err(|source| Lux3dError::ModelAssetResolution {
            message: format!(
                "failed to initialize Hugging Face API client for `{}`: {source}",
                family.huggingface_repo_id()
            ),
        })?;
    let repo = api.model(family.huggingface_repo_id().to_string());

    for filename in REQUIRED_PACKAGE_FILES {
        let fetched = repo
            .get(filename)
            .map_err(|source| Lux3dError::ModelAssetResolution {
                message: format!(
                    "failed to download `{filename}` from `{}`: {source}",
                    family.huggingface_repo_id()
                ),
            })?;
        copy_asset(&fetched, &package_dir.join(filename))?;
    }

    // Single copy on disk: the package dir now holds every required file.
    drop_hub_repo_cache(&hub_cache, family.huggingface_repo_id());

    Ok(())
}

fn copy_asset(source: &Path, target: &Path) -> Result<()> {
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent).map_err(|source_err| Lux3dError::ModelAssetIo {
            path: parent.to_path_buf(),
            source: source_err,
        })?;
    }
    fs::copy(source, target).map_err(|source_err| Lux3dError::ModelAssetIo {
        path: target.to_path_buf(),
        source: source_err,
    })?;
    Ok(())
}

fn load_canonical_package(
    family: ModelFamily,
    package_dir: PathBuf,
    expected_plan: Option<&CanonicalizationPlan>,
) -> Result<CanonicalWeightSetPaths> {
    let manifest_file = package_dir.join(MANIFEST_FILENAME);
    let checksums_file = package_dir.join(CHECKSUMS_FILENAME);
    let canonical_file = package_dir.join(CANONICAL_FILENAME);
    let resolved_config_file = package_dir.join(RESOLVED_CONFIG_FILENAME);
    let gguf_file = package_dir.join(GGUF_FILENAME);

    // A standalone quantized package contains only `model.gguf`; it embeds
    // the resolved config in GGUF metadata. Normalization plans still require
    // the safetensors source. When no standalone file is present, look for a
    // unique sharded GGUF first split in the directory.
    if !canonical_file.is_file() {
        if expected_plan.is_none() {
            if gguf_file.is_file() {
                return load_gguf_file(family, gguf_file);
            }
            if let Some(first_split) = discover_first_split(&package_dir)? {
                return load_sharded_gguf_from_first_split(family, first_split);
            }
        }
        return Err(Lux3dError::MissingCanonicalArtifact {
            path: canonical_file,
        });
    }

    for required in [
        manifest_file.clone(),
        checksums_file.clone(),
        canonical_file.clone(),
        resolved_config_file.clone(),
    ] {
        if !required.is_file() {
            return Err(Lux3dError::MissingCanonicalArtifact { path: required });
        }
    }

    let manifest = read_manifest(&manifest_file)?;
    validate_runtime_manifest(expected_plan, family, &manifest)?;

    let checksums = read_checksums(&checksums_file)?;
    validate_checksums(&package_dir, &checksums)?;

    Ok(CanonicalWeightSetPaths {
        manifest,
        canonical_file,
        resolved_config_file,
        manifest_file,
        checksums_file,
        embedded_resolved_config: None,
        shards: None,
    })
}

fn load_gguf_file(family: ModelFamily, gguf_file: PathBuf) -> Result<CanonicalWeightSetPaths> {
    let split_named_first = if let Some((prefix, split_no, split_count)) =
        parse_shard_filename(&gguf_file)
    {
        if split_no != 0 {
            let first_split = shard_filename(&prefix, 0, split_count);
            return Err(Lux3dError::CanonicalWeightsValidation {
                message: format!(
                    "GGUF `{}` is shard {} of {}, not the first split; open the first split `{}` instead",
                    gguf_file.display(),
                    split_no + 1,
                    split_count,
                    first_split.display()
                ),
            });
        }
        true
    } else {
        false
    };
    let content = read_gguf_content(&gguf_file)?;
    if is_sharded_gguf(&content) {
        return load_sharded_gguf(family, gguf_file, content);
    }
    if split_named_first {
        return Err(split_style_without_metadata_error(&gguf_file));
    }
    load_standalone_gguf_from_content(family, gguf_file, &content)
}

fn split_style_without_metadata_error(path: &Path) -> Lux3dError {
    validation(format!(
        "GGUF `{}` has split-style filename but no GGUF split metadata",
        path.display()
    ))
}

fn load_standalone_gguf_from_content(
    family: ModelFamily,
    gguf_file: PathBuf,
    content: &gguf_file::Content,
) -> Result<CanonicalWeightSetPaths> {
    let standalone = standalone_metadata_from_content(&gguf_file, family.as_str(), content)?;
    let manifest = CanonicalWeightsManifest {
        family,
        variant: None,
        normalizer_version: 0,
        raw_files: Box::default(),
        canonical_file: GGUF_FILENAME.to_string(),
        resolved_config_file: GGUF_FILENAME.to_string(),
        tensor_count: standalone.tensor_count,
        dtype_histogram: standalone.dtype_histogram,
        source_checksums: BTreeMap::new(),
    };

    Ok(CanonicalWeightSetPaths {
        manifest,
        canonical_file: gguf_file.clone(),
        resolved_config_file: gguf_file.clone(),
        manifest_file: gguf_file.clone(),
        checksums_file: gguf_file,
        embedded_resolved_config: Some(standalone.resolved_config),
        shards: None,
    })
}

fn discover_first_split(dir: &Path) -> Result<Option<PathBuf>> {
    if !dir.is_dir() {
        return Ok(None);
    }
    let entries = fs::read_dir(dir).map_err(|source| Lux3dError::ModelAssetIo {
        path: dir.to_path_buf(),
        source,
    })?;
    let mut first_splits: Vec<PathBuf> = Vec::new();
    let mut non_first: Vec<(PathBuf, PathBuf, u16)> = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|source| Lux3dError::ModelAssetIo {
            path: dir.to_path_buf(),
            source,
        })?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some((prefix, split_no, split_count)) = parse_shard_filename(&path) else {
            continue;
        };
        if split_no == 0 {
            first_splits.push(path);
        } else {
            non_first.push((path, prefix, split_count));
        }
    }
    first_splits.sort();
    if first_splits.len() > 1 {
        let listed = first_splits
            .iter()
            .map(|path| format!("`{}`", path.display()))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(Lux3dError::CanonicalWeightsValidation {
            message: format!(
                "directory `{}` contains multiple GGUF first-split shards ({listed}); pass the intended first split path explicitly",
                dir.display()
            ),
        });
    }
    if let Some(first) = first_splits.into_iter().next() {
        return Ok(Some(first));
    }
    if let Some((path, prefix, split_count)) = non_first.into_iter().next() {
        let expected = shard_filename(&prefix, 0, split_count);
        return Err(Lux3dError::CanonicalWeightsValidation {
            message: format!(
                "directory `{}` contains GGUF shard `{}` but no first split; open the first split `{}` instead",
                dir.display(),
                path.display(),
                expected.display()
            ),
        });
    }
    Ok(None)
}

fn load_sharded_gguf_from_first_split(
    family: ModelFamily,
    first_split: PathBuf,
) -> Result<CanonicalWeightSetPaths> {
    if let Some((_, split_no, split_count)) = parse_shard_filename(&first_split) {
        if split_no != 0 {
            let prefix = parse_shard_filename(&first_split)
                .map(|(prefix, _, _)| prefix)
                .unwrap_or_else(|| first_split.clone());
            let expected = shard_filename(&prefix, 0, split_count);
            return Err(Lux3dError::CanonicalWeightsValidation {
                message: format!(
                    "GGUF `{}` is shard {} of {}, not the first split; open the first split `{}` instead",
                    first_split.display(),
                    split_no + 1,
                    split_count,
                    expected.display()
                ),
            });
        }
    }
    let content = read_gguf_content(&first_split)?;
    if !is_sharded_gguf(&content) {
        return Err(split_style_without_metadata_error(&first_split));
    }
    load_sharded_gguf(family, first_split, content)
}

fn load_sharded_gguf(
    family: ModelFamily,
    first_split: PathBuf,
    first_content: gguf_file::Content,
) -> Result<CanonicalWeightSetPaths> {
    if family != ModelFamily::Trellis2 {
        return Err(validation(format!(
            "sharded GGUF packages are only supported for family `trellis2`, requested `{family}`"
        )));
    }
    let Some((prefix, filename_split_no, filename_split_count)) =
        parse_shard_filename(&first_split)
    else {
        return Err(validation(format!(
            "GGUF `{}` carries split metadata but does not use the `<prefix>-00001-of-0000N.gguf` split naming convention; shard files must be named by split, not `{}`",
            first_split.display(),
            first_split
                .file_name()
                .and_then(|value| value.to_str())
                .unwrap_or("model.gguf")
        )));
    };
    if filename_split_no != 0 {
        let expected = shard_filename(&prefix, 0, filename_split_count);
        return Err(validation(format!(
            "GGUF `{}` is shard {} of {}, not the first split; open the first split `{}` instead",
            first_split.display(),
            filename_split_no + 1,
            filename_split_count,
            expected.display()
        )));
    }

    let split_no = required_split_u16(&first_content, GGUF_SPLIT_NO_KEY, &first_split)?;
    if split_no != 0 {
        return Err(validation(format!(
            "GGUF `{}` first-split filename disagrees with metadata `{GGUF_SPLIT_NO_KEY} = {split_no}`; the file is corrupt or mislabeled",
            first_split.display()
        )));
    }
    let split_count = required_split_u16(&first_content, GGUF_SPLIT_COUNT_KEY, &first_split)?;
    if split_count == 0 {
        return Err(validation(format!(
            "GGUF `{}` declares `{GGUF_SPLIT_COUNT_KEY}` = 0",
            first_split.display()
        )));
    }
    if split_count != filename_split_count {
        return Err(validation(format!(
            "GGUF shard `{}` filename declares {filename_split_count} splits but `{GGUF_SPLIT_COUNT_KEY}` is {split_count}",
            first_split.display()
        )));
    }
    let declared_i32 =
        required_split_i32(&first_content, GGUF_SPLIT_TENSORS_COUNT_KEY, &first_split)?;
    if declared_i32 < 0 {
        return Err(validation(format!(
            "GGUF shard `{}` declares a negative `{GGUF_SPLIT_TENSORS_COUNT_KEY}` ({declared_i32})",
            first_split.display()
        )));
    }
    let declared_tensor_count = declared_i32 as usize;

    let Some(stated_family) = optional_gguf_string(&first_content, GGUF_FAMILY_KEY, &first_split)?
    else {
        return Err(validation(format!(
            "sharded GGUF first split `{}` is missing `{GGUF_FAMILY_KEY}`",
            first_split.display()
        )));
    };
    if stated_family != family.as_str() {
        return Err(validation(format!(
            "sharded GGUF `{}` is for family `{stated_family}`, requested `{}`",
            first_split.display(),
            family.as_str()
        )));
    }
    let Some(resolved) =
        optional_gguf_string(&first_content, GGUF_RESOLVED_CONFIG_KEY, &first_split)?
    else {
        return Err(validation(format!(
            "sharded GGUF first split `{}` has no embedded `{GGUF_RESOLVED_CONFIG_KEY}`",
            first_split.display()
        )));
    };
    let resolved_config: serde_json::Value = serde_json::from_str(resolved).map_err(|source| {
        validation(format!(
            "sharded GGUF `{}` has invalid embedded resolved config: {source}",
            first_split.display()
        ))
    })?;

    let Some(plan_json) = optional_gguf_string(&first_content, GGUF_SHARD_PLAN_KEY, &first_split)?
    else {
        return Err(validation(format!(
            "sharded GGUF first split `{}` is missing `{GGUF_SHARD_PLAN_KEY}`",
            first_split.display()
        )));
    };
    let plan = Trellis2ShardPlan::from_json(plan_json)?;
    let canonical_plan = Trellis2ShardPlan::canonical();
    if plan != canonical_plan {
        return Err(validation(format!(
            "sharded GGUF `{}` carries a shard plan that does not match the canonical TRELLIS.2 plan",
            first_split.display()
        )));
    }
    let split_count_usize = split_count as usize;
    if split_count_usize > plan.shards.len() {
        return Err(validation(format!(
            "GGUF `{}` declares {split_count} splits but the shard plan has only {}",
            first_split.display(),
            plan.shards.len()
        )));
    }
    for index in 0..split_count_usize {
        if plan.spec(index as u16).is_none() {
            return Err(validation(format!(
                "GGUF `{}` declares split {} but the shard plan has no spec for it",
                first_split.display(),
                index
            )));
        }
    }

    let base_spec = plan.spec(0).expect("canonical plan has split 0");
    validate_shard_metadata(&first_content, base_spec, &first_split)?;
    validate_shard_tensors(&first_content, base_spec, &first_split)?;
    let mut seen_tensors: HashSet<String> = first_content.tensor_infos.keys().cloned().collect();
    let mut shards_vec = vec![weight_shard_from_content(
        base_spec,
        first_split.clone(),
        &first_content,
    )];

    for sibling_split_no in 1..split_count {
        let spec = plan
            .spec(sibling_split_no)
            .expect("validated split spec exists");
        let sibling_path = shard_filename(&prefix, sibling_split_no, split_count);
        if !sibling_path.is_file() {
            if spec.optional {
                continue;
            }
            return Err(validation(format!(
                "missing required GGUF shard {} of {} (`{}`) at `{}`",
                sibling_split_no + 1,
                split_count,
                spec.role,
                sibling_path.display()
            )));
        }
        let sibling_content = read_gguf_content(&sibling_path)?;
        let sibling_split_no_meta =
            required_split_u16(&sibling_content, GGUF_SPLIT_NO_KEY, &sibling_path)?;
        if sibling_split_no_meta != sibling_split_no {
            return Err(validation(format!(
                "GGUF shard `{}` declares `{GGUF_SPLIT_NO_KEY}` = {sibling_split_no_meta}, expected {sibling_split_no}",
                sibling_path.display()
            )));
        }
        let sibling_split_count =
            required_split_u16(&sibling_content, GGUF_SPLIT_COUNT_KEY, &sibling_path)?;
        if sibling_split_count != split_count {
            return Err(validation(format!(
                "GGUF shard `{}` declares `{GGUF_SPLIT_COUNT_KEY}` = {sibling_split_count}, expected {split_count}",
                sibling_path.display()
            )));
        }
        let sibling_declared = required_split_i32(
            &sibling_content,
            GGUF_SPLIT_TENSORS_COUNT_KEY,
            &sibling_path,
        )?;
        if sibling_declared != declared_i32 {
            return Err(validation(format!(
                "GGUF shard `{}` declares `{GGUF_SPLIT_TENSORS_COUNT_KEY}` = {sibling_declared}, expected {declared_i32}",
                sibling_path.display()
            )));
        }
        if let Some(sibling_family) =
            optional_gguf_string(&sibling_content, GGUF_FAMILY_KEY, &sibling_path)?
        {
            if sibling_family != family.as_str() {
                return Err(validation(format!(
                    "GGUF shard `{}` is for family `{sibling_family}`, expected `{}`",
                    sibling_path.display(),
                    family.as_str()
                )));
            }
        }
        validate_shard_metadata(&sibling_content, spec, &sibling_path)?;
        for name in sibling_content.tensor_infos.keys() {
            if !seen_tensors.insert(name.clone()) {
                return Err(validation(format!(
                    "duplicate tensor `{name}` across GGUF shards (split {sibling_split_no} `{}` repeats an earlier shard's tensor)",
                    sibling_path.display()
                )));
            }
        }
        validate_shard_tensors(&sibling_content, spec, &sibling_path)?;
        shards_vec.push(weight_shard_from_content(
            spec,
            sibling_path,
            &sibling_content,
        ));
    }

    let present_tensor_count: usize = shards_vec.iter().map(|shard| shard.tensor_count).sum();
    if present_tensor_count > declared_tensor_count {
        return Err(validation(format!(
            "present GGUF shard tensors ({present_tensor_count}) exceed declared `{GGUF_SPLIT_TENSORS_COUNT_KEY}` ({declared_tensor_count})"
        )));
    }
    if shards_vec.len() == split_count_usize && present_tensor_count != declared_tensor_count {
        return Err(validation(format!(
            "all {split_count} GGUF shards are present but their tensor counts sum to {present_tensor_count}, declared `{GGUF_SPLIT_TENSORS_COUNT_KEY}` is {declared_tensor_count}"
        )));
    }

    let mut dtype_histogram = BTreeMap::new();
    for shard in &shards_vec {
        for (dtype, count) in &shard.dtype_histogram {
            *dtype_histogram.entry(dtype.clone()).or_insert(0usize) += count;
        }
    }
    let first_name = first_split
        .file_name()
        .and_then(|value| value.to_str())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| GGUF_FILENAME.to_string());
    let manifest = CanonicalWeightsManifest {
        family,
        variant: None,
        normalizer_version: 0,
        raw_files: Box::default(),
        canonical_file: first_name.clone(),
        resolved_config_file: first_name,
        tensor_count: present_tensor_count,
        dtype_histogram,
        source_checksums: BTreeMap::new(),
    };
    let shard_set = WeightShardSet {
        plan,
        split_count,
        declared_tensor_count,
        shards: shards_vec,
    };

    Ok(CanonicalWeightSetPaths {
        manifest,
        canonical_file: first_split.clone(),
        resolved_config_file: first_split.clone(),
        manifest_file: first_split.clone(),
        checksums_file: first_split,
        embedded_resolved_config: Some(resolved_config),
        shards: Some(shard_set),
    })
}

fn validate_shard_metadata(
    content: &gguf_file::Content,
    spec: &ShardSpec,
    path: &Path,
) -> Result<()> {
    if let Some(value) = content.metadata.get(GGUF_SHARD_ROLE_KEY) {
        match value {
            gguf_file::Value::String(role) if role == &spec.role => {}
            gguf_file::Value::String(role) => {
                return Err(validation(format!(
                    "GGUF shard `{}` declares `{GGUF_SHARD_ROLE_KEY}` = `{role}`, expected `{}`",
                    path.display(),
                    spec.role
                )));
            }
            _ => {
                return Err(validation(format!(
                    "GGUF shard `{}` metadata `{GGUF_SHARD_ROLE_KEY}` must be a String",
                    path.display()
                )));
            }
        }
    }
    if let Some(value) = content.metadata.get(GGUF_SHARD_OPTIONAL_KEY) {
        match value {
            gguf_file::Value::Bool(optional) if *optional == spec.optional => {}
            gguf_file::Value::Bool(optional) => {
                return Err(validation(format!(
                    "GGUF shard `{}` declares `{GGUF_SHARD_OPTIONAL_KEY}` = {optional}, expected {}",
                    path.display(),
                    spec.optional
                )));
            }
            _ => {
                return Err(validation(format!(
                    "GGUF shard `{}` metadata `{GGUF_SHARD_OPTIONAL_KEY}` must be a Bool",
                    path.display()
                )));
            }
        }
    }
    if let Some(value) = content.metadata.get(GGUF_SHARD_PREFIXES_KEY) {
        let items = match value {
            gguf_file::Value::Array(items) => items,
            _ => {
                return Err(validation(format!(
                    "GGUF shard `{}` metadata `{GGUF_SHARD_PREFIXES_KEY}` must be an Array of Strings",
                    path.display()
                )));
            }
        };
        let mut actual = Vec::with_capacity(items.len());
        for item in items {
            match item {
                gguf_file::Value::String(prefix) => actual.push(prefix.clone()),
                _ => {
                    return Err(validation(format!(
                        "GGUF shard `{}` metadata `{GGUF_SHARD_PREFIXES_KEY}` must contain only Strings",
                        path.display()
                    )));
                }
            }
        }
        let mut expected = spec.prefixes.clone();
        actual.sort();
        expected.sort();
        if actual != expected {
            return Err(validation(format!(
                "GGUF shard `{}` declares `{GGUF_SHARD_PREFIXES_KEY}` = {actual:?}, expected {:?} for split {}",
                path.display(),
                expected,
                spec.split_no
            )));
        }
    }
    Ok(())
}

fn validate_shard_tensors(
    content: &gguf_file::Content,
    spec: &ShardSpec,
    path: &Path,
) -> Result<()> {
    for name in content.tensor_infos.keys() {
        let prefix = top_level_prefix(name);
        if !spec.prefixes.iter().any(|item| item == prefix) {
            return Err(validation(format!(
                "GGUF shard `{}` contains tensor `{name}` with prefix `{prefix}`, which does not belong to split {} (`{}`: {})",
                path.display(),
                spec.split_no,
                spec.role,
                spec.prefixes.join(", ")
            )));
        }
    }
    Ok(())
}

fn weight_shard_from_content(
    spec: &ShardSpec,
    path: PathBuf,
    content: &gguf_file::Content,
) -> WeightShard {
    let mut dtype_histogram = BTreeMap::new();
    for info in content.tensor_infos.values() {
        *dtype_histogram
            .entry(quantize::dtype_name(info.ggml_dtype).to_string())
            .or_insert(0usize) += 1;
    }
    WeightShard {
        split_no: spec.split_no,
        role: spec.role.clone(),
        optional: spec.optional,
        prefixes: spec.prefixes.clone(),
        path,
        tensor_count: content.tensor_infos.len(),
        dtype_histogram,
    }
}

fn read_gguf_content(path: &Path) -> Result<gguf_file::Content> {
    let mut file = fs::File::open(path).map_err(|source| Lux3dError::ModelAssetIo {
        path: path.to_path_buf(),
        source,
    })?;
    let content = gguf_file::Content::read(&mut file).map_err(|source| {
        validation(format!(
            "failed to read GGUF `{}`: {source}",
            path.display()
        ))
    })?;
    drop(file);
    Ok(content)
}

fn is_sharded_gguf(content: &gguf_file::Content) -> bool {
    content.metadata.contains_key(GGUF_SPLIT_NO_KEY)
        || content.metadata.contains_key(GGUF_SPLIT_COUNT_KEY)
        || content.metadata.contains_key(GGUF_SPLIT_TENSORS_COUNT_KEY)
}

fn required_split_u16(content: &gguf_file::Content, key: &str, path: &Path) -> Result<u16> {
    match content.metadata.get(key) {
        Some(gguf_file::Value::U16(value)) => Ok(*value),
        Some(other) => Err(validation(format!(
            "GGUF `{}` metadata `{key}` must be U16, found {other:?}",
            path.display()
        ))),
        None => Err(validation(format!(
            "GGUF `{}` is missing required split metadata `{key}`",
            path.display()
        ))),
    }
}

fn required_split_i32(content: &gguf_file::Content, key: &str, path: &Path) -> Result<i32> {
    match content.metadata.get(key) {
        Some(gguf_file::Value::I32(value)) => Ok(*value),
        Some(other) => Err(validation(format!(
            "GGUF `{}` metadata `{key}` must be I32, found {other:?}",
            path.display()
        ))),
        None => Err(validation(format!(
            "GGUF `{}` is missing required split metadata `{key}`",
            path.display()
        ))),
    }
}

fn validation(message: impl Into<String>) -> Lux3dError {
    Lux3dError::CanonicalWeightsValidation {
        message: message.into(),
    }
}

pub(crate) struct StandaloneGgufMetadata {
    pub resolved_config: serde_json::Value,
    pub tensor_count: usize,
    pub dtype_histogram: BTreeMap<String, usize>,
}

/// Read the metadata required to use a GGUF as a standalone package.
pub(crate) fn read_standalone_gguf(
    gguf_file: &Path,
    expected_family: &str,
) -> Result<StandaloneGgufMetadata> {
    let content = read_gguf_content(gguf_file)?;
    standalone_metadata_from_content(gguf_file, expected_family, &content)
}

fn standalone_metadata_from_content(
    gguf_file: &Path,
    expected_family: &str,
    content: &gguf_file::Content,
) -> Result<StandaloneGgufMetadata> {
    if let Some(stated) = gguf_metadata_string(content, GGUF_FAMILY_KEY) {
        if stated != expected_family {
            return Err(Lux3dError::CanonicalWeightsValidation {
                message: format!(
                    "GGUF `{}` is for family `{stated}`, requested `{expected_family}`",
                    gguf_file.display()
                ),
            });
        }
    }
    let Some(resolved) = gguf_metadata_string(content, GGUF_RESOLVED_CONFIG_KEY) else {
        return Err(Lux3dError::CanonicalWeightsValidation {
            message: format!(
                "standalone GGUF `{}` has no embedded `{GGUF_RESOLVED_CONFIG_KEY}`; \
                 quantize from a canonical package that contains `{RESOLVED_CONFIG_FILENAME}`",
                gguf_file.display()
            ),
        });
    };
    let resolved_config: serde_json::Value = serde_json::from_str(resolved).map_err(|source| {
        Lux3dError::CanonicalWeightsValidation {
            message: format!(
                "GGUF `{}` has invalid embedded resolved config: {source}",
                gguf_file.display()
            ),
        }
    })?;

    let mut dtype_histogram = BTreeMap::new();
    for info in content.tensor_infos.values() {
        *dtype_histogram
            .entry(quantize::dtype_name(info.ggml_dtype).to_string())
            .or_insert(0usize) += 1;
    }

    Ok(StandaloneGgufMetadata {
        resolved_config,
        tensor_count: content.tensor_infos.len(),
        dtype_histogram,
    })
}

fn gguf_metadata_string<'a>(content: &'a gguf_file::Content, key: &str) -> Option<&'a str> {
    match content.metadata.get(key) {
        Some(gguf_file::Value::String(value)) => Some(value.as_str()),
        _ => None,
    }
}

fn optional_gguf_string<'a>(
    content: &'a gguf_file::Content,
    key: &str,
    path: &Path,
) -> Result<Option<&'a str>> {
    match content.metadata.get(key) {
        Some(gguf_file::Value::String(value)) => Ok(Some(value.as_str())),
        Some(_) => Err(validation(format!(
            "GGUF `{}` metadata `{key}` must be a String",
            path.display()
        ))),
        None => Ok(None),
    }
}

pub(crate) fn is_gguf_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
}

fn read_manifest(path: &Path) -> Result<CanonicalWeightsManifest> {
    let body = fs::read_to_string(path).map_err(|source| Lux3dError::CanonicalManifestIo {
        path: path.to_path_buf(),
        source,
    })?;
    serde_json::from_str(&body).map_err(|source| Lux3dError::CanonicalManifestJson {
        path: path.to_path_buf(),
        source,
    })
}

pub(crate) fn read_checksums(path: &Path) -> Result<CanonicalChecksums> {
    let body = fs::read_to_string(path).map_err(|source| Lux3dError::CanonicalChecksumsIo {
        path: path.to_path_buf(),
        source,
    })?;
    serde_json::from_str(&body).map_err(|source| Lux3dError::CanonicalChecksumsJson {
        path: path.to_path_buf(),
        source,
    })
}

fn validate_runtime_manifest(
    expected_plan: Option<&CanonicalizationPlan>,
    family: ModelFamily,
    manifest: &CanonicalWeightsManifest,
) -> Result<()> {
    if manifest.family != family {
        return Err(Lux3dError::CanonicalWeightsValidation {
            message: format!(
                "manifest family `{}` does not match requested family `{}`",
                manifest.family, family
            ),
        });
    }

    let normalized_canonical = normalize_manifest_path(&manifest.canonical_file);
    if normalized_canonical != CANONICAL_FILENAME {
        return Err(Lux3dError::CanonicalWeightsValidation {
            message: format!(
                "manifest canonical file `{}` does not point to `{}`",
                manifest.canonical_file, CANONICAL_FILENAME
            ),
        });
    }

    let normalized_config = normalize_manifest_path(&manifest.resolved_config_file);
    if normalized_config != RESOLVED_CONFIG_FILENAME {
        return Err(Lux3dError::CanonicalWeightsValidation {
            message: format!(
                "manifest resolved config `{}` does not point to `{}`",
                manifest.resolved_config_file, RESOLVED_CONFIG_FILENAME
            ),
        });
    }

    if let Some(plan) = expected_plan {
        validate_plan_provenance(plan, manifest)?;
    }

    Ok(())
}

fn validate_plan_provenance(
    plan: &CanonicalizationPlan,
    manifest: &CanonicalWeightsManifest,
) -> Result<()> {
    let expected_raw_files = provenance_keys(plan.raw_files.iter().map(|path| path.as_path()));
    let manifest_raw_files = provenance_keys(
        manifest
            .raw_files
            .iter()
            .map(|entry| Path::new(entry.as_str())),
    );

    if manifest_raw_files != expected_raw_files {
        return Err(Lux3dError::CanonicalWeightsValidation {
            message: format!(
                "manifest raw files {:?} do not match plan {:?}",
                manifest.raw_files, expected_raw_files
            ),
        });
    }

    let expected_canonical = plan
        .canonical_root
        .join(&plan.canonical_filename)
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or(CANONICAL_FILENAME)
        .to_string();
    if expected_canonical != normalize_manifest_path(&manifest.canonical_file) {
        return Err(Lux3dError::CanonicalWeightsValidation {
            message: format!(
                "manifest canonical file `{}` does not match plan `{}`",
                manifest.canonical_file, expected_canonical
            ),
        });
    }

    let mut expected_checksums = BTreeMap::new();
    for (key, raw_file) in expected_raw_files.iter().zip(plan.raw_files.iter()) {
        let digest = sha256_file(raw_file)?;
        expected_checksums.insert(key.clone(), digest);
    }

    let manifest_checksum_keys = provenance_keys(
        manifest
            .source_checksums
            .keys()
            .map(|key| Path::new(key.as_str())),
    );
    let manifest_checksums = manifest
        .source_checksums
        .values()
        .zip(manifest_checksum_keys)
        .map(|(digest, key)| (key, digest.clone()))
        .collect::<BTreeMap<_, _>>();

    if manifest_checksums != expected_checksums {
        return Err(Lux3dError::CanonicalWeightsValidation {
            message: format!(
                "manifest source checksums {:?} do not match plan {:?}",
                manifest.source_checksums, expected_checksums
            ),
        });
    }

    Ok(())
}

/// Compute provenance keys for raw weight files.
///
/// Files whose basename is unique across the list keep the historical bare
/// `<basename>` key. Basenames that occur more than once are keyed as
/// `<parent-dir-name>/<basename>` so sharded raw layouts (e.g. the TripoSG
/// `transformer/` and `vae/` shards that share a filename) stay
/// distinguishable. Every pre-existing family has unique basenames, so this is
/// a strict generalization of the old basename-only keys; keys for existing
/// manifests are byte-identical.
pub(crate) fn provenance_keys<'a, I>(raw_files: I) -> Vec<String>
where
    I: IntoIterator<Item = &'a Path>,
{
    let files: Vec<&Path> = raw_files.into_iter().collect();
    let mut basename_counts: BTreeMap<String, usize> = BTreeMap::new();
    for path in &files {
        *basename_counts.entry(raw_file_basename(path)).or_default() += 1;
    }
    files
        .iter()
        .map(|path| {
            let basename = raw_file_basename(path);
            if basename_counts.get(&basename).copied().unwrap_or_default() > 1 {
                match path
                    .parent()
                    .and_then(|parent| parent.file_name())
                    .and_then(|value| value.to_str())
                {
                    Some(parent) => format!("{parent}/{basename}"),
                    None => basename,
                }
            } else {
                basename
            }
        })
        .collect()
}

fn raw_file_basename(path: &Path) -> String {
    path.file_name()
        .and_then(|value| value.to_str())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| path.to_string_lossy().replace('\\', "/"))
}

pub(crate) fn validate_checksums(package_dir: &Path, checksums: &CanonicalChecksums) -> Result<()> {
    for entry in &checksums.files {
        let normalized = normalize_manifest_path(&entry.relative_path);
        let absolute_path = package_dir.join(&normalized);
        if !absolute_path.is_file() {
            return Err(Lux3dError::MissingCanonicalArtifact {
                path: absolute_path,
            });
        }
        let metadata =
            fs::metadata(&absolute_path).map_err(|source| Lux3dError::CanonicalChecksumsIo {
                path: absolute_path.clone(),
                source,
            })?;
        if metadata.len() != entry.size_bytes {
            return Err(Lux3dError::CanonicalWeightsValidation {
                message: format!(
                    "size mismatch for `{}`: manifest={}, actual={}",
                    entry.relative_path,
                    entry.size_bytes,
                    metadata.len()
                ),
            });
        }
        let digest = sha256_file(&absolute_path)?;
        if digest != entry.sha256 {
            return Err(Lux3dError::CanonicalWeightsValidation {
                message: format!(
                    "sha256 mismatch for `{}`: manifest={}, actual={}",
                    entry.relative_path, entry.sha256, digest
                ),
            });
        }
    }
    Ok(())
}

pub(crate) fn normalize_manifest_path(path: &str) -> String {
    Path::new(path)
        .file_name()
        .and_then(|value| value.to_str())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| path.replace('\\', "/"))
}

pub(crate) fn sha256_file(path: &Path) -> Result<String> {
    // Stream the digest: canonical packages include a single ~16 GB
    // `model.safetensors`, and reading it whole would require the same amount
    // of resident host RAM just to verify it (the Colab T4 runtime has 12.9 GB
    // and gets OOM-killed before the mmap-based loader ever runs).
    let mut file = fs::File::open(path).map_err(|source| Lux3dError::CanonicalChecksumsIo {
        path: path.to_path_buf(),
        source,
    })?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0u8; 8 * 1024 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|source| Lux3dError::CanonicalChecksumsIo {
                path: path.to_path_buf(),
                source,
            })?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    Ok(format!("{:x}", digest.finalize()))
}
