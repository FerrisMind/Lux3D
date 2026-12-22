//! Sharded GGUF weight sets for TRELLIS.2.
//!
//! The monolithic standalone GGUF is split into additive shards following the
//! llama.cpp `split.no` / `split.count` / `split.tensors.count` convention:
//!
//! - split 0 (`base`, required): shared conditioning and decoder weights;
//! - split 1 (`512`, optional): the 512 flow DiTs;
//! - split 2 (`resolutions-1024-1536`, optional): the 1024/1536 flow DiTs;
//! - split 3 (`texture-mesh`, optional): the `shape_enc` stage.
//!
//! Tensor assignment is by top-level canonical prefix. The plan is identical
//! for every dtype; the first split carries the full canonical plan while
//! sibling shards carry split/shard metadata only.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use crate::{Result, error::Lux3dError};

/// GGUF metadata key: 0-based split index (`U16`).
pub const GGUF_SPLIT_NO_KEY: &str = "split.no";
/// GGUF metadata key: total number of shards in the set (`U16`).
pub const GGUF_SPLIT_COUNT_KEY: &str = "split.count";
/// GGUF metadata key: total tensor count across the full shard set (`I32`).
pub const GGUF_SPLIT_TENSORS_COUNT_KEY: &str = "split.tensors.count";
/// GGUF metadata key: JSON-encoded [`Trellis2ShardPlan`] (`String`).
pub const GGUF_SHARD_PLAN_KEY: &str = "lux3d.shard_plan";
/// GGUF metadata key: shard role (`String`).
pub const GGUF_SHARD_ROLE_KEY: &str = "lux3d.shard.role";
/// GGUF metadata key: whether the shard may be absent (`Bool`).
pub const GGUF_SHARD_OPTIONAL_KEY: &str = "lux3d.shard.optional";
/// GGUF metadata key: tensor prefixes owned by the shard (`Array<String>`).
pub const GGUF_SHARD_PREFIXES_KEY: &str = "lux3d.shard.prefixes";

/// Top-level tensor prefixes whose rank-2 `*.weight` tensors are quantized
/// with the primary dtype in sharded TRELLIS.2 packages.
pub const TRELLIS2_DIT_PREFIXES: [&str; 5] = [
    "ss_flow",
    "shape_dit_512",
    "shape_dit_1024",
    "tex_dit_512",
    "tex_dit_1024",
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShardSpec {
    pub split_no: u16,
    pub role: String,
    pub optional: bool,
    pub prefixes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Trellis2ShardPlan {
    pub shards: Vec<ShardSpec>,
}

impl Trellis2ShardPlan {
    /// Canonical four-split TRELLIS.2 plan.
    pub fn canonical() -> Self {
        Self {
            shards: vec![
                ShardSpec {
                    split_no: 0,
                    role: "base".to_string(),
                    optional: false,
                    prefixes: ["image_cond", "ss_flow", "ss_dec", "shape_dec", "tex_dec"]
                        .into_iter()
                        .map(str::to_string)
                        .collect(),
                },
                ShardSpec {
                    split_no: 1,
                    role: "512".to_string(),
                    optional: true,
                    prefixes: ["shape_dit_512", "tex_dit_512"]
                        .into_iter()
                        .map(str::to_string)
                        .collect(),
                },
                ShardSpec {
                    split_no: 2,
                    role: "resolutions-1024-1536".to_string(),
                    optional: true,
                    prefixes: ["shape_dit_1024", "tex_dit_1024"]
                        .into_iter()
                        .map(str::to_string)
                        .collect(),
                },
                ShardSpec {
                    split_no: 3,
                    role: "texture-mesh".to_string(),
                    optional: true,
                    prefixes: ["shape_enc"].into_iter().map(str::to_string).collect(),
                },
            ],
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.shards.is_empty() {
            return Err(validation(
                "GGUF shard plan must contain at least one shard",
            ));
        }
        for (index, spec) in self.shards.iter().enumerate() {
            if spec.split_no as usize != index {
                return Err(validation(format!(
                    "GGUF shard plan splits must be contiguous from 0; found split {} at position {index}",
                    spec.split_no
                )));
            }
            if spec.role.trim().is_empty() {
                return Err(validation(format!(
                    "GGUF shard plan split {} has an empty role",
                    spec.split_no
                )));
            }
            if spec.prefixes.is_empty() {
                return Err(validation(format!(
                    "GGUF shard plan split {} (`{}`) has no tensor prefixes",
                    spec.split_no, spec.role
                )));
            }
            for prefix in &spec.prefixes {
                if prefix.is_empty() || prefix.trim() != prefix || prefix.contains('.') {
                    return Err(validation(format!(
                        "GGUF shard plan split {} has invalid tensor prefix `{prefix}`; prefixes must be non-empty top-level names",
                        spec.split_no
                    )));
                }
            }
        }
        let base = &self.shards[0];
        if base.optional {
            return Err(validation(
                "GGUF shard plan split 0 (base shard) must be required",
            ));
        }
        validate_prefixes_disjoint(&self.shards)
    }

    pub fn spec(&self, split_no: u16) -> Option<&ShardSpec> {
        self.shards.iter().find(|spec| spec.split_no == split_no)
    }

    pub fn spec_for_prefix(&self, prefix: &str) -> Option<&ShardSpec> {
        self.shards
            .iter()
            .find(|spec| spec.prefixes.iter().any(|item| item == prefix))
    }

    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|source| Lux3dError::CanonicalWeightsValidation {
            message: format!("failed to serialize GGUF shard plan: {source}"),
        })
    }

    pub fn from_json(json: &str) -> Result<Self> {
        let plan: Self = serde_json::from_str(json).map_err(|source| {
            Lux3dError::CanonicalWeightsValidation {
                message: format!("failed to parse GGUF shard plan: {source}"),
            }
        })?;
        plan.validate()?;
        Ok(plan)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightShard {
    pub split_no: u16,
    pub role: String,
    pub optional: bool,
    pub prefixes: Vec<String>,
    pub path: PathBuf,
    pub tensor_count: usize,
    pub dtype_histogram: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightShardSet {
    pub plan: Trellis2ShardPlan,
    pub split_count: u16,
    pub declared_tensor_count: usize,
    /// Present shards ordered by `split_no`; missing optional shards are
    /// simply absent.
    pub shards: Vec<WeightShard>,
}

impl WeightShardSet {
    pub fn shard_for_split(&self, split_no: u16) -> Option<&WeightShard> {
        self.shards.iter().find(|shard| shard.split_no == split_no)
    }

    pub fn shard_for_prefix(&self, prefix: &str) -> Option<&WeightShard> {
        self.shards
            .iter()
            .find(|shard| shard.prefixes.iter().any(|item| item == prefix))
    }

    pub fn spec_for_prefix(&self, prefix: &str) -> Option<&ShardSpec> {
        self.plan.spec_for_prefix(prefix)
    }

    /// Resolve the shard that owns `prefix`, or return a missing-shard error
    /// naming `requested` and the expected shard path.
    pub fn ensure_prefix_available(&self, prefix: &str, requested: &str) -> Result<&WeightShard> {
        let Some(spec) = self.plan.spec_for_prefix(prefix) else {
            return Err(validation(format!(
                "{requested} requested tensor prefix `{prefix}`, which is not assigned to any shard in this GGUF shard set"
            )));
        };
        match self.shard_for_split(spec.split_no) {
            Some(shard) => Ok(shard),
            None => Err(self.missing_shard_error(spec.split_no, requested)),
        }
    }

    pub fn missing_shard_error(&self, split_no: u16, requested: &str) -> Lux3dError {
        let expected_path = self.expected_shard_path(split_no);
        let filename_split_count = self.filename_split_count(split_no);
        match self.plan.spec(split_no) {
            Some(spec) => {
                let kind = if spec.optional {
                    "optional"
                } else {
                    "required"
                };
                validation(format!(
                    "{requested} requires {kind} GGUF shard {} of {} (`{}`, prefixes: {}) at `{}`, which is not present in this shard set",
                    spec.split_no + 1,
                    filename_split_count,
                    spec.role,
                    spec.prefixes.join(", "),
                    expected_path.display()
                ))
            }
            None => validation(format!(
                "{requested} requires GGUF shard {} of {} at `{}`, which is not part of this {}-shard set",
                split_no + 1,
                filename_split_count,
                expected_path.display(),
                self.split_count
            )),
        }
    }

    pub fn first_split_path(&self) -> &Path {
        self.shards
            .iter()
            .find(|shard| shard.split_no == 0)
            .or_else(|| self.shards.first())
            .map(|shard| shard.path.as_path())
            .unwrap_or_else(|| Path::new(""))
    }

    fn filename_split_count(&self, split_no: u16) -> u16 {
        if split_no < self.split_count {
            self.split_count
        } else {
            u16::try_from(self.plan.shards.len()).unwrap_or(self.split_count)
        }
    }

    fn expected_shard_path(&self, split_no: u16) -> PathBuf {
        let first = self.first_split_path();
        let filename_split_count = self.filename_split_count(split_no);
        if let Some((prefix, _, _)) = parse_shard_filename(first) {
            return shard_filename(&prefix, split_no, filename_split_count);
        }
        let parent = first.parent().unwrap_or_else(|| Path::new(""));
        let stem = first
            .file_stem()
            .and_then(|value| value.to_str())
            .unwrap_or("model");
        shard_filename(&parent.join(stem), split_no, filename_split_count)
    }
}

/// `<prefix>-{split_no+1:05}-of-{split_count:05}.gguf`.
pub fn shard_filename(prefix: &Path, split_no: u16, split_count: u16) -> PathBuf {
    let parent = prefix.parent().unwrap_or_else(|| Path::new(""));
    let stem = prefix
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("");
    parent.join(format!(
        "{stem}-{:05}-of-{:05}.gguf",
        split_no + 1,
        split_count
    ))
}

/// Parse `<prefix>-{split_no+1:05}-of-{split_count:05}.gguf`.
///
/// Returns `(prefix_path, split_no_0_based, split_count)`. Prefixes may
/// themselves contain hyphens.
pub fn parse_shard_filename(path: &Path) -> Option<(PathBuf, u16, u16)> {
    let file_name = path.file_name()?.to_str()?;
    let stem = file_name.strip_suffix(".gguf")?;
    let (rest, count_part) = stem.rsplit_once('-')?;
    let (prefix_and_split, of_part) = rest.rsplit_once('-')?;
    if of_part != "of" {
        return None;
    }
    let (prefix_name, split_part) = prefix_and_split.rsplit_once('-')?;
    if prefix_name.is_empty()
        || split_part.len() != 5
        || count_part.len() != 5
        || !split_part.bytes().all(|byte| byte.is_ascii_digit())
        || !count_part.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let split_number: u16 = split_part.parse().ok()?;
    let split_count: u16 = count_part.parse().ok()?;
    if split_number == 0 || split_count == 0 || split_number > split_count {
        return None;
    }
    let parent = path.parent().unwrap_or_else(|| Path::new(""));
    let prefix = if parent.as_os_str().is_empty() {
        PathBuf::from(prefix_name)
    } else {
        parent.join(prefix_name)
    };
    Some((prefix, split_number - 1, split_count))
}

/// Top-level canonical tensor prefix (`shape_dit_512.blocks...` -> `shape_dit_512`).
pub fn top_level_prefix(tensor_name: &str) -> &str {
    tensor_name
        .split_once('.')
        .map(|(prefix, _)| prefix)
        .unwrap_or(tensor_name)
}

pub fn validate_prefixes_disjoint(specs: &[ShardSpec]) -> Result<()> {
    let mut seen: BTreeMap<&str, u16> = BTreeMap::new();
    for spec in specs {
        for prefix in &spec.prefixes {
            if prefix.is_empty() {
                return Err(validation(format!(
                    "GGUF shard plan split {} has an empty tensor prefix",
                    spec.split_no
                )));
            }
            if let Some(existing) = seen.insert(prefix.as_str(), spec.split_no) {
                return Err(validation(format!(
                    "GGUF shard plan assigns tensor prefix `{prefix}` to both split {existing} and split {}",
                    spec.split_no
                )));
            }
        }
    }
    Ok(())
}

fn validation(message: impl Into<String>) -> Lux3dError {
    Lux3dError::CanonicalWeightsValidation {
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        path::{Path, PathBuf},
    };

    use candle_core::{
        DType, Device, Tensor,
        quantized::{GgmlDType, QTensor, gguf_file},
    };

    use crate::{
        ModelAssetOptions, ModelFamily,
        error::Lux3dError,
        weights::{GGUF_FAMILY_KEY, GGUF_RESOLVED_CONFIG_KEY, load_canonical_weights},
    };

    use super::*;

    const RESOLVED_CONFIG: &str = r#"{"pipeline_args":{"steps":1},"stage_configs":{}}"#;

    fn scratch_dir(tag: &str) -> PathBuf {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("lux3d-shards-{tag}-{}-{stamp}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn qtensor_f16() -> QTensor {
        let device = Device::Cpu;
        let tensor = Tensor::zeros((2, 2), DType::F32, &device).unwrap();
        QTensor::quantize(&tensor, GgmlDType::F16).unwrap()
    }

    #[test]
    fn canonical_plan_has_four_disjoint_splits_and_roundtrips_json() {
        let plan = Trellis2ShardPlan::canonical();
        plan.validate().unwrap();
        assert_eq!(plan.shards.len(), 4);
        assert_eq!(plan.spec(0).unwrap().role, "base");
        assert!(!plan.spec(0).unwrap().optional);
        assert_eq!(plan.spec(1).unwrap().role, "512");
        assert!(plan.spec(1).unwrap().optional);
        assert_eq!(plan.spec(2).unwrap().role, "resolutions-1024-1536");
        assert!(plan.spec(2).unwrap().optional);
        assert_eq!(plan.spec(3).unwrap().role, "texture-mesh");
        assert!(plan.spec(3).unwrap().optional);
        assert_eq!(plan.spec_for_prefix("shape_dit_512").unwrap().split_no, 1);
        assert_eq!(plan.spec_for_prefix("shape_dit_1024").unwrap().split_no, 2);
        assert_eq!(plan.spec_for_prefix("shape_enc").unwrap().split_no, 3);
        assert!(plan.spec_for_prefix("unknown").is_none());

        let json = plan.to_json().unwrap();
        assert_eq!(Trellis2ShardPlan::from_json(&json).unwrap(), plan);

        let overlapping = Trellis2ShardPlan {
            shards: vec![
                ShardSpec {
                    split_no: 0,
                    role: "a".to_string(),
                    optional: false,
                    prefixes: vec!["shape_dit_512".to_string()],
                },
                ShardSpec {
                    split_no: 1,
                    role: "b".to_string(),
                    optional: true,
                    prefixes: vec!["shape_dit_512".to_string()],
                },
            ],
        };
        assert!(overlapping.validate().is_err());

        let missing_base = Trellis2ShardPlan {
            shards: vec![ShardSpec {
                split_no: 0,
                role: "base".to_string(),
                optional: true,
                prefixes: vec!["image_cond".to_string()],
            }],
        };
        assert!(missing_base.validate().is_err());
        assert!(Trellis2ShardPlan::from_json("{\"unknown\":1}").is_err());
    }

    #[test]
    fn shard_filename_roundtrip_handles_hyphens() {
        let prefix = Path::new("models/trellis2-q8_0-hyphen-name");
        for (split_no, split_count) in [(0u16, 3u16), (1, 3), (2, 3), (0, 2), (1, 2)] {
            let path = shard_filename(prefix, split_no, split_count);
            let file_name = path.file_name().unwrap().to_str().unwrap();
            assert_eq!(
                file_name,
                format!(
                    "trellis2-q8_0-hyphen-name-{:05}-of-{:05}.gguf",
                    split_no + 1,
                    split_count
                )
            );
            assert_eq!(
                parse_shard_filename(&path),
                Some((prefix.to_path_buf(), split_no, split_count))
            );
        }
        assert_eq!(
            parse_shard_filename(Path::new("trellis2-f16-00001-of-00003.gguf")),
            Some((PathBuf::from("trellis2-f16"), 0, 3))
        );
        assert!(parse_shard_filename(Path::new("model.gguf")).is_none());
        assert!(parse_shard_filename(Path::new("prefix-00000-of-00003.gguf")).is_none());
        assert!(parse_shard_filename(Path::new("prefix-00004-of-00003.gguf")).is_none());
        assert!(parse_shard_filename(Path::new("prefix-1-of-3.gguf")).is_none());
    }

    #[test]
    fn prefixes_must_be_disjoint_and_top_level_prefix_splits_once() {
        let specs = vec![
            ShardSpec {
                split_no: 0,
                role: "base".to_string(),
                optional: false,
                prefixes: vec!["image_cond".to_string(), "ss_flow".to_string()],
            },
            ShardSpec {
                split_no: 1,
                role: "extra".to_string(),
                optional: true,
                prefixes: vec!["shape_enc".to_string()],
            },
        ];
        validate_prefixes_disjoint(&specs).unwrap();

        let mut overlap = specs.clone();
        overlap[1].prefixes.push("ss_flow".to_string());
        assert!(validate_prefixes_disjoint(&overlap).is_err());

        assert_eq!(
            top_level_prefix("shape_dit_512.blocks.0.weight"),
            "shape_dit_512"
        );
        assert_eq!(top_level_prefix("bare"), "bare");
    }

    #[test]
    fn ensure_prefix_available_reports_missing_optional_shard_and_unknown_prefix() {
        let plan = Trellis2ShardPlan::canonical();
        let base = plan.spec(0).unwrap();
        let first = PathBuf::from("dir/trellis2-f16-00001-of-00004.gguf");
        let set = WeightShardSet {
            plan: plan.clone(),
            split_count: 4,
            declared_tensor_count: 4,
            shards: vec![WeightShard {
                split_no: 0,
                role: base.role.clone(),
                optional: false,
                prefixes: base.prefixes.clone(),
                path: first.clone(),
                tensor_count: 1,
                dtype_histogram: BTreeMap::new(),
            }],
        };
        assert_eq!(set.first_split_path(), first.as_path());
        assert!(set.shard_for_prefix("shape_dit_512").is_none());
        assert_eq!(set.spec_for_prefix("shape_dit_512").unwrap().split_no, 1);
        assert_eq!(set.spec_for_prefix("shape_dit_1024").unwrap().split_no, 2);
        assert_eq!(set.spec_for_prefix("shape_enc").unwrap().split_no, 3);
        assert!(set.shard_for_prefix("shape_dit_1024").is_none());

        set.ensure_prefix_available("image_cond", "TRELLIS.2 stage `image_cond`")
            .unwrap();
        let error = set
            .ensure_prefix_available("shape_dit_512", "TRELLIS.2 stage `shape_dit_512`")
            .unwrap_err()
            .to_string();
        assert!(error.contains("TRELLIS.2 stage `shape_dit_512`"), "{error}");
        assert!(error.contains("optional GGUF shard 2 of 4"), "{error}");
        assert!(
            error.contains("trellis2-f16-00002-of-00004.gguf"),
            "{error}"
        );
        let error = set
            .ensure_prefix_available("shape_dit_1024", "TRELLIS.2 pipeline `1024`")
            .unwrap_err()
            .to_string();
        assert!(error.contains("TRELLIS.2 pipeline `1024`"), "{error}");
        assert!(error.contains("optional GGUF shard 3 of 4"), "{error}");
        assert!(
            error.contains("trellis2-f16-00003-of-00004.gguf"),
            "{error}"
        );
        let error = set
            .ensure_prefix_available("shape_enc", "TRELLIS.2 `--texture-mesh`")
            .unwrap_err()
            .to_string();
        assert!(error.contains("GGUF shard 4 of 4"), "{error}");
        assert!(
            error.contains("trellis2-f16-00004-of-00004.gguf"),
            "{error}"
        );
        let error = set
            .ensure_prefix_available("nope", "requested feature")
            .unwrap_err()
            .to_string();
        assert!(error.contains("not assigned to any shard"), "{error}");

        let direct = set.missing_shard_error(1, "requested feature").to_string();
        assert!(direct.contains("requested feature"), "{direct}");

        // A 3-shard package (no `shape_enc`) has no split 3; the missing-shard
        // error names the canonical 4-shard filename, not `-of-00003`.
        let three_shard = WeightShardSet {
            plan: plan.clone(),
            split_count: 3,
            declared_tensor_count: 3,
            shards: vec![WeightShard {
                split_no: 0,
                role: base.role.clone(),
                optional: base.optional,
                prefixes: base.prefixes.clone(),
                path: PathBuf::from("dir/trellis2-f16-00001-of-00003.gguf"),
                tensor_count: 1,
                dtype_histogram: BTreeMap::new(),
            }],
        };
        let error = three_shard
            .ensure_prefix_available("shape_enc", "TRELLIS.2 `--texture-mesh`")
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("trellis2-f16-00004-of-00004.gguf"),
            "{error}"
        );
        assert!(error.contains("optional GGUF shard 4 of 4"), "{error}");
        assert!(!error.contains("4 of 3"), "impossible denominator: {error}");
        assert!(
            !error.contains("00004-of-00003"),
            "invalid split filename: {error}"
        );
        // A 2-shard base+512 package missing the 1024 split names
        // `-00003-of-00004.gguf`.
        let two_shard = WeightShardSet {
            plan: plan.clone(),
            split_count: 2,
            declared_tensor_count: 2,
            shards: vec![WeightShard {
                split_no: 0,
                role: base.role.clone(),
                optional: base.optional,
                prefixes: base.prefixes.clone(),
                path: PathBuf::from("dir/trellis2-f16-00001-of-00002.gguf"),
                tensor_count: 1,
                dtype_histogram: BTreeMap::new(),
            }],
        };
        let error = two_shard
            .ensure_prefix_available("shape_dit_1024", "TRELLIS.2 pipeline `1024`")
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("trellis2-f16-00003-of-00004.gguf"),
            "{error}"
        );
        assert!(error.contains("optional GGUF shard 3 of 4"), "{error}");
        assert!(!error.contains("3 of 2"), "impossible denominator: {error}");
        // A 1-of-4 set missing split 1 names `-00002-of-00004`.
        let one_of_four = WeightShardSet {
            plan: plan.clone(),
            split_count: 4,
            declared_tensor_count: 4,
            shards: vec![WeightShard {
                split_no: 0,
                role: base.role.clone(),
                optional: base.optional,
                prefixes: base.prefixes.clone(),
                path: PathBuf::from("dir/trellis2-f16-00001-of-00004.gguf"),
                tensor_count: 1,
                dtype_histogram: BTreeMap::new(),
            }],
        };
        let error = one_of_four
            .ensure_prefix_available("shape_dit_512", "TRELLIS.2 stage `shape_dit_512`")
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("trellis2-f16-00002-of-00004.gguf"),
            "{error}"
        );
    }

    fn write_shard(
        dir: &Path,
        prefix: &str,
        split_no: u16,
        split_count: u16,
        declared: i32,
        plan_json: &str,
        family: Option<&str>,
        resolved: Option<&str>,
        tensors: &[(&str, QTensor)],
        extra_metadata: &[(&str, gguf_file::Value)],
    ) -> PathBuf {
        let path = shard_filename(&dir.join(prefix), split_no, split_count);
        let plan = Trellis2ShardPlan::canonical();
        let spec = plan.spec(split_no).unwrap();
        let mut metadata: Vec<(&str, gguf_file::Value)> = vec![
            (GGUF_SPLIT_NO_KEY, gguf_file::Value::U16(split_no)),
            (GGUF_SPLIT_COUNT_KEY, gguf_file::Value::U16(split_count)),
            (
                GGUF_SPLIT_TENSORS_COUNT_KEY,
                gguf_file::Value::I32(declared),
            ),
            (
                GGUF_SHARD_ROLE_KEY,
                gguf_file::Value::String(spec.role.clone()),
            ),
            (
                GGUF_SHARD_OPTIONAL_KEY,
                gguf_file::Value::Bool(spec.optional),
            ),
            (
                GGUF_SHARD_PREFIXES_KEY,
                gguf_file::Value::Array(
                    spec.prefixes
                        .iter()
                        .map(|prefix| gguf_file::Value::String(prefix.clone()))
                        .collect(),
                ),
            ),
        ];
        if split_no == 0 {
            metadata.push((
                "general.architecture",
                gguf_file::Value::String("trellis2".to_string()),
            ));
            metadata.push((
                GGUF_FAMILY_KEY,
                gguf_file::Value::String(family.unwrap_or("trellis2").to_string()),
            ));
            metadata.push((
                GGUF_SHARD_PLAN_KEY,
                gguf_file::Value::String(plan_json.to_string()),
            ));
            if let Some(config) = resolved {
                metadata.push((
                    GGUF_RESOLVED_CONFIG_KEY,
                    gguf_file::Value::String(config.to_string()),
                ));
            }
        } else {
            if let Some(family) = family {
                metadata.push((
                    GGUF_FAMILY_KEY,
                    gguf_file::Value::String(family.to_string()),
                ));
            }
            if let Some(config) = resolved {
                metadata.push((
                    GGUF_RESOLVED_CONFIG_KEY,
                    gguf_file::Value::String(config.to_string()),
                ));
            }
        }
        metadata.extend(
            extra_metadata
                .iter()
                .map(|(key, value)| (*key, value.clone())),
        );
        let metadata_refs: Vec<(&str, &gguf_file::Value)> =
            metadata.iter().map(|(key, value)| (*key, value)).collect();
        let tensor_refs: Vec<(&str, &QTensor)> = tensors
            .iter()
            .map(|(name, tensor)| (*name, tensor))
            .collect();
        let mut file = fs::File::create(&path).unwrap();
        gguf_file::write(&mut file, &metadata_refs, &tensor_refs).unwrap();
        path
    }

    fn write_full_set(dir: &Path, prefix: &str, with_shape_enc: bool) -> Vec<PathBuf> {
        let plan_json = Trellis2ShardPlan::canonical().to_json().unwrap();
        let split_count = if with_shape_enc { 4 } else { 3 };
        let declared = i32::from(split_count);
        let mut paths = Vec::new();
        let t0 = qtensor_f16();
        paths.push(write_shard(
            dir,
            prefix,
            0,
            split_count,
            declared,
            &plan_json,
            Some("trellis2"),
            Some(RESOLVED_CONFIG),
            &[("image_cond.embed.weight", t0)],
            &[],
        ));
        let t1 = qtensor_f16();
        paths.push(write_shard(
            dir,
            prefix,
            1,
            split_count,
            declared,
            &plan_json,
            Some("trellis2"),
            None,
            &[("shape_dit_512.weight", t1)],
            &[],
        ));
        let t2 = qtensor_f16();
        paths.push(write_shard(
            dir,
            prefix,
            2,
            split_count,
            declared,
            &plan_json,
            Some("trellis2"),
            None,
            &[("shape_dit_1024.weight", t2)],
            &[],
        ));
        if with_shape_enc {
            let t3 = qtensor_f16();
            paths.push(write_shard(
                dir,
                prefix,
                3,
                split_count,
                declared,
                &plan_json,
                Some("trellis2"),
                None,
                &[("shape_enc.weight", t3)],
                &[],
            ));
        }
        paths
    }

    #[test]
    fn directory_discovery_and_explicit_first_split_load_shard_set() {
        let dir = scratch_dir("discover");
        let paths = write_full_set(&dir, "trellis2-f16", true);
        let weights = load_canonical_weights(
            ModelFamily::Trellis2,
            ModelAssetOptions {
                canonical_dir: Some(dir.clone()),
                cache_dir: None,
            },
        )
        .unwrap();
        let set = weights.shards.as_ref().unwrap();
        assert_eq!(set.split_count, 4);
        assert_eq!(set.declared_tensor_count, 4);
        assert_eq!(set.shards.len(), 4);
        assert_eq!(weights.canonical_file, paths[0]);
        assert_eq!(weights.manifest.tensor_count, 4);
        assert_eq!(weights.manifest.dtype_histogram.get("f16"), Some(&4));
        assert!(weights.embedded_resolved_config.is_some());
        assert!(weights.read_resolved_config_json().is_ok());
        assert_eq!(set.first_split_path(), paths[0].as_path());
        assert_eq!(
            set.shard_for_prefix("shape_dit_512").unwrap().path,
            paths[1]
        );
        assert_eq!(
            set.shard_for_prefix("shape_dit_1024").unwrap().path,
            paths[2]
        );
        assert_eq!(set.shard_for_prefix("shape_enc").unwrap().path, paths[3]);
        let error = match unsafe { weights.var_builder(DType::F32, &Device::Cpu) } {
            Ok(_) => panic!("sharded set must not open as one builder"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("shard"), "{error}");
        assert!(error.contains("prefix"), "{error}");

        let explicit = load_canonical_weights(
            ModelFamily::Trellis2,
            ModelAssetOptions {
                canonical_dir: Some(paths[0].clone()),
                cache_dir: None,
            },
        )
        .unwrap();
        assert_eq!(explicit.shards.as_ref().unwrap().shards.len(), 4);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn non_first_split_path_is_rejected_with_first_split_instruction() {
        let dir = scratch_dir("non-first");
        let paths = write_full_set(&dir, "trellis2-f16", true);
        let error = load_canonical_weights(
            ModelFamily::Trellis2,
            ModelAssetOptions {
                canonical_dir: Some(paths[1].clone()),
                cache_dir: None,
            },
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("not the first split"), "{error}");
        assert!(
            error.contains("trellis2-f16-00001-of-00004.gguf"),
            "{error}"
        );

        let only_sibling = scratch_dir("only-sibling");
        fs::copy(&paths[1], only_sibling.join(paths[1].file_name().unwrap())).unwrap();
        let error = load_canonical_weights(
            ModelFamily::Trellis2,
            ModelAssetOptions {
                canonical_dir: Some(only_sibling.clone()),
                cache_dir: None,
            },
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("no first split"), "{error}");
        assert!(
            error.contains("trellis2-f16-00001-of-00004.gguf"),
            "{error}"
        );
        let _ = fs::remove_dir_all(&only_sibling);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_optional_shards_load_but_route_errors_name_path() {
        let dir = scratch_dir("missing-optional");
        let plan_json = Trellis2ShardPlan::canonical().to_json().unwrap();
        let t0 = qtensor_f16();
        let first = write_shard(
            &dir,
            "trellis2-f16",
            0,
            3,
            3,
            &plan_json,
            Some("trellis2"),
            Some(RESOLVED_CONFIG),
            &[("image_cond.embed.weight", t0)],
            &[],
        );
        let weights = load_canonical_weights(
            ModelFamily::Trellis2,
            ModelAssetOptions {
                canonical_dir: Some(dir.clone()),
                cache_dir: None,
            },
        )
        .unwrap();
        let set = weights.shards.as_ref().unwrap();
        assert_eq!(set.shards.len(), 1);
        assert_eq!(weights.manifest.tensor_count, 1);
        assert!(set.shard_for_split(1).is_none());
        let error = set
            .ensure_prefix_available("shape_dit_1024", "TRELLIS.2 pipeline `1024`")
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("trellis2-f16-00003-of-00003.gguf"),
            "{error}"
        );
        assert!(error.contains("TRELLIS.2 pipeline `1024`"), "{error}");
        let error = set
            .ensure_prefix_available("shape_enc", "TRELLIS.2 `--texture-mesh`")
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("trellis2-f16-00004-of-00004.gguf"),
            "{error}"
        );
        assert!(error.contains("optional GGUF shard 4 of 4"), "{error}");
        assert!(!error.contains("4 of 3"), "impossible denominator: {error}");
        assert!(first.is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn wrong_split_metadata_and_duplicates_are_rejected() {
        let dir = scratch_dir("bad-meta");
        let plan_json = Trellis2ShardPlan::canonical().to_json().unwrap();
        let t0 = qtensor_f16();
        let t1 = qtensor_f16();
        write_shard(
            &dir,
            "trellis2-f16",
            0,
            2,
            2,
            &plan_json,
            Some("trellis2"),
            Some(RESOLVED_CONFIG),
            &[("image_cond.embed.weight", t0)],
            &[],
        );
        // Sibling metadata disagrees with the filename split count.
        write_shard(
            &dir,
            "trellis2-f16",
            1,
            2,
            2,
            &plan_json,
            Some("trellis2"),
            None,
            &[("shape_dit_512.weight", t1)],
            &[(GGUF_SPLIT_COUNT_KEY, gguf_file::Value::U16(3))],
        );
        let error = load_canonical_weights(
            ModelFamily::Trellis2,
            ModelAssetOptions {
                canonical_dir: Some(dir.clone()),
                cache_dir: None,
            },
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("split.count"), "{error}");
        let _ = fs::remove_dir_all(&dir);

        // Wrong metadata type: split.no as U32 instead of U16.
        let dir = scratch_dir("wrong-type");
        let t0 = qtensor_f16();
        write_shard(
            &dir,
            "trellis2-f16",
            0,
            2,
            2,
            &plan_json,
            Some("trellis2"),
            Some(RESOLVED_CONFIG),
            &[("image_cond.embed.weight", t0)],
            &[(GGUF_SPLIT_NO_KEY, gguf_file::Value::U32(0))],
        );
        let error = load_canonical_weights(
            ModelFamily::Trellis2,
            ModelAssetOptions {
                canonical_dir: Some(dir.clone()),
                cache_dir: None,
            },
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("U16"), "{error}");
        let _ = fs::remove_dir_all(&dir);

        // Duplicate tensor name across shards.
        let dir = scratch_dir("duplicate");
        let dup0 = qtensor_f16();
        write_shard(
            &dir,
            "trellis2-f16",
            0,
            2,
            2,
            &plan_json,
            Some("trellis2"),
            Some(RESOLVED_CONFIG),
            &[("image_cond.embed.weight", dup0)],
            &[],
        );
        let dup1 = qtensor_f16();
        write_shard(
            &dir,
            "trellis2-f16",
            1,
            2,
            2,
            &plan_json,
            Some("trellis2"),
            None,
            &[("image_cond.embed.weight", dup1)],
            &[],
        );
        let error = load_canonical_weights(
            ModelFamily::Trellis2,
            ModelAssetOptions {
                canonical_dir: Some(dir.clone()),
                cache_dir: None,
            },
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("duplicate"), "{error}");
        assert!(error.contains("image_cond.embed.weight"), "{error}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn family_mismatch_and_missing_required_metadata_are_rejected() {
        let dir = scratch_dir("family");
        let plan_json = Trellis2ShardPlan::canonical().to_json().unwrap();
        let t0 = qtensor_f16();
        write_shard(
            &dir,
            "trellis2-f16",
            0,
            1,
            1,
            &plan_json,
            Some("vggt"),
            Some(RESOLVED_CONFIG),
            &[("image_cond.embed.weight", t0)],
            &[],
        );
        let error = load_canonical_weights(
            ModelFamily::Trellis2,
            ModelAssetOptions {
                canonical_dir: Some(dir.clone()),
                cache_dir: None,
            },
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("family"), "{error}");
        assert!(error.contains("vggt"), "{error}");
        let _ = fs::remove_dir_all(&dir);

        // Sibling family mismatch.
        let dir = scratch_dir("sibling-family");
        let t0 = qtensor_f16();
        write_shard(
            &dir,
            "trellis2-f16",
            0,
            2,
            2,
            &plan_json,
            Some("trellis2"),
            Some(RESOLVED_CONFIG),
            &[("image_cond.embed.weight", t0)],
            &[],
        );
        let t1 = qtensor_f16();
        write_shard(
            &dir,
            "trellis2-f16",
            1,
            2,
            2,
            &plan_json,
            Some("vggt"),
            None,
            &[("shape_dit_512.weight", t1)],
            &[],
        );
        let error = load_canonical_weights(
            ModelFamily::Trellis2,
            ModelAssetOptions {
                canonical_dir: Some(dir.clone()),
                cache_dir: None,
            },
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("family"), "{error}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn split_metadata_requires_split_naming_and_canonical_plan() {
        let plan_json = Trellis2ShardPlan::canonical().to_json().unwrap();
        let t0 = qtensor_f16();

        // A file named `model.gguf` carrying split metadata is rejected.
        let dir = scratch_dir("model-gguf-split-meta");
        let model_gguf = dir.join("model.gguf");
        let metadata = vec![
            (GGUF_SPLIT_NO_KEY, gguf_file::Value::U16(0)),
            (GGUF_SPLIT_COUNT_KEY, gguf_file::Value::U16(1)),
            (GGUF_SPLIT_TENSORS_COUNT_KEY, gguf_file::Value::I32(1)),
            (
                GGUF_FAMILY_KEY,
                gguf_file::Value::String("trellis2".to_string()),
            ),
            (
                GGUF_RESOLVED_CONFIG_KEY,
                gguf_file::Value::String(RESOLVED_CONFIG.to_string()),
            ),
            (
                GGUF_SHARD_PLAN_KEY,
                gguf_file::Value::String(plan_json.clone()),
            ),
        ];
        let metadata_refs: Vec<(&str, &gguf_file::Value)> =
            metadata.iter().map(|(k, v)| (*k, v)).collect();
        let tensor_refs = vec![("image_cond.embed.weight", &t0)];
        let mut file = fs::File::create(&model_gguf).unwrap();
        gguf_file::write(&mut file, &metadata_refs, &tensor_refs).unwrap();
        drop(file);
        let error = load_canonical_weights(
            ModelFamily::Trellis2,
            ModelAssetOptions {
                canonical_dir: Some(dir.clone()),
                cache_dir: None,
            },
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("split naming"), "{error}");
        let _ = fs::remove_dir_all(&dir);

        // A non-canonical shard plan in the first split is rejected.
        let dir = scratch_dir("non-canonical-plan");
        let other_plan = Trellis2ShardPlan {
            shards: vec![ShardSpec {
                split_no: 0,
                role: "base".to_string(),
                optional: false,
                prefixes: ["image_cond", "ss_flow", "ss_dec", "shape_dec", "tex_dec"]
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
            }],
        };
        let other_plan_json = other_plan.to_json().unwrap();
        write_shard(
            &dir,
            "trellis2-f16",
            0,
            1,
            1,
            &other_plan_json,
            Some("trellis2"),
            Some(RESOLVED_CONFIG),
            &[("image_cond.embed.weight", t0)],
            &[],
        );
        let error = load_canonical_weights(
            ModelFamily::Trellis2,
            ModelAssetOptions {
                canonical_dir: Some(dir.clone()),
                cache_dir: None,
            },
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("canonical TRELLIS.2 plan"), "{error}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_monolithic_gguf_loads_unchanged() {
        let dir = scratch_dir("legacy");
        let path = dir.join("model.gguf");
        let metadata = vec![
            (
                "general.architecture",
                gguf_file::Value::String("trellis2".to_string()),
            ),
            (
                GGUF_FAMILY_KEY,
                gguf_file::Value::String("trellis2".to_string()),
            ),
            (
                GGUF_RESOLVED_CONFIG_KEY,
                gguf_file::Value::String(RESOLVED_CONFIG.to_string()),
            ),
        ];
        let metadata_refs: Vec<(&str, &gguf_file::Value)> =
            metadata.iter().map(|(k, v)| (*k, v)).collect();
        let tensor = qtensor_f16();
        let tensor_refs = vec![("image_cond.embed.weight", &tensor)];
        let mut file = fs::File::create(&path).unwrap();
        gguf_file::write(&mut file, &metadata_refs, &tensor_refs).unwrap();
        drop(file);

        let weights = load_canonical_weights(
            ModelFamily::Trellis2,
            ModelAssetOptions {
                canonical_dir: Some(dir.clone()),
                cache_dir: None,
            },
        )
        .unwrap();
        assert!(weights.shards.is_none());
        assert_eq!(weights.canonical_file, path);
        assert_eq!(weights.manifest.tensor_count, 1);
        assert!(weights.embedded_resolved_config.is_some());

        let explicit = load_canonical_weights(
            ModelFamily::Trellis2,
            ModelAssetOptions {
                canonical_dir: Some(path.clone()),
                cache_dir: None,
            },
        )
        .unwrap();
        assert!(explicit.shards.is_none());
        let builder = unsafe {
            explicit
                .var_builder(DType::F32, &Device::Cpu)
                .expect("legacy var builder")
        };
        assert!(builder.contains_tensor("image_cond.embed.weight"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn split_named_file_without_split_metadata_is_rejected() {
        let dir = scratch_dir("split-name-no-meta");
        let path = dir.join("trellis2-f16-00001-of-00004.gguf");
        let metadata = vec![
            (
                "general.architecture",
                gguf_file::Value::String("trellis2".to_string()),
            ),
            (
                GGUF_FAMILY_KEY,
                gguf_file::Value::String("trellis2".to_string()),
            ),
            (
                GGUF_RESOLVED_CONFIG_KEY,
                gguf_file::Value::String(RESOLVED_CONFIG.to_string()),
            ),
        ];
        let metadata_refs: Vec<(&str, &gguf_file::Value)> =
            metadata.iter().map(|(k, v)| (*k, v)).collect();
        let tensor = qtensor_f16();
        let tensor_refs = vec![("image_cond.embed.weight", &tensor)];
        let mut file = fs::File::create(&path).unwrap();
        gguf_file::write(&mut file, &metadata_refs, &tensor_refs).unwrap();
        drop(file);

        let error = load_canonical_weights(
            ModelFamily::Trellis2,
            ModelAssetOptions {
                canonical_dir: Some(path.clone()),
                cache_dir: None,
            },
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("split-style filename but no GGUF split metadata"),
            "{error}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn nonexistent_directory_keeps_missing_canonical_artifact() {
        let parent = scratch_dir("missing-dir");
        let missing = parent.join("does-not-exist");
        let error = load_canonical_weights(
            ModelFamily::Trellis2,
            ModelAssetOptions {
                canonical_dir: Some(missing.clone()),
                cache_dir: None,
            },
        )
        .unwrap_err();
        match error {
            Lux3dError::MissingCanonicalArtifact { path } => {
                assert_eq!(path, missing.join("model.safetensors"));
            }
            other => panic!("expected MissingCanonicalArtifact, got {other:?}"),
        }
        let _ = fs::remove_dir_all(&parent);
    }

    #[test]
    fn wrong_typed_first_split_and_sibling_metadata_are_rejected() {
        let plan_json = Trellis2ShardPlan::canonical().to_json().unwrap();
        for (key, label) in [
            (GGUF_FAMILY_KEY, "lux3d.family"),
            (GGUF_RESOLVED_CONFIG_KEY, "lux3d.resolved_config"),
            (GGUF_SHARD_PLAN_KEY, "lux3d.shard_plan"),
        ] {
            let dir = scratch_dir("wrong-first-type");
            let t0 = qtensor_f16();
            write_shard(
                &dir,
                "trellis2-f16",
                0,
                1,
                1,
                &plan_json,
                Some("trellis2"),
                Some(RESOLVED_CONFIG),
                &[("image_cond.embed.weight", t0)],
                &[(key, gguf_file::Value::U32(1))],
            );
            let error = load_canonical_weights(
                ModelFamily::Trellis2,
                ModelAssetOptions {
                    canonical_dir: Some(dir.clone()),
                    cache_dir: None,
                },
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains(label), "{error}");
            assert!(error.contains("must be a String"), "{error}");
            let _ = fs::remove_dir_all(&dir);
        }

        let dir = scratch_dir("wrong-sibling-family-type");
        let t0 = qtensor_f16();
        write_shard(
            &dir,
            "trellis2-f16",
            0,
            2,
            2,
            &plan_json,
            Some("trellis2"),
            Some(RESOLVED_CONFIG),
            &[("image_cond.embed.weight", t0)],
            &[],
        );
        let t1 = qtensor_f16();
        write_shard(
            &dir,
            "trellis2-f16",
            1,
            2,
            2,
            &plan_json,
            None,
            None,
            &[("shape_dit_512.weight", t1)],
            &[(GGUF_FAMILY_KEY, gguf_file::Value::U32(1))],
        );
        let error = load_canonical_weights(
            ModelFamily::Trellis2,
            ModelAssetOptions {
                canonical_dir: Some(dir.clone()),
                cache_dir: None,
            },
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("lux3d.family"), "{error}");
        assert!(error.contains("must be a String"), "{error}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sibling_shard_metadata_mismatches_are_rejected() {
        let plan_json = Trellis2ShardPlan::canonical().to_json().unwrap();
        let cases = [
            (
                GGUF_SHARD_ROLE_KEY,
                gguf_file::Value::String("wrong-role".to_string()),
                "wrong-role",
            ),
            (
                GGUF_SHARD_OPTIONAL_KEY,
                gguf_file::Value::Bool(false),
                "expected true",
            ),
            (
                GGUF_SHARD_PREFIXES_KEY,
                gguf_file::Value::Array(vec![gguf_file::Value::String(
                    "shape_dit_1024".to_string(),
                )]),
                "shape_dit_1024",
            ),
        ];
        for (index, (key, value, needle)) in cases.into_iter().enumerate() {
            let dir = scratch_dir(&format!("sibling-meta-{index}"));
            let t0 = qtensor_f16();
            write_shard(
                &dir,
                "trellis2-f16",
                0,
                2,
                2,
                &plan_json,
                Some("trellis2"),
                Some(RESOLVED_CONFIG),
                &[("image_cond.embed.weight", t0)],
                &[],
            );
            let t1 = qtensor_f16();
            write_shard(
                &dir,
                "trellis2-f16",
                1,
                2,
                2,
                &plan_json,
                Some("trellis2"),
                None,
                &[("shape_dit_512.weight", t1)],
                &[(key, value)],
            );
            let error = load_canonical_weights(
                ModelFamily::Trellis2,
                ModelAssetOptions {
                    canonical_dir: Some(dir.clone()),
                    cache_dir: None,
                },
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains(key), "{error}");
            assert!(error.contains(needle), "{error}");
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn directory_with_multiple_first_splits_is_rejected() {
        let dir = scratch_dir("multiple-first");
        let plan_json = Trellis2ShardPlan::canonical().to_json().unwrap();
        let t0 = qtensor_f16();
        write_shard(
            &dir,
            "trellis2-a",
            0,
            3,
            1,
            &plan_json,
            Some("trellis2"),
            Some(RESOLVED_CONFIG),
            &[("image_cond.embed.weight", t0)],
            &[],
        );
        let t1 = qtensor_f16();
        write_shard(
            &dir,
            "trellis2-b",
            0,
            3,
            1,
            &plan_json,
            Some("trellis2"),
            Some(RESOLVED_CONFIG),
            &[("image_cond.embed.weight", t1)],
            &[],
        );
        let error = load_canonical_weights(
            ModelFamily::Trellis2,
            ModelAssetOptions {
                canonical_dir: Some(dir.clone()),
                cache_dir: None,
            },
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("multiple GGUF first-split shards"),
            "{error}"
        );
        assert!(error.contains("trellis2-a-00001-of-00003.gguf"), "{error}");
        assert!(error.contains("trellis2-b-00001-of-00003.gguf"), "{error}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn first_split_metadata_split_no_mismatch_is_rejected() {
        let dir = scratch_dir("first-split-meta");
        let plan_json = Trellis2ShardPlan::canonical().to_json().unwrap();
        let t0 = qtensor_f16();
        let path = write_shard(
            &dir,
            "trellis2-f16",
            0,
            2,
            2,
            &plan_json,
            Some("trellis2"),
            Some(RESOLVED_CONFIG),
            &[("image_cond.embed.weight", t0)],
            &[(GGUF_SPLIT_NO_KEY, gguf_file::Value::U16(1))],
        );
        for target in [path.clone(), dir.clone()] {
            let error = load_canonical_weights(
                ModelFamily::Trellis2,
                ModelAssetOptions {
                    canonical_dir: Some(target),
                    cache_dir: None,
                },
            )
            .unwrap_err()
            .to_string();
            assert!(
                error.contains("first-split filename disagrees with metadata `split.no = 1`"),
                "{error}"
            );
            assert!(error.contains("corrupt or mislabeled"), "{error}");
            assert!(!error.contains("open the first split"), "{error}");
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
