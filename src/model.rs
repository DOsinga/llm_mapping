use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::BufReader,
    ops::ControlFlow,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use hf_hub::{Cache, Repo, RepoType, api::sync::ApiBuilder};
use oi_kit_inference::{
    api::{
        LoadedModel, ObservedGenerationEvent, OutputMode, PreparedChatGenerationSettings,
        TraceLimits,
    },
    backends::MlxBackendFactory,
    runtime::chat::ChatTemplateRequest,
};
use oi_kit_inference_core::{
    DevicePlan, ExecutionPlan, GenerationConfigOverrides, MODEL_LOGITS_OBSERVATION_PATH,
    TextExecutionSession, TextGenerationBackend, capture::*,
};
use oi_kit_inference_text::tokenizer::ModelChatTemplate;
use serde::Deserialize;
use serde_json::json;

use crate::ANSWERS;

const INDEX: &str = "model.safetensors.index.json";
const WEIGHTS: &str = "model.safetensors";
const LOCATION: &str = "EarthCoordinatePlaceholder";

#[derive(Deserialize)]
struct WeightIndex {
    weight_map: std::collections::BTreeMap<String, String>,
}

fn shards(index: &Path) -> Result<BTreeSet<String>> {
    let index: WeightIndex = serde_json::from_reader(BufReader::new(File::open(index)?))?;
    let names: BTreeSet<_> = index.weight_map.into_values().collect();
    ensure!(
        !names.is_empty()
            && names.iter().all(|name| {
                Path::new(name).file_name().and_then(|name| name.to_str()) == Some(name)
                    && name.ends_with(".safetensors")
            }),
        "expected root-level safetensors shards"
    );
    Ok(names)
}

fn cached_snapshot(config: PathBuf) -> Result<Option<PathBuf>> {
    let snapshot = config.parent().context("missing snapshot directory")?;
    let config: serde_json::Value = serde_json::from_reader(File::open(&config)?)?;
    let quantization_present =
        config["model_type"] != "inkling2_loop" || snapshot.join("hf_quant_config.json").is_file();
    let index = snapshot.join(INDEX);
    let weights_present = if index.is_file() {
        shards(&index)?
            .iter()
            .all(|name| snapshot.join(name).is_file())
    } else {
        snapshot.join(WEIGHTS).is_file()
    };
    Ok(
        (snapshot.join("tokenizer.json").is_file() && weights_present && quantization_present)
            .then(|| snapshot.to_owned()),
    )
}

pub fn resolve(model: &str, revision: &str) -> Result<(PathBuf, Option<String>)> {
    let local = Path::new(model);
    if local.exists() {
        return Ok((local.to_owned(), None));
    }
    ensure!(
        model.split('/').count() == 2
            && model.split('/').all(|part| {
                !matches!(part, "" | "." | "..")
                    && part
                        .bytes()
                        .all(|c| c.is_ascii_alphanumeric() || b"_.-".contains(&c))
            }),
        "expected a local model path or a Hugging Face model ID (owner/name)"
    );
    let cache = std::env::var_os("HF_HUB_CACHE")
        .map_or_else(Cache::from_env, |path| Cache::new(path.into()));
    ensure!(
        revision
            .split('/')
            .all(|part| !matches!(part, "" | "." | "..")),
        "invalid Hugging Face revision"
    );
    let repo = Repo::with_revision(model.into(), RepoType::Model, revision.into());
    let cached = cache.repo(repo.clone());
    let cached_config = cached.get("config.json").or_else(|| {
        if revision.len() == 40 && revision.bytes().all(|c| c.is_ascii_hexdigit()) {
            let config = cache
                .path()
                .join(repo.folder_name())
                .join("snapshots")
                .join(revision)
                .join("config.json");
            config.is_file().then_some(config)
        } else {
            None
        }
    });
    if let Some(config) = cached_config
        && let Some(snapshot) = cached_snapshot(config)?
    {
        let sha = snapshot
            .file_name()
            .and_then(|name| name.to_str())
            .map(str::to_owned);
        eprintln!("Using cached {model} ({})", snapshot.display());
        return Ok((snapshot, sha));
    }
    ensure!(
        !std::env::var("HF_HUB_OFFLINE")
            .is_ok_and(|value| matches!(value.as_str(), "1" | "true" | "TRUE")),
        "{model}@{revision} is not complete in the Hugging Face cache"
    );
    eprintln!("Fetching {model}@{revision} from Hugging Face");
    let mut builder = ApiBuilder::from_env()
        .with_cache_dir(cache.path().clone())
        .with_retries(2);
    if let Ok(token) = std::env::var("HF_TOKEN")
        && !token.trim().is_empty()
    {
        builder = builder.with_token(Some(token.trim().to_owned()));
    }
    let api = builder.build()?;
    let info = api
        .repo(repo)
        .info()
        .with_context(|| format!("looking up {model}@{revision}"))?;
    let pinned = api.repo(Repo::with_revision(
        model.into(),
        RepoType::Model,
        info.sha.clone(),
    ));
    let files: BTreeSet<_> = info
        .siblings
        .iter()
        .map(|file| file.rfilename.as_str())
        .collect();
    ensure!(
        files.contains("config.json")
            && files.contains("tokenizer.json")
            && (files.contains(INDEX) || files.contains(WEIGHTS)),
        "{model} needs config.json, tokenizer.json and a root-level safetensors checkpoint; for GGUF pass a local file"
    );
    let config = pinned.get("config.json")?;
    pinned.get("tokenizer.json")?;
    for name in [
        "tokenizer_config.json",
        "generation_config.json",
        "chat_template.jinja",
        "hf_quant_config.json",
        "processor_config.json",
    ] {
        if files.contains(name) {
            pinned.get(name)?;
        }
    }
    if files.contains(INDEX) {
        for name in shards(&pinned.get(INDEX)?)? {
            pinned
                .get(&name)
                .with_context(|| format!("fetching {name}"))?;
        }
    } else {
        pinned.get(WEIGHTS).context("fetching model weights")?;
    }
    cached.create_ref(&info.sha)?;
    Ok((
        config
            .parent()
            .context("missing snapshot directory")?
            .to_owned(),
        Some(info.sha),
    ))
}

pub fn score_grid(
    path: &Path,
    device: &str,
    locations: impl Iterator<Item = String>,
    on_scores: impl FnMut(f64, f64, (String, f64)) -> Result<()>,
) -> Result<()> {
    let plan = ExecutionPlan::fully_resident(DevicePlan::new("mlx", device)?);
    let text_snapshot = text_snapshot(path)?;
    let path = text_snapshot.as_ref().map_or(path, tempfile::TempDir::path);
    let mut model =
        LoadedModel::load_execution_plan(&MlxBackendFactory::default(), path, &plan, None)?
            .into_parts()
            .0;
    if !model.has_chat_template() {
        model.set_chat_template(Some(ModelChatTemplate::Single(
            "{{ messages[0].content }}\n".into(),
        )));
    }
    score_prompts(&mut model, locations, on_scores)
}

fn text_snapshot(path: &Path) -> Result<Option<tempfile::TempDir>> {
    let config_path = path.join("config.json");
    if !config_path.is_file() {
        return Ok(None);
    }
    let mut config: serde_json::Value = serde_json::from_reader(File::open(config_path)?)?;
    let processor = "processor_config.json";
    let omit = match config["model_type"].as_str() {
        Some("gemma4")
            if config["audio_config"].is_null() && !config["audio_token_id"].is_null() =>
        {
            config.as_object_mut().unwrap().remove("audio_token_id");
            "config.json"
        }
        Some("muse_glimmer") if path.join(processor).is_file() => processor,
        _ => return Ok(None),
    };
    let source = path.canonicalize()?;
    let snapshot = tempfile::Builder::new()
        .prefix("llm-mapping-model-")
        .tempdir()?;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let file = entry.path();
        if entry.file_name() != omit && file.is_file() {
            let file = file.canonicalize()?;
            let destination = snapshot.path().join(entry.file_name());
            // The checkpoint loader rejects payload symlinks outside the snapshot.
            if let Err(link_error) = fs::hard_link(&file, &destination) {
                #[cfg(target_os = "linux")]
                {
                    const TMPFS_MAGIC: u32 = 0x0102_1994;
                    const RAMFS_MAGIC: u32 = 0x8584_58f6;
                    let fs_type = rustix::fs::statfs(snapshot.path())?.f_type as u32;
                    ensure!(
                        !matches!(fs_type, TMPFS_MAGIC | RAMFS_MAGIC),
                        "cannot stage checkpoint in memory-backed temp space after a hard-link failure: {link_error}. Set TMPDIR to a disk-backed directory, ideally on the checkpoint filesystem"
                    );
                }
                fs::copy(&file, &destination).with_context(|| {
                    format!(
                        "copying {} after a hard-link failure: {link_error}",
                        file.display()
                    )
                })?;
            }
        }
    }
    if omit == "config.json" {
        serde_json::to_writer(File::create(snapshot.path().join(omit))?, &config)?;
    }
    Ok(Some(snapshot))
}

fn score_prompts<B: TextGenerationBackend, S: TextExecutionSession<B>>(
    model: &mut LoadedModel<B, S>,
    locations: impl Iterator<Item = String>,
    mut on_scores: impl FnMut(f64, f64, (String, f64)) -> Result<()>,
) -> Result<()> {
    let mut request = ChatTemplateRequest {
        messages: vec![json!({"role": "user", "content": LOCATION})],
        add_generation_prompt: true,
        ..Default::default()
    };
    let template = model.prepare_chat(request.clone())?;
    match template.format_profile_identity() {
        Some("harmony.channels.v1" | "muse-glimmer.atem.v1") => {
            request.reasoning_effort = Some("low".into());
        }
        _ => request.enable_thinking = Some(false),
    }
    let chat = model.prepare_chat(request)?;
    let (before, after) = chat
        .rendered_prompt()
        .split_once(LOCATION)
        .context("chat template omitted the coordinate placeholder")?;
    let answer_prefix = match chat.format_profile_identity() {
        Some("harmony.channels.v1") => "<|channel|>final<|message|>",
        Some("muse-glimmer.atem.v1") => " to=user<|message|>",
        Some("inkling.messages.v1") if after.ends_with("<|message_model|>") => "<|content_text|>",
        Some("inkling.messages.v1") => "<|message_model|><|content_text|>",
        _ => "",
    };
    let mut locations = locations.peekable();
    let first = locations.peek().context("no cells to score")?;
    let first_prompt = format!("{before}{first}{after}{answer_prefix}");
    let prefix = model.encode(&first_prompt, false)?;
    let groups = ANSWERS
        .iter()
        .map(|variants| {
            let mut group = BTreeSet::new();
            for variant in variants {
                let tokens = model.encode(&format!("{first_prompt}{variant}"), false)?;
                if let Some(ids) = tokens.strip_prefix(prefix.as_slice())
                    && !ids.is_empty()
                {
                    group.insert(ids.to_vec());
                }
            }
            ensure!(!group.is_empty(), "no token continuation for {variants:?}");
            Ok(group)
        })
        .collect::<Result<Vec<_>>>()?;
    let answers: Vec<_> = groups.iter().flatten().collect();
    ensure!(
        answers.iter().all(|answer| {
            answers
                .iter()
                .filter(|other| answer.starts_with(other))
                .count()
                == 1
        }),
        "answer choices have overlapping token sequences"
    );

    let mut continuations = BTreeMap::<Vec<u32>, BTreeSet<u32>>::new();
    for answer in answers {
        for (position, &id) in answer.iter().enumerate() {
            continuations
                .entry(answer[..position].to_vec())
                .or_default()
                .insert(id);
        }
    }
    let plans: Vec<_> = continuations
        .into_iter()
        .map(|(prefix, ids)| (prefix, ids.len(), score_plan(ids.into_iter().collect())))
        .collect();
    let settings = PreparedChatGenerationSettings {
        overrides: GenerationConfigOverrides {
            max_new_tokens: Some(1),
            temperature: Some(0.0),
            ..Default::default()
        },
        ..Default::default()
    };
    let trace = TraceLimits {
        per_record_bytes: 64 * 1024,
        total_bytes: 128 * 1024,
    };
    let answer_prefix_ids = model.encode(answer_prefix, false)?;
    for location in locations {
        let tokens = model.encode(&format!("{before}{location}{after}{answer_prefix}"), false)?;
        ensure!(
            tokens.ends_with(&answer_prefix_ids),
            "answer prefix did not tokenize as expected"
        );
        let mut paths = BTreeMap::from([(Vec::new(), 1.0)]);
        let mut top = None;
        for (prefix, options, plan) in &plans {
            model.reset()?;
            let mut input = tokens.clone();
            input.extend_from_slice(prefix);
            let run =
                model.prepare_observed_token_ids(&chat, input, settings, plan.clone(), trace)?;
            let mut scores = None;
            model.generate_observed(
                run,
                &[],
                Default::default(),
                |record| {
                    if let ObservedGenerationEvent::Token {
                        captures: Some(step),
                        ..
                    } = record.event
                    {
                        scores = step
                            .records
                            .into_iter()
                            .find_map(|record| match record.payload {
                                Some(CapturePayload::TokenScores(result)) => Some(result),
                                _ => None,
                            });
                    }
                    ControlFlow::Continue(())
                },
                OutputMode::Text,
            )?;
            let result = scores.context("model did not produce next-token scores")?;
            ensure!(
                result.scores.len() == *options,
                "model returned the wrong number of scores"
            );
            if prefix.is_empty() {
                let first = result.scores.first().context("missing next-token scores")?;
                let strongest = match &first.strongest_alternative {
                    Some(other) if other.score > first.target.score => other,
                    _ => &first.target,
                };
                top = Some((
                    model.decode(&[strongest.token_id], false)?,
                    (f64::from(strongest.score) - result.log_partition).exp(),
                ));
            }
            let probability = paths[prefix];
            for score in result.scores {
                let mut sequence = prefix.clone();
                sequence.push(score.target.token_id);
                paths.insert(sequence, probability * score.log_probability.exp());
            }
        }
        let [water, land] =
            [0, 1].map(|index| groups[index].iter().map(|variant| paths[variant]).sum());
        on_scores(water, land, top.context("missing top token")?)?;
    }
    Ok(())
}

fn score_plan(token_ids: Vec<u32>) -> CapturePlan {
    let usage = CaptureUsage {
        captures: 1,
        retained_bytes: 512 * 1024 * 1024,
        host_bytes: 16 * 1024 * 1024,
        encoded_bytes: 64 * 1024,
    };
    CapturePlan {
        selections: vec![CaptureSelection {
            id: "answers".into(),
            path: MODEL_LOGITS_OBSERVATION_PATH.into(),
            schedule: CaptureSchedule {
                decode: false,
                ..Default::default()
            },
            slices: vec![],
            transform: CaptureTransform::TokenScores {
                position: None,
                token_ids,
            },
        }],
        limits: CaptureLimits {
            per_step: usage,
            cumulative: usage,
            physical_native_bytes: None,
            on_limit: CaptureLimitPolicy::Fail,
        },
        ..CapturePlan::none()
    }
}
