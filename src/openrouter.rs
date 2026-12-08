use std::{collections::BTreeSet, time::Duration};

use anyhow::{Context, Result, ensure};
use futures::{StreamExt, stream};
use oi_kit_providers::{
    api_client::{ApiClient, AuthMethod},
    http_status::handle_response,
    retry::{RetryConfig, retry_operation},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::Cell;

const TOP_LOGPROBS: usize = 20;
const CONCURRENT_REQUESTS: usize = 12;

#[derive(Deserialize, Serialize)]
pub(super) struct TokenCoverage {
    provider: Option<String>,
    alternatives: usize,
    lowest_alternative_logprob: f64,
    observed_land_variants: usize,
    observed_ocean_variants: usize,
}

pub(super) fn score_grid(
    model: &str,
    choices: &[Vec<String>],
    mut locations: impl Iterator<Item = (u32, String)>,
    mut on_cell: impl FnMut(u32, Cell) -> Result<()>,
) -> Result<()> {
    let key = std::env::var("OPENROUTER_API_KEY")
        .ok()
        .filter(|key| !key.trim().is_empty())
        .context("set OPENROUTER_API_KEY to use --openrouter")?;
    let client = ApiClient::with_timeout_and_tls(
        "https://openrouter.ai".into(),
        AuthMethod::BearerToken(key),
        Duration::from_secs(30),
        None,
    )?
    .with_same_origin_redirects()?;
    let retries = RetryConfig::default().transient_only();
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(async {
            let (index, prompt) = locations.next().context("no cells to score")?;
            on_cell(
                index,
                score_cell(&client, &retries, model, &prompt, choices).await?,
            )?;
            let jobs = stream::iter(locations.map(|(index, prompt)| {
                let client = &client;
                let retries = &retries;
                async move {
                    let cell = score_cell(client, retries, model, &prompt, choices)
                        .await
                        .with_context(|| format!("scoring cell {index}"))?;
                    Ok::<_, anyhow::Error>((index, cell))
                }
            }))
            .buffer_unordered(CONCURRENT_REQUESTS);
            futures::pin_mut!(jobs);
            while let Some(result) = jobs.next().await {
                let (index, cell) = result?;
                on_cell(index, cell)?;
            }
            Ok(())
        })
}

async fn score_cell(
    client: &ApiClient,
    retries: &RetryConfig,
    model: &str,
    prompt: &str,
    choices: &[Vec<String>],
) -> Result<Cell> {
    let request = json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_completion_tokens": 4,
        "temperature": 0,
        "logprobs": true,
        "top_logprobs": TOP_LOGPROBS,
        "provider": {"require_parameters": true}
    });
    let response = retry_operation(retries, || async {
        let response = client
            .response_post("api/v1/chat/completions", &request)
            .await?;
        handle_response(response).await
    })
    .await?;
    if let Some(error) = response.pointer("/error/message").and_then(Value::as_str) {
        anyhow::bail!("OpenRouter returned an error: {error}");
    }
    parse_cell(response, choices)
        .with_context(|| format!("reading OpenRouter log probabilities for {model}"))
}

fn parse_cell(response: Value, choices: &[Vec<String>]) -> Result<Cell> {
    let [ocean_variants, land_variants] = choices else {
        anyhow::bail!("expected two surface choices");
    };
    let tokens = response
        .pointer("/choices/0/logprobs/content")
        .and_then(Value::as_array)
        .context("endpoint did not return token log probabilities")?;
    let first = tokens
        .iter()
        .find(|token| {
            token["token"]
                .as_str()
                .is_some_and(|token| !token.trim().is_empty())
        })
        .context("endpoint did not return a visible token")?;
    let alternatives = first["top_logprobs"]
        .as_array()
        .filter(|alternatives| !alternatives.is_empty())
        .context("endpoint did not return alternative token log probabilities")?;
    let mut lowest_alternative_logprob = f64::INFINITY;
    for candidate in alternatives {
        lowest_alternative_logprob = lowest_alternative_logprob.min(logprob(candidate)?);
    }
    let mut seen = BTreeSet::new();
    let mut land = 0.0;
    let mut ocean = 0.0;
    let mut observed_land = 0;
    let mut observed_ocean = 0;
    for candidate in std::iter::once(first).chain(alternatives) {
        let token = candidate["token"].as_str().context("missing token text")?;
        if !seen.insert(token) {
            continue;
        }
        let probability = logprob(candidate)?.exp();
        if land_variants.iter().any(|variant| variant == token) {
            land += probability;
            observed_land += 1;
        } else if ocean_variants.iter().any(|variant| variant == token) {
            ocean += probability;
            observed_ocean += 1;
        }
    }
    ensure!(
        land + ocean > 0.0,
        "neither answer appeared in the returned token alternatives"
    );
    let top = first["token"]
        .as_str()
        .context("missing visible token text")?;
    let mut cell = Cell::from_surface(ocean, land, (top.into(), logprob(first)?.exp()))?;
    cell.surface.as_mut().unwrap().openrouter = Some(TokenCoverage {
        provider: response["provider"].as_str().map(str::to_owned),
        alternatives: alternatives.len(),
        lowest_alternative_logprob,
        observed_land_variants: observed_land,
        observed_ocean_variants: observed_ocean,
    });
    Ok(cell)
}

fn logprob(token: &Value) -> Result<f64> {
    token["logprob"]
        .as_f64()
        .filter(|logprob| logprob.is_finite() && *logprob <= 0.0)
        .context("invalid token log probability")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scores_visible_alternatives_and_preserves_missing_variants() -> Result<()> {
        let response = json!({
            "provider": "OpenAI",
            "choices": [{"logprobs": {"content": [
                {"token": "\n", "logprob": 0.0},
                {"token": "Land", "logprob": 0.8_f64.ln(), "top_logprobs": [
                    {"token": "Land", "logprob": 0.8_f64.ln()},
                    {"token": " land", "logprob": 0.1_f64.ln()},
                    {"token": "Earth", "logprob": 0.09_f64.ln()}
                ]}
            ]}}]
        });
        let choices = [vec!["Water".into()], vec!["Land".into(), " land".into()]];
        let cell = parse_cell(response, &choices)?;
        let surface = cell.surface.context("missing surface")?;
        let coverage = surface.openrouter.context("missing OpenRouter coverage")?;
        assert_eq!(surface.ocean_probability, 0.0);
        assert!((surface.land_probability - 0.9).abs() < 1e-10);
        assert_eq!(surface.top_token, "Land");
        assert_eq!(coverage.observed_land_variants, 2);
        assert_eq!(coverage.observed_ocean_variants, 0);
        assert_eq!(coverage.lowest_alternative_logprob, 0.09_f64.ln());
        Ok(())
    }
}
