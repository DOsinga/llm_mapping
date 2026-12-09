use std::{collections::BTreeSet, time::Duration};

use anyhow::{Context, Result, ensure};
use futures::{StreamExt, stream};
use oi_kit_providers::{
    api_client::{ApiClient, AuthMethod},
    errors::ProviderError,
    http_status::{extract_retry_after, handle_response, map_http_error_to_provider_error},
    retry::{RetryConfig, retry_operation},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{ANSWERS, Cell};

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
            on_cell(index, score_cell(&client, &retries, model, &prompt).await?)?;
            let jobs = stream::iter(locations.map(|(index, prompt)| {
                let client = &client;
                let retries = &retries;
                async move {
                    let cell = score_cell(client, retries, model, &prompt)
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
        let headers = response.headers().clone();
        let response = handle_response(response).await?;
        if let Some(error) = response
            .get("error")
            .filter(|error| error.is_object())
            .or_else(|| {
                response
                    .pointer("/choices/0/error")
                    .filter(|error| error.is_object())
            })
        {
            let code = match error["code"].as_u64() {
                Some(code @ 400..=599) => code as u16,
                _ => 502,
            };
            let envelope = json!({"error": error});
            let retry_delay = extract_retry_after(&headers, Some(&envelope));
            let classified = map_http_error_to_provider_error(
                code.try_into().unwrap(),
                Some(envelope),
                "OpenRouter chat completion",
            );
            return Err(match (code, classified) {
                (408, ProviderError::RequestFailed(details)) => {
                    ProviderError::NetworkError(details)
                }
                (_, ProviderError::RateLimitExceeded { details, .. }) => {
                    ProviderError::RateLimitExceeded {
                        details,
                        retry_delay,
                    }
                }
                (_, other) => other,
            });
        }
        Ok(response)
    })
    .await?;
    parse_cell(response)
        .with_context(|| format!("reading OpenRouter log probabilities for {model}"))
}

fn parse_cell(response: Value) -> Result<Cell> {
    let [ocean_variants, land_variants] = ANSWERS;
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
        if land_variants.contains(&token) {
            land += probability;
            observed_land += 1;
        } else if ocean_variants.contains(&token) {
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
    cell.surface.openrouter = Some(TokenCoverage {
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
    fn retries_transient_errors_inside_a_successful_http_response() -> Result<()> {
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
        use tokio::net::TcpListener;

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let listener = TcpListener::bind("127.0.0.1:0").await?;
            let client = ApiClient::with_timeout_and_tls(
                format!("http://{}", listener.local_addr()?),
                AuthMethod::BearerToken("test".to_owned()),
                Duration::from_secs(3),
                None,
            )?;
            let serve = async {
                for payload in [
                    json!({"error": {"code": 503, "message": "overloaded"}}),
                    json!({"choices": [{"error": {"code": 502, "message": "disconnected"}}]}),
                    json!({"choices": [{"logprobs": {"content": [{
                        "token": "Land", "logprob": -0.1,
                        "top_logprobs": [{"token": "Water", "logprob": -3.0}]
                    }]}}]}),
                    json!({"error": {"code": 401, "message": "bad key"}}),
                ] {
                    let (socket, _) = listener.accept().await?;
                    let mut socket = BufReader::new(socket);
                    let mut body_size = 0;
                    loop {
                        let mut line = String::new();
                        ensure!(socket.read_line(&mut line).await? > 0, "incomplete request");
                        if line == "\r\n" {
                            break;
                        }
                        if let Some(length) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                            body_size = length.trim().parse()?;
                        }
                    }
                    socket.read_exact(&mut vec![0; body_size]).await?;
                    let body = payload.to_string();
                    let reply = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    socket.get_mut().write_all(reply.as_bytes()).await?;
                }
                Ok::<_, anyhow::Error>(())
            };
            let request = async {
                let retries = RetryConfig::new(2, 0, 1.0, 0).transient_only();
                let cell = score_cell(&client, &retries, "test-model", "point").await?;
                assert_eq!(cell.surface.top_token.as_deref(), Some("Land"));
                let result = score_cell(&client, &retries, "test-model", "point").await;
                assert!(matches!(result.err().and_then(|err| err.downcast::<ProviderError>().ok()),
                    Some(ProviderError::Authentication(_))));
                Ok::<_, anyhow::Error>(())
            };
            tokio::time::timeout(Duration::from_secs(5), async {
                futures::try_join!(serve, request).map(|_| ())
            }).await?
        })
    }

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
        let surface = parse_cell(response)?.surface;
        let coverage = surface.openrouter.context("missing OpenRouter coverage")?;
        assert_eq!(surface.ocean_probability, 0.0);
        assert!((surface.land_probability - 0.9).abs() < 1e-10);
        assert_eq!(surface.top_token.as_deref(), Some("Land"));
        assert_eq!(coverage.observed_land_variants, 2);
        assert_eq!(coverage.observed_ocean_variants, 0);
        assert_eq!(coverage.lowest_alternative_logprob, 0.09_f64.ln());
        Ok(())
    }
}
