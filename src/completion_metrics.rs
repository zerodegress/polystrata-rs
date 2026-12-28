use serde::Serialize;

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct CompletionMetrics {
    pub generated_tokens: u64,
    pub prompt_tokens: u64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub finish: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drafts_accepted: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drafts_offered: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_reused: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub experts_from_vram: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub experts: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ram_blobs: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_blobs: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_read: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub offloaded: Option<u64>,
    #[serde(
        rename = "prefill_tokens_per_second",
        skip_serializing_if = "Option::is_none"
    )]
    pub prefill_tokens_per_second: Option<f64>,
    #[serde(
        rename = "decode_tokens_per_second",
        skip_serializing_if = "Option::is_none"
    )]
    pub decode_tokens_per_second: Option<f64>,
    #[serde(
        rename = "draft_acceptance_rate",
        skip_serializing_if = "Option::is_none"
    )]
    pub draft_acceptance_rate: Option<f64>,
}

fn parse_unsigned(text: &str) -> Option<u64> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    text.parse::<u64>().ok()
}

fn parse_nonnegative_float(text: &str) -> Option<f64> {
    let value = text.parse::<f64>().ok()?;
    if value >= 0.0 && !value.is_infinite() {
        Some(value)
    } else {
        None
    }
}

fn metric_ratio(numerator: f64, denominator: f64) -> Option<f64> {
    if denominator == 0.0 {
        return None;
    }
    let rate = numerator / denominator;
    if rate.is_infinite() {
        None
    } else {
        Some(rate)
    }
}

pub fn parse_completion_metrics(fields: &[&str], generated: i64) -> Option<CompletionMetrics> {
    if fields.len() < 6 {
        return None;
    }
    let prompt = parse_unsigned(fields[2])?;
    let prefill = parse_nonnegative_float(fields[3])?;
    let decode = parse_nonnegative_float(fields[4])?;
    let mut metrics = CompletionMetrics {
        generated_tokens: generated as u64,
        prompt_tokens: prompt,
        prefill_ms: prefill,
        decode_ms: decode,
        finish: fields[5].to_string(),
        ..CompletionMetrics::default()
    };
    for index in 0..10 {
        let field = 6 + index;
        if field >= fields.len() {
            break;
        }
        let value = fields[field];
        match index {
            0 => metrics.drafts_accepted = parse_unsigned(value),
            1 => metrics.drafts_offered = parse_unsigned(value),
            2 => metrics.prompt_tokens_reused = parse_unsigned(value),
            3 => metrics.experts_from_vram = parse_unsigned(value),
            4 => metrics.experts = parse_unsigned(value),
            5 => metrics.ram_blobs = parse_unsigned(value),
            6 => metrics.file_blobs = parse_unsigned(value),
            7 => metrics.file_mb = parse_nonnegative_float(value),
            8 => metrics.prompt_tokens_read = parse_unsigned(value),
            9 => metrics.offloaded = parse_unsigned(value),
            _ => {}
        }
    }
    if let Some(read) = metrics.prompt_tokens_read {
        metrics.prefill_tokens_per_second = metric_ratio(read as f64 * 1000.0, prefill);
    } else if let Some(reused) = metrics.prompt_tokens_reused {
        if reused <= prompt {
            metrics.prefill_tokens_per_second =
                metric_ratio((prompt - reused) as f64 * 1000.0, prefill);
        }
    }
    metrics.decode_tokens_per_second = metric_ratio(generated as f64 * 1000.0, decode);
    if let (Some(accepted), Some(offered)) = (metrics.drafts_accepted, metrics.drafts_offered) {
        if accepted <= offered {
            metrics.draft_acceptance_rate = metric_ratio(accepted as f64, offered as f64);
        }
    }
    Some(metrics)
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_ratios_with_precedence_and_bounds() {
        assert_eq!(metric_ratio(0.0, 0.0), None);
        assert_eq!(metric_ratio(0.0, 1.0), Some(0.0));
        assert_eq!(metric_ratio(1.0, 0.0), None);
        let fields = [
            "DONE", "8", "10", "4", "20", "length", "2", "4", "6", "100", "120", "3", "4", "1.5",
            "4", "1",
        ];
        let metrics = parse_completion_metrics(&fields, 8).expect("metrics");
        assert_eq!(metrics.prompt_tokens, 10);
        assert_eq!(metrics.prefill_tokens_per_second, Some(1000.0));
        assert_eq!(metrics.decode_tokens_per_second, Some(400.0));
        assert_eq!(metrics.draft_acceptance_rate, Some(0.5));
        assert_eq!(metrics.experts_from_vram, Some(100));
        assert_eq!(metrics.experts, Some(120));
        assert_eq!(metrics.ram_blobs, Some(3));
        assert_eq!(metrics.file_blobs, Some(4));
        assert_eq!(metrics.file_mb, Some(1.5));
        assert_eq!(metrics.offloaded, Some(1));
        let legacy =
            parse_completion_metrics(&["DONE", "2", "20", "4", "8", "stop"], 2).expect("legacy");
        assert_eq!(legacy.drafts_accepted, None);
        assert_eq!(legacy.prefill_tokens_per_second, None);
        assert_eq!(legacy.decode_tokens_per_second, Some(250.0));
        assert_eq!(legacy.draft_acceptance_rate, None);
        assert_eq!(
            parse_completion_metrics(&["DONE", "2", "20", "NaN", "8", "stop"], 2),
            None
        );
        let nan_optional = [
            "DONE", "2", "20", "4", "8", "stop", "0", "0", "0", "0", "0", "0", "0", "NaN",
        ];
        let metrics = parse_completion_metrics(&nan_optional, 2).expect("nan optional");
        assert_eq!(metrics.file_mb, None);
        assert_eq!(
            parse_completion_metrics(&["DONE", "2", "x", "4", "8", "stop"], 2),
            None
        );
    }
}
