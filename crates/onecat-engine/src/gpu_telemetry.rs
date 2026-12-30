// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Optional, model-bound hardware fields for the authenticated telemetry endpoint.

use std::{
    collections::HashMap,
    sync::{Arc, LazyLock},
    time::{Duration, Instant},
};

use onecat_ops::runtime::cuda_pci_bus_id;
use serde_json::{Map, Value, json};
use tokio::{process::Command, sync::Mutex, time::timeout};

type Fields = Map<String, Value>;
type Entry = Arc<Mutex<Sample>>;
const DEADLINE: Duration = Duration::from_secs(1);

#[derive(Default)]
struct Sample {
    buses: Vec<String>,
    last: Option<(Instant, Fields)>,
}

/// CUDA ordinals can be filtered and reordered. Never treat them as NVML indices.
pub async fn fields(devices: &[i32]) -> Fields {
    static CACHE: LazyLock<parking_lot::Mutex<HashMap<Vec<i32>, Entry>>> =
        LazyLock::new(Default::default);
    if devices.is_empty() {
        return Fields::new();
    }
    let selected = devices.to_vec();
    let entry = CACHE.lock().entry(selected.clone()).or_default().clone();
    cached(entry, DEADLINE, move |buses| async move {
        let buses = if buses.is_empty() {
            tokio::task::spawn_blocking(move || {
                selected
                    .into_iter()
                    .map(cuda_pci_bus_id)
                    .collect::<Result<Vec<_>, _>>()
            })
            .await
            .ok()
            .and_then(Result::ok)
            .unwrap_or_default()
        } else {
            buses
        };
        let values = if buses.is_empty() {
            Fields::new()
        } else {
            timeout(DEADLINE, query(&buses))
                .await
                .ok()
                .flatten()
                .unwrap_or_default()
        };
        (buses, values)
    })
    .await
}

async fn cached<F, Fut>(entry: Entry, deadline: Duration, collect: F) -> Fields
where
    F: FnOnce(Vec<String>) -> Fut + Send + 'static,
    Fut: Future<Output = (Vec<String>, Fields)> + Send + 'static,
{
    let read = async {
        let mut sample = entry.lock_owned().await;
        if let Some((time, values)) = &sample.last
            && time.elapsed() < Duration::from_secs(5)
        {
            return values.clone();
        }
        // Keep ownership until blocking discovery finishes, even if the caller times out.
        tokio::spawn(async move {
            let (buses, values) = collect(std::mem::take(&mut sample.buses)).await;
            sample.buses = buses;
            sample.last = Some((Instant::now(), values.clone()));
            values
        })
        .await
        .unwrap_or_default()
    };
    timeout(deadline, read).await.unwrap_or_default()
}

async fn query(buses: &[String]) -> Option<Fields> {
    let output = Command::new("nvidia-smi")
        .arg(format!("--id={}", buses.join(",")))
        .arg("--query-gpu=pci.bus_id,power.limit,memory.total,driver_version,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max")
        .arg("--format=csv,noheader,nounits")
        .kill_on_drop(true)
        .output().await.ok()?;
    if !output.status.success() {
        return None;
    }
    Some(parse(buses, std::str::from_utf8(&output.stdout).ok()?))
}

fn parse(buses: &[String], csv: &str) -> Map<String, Value> {
    let mut result = Map::new();
    let mut cards = Vec::new();
    for bus in buses {
        let mut matches = csv.lines().filter_map(|line| {
            let row: [&str; 8] = line
                .split(',')
                .map(str::trim)
                .collect::<Vec<_>>()
                .try_into()
                .ok()?;
            row[0]
                .trim_start_matches('0')
                .eq_ignore_ascii_case(bus.trim_start_matches('0'))
                .then_some(row)
        });
        let Some(row) = matches.next() else {
            return result;
        };
        if matches.next().is_some() || cards.contains(&row) {
            return result;
        }
        cards.push(row);
    }
    let Some(first) = cards.first() else {
        return result;
    };
    result.insert("gpu_count".into(), json!(cards.len()));
    for (field, column, unit) in [("gpu_power_limit_w", 1, 1.0), ("vram_gb", 2, 1024.0)] {
        let total: Option<f64> = cards
            .iter()
            .map(|row| {
                row[column]
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite() && *v > 0.0)
            })
            .sum();
        if let Some(total) = total {
            result.insert(field.into(), json!((total / unit * 100.0).round() / 100.0));
        }
    }
    let driver = first[3];
    if !driver.is_empty() && driver.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
        result.insert("gpu_driver".into(), json!(driver));
    }
    let links: Option<Vec<_>> = cards
        .iter()
        .map(|row| {
            let pair = |a: &str, b: &str| {
                let gen_id = a.parse::<u32>().ok()?;
                let width = b.parse::<u32>().ok()?;
                (gen_id > 0 && width > 0).then(|| format!("Gen{gen_id} x{width}"))
            };
            let mut link = pair(row[4], row[5])?;
            if let Some(max) = pair(row[6], row[7]).filter(|max| *max != link) {
                link.push_str(&format!(" (max {max})"));
            }
            Some(link)
        })
        .collect();
    if let Some(links) = links {
        result.insert("pcie".into(), json!(links.join(" | ")));
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn timeout_does_not_duplicate_inflight_work() {
        let entry = Entry::default();
        let (send, recv) = tokio::sync::oneshot::channel();
        let first = cached(entry.clone(), Duration::from_millis(10), |_| async move {
            recv.await.unwrap();
            (
                vec!["bus".into()],
                Fields::from_iter([("gpu_count".to_owned(), json!(1))]),
            )
        })
        .await;
        assert!(first.is_empty());
        assert!(entry.try_lock().is_err());
        send.send(()).unwrap();
        for _ in 0..2 {
            let hit = cached(entry.clone(), DEADLINE, |_| async {
                panic!("duplicate collection")
            })
            .await;
            assert_eq!(hit["gpu_count"], 1);
        }
        entry.lock().await.last = None;
        let failed = cached(entry.clone(), DEADLINE, |buses| async move {
            assert_eq!(buses, ["bus"]);
            (buses, Fields::new())
        })
        .await;
        assert!(failed.is_empty());
        assert!(entry.lock().await.last.is_some());
    }

    #[test]
    fn aggregate_only_the_selected_gpus_in_cuda_order() {
        let cards = ["0000:03:00.0".to_owned(), "0000:02:00.0".to_owned()];
        let csv = "00000000:02:00.0, 250.00, 16384, 580.196.11, 3, 8, 3, 16
                   00000000:03:00.0, 250.00, 16384, 580.196.11, 3, 16, 3, 16
                   00000000:82:00.0, 50.00, 4096, 580.196.11, 1, 1, 3, 16";
        assert_eq!(
            Value::Object(parse(&cards, csv)),
            json!({
                "gpu_count":2, "gpu_power_limit_w":500.0, "vram_gb":32.0,
                "gpu_driver":"580.196.11", "pcie":"Gen3 x16 | Gen3 x8 (max Gen3 x16)"
            })
        );
        assert!(parse(&cards, &csv.replace("03:00.0", "04:00.0")).is_empty());
        let partial = parse(&cards, &csv.replacen("250.00", "[N/A]", 1));
        assert!(!partial.contains_key("gpu_power_limit_w"));
        assert_eq!(partial["vram_gb"], 32.0);
        assert!(parse(&cards, &format!("{csv}\n{csv}")).is_empty());
    }
}
