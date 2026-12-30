// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Sample the selected CUDA devices while the HTTP or local bench workload runs.

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::process::Command;
use std::sync::mpsc;
use std::time::Duration;

#[derive(Default)]
struct Gpu {
    index: u32,
    name: String,
    power_limit_w: f64,
    mem_used_mib: u64,
    ecc: u64,
    clocks: Vec<u32>,
    peak_temp_c: Option<u32>,
    thermal_slowdown: Option<bool>,
}

fn sample_csv(csv: &str, buses: &[String], gpus: &mut [Gpu]) -> Result<()> {
    let mut seen = vec![false; buses.len()];
    for line in csv.lines().filter(|line| !line.trim().is_empty()) {
        let (bus, counters) = line
            .split_once(',')
            .context("Malformed nvidia-smi record")?;
        // NVML prints eight domain digits, CUDA normally prints four.
        let bus = bus.trim().trim_start_matches('0');
        let Some(rank) = buses
            .iter()
            .position(|id| id.trim_start_matches('0').eq_ignore_ascii_case(bus))
        else {
            continue;
        };
        ensure!(!seen[rank], "Duplicate GPU record for {bus}");
        seen[rank] = true;
        let p: Vec<_> = counters.split(',').map(str::trim).collect();
        ensure!(p.len() == 10, "Malformed nvidia-smi counters for {bus}");
        let gpu = &mut gpus[rank];
        gpu.index = p[0].parse()?;
        gpu.name = p[1].to_owned();
        let clock = p[2].parse::<u32>()?;
        gpu.ecc = gpu.ecc.max(
            p[3].parse()
                .with_context(|| format!("GPU {} uncorrected ECC count unavailable", gpu.index))?,
        );
        gpu.mem_used_mib = p[4].parse()?;
        let watts = p[5].parse::<f64>()?;
        ensure!(
            watts.is_finite() && watts > 0.0,
            "Invalid power limit for {bus}"
        );
        ensure!(
            gpu.power_limit_w == 0.0 || gpu.power_limit_w == watts,
            "GPU {} power limit changed during verification",
            gpu.index
        );
        gpu.power_limit_w = watts;
        let utilization = p[6].parse::<u32>()?;
        ensure!(utilization <= 100, "Invalid GPU utilization for {bus}");
        if let Ok(temp) = p[7].parse::<u32>() {
            gpu.peak_temp_c = Some(gpu.peak_temp_c.unwrap_or_default().max(temp));
        }
        match (p[8], p[9]) {
            ("Active", _) | (_, "Active") => gpu.thermal_slowdown = Some(true),
            ("Not Active", "Not Active") if gpu.thermal_slowdown.is_none() => {
                gpu.thermal_slowdown = Some(false);
            }
            _ => {}
        }
        if utilization > 0 {
            gpu.clocks.push(clock);
        }
    }
    ensure!(
        !seen.is_empty() && seen.iter().all(|&found| found),
        "Missing selected GPU records"
    );
    Ok(())
}

fn summarize(gpus: &mut [Gpu], min_mhz: i32, http: bool) -> (Value, Vec<String>) {
    let mut warnings = Vec::new();
    let mut violations = Vec::new();
    let mut rows = Vec::new();
    for gpu in gpus {
        let id = gpu.index;
        if gpu.ecc != 0 {
            violations.push(format!("GPU {id} uncorrected ECC errors = {}", gpu.ecc));
        }
        if gpu.name.contains("V100") && gpu.power_limit_w != 250.0 {
            violations.push(format!(
                "GPU {id} power limit {} W, expected 250 W for V100 acceptance",
                gpu.power_limit_w
            ));
        }
        let n = gpu.clocks.len();
        gpu.clocks.sort_unstable();
        let median = (n > 0)
            .then(|| (f64::from(gpu.clocks[(n - 1) / 2]) + f64::from(gpu.clocks[n / 2])) / 2.0);
        if min_mhz > 0 {
            if n < 3 {
                violations.push(format!(
                    "GPU {id} insufficient active SM clock samples ({n} < 3)"
                ));
            } else if let Some(mhz) = median
                && mhz < f64::from(min_mhz)
            {
                let message = format!("GPU {id} median SM clock {mhz} MHz < {min_mhz} MHz");
                if http {
                    eprintln!("[golden-ci] WARNING: {message}");
                    warnings.push(message);
                } else {
                    violations.push(message);
                }
            }
        }
        rows.push(
            json!({"index": id, "name":gpu.name, "sm_mhz":median, "active_samples":n,
            "peak_temp_c":gpu.peak_temp_c, "thermal_slowdown":gpu.thermal_slowdown,
            "power_limit_w":gpu.power_limit_w, "ecc":gpu.ecc, "mem_used_mib":gpu.mem_used_mib}),
        );
    }
    (
        json!({"gpus":rows,"min_sm_mhz":min_mhz,"warnings":warnings,"violations":violations,"ok":violations.is_empty()}),
        violations,
    )
}

pub(super) fn monitor(
    buses: Vec<String>,
    min_mhz: i32,
    http: bool,
    stop: mpsc::Receiver<()>,
) -> Result<(Value, Vec<String>)> {
    let mut gpus: Vec<_> = buses.iter().map(|_| Gpu::default()).collect();
    loop {
        let out = Command::new("nvidia-smi").args([
            "--query-gpu=pci.bus_id,index,name,clocks.sm,ecc.errors.uncorrected.volatile.total,memory.used,power.limit,utilization.gpu,temperature.gpu,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown",
            "--format=csv,noheader,nounits",
        ]).output().context("failed to execute nvidia-smi")?;
        ensure!(
            out.status.success(),
            "nvidia-smi exited with {}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        );
        sample_csv(&String::from_utf8_lossy(&out.stdout), &buses, &mut gpus)?;
        if !matches!(
            stop.recv_timeout(Duration::from_millis(150)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ) {
            return Ok(summarize(&mut gpus, min_mhz, http));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selected_gpu_active_median_ignores_idle_and_respects_override() {
        let buses = ["0000:af:00.0".into()];
        let mut gpus = [Gpu::default()];
        for (clock, load) in [(135, 0), (135, 0), (1200, 90), (1350, 87), (1530, 92)] {
            let csv = format!(
                "00000000:AF:00.0, 0, V100, {clock}, 0, 128, 250.00, {load}, 65, Not Active, Not Active\n00000000:B0:00.0, 1, T1000, 1380, N/A, 256, N/A, 0"
            );
            sample_csv(&csv, &buses, &mut gpus).unwrap();
        }
        let (report, errors) = summarize(&mut gpus, 1350, false);
        assert!(errors.is_empty());
        assert_eq!(report["gpus"][0]["active_samples"], 3);
        assert_eq!(report["gpus"][0]["sm_mhz"], 1350.0);
        assert_eq!(report["gpus"][0]["thermal_slowdown"], false);
        assert_eq!(report["gpus"][0]["peak_temp_c"], 65);
        assert_eq!(summarize(&mut gpus, 1500, false).1.len(), 1);
        let (http, errors) = summarize(&mut gpus, 1500, true);
        assert!(errors.is_empty());
        assert_eq!(http["ok"], true);
        assert_eq!(
            http["warnings"][0],
            "GPU 0 median SM clock 1350 MHz < 1500 MHz"
        );
        assert_eq!(summarize(&mut gpus, 0, true).0["warnings"], json!([]));
        gpus[0].clocks.push(1349);
        assert_eq!(summarize(&mut gpus, 1350, false).1.len(), 1);
    }

    #[test]
    fn missing_counters_power_and_ecc_cannot_pass_as_idle() {
        let buses = ["0000:b1:00.0".into(), "0000:af:00.0".into()];
        let mut gpus = [Gpu::default(), Gpu::default()];
        let csv = "00000000:AF:00.0, 0, V100, 135, 0, 128, 150, 0, N/A, N/A, N/A\n00000000:B1:00.0, 2, V100, 1530, 3, 512, 250, 93, 77, Not Active, Active";
        assert!(sample_csv("", &buses, &mut gpus).is_err());
        assert!(sample_csv(&csv.replace(", 3,", ", N/A,"), &buses, &mut gpus).is_err());
        sample_csv(csv, &buses, &mut gpus).unwrap();
        let (report, errors) = summarize(&mut gpus, 0, true);
        assert_eq!(report["gpus"][0]["thermal_slowdown"], true);
        assert_eq!(report["gpus"][1]["thermal_slowdown"], Value::Null);
        assert_eq!(errors.len(), 2);
        assert!(errors[0].contains("GPU 2 uncorrected ECC errors = 3"));
        assert!(errors[1].contains("GPU 0 power limit 150 W"));
        assert_eq!(summarize(&mut gpus, 1350, true).1.len(), 4);
        assert!(sample_csv(&csv.replace(", 150,", ", 250,"), &buses, &mut gpus).is_err());
    }
}
