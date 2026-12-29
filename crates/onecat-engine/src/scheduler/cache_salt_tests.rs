// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::*;

// Check actual scheduled positions, not just the usage counters.
#[test]
fn cache_salt_separates_replay_and_adapter_generations() {
    let tok = dummy_tokenizer();
    for shifted in [false, true] {
        let mut sched = ContinuousScheduler::new(
            PagedKvPool::new(48, 4, true),
            8,
            4,
            32,
            128,
            true,
            4,
            1,
            vec![63],
        )
        .with_hybrid_prefix_cache(9, 12)
        .with_mtp_prefix_next(shifted);
        let a = Some(CacheSalt::parse("A").unwrap());
        let b = Some(CacheSalt::parse("B").unwrap());
        for (id, (salt, adapter, hit)) in [
            (a, 0, 0),
            (None, 0, 0),
            (a, 0, 8),
            (b, 0, 0),
            (b, 0, 8),
            (a, 0, 8),
            (None, 0, 8),
            (a, 1, 0),
            (a, 1, 8),
            (a, 2, 0),
            (b, 1, 0),
            (a, 1, 8),
        ]
        .into_iter()
        .enumerate()
        {
            let (mut req, mut rx) = make_req(id as u64 + 1, (1..=10).collect(), 1, None);
            req.sampling.cache_salt = salt;
            req.sampling.session_id = Some(42);
            if adapter != 0 {
                req.lora_adapter = Some(crate::engine::LoraAdapter::for_test(0, adapter));
            }
            sched.enqueue(req);
            let mut positions = Vec::new();
            let mut restores = 0;
            while let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
                positions.extend_from_slice(&step.input.positions);
                restores += step.restore_gdn_copies.len();
                sched.commit_step(&step, &[5], &tok);
            }
            assert_eq!(
                positions,
                (hit..10).collect::<Vec<_>>(),
                "request {id}, shifted {shifted}"
            );
            assert_eq!(restores, usize::from(hit > 0));
            let output = rx.try_recv().unwrap();
            assert_eq!(
                (output.prompt_tokens, output.cached_tokens),
                (10, hit as usize)
            );
        }
    }
}

#[test]
fn cache_salt_eviction_reclaims_pages_and_cancelled_work() {
    let tok = dummy_tokenizer();
    let mut sched = ContinuousScheduler::new(
        PagedKvPool::new(8, 4, true),
        8,
        1,
        8,
        32,
        true,
        0,
        0,
        vec![63],
    )
    .with_hybrid_prefix_cache(9, 3);
    for id in 1..=258 {
        let salt = if id == 258 { 1 } else { id };
        let (mut req, _rx) = make_req(id, (1..=10).collect(), 1, None);
        req.sampling.cache_salt = Some(CacheSalt::parse(&salt.to_string()).unwrap());
        let cancel = req.cancel.clone();
        sched.enqueue(req);
        let ScheduledWork::Standard(first) = sched.schedule_next().unwrap() else {
            panic!()
        };
        assert_eq!(first.input.positions[0], 0);
        assert!(first.restore_gdn_copies.is_empty());
        sched.commit_step(&first, &[5], &tok);
        if id % 5 == 0 {
            cancel.cancel();
        }
        while let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
            sched.commit_step(&step, &[5], &tok);
        }
        assert_eq!(sched.running_count(), 0);
    }
    assert_eq!(sched.prefix_cache_hit_tokens(), 0);
}

#[test]
fn cache_salt_preserves_initial_usage_across_decode_preemption() {
    let tok = dummy_tokenizer();
    let mut sched = ContinuousScheduler::new(
        PagedKvPool::new(16, 4, true),
        8,
        1,
        16,
        32,
        true,
        0,
        0,
        vec![63],
    );
    for (id, salt, cached) in [(1, "A", 0), (2, "B", 0), (3, "A", 8)] {
        let (mut req, mut rx) = make_req(id, (1..=10).collect(), 3, None);
        req.sampling.cache_salt = Some(CacheSalt::parse(salt).unwrap());
        sched.enqueue(req);
        let ScheduledWork::Standard(first) = sched.schedule_next().unwrap() else {
            panic!()
        };
        assert_eq!(first.input.positions[0], cached);
        sched.commit_step(&first, &[5], &tok);
        sched.preempt_running_at(0);
        while let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
            sched.commit_step(&step, &[6], &tok);
        }
        let mut outputs = 0;
        while let Ok(out) = rx.try_recv() {
            assert_eq!(
                (out.prompt_tokens, out.cached_tokens),
                (10, cached as usize)
            );
            outputs += 1;
        }
        assert_eq!(outputs, 3);
    }
    assert_eq!(sched.prefix_cache_total_prompt_tokens(), 30);
    assert_eq!(sched.prefix_cache_hit_tokens(), 8);
}
