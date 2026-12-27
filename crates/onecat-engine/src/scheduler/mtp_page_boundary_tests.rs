// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// P12 regression (CPU scheduler/KV bookkeeping only — no model weights, GPU KV writes, or
// numeric path): a partial-accept DFlash round that crosses a KV page boundary must roll back
// the rejected page while preserving the reused, pinned radix prefix (Glimmer-style warm B).

use super::*;

#[test]
fn p12_mtp_partial_accept_preserves_reused_radix_prefix_across_page_boundary() {
    let tok = dummy_tokenizer();
    // 286-token prompt reuses a 272-token (17-page) radix prefix; the 14-token suffix fills
    // page idx17 part-way, so the first MTP round (base kv_len 286) crosses the 288 boundary.
    let prompt: Vec<i32> = (1..=286).collect();
    let mut sched = ContinuousScheduler::new(
        PagedKvPool::new(64, 16, true),
        32,
        1,
        512,
        4096,
        true,
        7,
        4,
        vec![127],
    )
    .with_model_family(ModelFamily::MuseGlimmer)
    .with_spec_dynamic(false);

    let (req1, _rx1) = make_req(1, prompt.clone(), 1, None, 0);
    sched.enqueue(req1);
    let Some(ScheduledWork::Standard(p1)) = sched.schedule_next() else {
        panic!("expected cold prefill");
    };
    sched.commit_step(&p1, &[10], &tok);
    assert_eq!(sched.kv_pool.radix_cached_blocks(), 17);

    // Warm B recomputes only the 14-token suffix; page idx17 stays unhashed (17 radix pages).
    let (req2, _rx2) = make_req(2, prompt.clone(), 64, None, 0);
    let cancel2 = req2.cancel.clone();
    sched.enqueue(req2);
    let Some(ScheduledWork::Standard(p2)) = sched.schedule_next() else {
        panic!("expected warm prefill");
    };
    assert_eq!(p2.input.num_tokens, 14);
    assert_eq!(p2.input.token_ids, prompt[272..]);
    assert_eq!(p2.input.positions[0], 272);
    sched.commit_step(&p2, &[61], &tok);
    assert_eq!(sched.kv_pool.radix_cached_blocks(), 17);

    // Round at kv_len 286 allocates page idx18 across the 288 boundary. Bonus-only accept
    // (accepted_counts=[1] => j=0: all 7 drafts rejected, only verify[0] commits) must roll
    // the page back and leave the reused prefix pinned, canonical, and exactly 17 pages deep.
    let Some(ScheduledWork::MtpRound(r1)) = sched.schedule_next() else {
        panic!("expected MTP round");
    };
    assert_eq!(r1.round.base_kv_lens, vec![286]);
    assert_eq!(sched.kv_pool.block_table(2).unwrap().len(), 19);
    let (cs1, _sync1) = sched.commit_mtp_round_with_counts(
        &r1,
        &[99, 31, 32, 33, 34, 35, 36],
        &[30, 31, 32, 33, 34, 35, 36, 37],
        Some(&[1]),
        None,
        Some(1),
        &tok,
    );
    assert_eq!(cs1.mtp_draft_accepted, 0);
    assert_eq!(cs1.mtp_verified_tokens, 1);
    assert!(cs1.rolled_back_kv_blocks);
    assert_eq!(sched.kv_pool.seq_len(2), 287);
    assert_eq!(sched.kv_pool.block_table(2).unwrap().len(), 18);
    let hashes = sched.kv_pool.peek_prefix_hashes(&prompt);
    assert_eq!(hashes.len(), 17);
    assert_eq!(sched.kv_pool.count_unpinned_prefix_blocks(&hashes), 0);

    // Full accept rewrites the rejected slot 287 and fills page idx17 to 288 tokens; only that
    // page is hashed (radix 17 -> 18), never the still-partial page idx18.
    let Some(ScheduledWork::MtpRound(r2)) = sched.schedule_next() else {
        panic!("expected MTP round 2");
    };
    assert_eq!(r2.round.base_kv_lens, vec![287]);
    let (cs2, _sync2) = sched.commit_mtp_round(
        &r2,
        &[40, 41, 42, 43, 44, 45, 46],
        &[40, 41, 42, 43, 44, 45, 46, 47],
        Some(1),
        &tok,
    );
    assert!(!cs2.rolled_back_kv_blocks);
    assert_eq!(sched.kv_pool.seq_len(2), 295);
    assert_eq!(sched.kv_pool.radix_cached_blocks(), 18);

    // Behavioral end-to-end check: a follow-up prompt replaying all accepted tokens must hit
    // exactly the 18 committed pages (288 tokens) — the rejected page never entered the radix
    // tree and no speculative draft suffix is reusable.
    cancel2.cancel();
    sched.evict_cancelled();
    assert_eq!(sched.running_count(), 0);
    assert_eq!(sched.kv_pool.free_blocks(), 64);
    let mut follow = prompt.clone();
    follow.extend([61, 30]);
    follow.extend(40..=47);
    assert_eq!(follow.len(), 296);
    let (req3, _rx3) = make_req(3, follow, 2, None, 0);
    sched.enqueue(req3);
    let Some(ScheduledWork::Standard(p3)) = sched.schedule_next() else {
        panic!("expected follow-up prefill");
    };
    assert_eq!(p3.input.num_tokens, 8);
    assert_eq!(p3.input.positions[0], 288);
}
