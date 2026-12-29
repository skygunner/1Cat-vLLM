// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Node 22+. Use only with an idle, isolated test engine. See docs/fork/cache-salt.md.
import { createHash, randomBytes } from 'node:crypto'
import { readFileSync, appendFileSync } from 'node:fs'
import { setTimeout as sleep } from 'node:timers/promises'
import assert from 'node:assert/strict'

const [, , mode, file, ...lengths] = process.argv
const base = process.env.BASE_URL || 'http://127.0.0.1:18973'
const model = process.env.MODEL || 'salt-test'
const url = '/v1/chat/completions'
const rand = () => randomBytes(16).toString('hex')
assert(['127.0.0.1', 'localhost', '[::1]'].includes(new URL(base).hostname))
assert(file && ['before', 'after', 'pairs', 'red', 'matrix', 'edges', 'parallel', 'churn', 'contrast'].includes(mode),
  'Usage: node check-cache-salt.mjs <before|after|pairs|red|matrix|edges|parallel|churn|contrast> out.jsonl [lengths...]')
const headers = { 'Content-Type': 'application/json' }
if (process.env.ONECAT_API_KEY) headers.Authorization = 'Bearer ' + process.env.ONECAT_API_KEY
const request = (path, body) => fetch(base + path, {
  method: body ? 'POST' : 'GET', body: body && JSON.stringify(body), headers, redirect: 'error',
})
const json = async (path, body) => {
  const res = await request(path, body)
  assert.equal(res.status, 200, path)
  return res.json()
}
const telemetry = () => json('/v1/telemetry')
const payload = (messages, salt, stream, max_tokens = 32) => ({
  model, messages, cache_salt: salt, temperature: 0, seed: 42, max_tokens, stream,
  stream_options: stream ? { include_usage: true } : undefined,
})

// Exact rendered length and a digest of token IDs, never of the salt.
async function input(target, label = 'test' + target) {
  let n = target - 180
  for (let i = 0; i < 4; i++) {
    const messages = [{ role: 'user', content: label + ' x'.repeat(n) + '\nSummarize the pattern briefly.' }]
    const ids = (await json('/tokenize', { model, messages, add_generation_prompt: true })).tokens
    if (ids.length === target) {
      const hash = createHash('sha256').update(JSON.stringify(ids)).digest('hex').slice(0, 16)
      return { messages, hash, target }
    }
    n += target - ids.length
  }
  throw Error('Could not calibrate token length')
}

async function run(inp, group, tag, salt, stream = false, extra = {}, concurrent = false) {
  const before = concurrent ? null : await telemetry()
  const start = Date.now()
  const res = await request(url, { ...payload(inp.messages, salt, stream), ...extra })
  assert.equal(res.status, 200, group)
  const text = await res.text()
  const end = Date.now()
  if (salt) assert(!text.includes(salt))
  let out
  if (stream) {
    assert(text.includes('[DONE]'))
    const chunks = text.split(/\r?\n/).filter(s => s.startsWith('data: ') && !s.includes('[DONE]'))
      .map(s => JSON.parse(s.slice(6)))
    out = chunks.findLast(s => s.usage)
    if (out && !out.timings) out.timings = chunks.findLast(s => s.timings)?.timings
  } else out = JSON.parse(text)
  const u = out?.usage, t = out?.timings
  assert(u && t, 'Missing timing or usage')
  const after = concurrent ? null : await telemetry()
  const hit = u.prompt_tokens_details.cached_tokens
  const ids = out.choices[0]?.token_ids
  if (extra.return_token_ids) assert.equal(ids?.length, u.completion_tokens)
  const row = {
    generated: ids && createHash('sha256').update(JSON.stringify(ids)).digest('hex').slice(0, 16),
    group, tag, mode: stream ? 'SSE' : 'JSON', input: inp.hash, prompt: u.prompt_tokens,
    hit, cache_n: t.cache_n, prefill: t.prompt_n, ms: t.prompt_ms, tps: t.prompt_per_second,
    decode: t.predicted_per_second, ttft: u.timings?.ttft_s * 1000, output: u.completion_tokens,
    draft: t.draft_n ?? 0, budget: u.completion_tokens_details?.thinking_budget,
    wall_ms: end - start, engine: after ? after.prompt_tokens_total - before.prompt_tokens_total : null,
    engine_hit: after ? after.prefix_cache_hit_tokens - before.prefix_cache_hit_tokens : null,
    start, at: end,
  }
  appendFileSync(file, JSON.stringify(row) + '\n')
  if (group !== 'churn') console.log(group, tag, row.prompt, hit, row.prefill, row.engine, Math.round(row.tps), row.output)
  assert.equal(u.prompt_tokens, inp.target)
  assert.equal(hit, t.cache_n)
  assert.equal(hit + t.prompt_n, u.prompt_tokens)
  assert.equal(u.prompt_cache_hit_tokens, hit)
  assert.equal(u.prompt_cache_miss_tokens, t.prompt_n)
  assert.equal(t.prefill_tokens_per_second, t.prompt_per_second)
  if (t.prompt_n > 0) assert(Math.abs(t.prompt_n * 1000 / t.prompt_ms - t.prompt_per_second) < 1e-5)
  if (!concurrent) {
    assert.equal(row.engine, row.prefill)
    assert.equal(row.engine_hit, row.hit)
  }
  return row
}

if (['before', 'after', 'pairs'].includes(mode)) {
  const reps = Number(process.env.REPS || 5)
  assert(lengths.length && reps > 0)
  for (const target of lengths.map(Number)) {
    const inp = await input(target)
    if (mode !== 'pairs') {
      for (let i = 0; i <= reps; i++) await run(inp, mode, 'none')
    } else {
      for (let i = 1; i <= reps; i++) {
        const salt = rand()
        assert.equal((await run(inp, 'cold', 'P' + i, salt)).hit, 0)
        assert((await run(inp, 'warm', 'P' + i, salt)).hit > 0)
      }
    }
  }
}

if (['red', 'matrix'].includes(mode)) {
  const inp = await input(1024, 'probe'), a = rand(), b = rand(), c = rand(), d = rand()
  const models = await json('/v1/models')
  const supported = models.data.find(m => m.id === model)?.supported_parameters?.includes('cache_salt')
  console.log('cache_salt declared', !!supported)
  if (mode === 'matrix') assert(supported)
  const cases = [['none'], ['A', a], ['A', a], ['B', b], ['B', b], ['A', a], ['C', c], ['none']]
  for (const [i, [tag, salt]] of cases.entries()) {
    const row = await run(inp, mode, tag, salt, i % 2 === 1)
    if (mode === 'matrix') {
      if ([1, 3, 6].includes(i)) assert.equal(row.hit, 0)
      if ([2, 4, 5, 7].includes(i)) assert(row.hit > 0)
    }
  }
  if (mode === 'matrix') {
    const edit = await input(1024, 'other')
    assert((await run(edit, 'edited', 'A', a)).hit < 1008)
    for (const stream of [true, false]) {
      const row = await run(inp, 'budget', 'D', d, stream, { thinking_token_budget: 8 })
      assert.equal(row.hit === 0, stream)
      assert.equal(row.budget, 8)
    }
  }
}

// On a freshly started engine, even the unsalted request after a salted one must be cold.
if (mode === 'edges') {
  const inp = await input(1024, 'edges')
  const secret = rand(), sentinel = rand(), max = secret + 'ä'.repeat(112)
  const before = await telemetry()
  const invalid = [null, 0, true, [], { sentinel }, '', ' ', max + 'x'].map(cache_salt => ({ cache_salt }))
  invalid.push({ cache_salt: secret, cache_namespace: sentinel })
  for (const fields of invalid) {
    const res = await request(url, { ...payload(inp.messages, undefined, false), ...fields })
    const text = await res.text()
    assert([400, 422].includes(res.status))
    assert(text.includes('cache_salt') && !text.includes(sentinel) && !text.includes(secret))
  }
  assert.equal((await telemetry()).prompt_tokens_total, before.prompt_tokens_total)
  console.log('rejected before generation', invalid.length)
  const check = { return_token_ids: true }
  const salted = await run(inp, 'edges', 'E', max, false, check)
  const plain = await run(inp, 'edges', 'none', undefined, false, check)
  assert.equal(salted.hit, 0)
  assert.equal(plain.hit, 0)
  console.log('cold generated token hashes equal', salted.generated === plain.generated)
  assert((await run(inp, 'alias', 'E', undefined, true, { cache_namespace: max })).hit > 0)
  const fresh = await run(inp, 'edges', 'F', secret, false, check)
  assert.equal(fresh.hit, 0)
  console.log('second cold salt generated token hash equal', fresh.generated === plain.generated)
  const stats = JSON.stringify(await telemetry())
  assert(!stats.includes(secret))
  if (process.env.SERVER_LOG) {
    const log = readFileSync(process.env.SERVER_LOG, 'utf8')
    assert(!log.includes(secret) && !log.includes(sentinel))
    console.log('log sentinel scan OK')
  }
  const res = await request(url, payload(inp.messages, rand(), true, 1024))
  assert.equal(res.status, 200)
  const reader = res.body.getReader()
  const first = await reader.read()
  assert(first.value?.length && !new TextDecoder().decode(first.value).includes('[DONE]'))
  await reader.cancel()
  for (let i = 0; i < 100 && (await json('/ready')).inflight; i++) await sleep(50)
  assert.equal((await json('/ready')).inflight, 0)
  for (let i = 0; i < 100 && (await telemetry()).running_reqs; i++) await sleep(50)
  assert.equal((await telemetry()).running_reqs, 0)
  assert.equal((await run(inp, 'post-cancel', 'G', rand())).hit, 0)
  assert((await run(inp, 'post-cancel', 'F', secret)).hit > 0)
}

// Start empty. Compare equally cold paths and an explicitly warmed template.
if (mode === 'contrast') {
  const inp = await input(32768), a = rand(), b = rand(), w = rand()
  const check = { return_token_ids: true }
  const cases = [['A', a], ['none', undefined], ['B', b], ['W', w]]
  const messages = [{ role: 'user', content: 'Hello' }]
  const ids = (await json('/tokenize', { model, messages, add_generation_prompt: true })).tokens
  const hash = createHash('sha256').update(JSON.stringify(ids)).digest('hex').slice(0, 16)
  const hello = { messages, hash, target: ids.length }
  const first = []
  for (const [tag, salt] of cases) {
    if (tag === 'W') assert.equal((await run(hello, 'template', tag, w, false, { max_tokens: 16 })).hit, 0)
    const r = await run(inp, 'contrast', tag, salt, false, check)
    if (tag === 'W') assert(r.hit > 0 && r.hit <= hello.target)
    else assert.equal(r.hit, 0)
    first.push(r)
  }
  console.log('outputs equal to unsalted', first.map(r => r.generated === first[1].generated))
  for (let i = 0; i < 5; i++) {
    for (const [tag, salt] of cases) {
      const r = await run(inp, 'contrast-warm', tag, salt, false, check)
      assert(r.hit > 0)
    }
  }
}

if (mode === 'parallel') {
  const inp = await input(4096, 'batched'), salts = [rand(), rand()]
  const before = await telemetry()
  let running = 0, inflight = 0, finished = false
  const work = Promise.all(salts.map((s, i) =>
    run(inp, 'parallel', 'AB'[i], s, !!i, { max_tokens: 512 }, true)))
    .finally(() => { finished = true })
  while (!finished) {
    const snapshot = await telemetry()
    running = Math.max(running, snapshot.running_reqs)
    inflight = Math.max(inflight, snapshot.inflight)
    await sleep(25)
  }
  const rows = await work
  const after = await telemetry()
  console.log('peak running', running, 'peak inflight', inflight)
  for (const r of rows) assert.equal(r.hit, 0)
  assert.equal(after.prompt_tokens_total - before.prompt_tokens_total, 2 * inp.target)
  assert.equal(after.prefix_cache_hit_tokens, before.prefix_cache_hit_tokens)
  for (const [i, s] of salts.entries()) assert((await run(inp, 'repeat', 'AB'[i], s)).hit > 0)
  assert.equal(running, 2, 'Use an engine with two real scheduler slots')

  const scope = rand()
  for (const stream of [false, true]) {
    const res = await request(url, { ...payload(inp.messages, scope, stream), n: 2 })
    assert.equal(res.status, 200)
    const text = await res.text()
    assert(!text.includes(scope))
    const frames = stream ? text.split(/\r?\n/).filter(s => s.startsWith('data: {')).map(s => JSON.parse(s.slice(6))) : [JSON.parse(text)]
    const u = frames.findLast(s => s.usage)?.usage
    assert.equal(u.prompt_tokens, inp.target)
    assert.equal(new Set(frames.flatMap(s => s.choices.map(c => c.index))).size, 2)
    assert.equal(u.prompt_tokens_details.cached_tokens > 0, stream)
    assert(!u.timings && !frames.some(s => s.timings))
    console.log('n=2', stream ? 'SSE' : 'JSON', u.prompt_tokens, u.prompt_tokens_details.cached_tokens, u.completion_tokens)
  }
}

if (mode === 'churn') {
  const inp = await input(512, 'evict'), a = rand(), count = Number(process.env.REPS || 256)
  const short = { max_tokens: 1 }
  for (let i = 0; i <= count; i++) {
    const row = await run(inp, 'churn', 'S' + i, i ? rand() : a, false, short)
    assert.equal(row.hit, 0)
    if (i % 32 === 0) {
      const t = await telemetry()
      console.log('churn', i, t.kv_blocks_free, '/', t.kv_blocks_total)
    }
  }
  const revisit = await run(inp, 'revisit', 'S0', a, false, short)
  console.log('original entry still resident', revisit.hit > 0)
  assert((await run(inp, 'repeat', 'S0', a, false, short)).hit > 0)
}
