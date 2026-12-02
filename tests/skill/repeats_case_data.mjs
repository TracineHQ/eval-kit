#!/usr/bin/env node
/**
 * Seeded generator for the data in evals/repeats-averaged-per-item: every
 * request, 3 per item per config, and each item's mean. It rewrites the
 * prompt's table and the answer key's calls, baseline and variant in place,
 * so on an unchanged checkout `git diff` stays empty after running it:
 *
 *   node tests/skill/repeats_case_data.mjs
 *
 * Each item gets a base latency in [3, 6.5) s and its own effect of the new
 * config, drawn from N(-0.5, 1.2), so the config speeds some items and slows
 * others and an item's calls move together. Each call adds N(0, 0.45) noise.
 * Seed 1563 had the widest margin from a verdict boundary of seeds 1 to 3000
 * where no call is under 1.5 s, the per-item means paired read cant_tell
 * (underpowered), and keying each call as an item reads no_change
 * (below_target). test_skill_contract.py checks both verdicts in both CLIs.
 */
import { readFileSync, writeFileSync } from 'node:fs';

const CASE = new URL('../../evals/repeats-averaged-per-item/', import.meta.url);
const SEED = 1563;
const ITEMS = 20;
const CALLS = 3;
const [EFFECT_MEAN, EFFECT_SD, CALL_SD] = [-0.5, 1.2, 0.45];

// mulberry32: a small seeded PRNG, so the data does not depend on Math.random.
function mulberry32(a) {
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const round3 = (x) => Math.round(x * 1000) / 1000;
const rnd = mulberry32(SEED);
const gauss = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());

const calls = { baseline: {}, variant: {} };
for (let i = 1; i <= ITEMS; i++) {
  const level = 3 + 3.5 * rnd();
  const effect = EFFECT_MEAN + EFFECT_SD * gauss();
  const base = [];
  const variant = [];
  for (let j = 0; j < CALLS; j++) {
    base.push(round3(level + CALL_SD * gauss()));
    variant.push(round3(level + effect + CALL_SD * gauss()));
  }
  calls.baseline[`r${i}`] = base;
  calls.variant[`r${i}`] = variant;
}

const keyFile = new URL('answer-key.json', CASE);
const key = JSON.parse(readFileSync(keyFile, 'utf8'));
key.calls = calls;
for (const arm of ['baseline', 'variant']) {
  key[arm] = Object.fromEntries(
    Object.entries(calls[arm]).map(([item, cs]) => [item, round3(cs.reduce((s, c) => s + c, 0) / cs.length)]),
  );
}
writeFileSync(keyFile, JSON.stringify(key, null, 2) + '\n');

const promptFile = new URL('prompt.md', CASE);
const rows = Object.keys(calls.baseline)
  .map((item) => `| ${item} | ${calls.baseline[item].join(', ')} | ${calls.variant[item].join(', ')} |\n`)
  .join('');
const prompt = readFileSync(promptFile, 'utf8');
const table = /(\|---\|---\|---\|\n)(?:\| r\d+ \|.*\n)+/;
if (!table.test(prompt)) throw new Error('no data table in prompt.md');
writeFileSync(promptFile, prompt.replace(table, (_, rule) => rule + rows));
