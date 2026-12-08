#!/usr/bin/env node
/**
 * eval-kit CLI. Thin wrapper over lib/stats.mjs: read scores, call
 * verdict() or the power functions, print. The Python CLI
 * (python -m eval_kit) prints the same text and JSON; cross-validation
 * holds them to it.
 *
 * Copyright 2026 TracineHQ
 * Licensed under the Apache License, Version 2.0.
 */

import { closeSync, openSync, readSync, realpathSync, writeSync } from 'node:fs';
import { constants } from 'node:os';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { stats, pairedTTest, requiredN, requiredNPaired, verdict } from './lib/stats.mjs';

const VERSION = '0.3.0';

// Exit codes. Outcome codes apply only with --gate, so plain analysis
// never fails a build.
const EXIT_OK = 0;
const EXIT_REGRESSED = 1;
const EXIT_USAGE = 2;
const EXIT_CANT_TELL = 3;

const HELP = `eval-kit ${VERSION}: did the eval get better, or is that noise?

Examples:
  eval-kit compare --baseline base.json --variant new.json --target 3
  eval-kit compare --baseline base.json --variant new.json --target 3 --gate
  jq '[.runs[].score]' results.json | eval-kit compare --baseline base.json --variant - --target 3
  eval-kit power --baseline pilot.json --target 3
  eval-kit power --std 2.1 --target 3

compare   Test a variant against a baseline and give a verdict:
          improved, regressed, no_change, or cant_tell.
power     How many runs per arm (or items, when paired) to detect --target.
          Sizes from --std, --sd-diff, or pilot scores. A --baseline array
          alone uses its std. With --variant too, power reads the design the
          way compare does: independent runs use the pooled std of both arms,
          sqrt((sd1^2 + sd2^2) / 2); paired items use the std of their
          differences. A spread of 0 warns: the n is the minimum, not a plan.

Input files are JSON. An array of numbers is one score per run, compared
with Welch's t-test. An object of {"item id": score} pairs items across the
two files by id and uses the paired t-test. --paired pairs two arrays by index.
Use - to read one of the files from stdin.

Options:
  --baseline FILE     Baseline scores
  --variant FILE      Variant scores (compare; two-arm power pilot)
  --target N          Smallest shift worth acting on, in score units. Required.
                      Pick it before looking at results.
  --paired            Pair arrays by index (objects always pair by id)
  --lower-is-better   Lower scores are better (latency, error rate); no effect on power
  --std N             power: baseline standard deviation, instead of --baseline
  --sd-diff N         power --paired: std of per-item differences
  --json              Machine-readable output
  --gate              compare: exit 1 on regressed; 3 on cant_tell, or when
                      one arm is constant (a ceiling or a broken harness)
  -h, --help          Show this help
  --version           Show the version

Exit codes: 0 ok, 1 regressed (--gate), 2 usage, input, output or
internal error, 3 cant_tell or a constant arm (--gate).
`;

class UsageError extends Error {}

// Any other exception is a bug here, not in the input. Exit 2 with one line
// rather than Node's stack trace and exit 1, which --gate reads as regressed.
// Same text as the Python CLI.
const INTERNAL_ERROR =
  'eval-kit: internal error, a bug in eval-kit and not in your input. Please report it: https://github.com/TracineHQ/eval-kit/issues';

// Pass/fail scores (every value 0 or 1) are refused: the t-tests misstate p
// on them. Same text as the Python CLI.
const BINARY_COMPARE =
  'every score in both arms is 0 or 1 (pass/fail). The t-tests here misstate p on pass/fail data, so compare refuses it; use an exact binomial or Bayesian method instead.';
const BINARY_POWER =
  'every pilot score is 0 or 1 (pass/fail). The t-tests here misstate p on pass/fail data, so power refuses it; use an exact binomial or Bayesian method instead.';
const allPassFail = (...arms) => arms.every((arm) => arm.every((x) => x === 0 || x === 1));

// OS wording for the common read failures, so both CLIs say the same thing.
const READ_ERRORS = {
  ENOENT: 'No such file or directory',
  EACCES: 'Permission denied',
  EISDIR: 'Is a directory',
  ENOTDIR: 'Not a directory',
  ELOOP: 'Too many levels of symbolic links',
  ENAMETOOLONG: 'File name too long',
};

// The same for failed writes, keyed by errno name.
const WRITE_ERRORS = {
  ENOSPC: 'No space left on device',
  EPIPE: 'Broken pipe',
  EBADF: 'Bad file descriptor',
  EIO: 'Input/output error',
  EFBIG: 'File too large',
  EDQUOT: 'Disk quota exceeded',
};

// Why a write failed: the wording above, found by errno number (libuv calls
// some errnos, such as EDQUOT, UNKNOWN), or else the bare number. The Python
// CLI's _write_reason does the same, so both print the same line on Linux and
// macOS. Windows libuv numbers errnos its own way, so there JS prints the number.
const ERRNO = constants.errno;
function writeReason(err) {
  const name = Object.keys(WRITE_ERRORS).find((key) => ERRNO[key] === -err.errno);
  return name === undefined ? `errno ${-err.errno}` : WRITE_ERRORS[name];
}

// stdout refused the output, so the file meant to hold it is empty or cut
// short. A gate must not pass then, so this exits 2, like any error that
// leaves no verdict.
class OutputError extends Error {}

const pause = new Int32Array(new SharedArrayBuffer(4));

// Write text and a newline to stdout, every byte, or throw OutputError.
// console.log drops a failed write, and on a file a short one too, so the
// exit code would claim a verdict that never arrived. A full pipe that
// something sharing it left non-blocking (EAGAIN) is waited out, not failed.
// A reader that left (EPIPE, as with | head) drops the rest and keeps the
// verdict's code: the gate's answer is the code, and the caller still gets it.
function say(text) {
  const data = Buffer.from(`${text}\n`, 'utf8');
  let at = 0;
  while (at < data.length) {
    try {
      at += writeSync(1, data, at);
    } catch (err) {
      if (err.code === 'EPIPE') return;
      if (err.code !== 'EAGAIN') throw new OutputError(`cannot write stdout: ${writeReason(err)}`);
      Atomics.wait(pause, 0, 0, 5);
    }
  }
}

// An id as messages print it: quoted, with backslash, quote and C0/C1 control
// characters escaped, so an id cannot forge a line or reach the terminal as
// an escape sequence. Same rule as the Python CLI's _quote_id.
function quoteId(id) {
  let out = '"';
  for (let i = 0; i < id.length; i++) {
    const c = id.charCodeAt(i);
    if (c === 0x5c) out += '\\\\';
    else if (c === 0x22) out += '\\"';
    else if (c <= 0x1f || (c >= 0x7f && c <= 0x9f)) out += `\\u${c.toString(16).padStart(4, '0')}`;
    else out += id[i];
  }
  return out + '"';
}

const JSON_SPACE = new Set([' ', '\t', '\n', '\r']);

// Score files are flat. Refuse deep nesting before parsing, identically in
// both CLIs (Python's json recurses and would crash where Node's parses).
// Returns the raw text of each key of a top-level object, in file order:
// JSON.parse keeps only the last of a repeated key, so readScores checks them.
const MAX_DEPTH = 64;
function scanScoreText(text, name) {
  let depth = 0;
  let inString = false;
  let escaped = false;
  let topObject = false;
  let raw = null; // a depth-1 string of a top-level object, as written
  let pending = null; // that string once closed, until ':' shows it was a key
  const keys = [];
  for (const ch of text) {
    if (inString) {
      if (escaped) escaped = false;
      else if (ch === '\\') escaped = true;
      else if (ch === '"') {
        inString = false;
        pending = raw;
        raw = null;
        continue;
      }
      if (raw !== null) raw += ch;
      continue;
    }
    if (pending !== null && !JSON_SPACE.has(ch)) {
      if (ch === ':') keys.push(pending);
      pending = null;
    }
    if (ch === '"') {
      inString = true;
      if (topObject && depth === 1) raw = '';
    } else if (ch === '[' || ch === '{') {
      if (depth === 0) topObject = ch === '{';
      if (++depth > MAX_DEPTH) throw new UsageError(`${name} is nested too deeply to be a score file`);
    } else if (ch === ']' || ch === '}') {
      depth--;
    }
  }
  return keys;
}

// The first key, in file order, whose second occurrence comes first.
function firstRepeat(rawKeys) {
  const seen = new Set();
  for (const raw of rawKeys) {
    const key = JSON.parse(`"${raw}"`);
    if (seen.has(key)) return key;
    seen.add(key);
  }
  return null;
}

// Score files are small. Reading stops past this, so /dev/zero or a runaway pipe
// cannot grow memory without bound. Same limit and text as the Python CLI.
const MAX_INPUT = 64 * 1024 * 1024;
const TOO_BIG = 'is over 64 MiB, too big for a score file';

// A score file, or stdin for -, as text: read to EOF, or refuse past MAX_INPUT
// bytes. Reads the way the Python CLI's _read_to_eof does.
function readText(path, name) {
  let fd = 0;
  try {
    if (path !== '-') fd = openSync(path, 'r');
    // Fill each 64 KiB chunk before starting the next, so memory follows the bytes read and
    // not the number of reads: a pipe can deliver one byte per read.
    // No Buffer.from here: test_verdict_and_cli.py patches it to inject a fault at output.
    const chunks = [];
    let chunk = new Uint8Array(65536);
    let used = 0;
    let total = 0;
    let n;
    // Never more than MAX_INPUT + 1 bytes in all: one past the limit is enough to refuse.
    while ((n = readSync(fd, chunk, used, Math.min(chunk.length - used, MAX_INPUT + 1 - total), null)) > 0) {
      used += n;
      total += n;
      if (total > MAX_INPUT) throw new UsageError(`${name} ${TOO_BIG}`);
      if (used === chunk.length) {
        chunks.push(chunk);
        chunk = new Uint8Array(65536);
        used = 0;
      }
    }
    chunks.push(chunk.subarray(0, used));
    // Invalid UTF-8 decodes to U+FFFD, and a BOM stays, as in the Python CLI.
    return new TextDecoder('utf-8', { ignoreBOM: true }).decode(Buffer.concat(chunks, total));
  } catch (err) {
    if (err instanceof UsageError) throw err;
    throw new UsageError(`cannot read ${name}: ${READ_ERRORS[err.code] ?? err.code ?? err.message}`);
  } finally {
    if (fd !== 0) closeSync(fd);
  }
}

function readScores(path) {
  const name = path === '-' ? 'stdin' : path;
  const text = readText(path, name);
  const rawKeys = scanScoreText(text, name);
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    throw new UsageError(`${name} is not valid JSON`);
  }
  const repeat = firstRepeat(rawKeys);
  if (repeat !== null) {
    throw new UsageError(`${name} repeats item id ${quoteId(repeat)}; give each item one score (average repeated calls first; not for pass/fail calls)`);
  }
  const values = Array.isArray(data) ? data : data && typeof data === 'object' ? Object.values(data) : null;
  if (!values || !values.every((v) => typeof v === 'number' && Number.isFinite(v))) {
    throw new UsageError(`${name} must be a JSON array of numbers or an object of {"item id": number}`);
  }
  // Past 1e15, sums and toFixed lose the digits the report prints.
  if (values.some((v) => Math.abs(v) >= 1e15)) throw new UsageError(`${name} has a score of 1e15 or more; rescale the scores`);
  return Array.isArray(data) ? { values: data } : { values, ids: Object.keys(data), byId: data };
}

// Align two score sets. Objects pair by id; arrays pass through.
function align(base, vari, pairedFlag) {
  if (base.ids || vari.ids) {
    if (!base.ids || !vari.ids) throw new UsageError('both files must be arrays, or both objects keyed by item id');
    const missing = base.ids.filter((id) => !Object.hasOwn(vari.byId, id));
    const extra = vari.ids.filter((id) => !Object.hasOwn(base.byId, id));
    if (missing.length || extra.length) {
      const show = (ids) => ids.slice(0, 5).map(quoteId).join(', ') + (ids.length > 5 ? ', ...' : '');
      throw new UsageError(
        [missing.length && `missing from variant: ${show(missing)}`, extra.length && `missing from baseline: ${show(extra)}`]
          .filter(Boolean)
          .join('; '),
      );
    }
    return { a: base.values, b: base.ids.map((id) => vari.byId[id]), paired: true };
  }
  if (pairedFlag && base.values.length !== vari.values.length) {
    throw new UsageError(`--paired needs equal lengths (baseline ${base.values.length}, variant ${vari.values.length})`);
  }
  return { a: base.values, b: vari.values, paired: pairedFlag };
}

// Plain decimal or exponent notation only, the same grammar as the Python CLI
// (no hex, underscores, or Infinity).
const NUMBER = /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/;
const toNumber = (raw) => (NUMBER.test(raw) ? Number(raw) : NaN);

function parseTarget(raw) {
  if (raw === undefined) throw new UsageError('--target is required: the smallest shift worth acting on');
  const target = toNumber(raw);
  if (!(target > 0) || !Number.isFinite(target)) throw new UsageError('--target must be a positive number');
  return target;
}

function parseNonNegative(raw, name) {
  const value = toNumber(raw);
  if (!(value >= 0) || !Number.isFinite(value)) throw new UsageError(`${name} must be a non-negative number`);
  return value;
}

// Fixed-point formatting shared with the Python CLI. The bindings agree to
// ~1e-15, which can straddle a display rounding boundary, so settle the value
// at 9 decimals first. Ties away from zero, no negative zero.
const fixed = (x, digits) => (Number(x.toFixed(9)) + 0).toFixed(digits);
// Keep the ordinary display, but show two significant digits when a real
// spread would otherwise look exactly zero.
const spreadText = (x) => x !== 0 && fixed(x, 2) === '0.00' ? x.toExponential(1) : fixed(x, 2);
const signed = (x, digits) => ((x + 0 >= 0 ? '+' : '') + fixed(x, digits));
const pText = (p) => (p < 0.001 ? '< 0.001' : fixed(p, 3));

function compareText(v, sa, sb) {
  const unit = v.design === 'paired' ? 'items' : 'runs per arm';
  const design = v.design === 'paired' ? 'paired t-test, same items in both arms' : "Welch's t-test, independent runs";
  // verdict() gives null for what the data cannot define. zero_spread: no
  // spread to estimate a CI, p, or effect size from, so all four are null. A
  // constant baseline: Glass's delta has no scale, so effect alone is null.
  let effect;
  if (v.reason === 'zero_spread') effect = `undefined (no spread in ${v.design === 'paired' ? 'the item differences' : 'either arm'})`;
  else if (v.effect === null) effect = 'off-scale (the baseline has no spread)';
  else effect = fixed(v.effect, 2);
  const ci = v.ciLo === null || v.ciHi === null ? 'undefined' : `[${signed(v.ciLo, 2)}, ${signed(v.ciHi, 2)}]`;
  const p = v.p === null ? 'undefined' : pText(v.p);
  const lines = [
    `eval-kit compare: ${design}`,
    `  baseline  n=${v.nBaseline}  mean ${fixed(sa.mean, 2)}`,
    `  variant   n=${v.nVariant}  mean ${fixed(sb.mean, 2)}`,
    `  shift     ${signed(v.shift, 2)}  95% CI ${ci}`,
    `  p         ${p}`,
    `  ${v.effectName.padEnd(8)}  ${effect}`,
    `  spread    ${spreadText(v.spread)} (${v.design === 'paired' ? 'sd of differences' : 'pooled std'})`,
    `  target    ${v.target} (${v.lowerIsBetter ? 'lower' : 'higher'} is better)`,
    '',
  ];
  const size = fixed(Math.abs(v.shift), 2);
  if (v.verdict === 'improved' || v.verdict === 'regressed') {
    const dir = v.shift > 0 ? 'higher' : 'lower';
    lines.push(`${v.verdict.toUpperCase()}. The variant scores ${dir} by ${size}, p ${p}.`);
    if (Math.abs(v.shift) < v.target) {
      lines.push(`The estimate is below the ${v.target}-point target, but the 95% CI reaches it.`);
    }
  } else if (v.reason === 'below_target') {
    lines.push(`NO CHANGE at this target. The shift is real (p ${p}), but the 95% CI rules out a shift`);
    lines.push(`of ${v.target} or more in either direction.`);
  } else if (v.verdict === 'no_change') {
    lines.push(`NO CHANGE. The 95% CI rules out a shift of ${v.target} or more in either direction.`);
  } else if (v.reason === 'zero_spread') {
    const what =
      v.design === 'paired'
        ? 'Every item moved by exactly the same amount'
        : 'Every run in both arms scored the same';
    lines.push(`CAN'T TELL. ${what}. That is usually a broken harness; check it before reading anything.`);
  } else {
    lines.push(`CAN'T TELL YET. The 95% CI includes both no change and a ${v.target}-point shift.`);
    const have = v.design === 'paired' ? v.nBaseline : Math.min(v.nBaseline, v.nVariant);
    lines.push(
      v.needed > have
        ? `Resolving it takes ${v.needed} ${unit} at the spread seen so far; you have ${have}.`
        : `The CI is still too wide at this spread; add ${unit === 'items' ? 'items' : 'runs to both arms'}.`,
    );
  }
  if (v.constantArm) {
    const mean = v.constantArm === 'baseline' ? sa.mean : sb.mean;
    const unitName = v.design === 'paired' ? 'item' : 'run';
    lines.push(`Every ${v.constantArm} ${unitName} scored the same (${fixed(mean, 2)}). That is a ceiling or a broken harness;`);
    lines.push('check which before trusting this verdict.');
  }
  return lines.join('\n');
}

// stdin can feed one arm, not both.
function checkOneStdin(opts) {
  if (opts.baseline === '-' && opts.variant === '-') throw new UsageError('only one of --baseline and --variant can be -');
}

function runCompare(opts) {
  if (opts.std !== undefined || opts['sd-diff'] !== undefined) {
    throw new UsageError('compare reads the spread from the scores; --std and --sd-diff are for power');
  }
  if (!opts.baseline || !opts.variant) throw new UsageError('compare needs --baseline and --variant');
  checkOneStdin(opts);
  const target = parseTarget(opts.target);
  const { a, b, paired } = align(readScores(opts.baseline), readScores(opts.variant), opts.paired);
  if (a.length < 2 || b.length < 2) throw new UsageError('each arm needs at least 2 scores');
  if (allPassFail(a, b)) throw new UsageError(BINARY_COMPARE);

  const v = verdict(a, b, { target, paired, lowerIsBetter: opts['lower-is-better'] });
  const sa = stats(a);
  const sb = stats(b);
  // ciLo, ciHi, p and effect are null where verdict() says the data cannot
  // define them; any other non-finite value means the scores overflowed.
  const finiteOrNull = (x) => x === null || Number.isFinite(x);
  if (![sa.mean, sb.mean, v.shift].every(Number.isFinite) || ![v.ciLo, v.ciHi, v.p, v.effect].every(finiteOrNull)) {
    throw new UsageError('the scores are out of range for double precision; rescale them');
  }
  if (v.needed !== null && !(v.needed <= Number.MAX_SAFE_INTEGER)) throw new UsageError('--target is too small for this spread: the run count is too large to compute');
  if (opts.json) say(JSON.stringify(v, null, 2));
  else say(compareText(v, sa, sb));

  if (!opts.gate) return EXIT_OK;
  if (v.verdict === 'regressed') return EXIT_REGRESSED;
  // A constant arm is a ceiling or a broken harness, and the text says to check
  // which before trusting the verdict. A gate cannot check, so it holds.
  if (v.verdict === 'cant_tell' || v.constantArm !== null) return EXIT_CANT_TELL;
  return EXIT_OK;
}

// The common std at which requiredN's two-arm math (equal n per arm) gives
// the standard error these two spreads give: sqrt((sdA^2 + sdB^2) / 2). It is
// the usual pooled std when the pilot arms are the same size. Scaled so tiny
// or huge spreads don't underflow or overflow when squared.
function pooledStd(sdA, sdB) {
  const scale = Math.max(sdA, sdB);
  if (scale === 0) return 0;
  const a = sdA / scale;
  const b = sdB / scale;
  return scale * Math.sqrt((a * a + b * b) / 2);
}

function runPower(opts) {
  const target = parseTarget(opts.target);
  if (opts.gate) throw new UsageError('--gate is for compare; power has no verdict to gate on');
  if (opts.baseline === '' || opts.variant === '') {
    throw new UsageError('--baseline and --variant need a file path, or - for stdin');
  }
  const pilotFiles = opts.baseline !== undefined || opts.variant !== undefined;
  if ([opts.std !== undefined, opts['sd-diff'] !== undefined, pilotFiles].filter(Boolean).length > 1) {
    throw new UsageError('give one spread source: --std, --sd-diff, or pilot files (--baseline, optionally --variant)');
  }
  checkOneStdin(opts);
  let spread;
  let paired = opts.paired;
  let what = 'baseline std';
  let constant = null; // what had no spread, for the warning
  let constantArm = null; // the one constant arm of a two-arm pilot
  let nBaseline = null; // pilot size, null without a pilot
  let nVariant = null;
  if (opts.std !== undefined) {
    if (paired) throw new UsageError('--std sizes independent runs; for --paired use --sd-diff');
    spread = parseNonNegative(opts.std, '--std');
    if (spread === 0) constant = 'A std of 0 means every run scores the same';
  } else if (opts['sd-diff'] !== undefined) {
    spread = parseNonNegative(opts['sd-diff'], '--sd-diff');
    paired = true;
    if (spread === 0) constant = 'An sd of 0 means every item moves by the same amount';
  } else if (opts.baseline && opts.variant) {
    // Pair exactly when compare would: objects by id, arrays only with --paired.
    const pilot = align(readScores(opts.baseline), readScores(opts.variant), paired);
    paired = pilot.paired;
    nBaseline = pilot.a.length;
    nVariant = pilot.b.length;
    if (paired) {
      const r = pairedTTest(pilot.a, pilot.b);
      if (!r) throw new UsageError('the paired pilot needs at least 2 items');
      const sa = stats(pilot.a);
      const sb = stats(pilot.b);
      // Both arms constant up to rounding is no spread, as in verdict().
      spread = sa.std === 0 && sb.std === 0 ? 0 : r.sdDiff;
      if (spread === 0) constant = 'Every item moved by exactly the same amount';
      else if (sa.std === 0) {
        constant = `Every baseline item scored the same (${fixed(sa.mean, 2)})`;
        constantArm = 'baseline';
      } else if (sb.std === 0) {
        constant = `Every variant item scored the same (${fixed(sb.mean, 2)})`;
        constantArm = 'variant';
      }
    } else {
      if (pilot.a.length < 2 || pilot.b.length < 2) throw new UsageError('each arm needs at least 2 scores');
      const sa = stats(pilot.a);
      const sb = stats(pilot.b);
      spread = pooledStd(sa.std, sb.std);
      what = 'pooled std';
      if (spread === 0) {
        constant = 'Every run in both arms scored the same';
      } else if (sa.std === 0) {
        constant = `Every baseline run scored the same (${fixed(sa.mean, 2)})`;
        constantArm = 'baseline';
      } else if (sb.std === 0) {
        constant = `Every variant run scored the same (${fixed(sb.mean, 2)})`;
        constantArm = 'variant';
      }
    }
    if (allPassFail(pilot.a, pilot.b)) throw new UsageError(BINARY_POWER);
  } else if (opts.baseline) {
    if (paired) throw new UsageError('--paired power needs --sd-diff, or --baseline and --variant from a pilot');
    const base = readScores(opts.baseline);
    if (base.ids) {
      const name = opts.baseline === '-' ? 'stdin' : opts.baseline;
      throw new UsageError(`${name} is keyed by item id, so it sizes paired items: add --variant from the same items, or give --sd-diff`);
    }
    const s = stats(base.values);
    if (!s || s.n < 2) throw new UsageError('the baseline needs at least 2 scores');
    if (allPassFail(base.values)) throw new UsageError(BINARY_POWER);
    spread = s.std;
    nBaseline = s.n;
    if (spread === 0) constant = `Every baseline run scored the same (${fixed(s.mean, 2)})`;
  } else {
    throw new UsageError('power needs --std, --sd-diff, or a pilot: --baseline, optionally with --variant');
  }

  const needed = paired ? requiredNPaired(spread, target) : requiredN(spread, target);
  if (!(needed <= Number.MAX_SAFE_INTEGER)) throw new UsageError('--target is too small for this spread: the run count is too large to compute');
  const design = paired ? 'paired' : 'welch';
  if (opts.json) {
    say(JSON.stringify({ design, target, spread, needed, nBaseline, nVariant, constantArm }, null, 2));
    return EXIT_OK;
  }
  const unit = paired ? 'items' : 'runs per arm';
  if (paired) what = 'sd of differences';
  // The pilot size, since a small pilot's spread is a rough estimate.
  let pilotSize = '';
  if (paired && nBaseline !== null) pilotSize = ` from ${nBaseline} items`;
  else if (nVariant !== null) pilotSize = ` from ${nBaseline} and ${nVariant} runs`;
  else if (nBaseline !== null) pilotSize = ` from ${nBaseline} runs`;
  const lines = [`${needed} ${unit} to detect a ${target}-point shift (${what} ${spreadText(spread)}${pilotSize}, 80% power, alpha 0.05)`];
  if (constant) {
    lines.push(`${constant}. That is ${spread === 0 && paired ? 'usually' : 'a ceiling or'} a broken harness;`);
    lines.push(
      spread === 0
        ? `check ${paired ? 'it' : 'which'} first. With no spread to size from, ${needed} is the minimum, not a plan.`
        : 'check which before trusting this number.',
    );
  }
  say(lines.join('\n'));
  return EXIT_OK;
}

// The option name in parseArgs' unknown-option message. The message is
// "Unknown option '<name>'. To specify ... as in '-- <JSON of name>", and the
// name can hold any text, so take the split whose JSON tail matches.
const UNKNOWN_HEAD = "Unknown option '";
const UNKNOWN_MID =
  "'. To specify a positional argument starting with a '-', place it at the end of the command after '--', as in '-- ";
function unknownOptionName(message) {
  if (!message.startsWith(UNKNOWN_HEAD)) return null;
  for (let at = message.indexOf(UNKNOWN_MID); at !== -1; at = message.indexOf(UNKNOWN_MID, at + 1)) {
    const name = message.slice(UNKNOWN_HEAD.length, at);
    if (message.slice(at + UNKNOWN_MID.length) === JSON.stringify(name)) return name;
  }
  return null;
}

// parseArgs messages, reworded to match the Python CLI's. args is what
// parseArgs saw, after attachNegativeValues.
function parseErrorText(message, args) {
  let name = unknownOptionName(message);
  if (name !== null) {
    // parseArgs walks short flags by UTF-16 code unit. Restore an astral
    // character from the original token before printing the unknown flag.
    if (/[\uD800-\uDBFF]$/.test(name)) {
      const half = name.at(-1);
      const token = args.find((arg) => arg.startsWith('-') && !arg.startsWith('--') && arg.includes(half));
      if (token) name = name.slice(0, -1) + [...token.slice(token.indexOf(half))][0];
    }
    return `unknown option: ${name}`;
  }
  const missing = message.match(/Option '(--[\w-]+)(?: <value>)?' argument (missing|is ambiguous)/);
  if (missing) return `${missing[1]} needs a value`;
  // A flag with a short alias comes as '-h, --help'.
  const extra = message.match(/Option '(?:-\w, )?(--[\w-]+)' does not take an argument/);
  if (extra) return `${extra[1]} takes no value`;
  return message;
}

const VALUE_FLAGS = new Set(['--baseline', '--variant', '--target', '--std', '--sd-diff']);

// parseArgs refuses `--target -1` as ambiguous; argparse reads -1 as the value.
// Attach negative numbers to their flag so both CLIs reach the same check.
function attachNegativeValues(argv) {
  const out = [];
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--') return out.concat(argv.slice(i));
    if (VALUE_FLAGS.has(argv[i]) && /^-(\d|\.\d)/.test(argv[i + 1] ?? '')) {
      out.push(`${argv[i]}=${argv[i + 1]}`);
      i++;
    } else {
      out.push(argv[i]);
    }
  }
  return out;
}

export function main(argv) {
  try {
    return run(argv);
  } catch (err) {
    console.error(err instanceof OutputError ? `eval-kit: ${err.message}` : INTERNAL_ERROR);
    return EXIT_USAGE;
  }
}

function run(argv) {
  let parsed;
  let args = argv;
  try {
    args = attachNegativeValues(argv);
    parsed = parseArgs({
      args,
      allowPositionals: true,
      tokens: true,
      options: {
        baseline: { type: 'string' },
        variant: { type: 'string' },
        target: { type: 'string' },
        paired: { type: 'boolean', default: false },
        'lower-is-better': { type: 'boolean', default: false },
        std: { type: 'string' },
        'sd-diff': { type: 'string' },
        json: { type: 'boolean', default: false },
        gate: { type: 'boolean', default: false },
        help: { type: 'boolean', short: 'h', default: false },
        version: { type: 'boolean', default: false },
      },
    });
    // parseArgs treats a dash inside a short cluster as an option terminator.
    // The Python CLI checks every letter, including that dash.
    for (const token of args) {
      if (token === '--') break;
      if (token.startsWith('-') && !token.startsWith('--') && token !== '-') {
        for (const letter of token.slice(1)) {
          if (letter !== 'h') throw new Error(`unknown option: -${letter}`);
        }
      }
    }
    // A repeated value flag would silently keep its last value. Name the flag
    // whose second occurrence comes first.
    const seen = new Set();
    for (const token of parsed.tokens) {
      if (token.kind !== 'option' || !VALUE_FLAGS.has(`--${token.name}`)) continue;
      if (seen.has(token.name)) throw new Error(`--${token.name} given more than once`);
      seen.add(token.name);
    }
  } catch (err) {
    console.error(`eval-kit: ${parseErrorText(err.message, args)}\nRun eval-kit --help for usage.`);
    return EXIT_USAGE;
  }
  const { values: opts, positionals } = parsed;
  if (opts.version) {
    say(VERSION);
    return EXIT_OK;
  }
  if (opts.help || positionals.length === 0) {
    say(HELP);
    return opts.help ? EXIT_OK : EXIT_USAGE;
  }
  try {
    if (positionals.length > 1) throw new UsageError(`unexpected argument: ${positionals[1]}`);
    if (positionals[0] === 'compare') return runCompare(opts);
    if (positionals[0] === 'power') return runPower(opts);
    throw new UsageError(`unknown command: ${positionals[0]} (use compare or power)`);
  } catch (err) {
    if (!(err instanceof UsageError)) throw err;
    console.error(`eval-kit: ${err.message}`);
    return EXIT_USAGE;
  }
}

// Run only as a program, not when imported (npm's bin shim is a symlink).
if (process.argv[1] && realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) {
  process.exitCode = main(process.argv.slice(2));
}
