#!/usr/bin/env node
/**
 * vision_bridge.mjs — Stage 4 selective Vision adjudication bridge for `manuscripts-genizah` v5.1.
 *
 * Reads a JSON request from stdin:
 *   {
 *     "model": "gemini-helium",
 *     "concurrency": 4,
 *     "jobs": [
 *       {
 *         "job_id": "folio_batch_0",
 *         "image_path": "/tmp/...",
 *         "mime_type": "image/jpeg",
 *         "system_instruction": "...",
 *         "prompt": "...",
 *         "thinking_level": "medium",
 *         "schema": { ... }
 *       }
 *     ]
 *   }
 *
 * Calls `@google/genai` via the Interactions API (`ai.interactions.create`, `store: false`,
 * `User-Agent: 'aistudio-build'`) with bounded concurrency and exponential backoff retries,
 * and writes structured JSON results to stdout.
 */

import 'dotenv/config';
import fs from 'node:fs/promises';
import { GoogleGenAI } from '@google/genai';

function readStdin() {
  return new Promise((resolve, reject) => {
    const chunks = [];
    process.stdin.on('data', (c) => chunks.push(c));
    process.stdin.on('end', () => resolve(Buffer.concat(chunks).toString('utf-8')));
    process.stdin.on('error', reject);
  });
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

function withTimeout(promise, ms, label) {
  let timer;
  const timeoutPromise = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(`TIMEOUT after ${ms}ms (${label})`)), ms);
  });
  return Promise.race([promise, timeoutPromise]).finally(() => clearTimeout(timer));
}

async function runJob(ai, model, job, maxAttempts = 3) {
  const t0 = Date.now();
  const imgBuf = await fs.readFile(job.image_path);
  const b64 = imgBuf.toString('base64');
  const mime = job.mime_type || 'image/jpeg';
  let anchorB64 = null;
  let anchorMime = job.anchor_mime_type || 'image/jpeg';
  if (job.anchor_image_path) {
    const abuf = await fs.readFile(job.anchor_image_path);
    anchorB64 = abuf.toString('base64');
  }
  const perAttemptMs = Number(job.timeout_ms || 120000);

  let lastErr = null;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    const a0 = Date.now();
    try {
      const inputBlocks = [];
      if (anchorB64) {
        inputBlocks.push({ type: 'image', mime_type: anchorMime, data: anchorB64 });
      }
      inputBlocks.push({ type: 'image', mime_type: mime, data: b64 });
      inputBlocks.push({ type: 'text', text: job.prompt });
      const payload = {
        model: job.model || model || 'gemini-helium',
        store: false,
        system_instruction: job.system_instruction,
        input: inputBlocks,
        generation_config: {
          thinking_level: job.thinking_level || 'minimal',
        },
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          ...(job.schema ? { schema: job.schema } : {}),
        },
      };
      const interaction = await withTimeout(ai.interactions.create(payload), perAttemptMs, job.job_id);
      const rawText = (interaction.output_text || '').trim();
      let parsed = null;
      try {
        parsed = JSON.parse(rawText);
      } catch {
        // Fallback: strip accidental markdown fences if any
        const m = rawText.match(/\{[\s\S]*\}/);
        if (m) parsed = JSON.parse(m[0]);
        else throw new Error(`Invalid JSON output: ${rawText.slice(0, 200)}`);
      }
      const sec = Number(((Date.now() - t0) / 1000).toFixed(3));
      process.stderr.write(`[VISION] ${job.job_id} ok in ${sec}s (attempt ${attempt})\n`);
      return {
        job_id: job.job_id,
        ok: true,
        elapsed_sec: sec,
        attempts: attempt,
        result: parsed,
      };
    } catch (err) {
      lastErr = err;
      const msg = String(err?.message || err);
      const aSec = Number(((Date.now() - a0) / 1000).toFixed(1));
      process.stderr.write(`[VISION] ${job.job_id} err attempt ${attempt} (${aSec}s): ${msg.slice(0, 120)}\n`);
      const isDailyQuota = msg.includes('per day') || msg.includes('RPD');
      const retryable =
        !isDailyQuota &&
        (msg.includes('TIMEOUT') ||
          msg.includes('429') ||
          msg.includes('RESOURCE_EXHAUSTED') ||
          msg.includes('500') ||
          msg.includes('503') ||
          msg.includes('504') ||
          msg.includes('UNAVAILABLE') ||
          msg.includes('fetch failed') ||
          msg.includes('ECONNRESET') ||
          msg.includes('ETIMEDOUT') ||
          msg.includes('Invalid JSON'));
      if (!retryable || attempt === maxAttempts) {
        break;
      }
      await sleep(1500 * attempt);
    }
  }
  return {
    job_id: job.job_id,
    ok: false,
    elapsed_sec: Number(((Date.now() - t0) / 1000).toFixed(3)),
    error: String(lastErr?.message || lastErr || 'Unknown error'),
  };
}

async function main() {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    process.stderr.write('ERROR: GEMINI_API_KEY is not set in environment.\n');
    process.exit(2);
  }
  const raw = await readStdin();
  const req = JSON.parse(raw || '{}');
  const jobs = Array.isArray(req.jobs) ? req.jobs : [];
  const model = req.model || 'gemini-helium';
  const concurrency = Math.max(1, Math.min(8, Number(req.concurrency || 4)));

  const ai = new GoogleGenAI({
    apiKey,
    httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
  });

  const results = new Array(jobs.length);
  let nextIdx = 0;

  async function worker() {
    while (true) {
      const idx = nextIdx++;
      if (idx >= jobs.length) break;
      results[idx] = await runJob(ai, model, jobs[idx]);
    }
  }

  await Promise.all(Array.from({ length: Math.min(concurrency, Math.max(1, jobs.length)) }, () => worker()));
  process.stdout.write(JSON.stringify({ model, count: results.length, results }) + '\n');
}

main().catch((err) => {
  process.stderr.write(`FATAL: ${err?.stack || err}\n`);
  process.exit(1);
});
