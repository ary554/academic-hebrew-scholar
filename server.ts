import 'dotenv/config';
import express from 'express';
import { execFile } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import type { GoogleGenAI } from '@google/genai';

const execFileAsync = promisify(execFile);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname);
const SCRIPTS_DIR = path.resolve(REPO_ROOT, '.agents/skills/manuscripts-genizah/scripts');
const REFS_DIR = path.resolve(REPO_ROOT, '.agents/skills/manuscripts-genizah/references');

// Bit-exact bounded cache for enhance_manuscript.py line_groups/ strips (zero accuracy loss, saves 5-10s on repeat reads)
interface EnhancedStripCacheEntry {
  stripFiles: Array<{ name: string; data: string }>;
  hasCatchword: boolean;
}
const ENHANCE_STRIP_CACHE = new Map<string, EnhancedStripCacheEntry>();
const MAX_STRIP_CACHE_ENTRIES = 16;

let _aiClient: GoogleGenAI | null = null;
async function getAiClient(): Promise<GoogleGenAI> {
  if (!_aiClient) {
    const { GoogleGenAI: GoogleGenAICtor } = await import('@google/genai');
    _aiClient = new GoogleGenAICtor({
      apiKey: process.env.GEMINI_API_KEY,
      httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
    });
  }
  return _aiClient;
}

const TRADITION_GUIDE_MAP: Record<string, string> = {
  ashkenazi: 'scripts/ashkenazi.md',
  'ashkenazi-cursive': 'scripts/ashkenazi.md',
  italian: 'scripts/italian.md',
  'italian-cursive': 'scripts/italian.md',
  sephardi: 'scripts/sephardi-provencal.md',
  solitreo: 'scripts/sephardi-provencal.md',
  byzantine: 'scripts/byzantine-romaniote.md',
  maghrebi: 'scripts/maghrebi.md',
  yemenite: 'scripts/yemenite.md',
  oriental: 'scripts/persian-and-karaite.md',
  'oriental-karaite': 'scripts/persian-and-karaite.md',
  karaite: 'scripts/persian-and-karaite.md',
  'judeo-arabic': 'paleography-and-judeo-arabic.md',
  'yiddish-mashait': 'scripts/yiddish-mashait.md',
};

async function loadTraditionGuide(traditionHint?: string): Promise<{ name: string; excerpt: string } | null> {
  if (!traditionHint) return null;
  const key = traditionHint.trim().toLowerCase();
  const rel = TRADITION_GUIDE_MAP[key];
  if (!rel) return null;
  try {
    const full = path.resolve(REFS_DIR, rel);
    if (!full.startsWith(REFS_DIR + path.sep)) return null;
    const text = await fs.readFile(full, 'utf-8');
    return { name: rel, excerpt: text.slice(0, 3500) };
  } catch {
    return null;
  }
}

const V33_FILE_CATALOG = [
  {
    relPath: '.agents/skills/manuscripts-genizah/scripts/enhance_manuscript.py',
    title: 'enhance_manuscript.py (v3.6)',
    category: 'עיבוד תמונה, דיו מרוחה ו-PCA',
    summary: 'סינון שולי דף ריקים מדיו (אין יותר שורות דמה בקצה העליון/תחתון), גלאי שומר דף מותאם לרזולוציה מלאה (4584×6076), --ink-mode bled ו-PCA',
    baseBranchStatus: 'שודרג ב-v3.6',
  },
  {
    relPath: '.agents/skills/manuscripts-genizah/scripts/edition_witness.py',
    title: 'edition_witness.py (v3.6)',
    category: 'עד השוואה ממהדורה מדעית',
    summary: 'תעתוק אוטומטי של מהדורה מדעית בערבית (כגון נמוי לכתאב אלאנואר) לערבית-יהודית בעברית + יישור שורות עמיד לקיצורים כעד השוואה בלבד',
    baseBranchStatus: 'מודול v3.5/v3.6',
  },
  {
    relPath: '.agents/skills/manuscripts-genizah/scripts/fetch_iiif.py',
    title: 'fetch_iiif.py (v3.6 — OPenn + Retries)',
    category: 'הורדה ברזולוציה מלאה',
    summary: 'OPenn רזולוציה מלאה (master/) עם 3 ניסיונות חוזרים אוטומטיים (backoff) וכתיבה אטומית + ברירת מחדל --jobs 1 ל-OPenn והתרעת <2500px',
    baseBranchStatus: 'שודרג ב-v3.6',
  },
  {
    relPath: '.agents/skills/manuscripts-genizah/scripts/run_htr.py',
    title: 'run_htr.py (v3.6)',
    category: 'HTR, ניתוב אוטומטי וגלוסות',
    summary: 'ניתוב אוטומטי (route-model / --model auto) ל-geniza בכתב מזרחי/קראי/תימני וערבית-יהודית, batch-transcribe, align-glosses ו-sofer_mahir',
    baseBranchStatus: 'שודרג ב-v3.5/v3.6',
  },
  {
    relPath: '.agents/skills/manuscripts-genizah/scripts/setup_htr_linux.sh',
    title: 'setup_htr_linux.sh (שוחזר v3.6)',
    category: 'התקנת Kraken בלינוקס',
    summary: 'סקריפט ההתקנה המבודד של Kraken + ketos שוחזר מהענף sefer-issur-ve-heter כדי ש-run_htr.py ימצא אותו מיידית',
    baseBranchStatus: 'שוחזר ב-v3.6',
  },
  {
    relPath: '.agents/skills/manuscripts-genizah/scripts/disambiguate_word.py',
    title: 'disambiguate_word.py (v3.6)',
    category: 'פתיחת עמימות וערבית-יהודית',
    summary: 'מילון ערבית-יהודית מובנה, פירוק תחיליות (ו/ב/כ/ל/פ+אל), טבלת בלבול oriental-karaite וחיבור ל-edition-file בערבית או בעברית',
    baseBranchStatus: 'שודרג ב-v3.5/v3.6',
  },
  {
    relPath: '.agents/skills/manuscripts-genizah/references/judeo_arabic_lexicon.json',
    title: 'judeo_arabic_lexicon.json (v3.6)',
    category: 'מילון ערבית-יהודית',
    summary: 'לקסיקון ערבית-יהודית קלאסית וקראית/פילוסופית/הלכתית (270+ ערכים) לאימות מועמדים',
    baseBranchStatus: 'משאב v3.5/v3.6',
  },
  {
    relPath: '.agents/skills/manuscripts-genizah/references/visual_charts/README.md',
    title: 'visual_charts/README.md (+ PNG שוחזר)',
    category: 'לוחות כתב פלאוגרפיים',
    summary: 'תיקיית visual_charts שוחזרה במלואה כולל לוח הכתב הפרובנסלי-ספרדי (provencal_sephardi_cursive_17c.png כלול ב-ZIP)',
    baseBranchStatus: 'שוחזר ב-v3.6',
  },
  {
    relPath: '.agents/skills/manuscripts-genizah/scripts/triage_manuscript.py',
    title: 'triage_manuscript.py (v3.6)',
    category: 'טריאז׳, למידה פעילה וחילוף סופר',
    summary: 'טריאז׳ דיוק-תחילה וייצוא יעדי word_quad, בורר Active Learning ל-27 אותיות עבור ketos וגלאי חילופי ידיים בין דפים',
    baseBranchStatus: 'מודול v3.4–v3.6',
  },
  {
    relPath: '.agents/skills/manuscripts-genizah/scripts/verify_htr_consensus.py',
    title: 'verify_htr_consensus.py (v3.6 — תוקן %)',
    category: 'אימות כפול מודע-בלבול',
    summary: 'תוקן באג 100%% ב-argparse (--help עובר CI), הצלבת HTR↔Vision לפי ביטחון וזוגות בלבול + ייצוא GT נקי ל-ketos',
    baseBranchStatus: 'תוקן ב-v3.6',
  },
  {
    relPath: '.agents/skills/manuscripts-genizah/scripts/scribe_anchor.py',
    title: 'scribe_anchor.py (v3.6 — תוקן %)',
    category: 'עוגן סופר',
    summary: 'תוקן באג 100%% ב-argparse (--help עובר CI), עוגן שורות (27 אותיות) + לוח זוגות אותיות מבלבלות + refine ו-prune',
    baseBranchStatus: 'תוקן ב-v3.6',
  },
  {
    relPath: '.agents/skills/manuscripts-genizah/scripts/collate_witnesses.py',
    title: 'collate_witnesses.py (מאוחד)',
    category: 'אפארט, עדי נוסח ו-TEI',
    summary: 'השוואת עדי נוסח עם סינון כתיב מלא/חסר, אפארט חיובי/שלילי, טיוטת סטמה וייצוא TEI-XML P5 ו-book-json לעימוד ספר',
    baseBranchStatus: 'מוזג מ-academic-hebrew-scholar-remote',
  },
  {
    relPath: '.agents/skills/manuscripts-genizah/scripts/expand_abbreviations.py',
    title: 'expand_abbreviations.py (מאוחד)',
    category: 'פתיחת קיצורים וראשי תיבות',
    summary: 'פתיחת קיצורים וראשי תיבות עבריים וארמיים לפי מסורת (אשכנזי, ספרדי, איטלקי, תימני, גניזה)',
    baseBranchStatus: 'מוזג מ-academic-hebrew-scholar-remote',
  },
  {
    relPath: 'notebooks/hebrew_manuscript_gpu_htr.ipynb',
    title: 'hebrew_manuscript_gpu_htr.ipynb (חדש — Colab GPU)',
    category: 'מחברת GPU חינמית (דיוק פי ~10)',
    summary: 'מחברת Google Colab חינמית עם T4 GPU: הורדת OPenn מלאה, Kraken + sofer_mahir ב-1–2 שניות לדף ואימון ketos על יד הסופר ב-3–5 דקות',
    baseBranchStatus: 'חדש ב-v3.6',
  },
  {
    relPath: '.agents/skills/manuscripts-genizah/SKILL.md',
    title: 'SKILL.md (v3.6)',
    category: 'מתודולוגיה וסוכן',
    summary: 'נוהל v3.6 המלא: OPenn רזולוציה מלאה עם ניסיונות חוזרים, דיו מרוחה בלי Sauvola, ניתוב geniza, עד מהדורה בערבית ומחברת GPU',
    baseBranchStatus: 'שודרג ב-v3.6',
  },
  {
    relPath: 'ci_workflow_template.yml',
    title: 'ci_workflow_template.yml (v3.6)',
    category: 'CI ובדיקות',
    summary: 'מגן נגד נתיבים מקומיים, בדיקות --help לכל הסקריפטים, route-model ל-geniza ו-17 בדיקות יחידה ורגרסיה',
    baseBranchStatus: 'שודרג ב-v3.6',
  },
  {
    relPath: 'tests/test_manuscripts_v3_3.py',
    title: 'tests/test_manuscripts_v3_3.py (v3.6 — 17 בדיקות)',
    category: 'CI ובדיקות',
    summary: '17 בדיקות יחידה ורגרסיה (כולל בדיקת --help לכל הסקריפטים, שחזור setup_htr_linux.sh ו-visual_charts, ניסיונות חוזרים ב-OPenn ומחברת Colab)',
    baseBranchStatus: 'שודרג ב-v3.6',
  },
  {
    relPath: 'scripts/merge_skills_to_main.sh',
    title: 'merge_skills_to_main.sh (v3.6)',
    category: 'מיזוג נקי ל-main',
    summary: 'מתוקן לעותקים חדשים (מושך מ-origin/sefer-issur-ve-heter), חוסם PDF (~72MB) ומתריע על נתיבי Windows בשאר הכישורים',
    baseBranchStatus: 'תוקן ב-v3.4–v3.6',
  },
  {
    relPath: 'scripts/merge_skills_to_main.ps1',
    title: 'merge_skills_to_main.ps1 (v3.6)',
    category: 'מיזוג נקי ל-main',
    summary: 'גרסת PowerShell מתוקנת לעותקים חדשים (origin/sefer-issur-ve-heter) עם חסימת PDF והתרעת נתיבים קשיחים',
    baseBranchStatus: 'תוקן ב-v3.4–v3.6',
  },
  {
    relPath: '.agents/skills/manuscripts-genizah/scripts/selective_adjudicate.py',
    title: 'selective_adjudicate.py (v5.1 — שלב ג׳)',
    category: 'קונצנזוס א-סימטרי ונתב הסלמה',
    summary: 'קונצנזוס Top-2 + זקיף BiblIA_01 לדגלול בלבד, שומרי זוגות בלבול ומילים מחוברות, וגלאי היסט תחום ברמת העמוד',
    baseBranchStatus: 'חדש ב-v5.1',
  },
  {
    relPath: '.agents/skills/manuscripts-genizah/scripts/vision_adjudicate.py',
    title: 'vision_adjudicate.py (v5.1 — שלב ד׳)',
    category: 'הכרעת Vision סלקטיבית ו-ketos',
    summary: 'הכרעת Gemini Vision ממוקדת על רצועות מוסלמות עם מגן היסט/עריכה חדשה תלוי-דרגת-מודל וייצוא מניפסט ketos',
    baseBranchStatus: 'חדש ב-v5.1',
  },
  {
    relPath: '.agents/skills/manuscripts-genizah/scripts/ashkenazi_pipeline.py',
    title: 'ashkenazi_pipeline.py (v5.1 — 4 שכבות אשכנז)',
    category: 'שחזור שורות, עוגן סופר ו-ketos אשכנזי',
    summary: '4 שכבות תיקון לכתב אשכנזי רהוט-למחצה: נירמול RTL + חילוץ פערים מוכחי-דיו, עוגן סופר חזותי אוטומטי, בניית מאגר ketos (Kraken 7.3) ורישום מודל בסיס',
    baseBranchStatus: 'חדש ב-v5.1',
  },
  {
    relPath: '.agents/skills/manuscripts-genizah/references/ashkenazi_semicursive_training_plan.json',
    title: 'ashkenazi_semicursive_training_plan.json (v5.1)',
    category: 'תוכנית אימון מודל בסיס אשכנזי',
    summary: 'תוכנית שכבה 4 לאימון Ashkenazi_SemiCursive_v51.mlmodel עם חומת הפרדה מוחלטת מול 18 דפי clean_holdout',
    baseBranchStatus: 'חדש ב-v5.1',
  },
];

const V33_BINARY_ASSETS = [
  '.agents/skills/manuscripts-genizah/references/visual_charts/provencal_sephardi_cursive_17c.png',
];

function isSafeExternalHttpsUrl(rawUrl: string): URL | null {
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol !== 'https:') return null;
    const host = parsed.hostname.toLowerCase();
    if (
      host === 'localhost' ||
      host === '0.0.0.0' ||
      host === '::1' ||
      host.endsWith('.local') ||
      host.endsWith('.internal') ||
      /^127\./.test(host) ||
      /^10\./.test(host) ||
      /^192\.168\./.test(host) ||
      /^169\.254\./.test(host) ||
      /^172\.(1[6-9]|2\d|3[01])\./.test(host)
    ) {
      return null;
    }
    return parsed;
  } catch {
    return null;
  }
}

async function runPython(scriptPath: string, args: string[], timeoutMs = 15000) {
  const resolved = path.resolve(scriptPath);
  if (!resolved.startsWith(REPO_ROOT + path.sep)) {
    throw new Error('Blocked path outside repository root');
  }
  return execFileAsync('python3', [resolved, ...args], {
    cwd: REPO_ROOT,
    timeout: timeoutMs,
    maxBuffer: 2 * 1024 * 1024,
    env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
  });
}

async function createServer() {
  const app = express();
  app.use(express.json({ limit: '12mb' }));

  // 1. Catalog of real tested v3.6 / v4.1 files on disk (single source of truth at repo root)
  app.get('/api/v33/files', async (_req, res) => {
    try {
      const files = await Promise.all(
        V33_FILE_CATALOG.map(async (entry) => {
          const fullPath = path.resolve(REPO_ROOT, entry.relPath);
          if (!fullPath.startsWith(REPO_ROOT + path.sep)) {
            throw new Error('Invalid catalog path');
          }
          const content = await fs.readFile(fullPath, 'utf-8');
          const stat = await fs.stat(fullPath);
          return {
            ...entry,
            sizeBytes: stat.size,
            lineCount: content.split('\n').length,
            content,
          };
        })
      );
      res.json({
        version: '3.6.0',
        baseBranch: 'main (unified v4.1)',
        files,
      });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to load v3.6 files' });
    }
  });

  // 1b. Binary reference assets (e.g. visual_charts PNGs) included in ZIP bundle
  app.get('/api/v33/binary-assets', async (_req, res) => {
    try {
      const assets = await Promise.all(
        V33_BINARY_ASSETS.map(async (relPath) => {
          const fullPath = path.resolve(REPO_ROOT, relPath);
          if (!fullPath.startsWith(REPO_ROOT + path.sep)) {
            throw new Error('Invalid binary asset path');
          }
          const buf = await fs.readFile(fullPath);
          return { relPath, base64: buf.toString('base64'), sizeBytes: buf.length };
        })
      );
      res.json({ assets });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to load binary assets' });
    }
  });

  // 2. Run REAL Python CI & regression test suite on disk
  app.post('/api/v33/run-ci', async (_req, res) => {
    const checks: Array<{ name: string; status: 'pass' | 'fail'; durationMs: number; output: string }> = [];

    const runStep = async (name: string, cmd: string, args: string[]) => {
      const t0 = Date.now();
      try {
        const { stdout, stderr } = await execFileAsync(cmd, args, {
          cwd: REPO_ROOT,
          timeout: 20000,
          maxBuffer: 2 * 1024 * 1024,
          env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
        });
        checks.push({
          name,
          status: 'pass',
          durationMs: Date.now() - t0,
          output: (stdout || stderr || 'OK').trim(),
        });
      } catch (err: unknown) {
        const e = err as { stdout?: string; stderr?: string; message?: string };
        checks.push({
          name,
          status: 'fail',
          durationMs: Date.now() - t0,
          output: [e.stdout, e.stderr, e.message].filter(Boolean).join('\n').trim(),
        });
      }
    };

    const pyFiles = [
      '.agents/skills/manuscripts-genizah/scripts/enhance_manuscript.py',
      '.agents/skills/manuscripts-genizah/scripts/edition_witness.py',
      '.agents/skills/manuscripts-genizah/scripts/fetch_iiif.py',
      '.agents/skills/manuscripts-genizah/scripts/run_htr.py',
      '.agents/skills/manuscripts-genizah/scripts/triage_manuscript.py',
      '.agents/skills/manuscripts-genizah/scripts/verify_htr_consensus.py',
      '.agents/skills/manuscripts-genizah/scripts/scribe_anchor.py',
      '.agents/skills/manuscripts-genizah/scripts/disambiguate_word.py',
      '.agents/skills/manuscripts-genizah/scripts/collate_witnesses.py',
      '.agents/skills/manuscripts-genizah/scripts/expand_abbreviations.py',
      '.agents/skills/manuscripts-genizah/scripts/evaluate_pipeline.py',
      '.agents/skills/manuscripts-genizah/scripts/selective_adjudicate.py',
      '.agents/skills/manuscripts-genizah/scripts/vision_adjudicate.py',
      '.agents/skills/manuscripts-genizah/scripts/ashkenazi_pipeline.py',
      'tests/test_manuscripts_v3_3.py',
      'tests/test_eval_v5_stage1.py',
      'tests/test_eval_v5_stage2.py',
      'tests/test_eval_v5_stage3.py',
      'tests/test_eval_v5_stage4.py',
      'tests/test_eval_v5_ashkenazi.py',
    ];

    await runStep('בדיקת תחביר Python v5.1 (py_compile)', 'python3', ['-m', 'py_compile', ...pyFiles]);
    await runStep('בדיקת תחביר Shell (merge + setup_htr + setup_imaging)', 'bash', [
      '-n',
      'scripts/merge_skills_to_main.sh',
      '.agents/skills/manuscripts-genizah/scripts/setup_htr_linux.sh',
      '.agents/skills/manuscripts-genizah/scripts/setup_imaging_linux.sh',
    ]);
    await runStep('אימות מניפסט הערכה v5.1 ואפס זיהום (validate-manifest)', 'python3', [
      '.agents/skills/manuscripts-genizah/scripts/evaluate_pipeline.py',
      'validate-manifest',
      '--manifest',
      '.agents/skills/manuscripts-genizah/references/clean_eval_manifest.json',
      '--provenance',
      '.agents/skills/manuscripts-genizah/references/model_provenance.json',
    ]);
    await runStep('ניתוב אוטומטי v5.1 אשכנזי רהוט-למחצה (run_htr.py route-model)', 'python3', [
      '.agents/skills/manuscripts-genizah/scripts/run_htr.py',
      'route-model',
      '--tradition',
      'ashkenazi-cursive',
      '--language',
      'hebrew',
    ]);
    await runStep('מערך 46 בדיקות v5.1 (שלבים א׳–ד׳ + 4 שכבות אשכנז)', 'python3', [
      '-m',
      'unittest',
      'discover',
      '-s',
      'tests',
      '-p',
      'test_eval_v5_*.py',
      '-v',
    ]);
    await runStep('מערך 57 בדיקות יחידה ורגרסיה v3.6–v4.x (unittest)', 'python3', [
      '-m',
      'unittest',
      'discover',
      '-s',
      'tests',
      '-p',
      'test_manuscripts_v3_3.py',
      '-v',
    ]);

    const allPassed = checks.every((c) => c.status === 'pass');
    res.json({ allPassed, ranAt: new Date().toISOString(), checks });
  });

  // 3. Live runner for REAL verify_htr_consensus.py (single source of truth!)
  app.post('/api/v33/consensus', async (req, res) => {
    const { htrInput, visionText, stage, minConfidence, strictOrthography } = req.body ?? {};
    if (typeof htrInput !== 'string' || typeof visionText !== 'string' || !htrInput.trim() || !visionText.trim()) {
      res.status(400).json({ error: 'יש להזין גם פלט HTR וגם תעתוק Vision.' });
      return;
    }
    if (htrInput.length > 120000 || visionText.length > 120000) {
      res.status(400).json({ error: 'הקלט חורג ממגבלת הגודל המותרת.' });
      return;
    }
    const safeStage = stage === 'post-finetune' ? 'post-finetune' : 'pre-finetune';
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'ahs-v35-cons-'));
    try {
      const trimmedHtr = htrInput.trim();
      const htrExt = trimmedHtr.startsWith('{') || trimmedHtr.startsWith('[')
        ? '.json'
        : trimmedHtr.startsWith('<')
          ? '.xml'
          : '.md';
      const htrFile = path.join(tmpDir, `htr${htrExt}`);
      const visFile = path.join(tmpDir, 'vision.md');
      await fs.writeFile(htrFile, trimmedHtr, 'utf-8');
      await fs.writeFile(visFile, visionText, 'utf-8');

      const args = [
        'compare',
        '--htr',
        htrFile,
        '--vision',
        visFile,
        '--stage',
        safeStage,
        '--format',
        'json',
      ];
      if (typeof minConfidence === 'number' && minConfidence >= 0 && minConfidence <= 1) {
        args.push('--min-confidence', String(minConfidence));
      }
      if (strictOrthography === true) {
        args.push('--strict-orthography');
      }

      const { stdout } = await runPython(path.join(SCRIPTS_DIR, 'verify_htr_consensus.py'), args);
      const report = JSON.parse(stdout);
      res.json(report);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'שגיאה בהרצת verify_htr_consensus.py' });
    } finally {
      await fs.rm(tmpDir, { recursive: true, force: true });
    }
  });

  // 3b. Live runner for REAL triage_manuscript.py (accuracy-first triage + auto word_quad targets)
  app.post('/api/v33/triage', async (req, res) => {
    const { htrInput, stage } = req.body ?? {};
    if (typeof htrInput !== 'string' || !htrInput.trim()) {
      res.status(400).json({ error: 'יש להזין פלט HTR JSON להרצת טריאז׳.' });
      return;
    }
    if (htrInput.length > 120000) {
      res.status(400).json({ error: 'הקלט חורג ממגבלת הגודל המותרת.' });
      return;
    }
    const safeStage = stage === 'post-finetune' ? 'post-finetune' : 'pre-finetune';
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'ahs-v35-tri-'));
    try {
      const htrFile = path.join(tmpDir, 'htr.json');
      await fs.writeFile(htrFile, htrInput.trim(), 'utf-8');
      const { stdout } = await runPython(path.join(SCRIPTS_DIR, 'triage_manuscript.py'), [
        'triage',
        '--htr',
        htrFile,
        '--stage',
        safeStage,
        '--format',
        'json',
      ]);
      res.json(JSON.parse(stdout));
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'שגיאה בהרצת triage_manuscript.py' });
    } finally {
      await fs.rm(tmpDir, { recursive: true, force: true });
    }
  });

  // 3b-v5. Stage 3/4 v5.1 Asymmetric Consensus & Selective Vision Escalation Planner
  app.post('/api/v5/selective-adjudicate', async (req, res) => {
    const { primaryHtr, secondaryHtr, sentinelHtr, tradition, profile } = req.body ?? {};
    if (typeof primaryHtr !== 'string' || !primaryHtr.trim() || typeof secondaryHtr !== 'string' || !secondaryHtr.trim()) {
      res.status(400).json({ error: 'יש להזין פלטי HTR JSON עבור המנוע הראשי והמנוע המשני.' });
      return;
    }
    if (
      primaryHtr.length > 250000 ||
      secondaryHtr.length > 250000 ||
      (typeof sentinelHtr === 'string' && sentinelHtr.length > 250000)
    ) {
      res.status(400).json({ error: 'הקלט חורג ממגבלת הגודל המותרת.' });
      return;
    }
    const allowedProfiles = new Set([
      'stage2_top2_baseline',
      'stage3_balanced',
      'stage3_high_recall',
      'stage3_zero_hallucination',
    ]);
    const safeProfile = typeof profile === 'string' && allowedProfiles.has(profile) ? profile : 'stage3_high_recall';
    const safeTrad =
      typeof tradition === 'string' && /^[a-z0-9_-]{1,40}$/i.test(tradition.trim())
        ? tradition.trim().toLowerCase()
        : '';
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'ahs-v51-sel-'));
    try {
      const p1 = path.join(tmpDir, 'primary.json');
      const p2 = path.join(tmpDir, 'secondary.json');
      const outPath = path.join(tmpDir, 'plan.json');
      await fs.writeFile(p1, primaryHtr.trim(), 'utf-8');
      await fs.writeFile(p2, secondaryHtr.trim(), 'utf-8');
      const pyArgs = ['select-targets', '--primary', p1, '--secondary', p2, '--profile', safeProfile, '--out', outPath];
      if (typeof sentinelHtr === 'string' && sentinelHtr.trim()) {
        const p3 = path.join(tmpDir, 'sentinel.json');
        await fs.writeFile(p3, sentinelHtr.trim(), 'utf-8');
        pyArgs.push('--sentinel', p3);
      }
      if (safeTrad) pyArgs.push('--tradition', safeTrad);
      await runPython(path.join(SCRIPTS_DIR, 'selective_adjudicate.py'), pyArgs, 20000);
      const rawPlan = await fs.readFile(outPath, 'utf-8');
      res.json(JSON.parse(rawPlan));
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'שגיאה בהרצת selective_adjudicate.py' });
    } finally {
      await fs.rm(tmpDir, { recursive: true, force: true });
    }
  });

  // 3b-v5b. Read-only empirical v5.1 benchmark summaries (Stages 2, 3, and 4 — stored outside .agents/ in benchmarks/results/)
  app.get('/api/v5/benchmarks', async (_req, res) => {
    const out: Record<string, unknown> = {};
    const BENCH_RESULTS_DIR = path.resolve(process.cwd(), 'benchmarks', 'results');
    for (const stage of ['stage2', 'stage3', 'stage4']) {
      try {
        const full = path.resolve(BENCH_RESULTS_DIR, `${stage}_results.json`);
        if (!full.startsWith(BENCH_RESULTS_DIR + path.sep)) continue;
        const parsed = JSON.parse(await fs.readFile(full, 'utf-8'));
        out[stage] = {
          schema_version: parsed.schema_version,
          gt_verification_status: parsed.gt_verification_status ?? 'draft_agent_gt',
          evaluation_basis_label: parsed.evaluation_basis_label ?? 'מול טיוטה (draft_agent_gt)',
          clean_folios: parsed.clean_folios,
          total_verified_gt_lines: parsed.total_verified_gt_lines,
          progression: parsed.progression ?? null,
          overall_clean: parsed.report?.overall_clean ?? null,
        };
      } catch {
        out[stage] = null;
      }
    }
    try {
      const ashkPath = path.resolve(REFS_DIR, 'ashkenazi_semicursive_training_plan.json');
      if (ashkPath.startsWith(REFS_DIR + path.sep)) {
        out.ashkenazi_training_plan = JSON.parse(await fs.readFile(ashkPath, 'utf-8'));
      }
    } catch {
      out.ashkenazi_training_plan = null;
    }
    res.json(out);
  });

  // 3c. Live runner for REAL edition_witness.py (Arabic->Judeo-Arabic transliteration & witness alignment)
  app.post('/api/v33/edition-align', async (req, res) => {
    const { editionText, draftText, useDiacritics } = req.body ?? {};
    if (typeof editionText !== 'string' || !editionText.trim()) {
      res.status(400).json({ error: 'יש להזין טקסט מהדורה מדעית (בערבית או בערבית-יהודית).' });
      return;
    }
    if (editionText.length > 120000 || (typeof draftText === 'string' && draftText.length > 120000)) {
      res.status(400).json({ error: 'הקלט חורג ממגבלת הגודל המותרת.' });
      return;
    }
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'ahs-v35-ed-'));
    try {
      const edFile = path.join(tmpDir, 'edition.txt');
      await fs.writeFile(edFile, editionText.trim(), 'utf-8');

      const trArgs = ['transliterate', '--input', edFile];
      if (useDiacritics === true) trArgs.push('--diacritics');
      const { stdout: transliterated } = await runPython(path.join(SCRIPTS_DIR, 'edition_witness.py'), trArgs);

      let alignment = null;
      if (typeof draftText === 'string' && draftText.trim()) {
        const draftFile = path.join(tmpDir, 'draft.md');
        await fs.writeFile(draftFile, draftText.trim(), 'utf-8');
        const alArgs = ['align', '--draft', draftFile, '--edition', edFile, '--format', 'json'];
        if (useDiacritics === true) alArgs.push('--diacritics');
        const { stdout: alignedJson } = await runPython(path.join(SCRIPTS_DIR, 'edition_witness.py'), alArgs);
        alignment = JSON.parse(alignedJson);
      }

      res.json({ transliterated: transliterated.trim(), alignment });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'שגיאה בהרצת edition_witness.py' });
    } finally {
      await fs.rm(tmpDir, { recursive: true, force: true });
    }
  });

  // 4. Live runner for REAL disambiguate_word.py (Hebrew + Judeo-Arabic v3.5)
  app.post('/api/v33/disambiguate', async (req, res) => {
    const { pattern, tradition, language, contextText, editionText } = req.body ?? {};
    if (typeof pattern !== 'string' || !pattern.trim() || pattern.length > 60) {
      res.status(400).json({ error: 'יש להזין תבנית פלאוגרפית או מילה משוערת (עד 60 תווים), למשל ו[בכ]ת[דר] או ואלבתאב.' });
      return;
    }
    const allowedTraditions = new Set([
      'ashkenazi',
      'ashkenazi-cursive',
      'italian',
      'italian-cursive',
      'sephardi',
      'solitreo',
      'maghrebi',
      'oriental',
      'oriental-karaite',
      'karaite',
      'judeo-arabic',
      'yemenite',
      'yiddish-mashait',
    ]);
    const safeTradition = typeof tradition === 'string' && allowedTraditions.has(tradition)
      ? tradition
      : 'ashkenazi-cursive';
    const safeLang =
      language === 'judeo-arabic' || language === 'hebrew' ? language : 'auto';

    const trimmed = pattern.trim();
    const isPattern = trimmed.includes('[') || trimmed.includes('?');
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'ahs-v35-dis-'));
    try {
      const args = [
        isPattern ? '--pattern' : '--word',
        trimmed,
        '--tradition',
        safeTradition,
        '--language',
        safeLang,
      ];
      if (typeof contextText === 'string' && contextText.trim()) {
        const ctxFile = path.join(tmpDir, 'context.txt');
        await fs.writeFile(ctxFile, contextText.slice(0, 60000), 'utf-8');
        args.push('--context-file', ctxFile);
      }
      if (typeof editionText === 'string' && editionText.trim()) {
        const edFile = path.join(tmpDir, 'edition.txt');
        await fs.writeFile(edFile, editionText.slice(0, 60000), 'utf-8');
        args.push('--edition-file', edFile);
      }
      const { stdout } = await runPython(path.join(SCRIPTS_DIR, 'disambiguate_word.py'), args);
      res.json({ pattern: trimmed, tradition: safeTradition, language: safeLang, markdown: stdout });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'שגיאה בהרצת disambiguate_word.py' });
    } finally {
      await fs.rm(tmpDir, { recursive: true, force: true });
    }
  });

  // 5. Safe IIIF Manifest Inspector (v2 & v3, HTTPS-only, SSRF-protected)
  app.post('/api/iiif/inspect', async (req, res) => {
    const { manifestUrl } = req.body ?? {};
    if (typeof manifestUrl !== 'string') {
      res.status(400).json({ error: 'כתובת מניפסט חסרה.' });
      return;
    }
    const parsed = isSafeExternalHttpsUrl(manifestUrl.trim());
    if (!parsed) {
      res.status(400).json({ error: 'כתובת מניפסט חייבת להיות HTTPS ציבורית תקינה.' });
      return;
    }
    try {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 10000);
      const response = await fetch(parsed.toString(), {
        signal: controller.signal,
        headers: { 'User-Agent': 'academic-hebrew-scholar/3.5', Accept: 'application/json' },
      });
      clearTimeout(timer);
      if (!response.ok) {
        res.status(502).json({ error: `השרת המרוחק החזיר שגיאה (${response.status}).` });
        return;
      }
      const text = await response.text();
      if (text.length > 5 * 1024 * 1024) {
        res.status(413).json({ error: 'קובץ המניפסט גדול מדי.' });
        return;
      }
      const manifest = JSON.parse(text);
      const extractLabel = (val: unknown): string => {
        if (!val) return '';
        if (typeof val === 'string') return val;
        if (Array.isArray(val)) return extractLabel(val[0]);
        if (typeof val === 'object') {
          const obj = val as Record<string, unknown>;
          if (typeof obj['@value'] === 'string') return obj['@value'];
          for (const lang of ['he', 'en', 'none']) {
            if (Array.isArray(obj[lang]) && obj[lang].length > 0) return String(obj[lang][0]);
          }
          const first = Object.values(obj)[0];
          if (Array.isArray(first) && first.length > 0) return String(first[0]);
        }
        return '';
      };

      const canvases: Array<{ index: number; label: string; imageUrl: string }> = [];
      if (Array.isArray(manifest.sequences) && manifest.sequences[0]?.canvases) {
        manifest.sequences[0].canvases.slice(0, 60).forEach((cv: Record<string, unknown>, i: number) => {
          const imgs = Array.isArray(cv.images) ? (cv.images as Array<Record<string, unknown>>) : [];
          const resource = (imgs[0]?.resource as Record<string, unknown>) || {};
          const svc = (resource.service as Record<string, unknown>) || {};
          const svcId = String(svc['@id'] || svc.id || '');
          const rawUrl = svcId
            ? `${svcId.replace(/\/$/, '')}/full/full/0/default.jpg`
            : String(resource['@id'] || resource.id || '');
          if (rawUrl) {
            canvases.push({
              index: i + 1,
              label: extractLabel(cv.label) || `דף ${i + 1}`,
              imageUrl: rawUrl,
            });
          }
        });
      } else if (Array.isArray(manifest.items)) {
        manifest.items.slice(0, 60).forEach((cv: Record<string, unknown>, i: number) => {
          const pages = Array.isArray(cv.items) ? (cv.items as Array<Record<string, unknown>>) : [];
          const annos = Array.isArray(pages[0]?.items) ? (pages[0].items as Array<Record<string, unknown>>) : [];
          const bodyRaw = annos[0]?.body;
          const body = (Array.isArray(bodyRaw) ? bodyRaw[0] : bodyRaw) as Record<string, unknown> | undefined;
          const svcRaw = body?.service;
          const svc = (Array.isArray(svcRaw) ? svcRaw[0] : svcRaw) as Record<string, unknown> | undefined;
          const svcId = String(svc?.id || svc?.['@id'] || '');
          const rawUrl = svcId
            ? `${svcId.replace(/\/$/, '')}/full/max/0/default.jpg`
            : String(body?.id || body?.['@id'] || '');
          if (rawUrl) {
            canvases.push({
              index: i + 1,
              label: extractLabel(cv.label) || `דף ${i + 1}`,
              imageUrl: rawUrl,
            });
          }
        });
      }

      res.json({
        title: extractLabel(manifest.label) || 'מניפסט IIIF',
        totalCanvases: canvases.length,
        canvases,
      });
    } catch (err) {
      res.status(502).json({ error: err instanceof Error ? err.message : 'שגיאה בטעינת מניפסט IIIF.' });
    }
  });

  // 5b. Live runner for REAL expand_abbreviations.py
  app.post('/api/v33/expand-abbreviations', async (req, res) => {
    const { text, tradition } = req.body ?? {};
    if (typeof text !== 'string' || !text.trim()) {
      res.status(400).json({ error: 'יש להזין טקסט לפתיחת קיצורים.' });
      return;
    }
    if (text.length > 120000) {
      res.status(400).json({ error: 'הקלט חורג ממגבלת הגודל המותרת.' });
      return;
    }
    const allowed = new Set(['ashkenazi', 'sephardi', 'italian', 'yemenite', 'oriental', 'genizah', 'all']);
    const safeTradition = typeof tradition === 'string' && allowed.has(tradition) ? tradition : 'all';
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'ahs-v40-abbr-'));
    try {
      const inFile = path.join(tmpDir, 'input.txt');
      await fs.writeFile(inFile, text, 'utf-8');
      const { stdout } = await runPython(path.join(SCRIPTS_DIR, 'expand_abbreviations.py'), [
        '--input',
        inFile,
        '--tradition',
        safeTradition,
      ]);
      res.json({ tradition: safeTradition, output: stdout });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'שגיאה בהרצת expand_abbreviations.py' });
    } finally {
      await fs.rm(tmpDir, { recursive: true, force: true });
    }
  });

  // 5c. Live runner for REAL confidence-gated TTA + ROVER merger (run_htr.py tta-rover)
  app.post('/api/v33/tta-rover', async (req, res) => {
    const { views, confidenceGate } = req.body ?? {};
    if (!Array.isArray(views) || views.length < 2 || views.length > 5) {
      res.status(400).json({ error: 'יש להזין בין 2 ל-5 פלטי HTR JSON למיזוג ROVER.' });
      return;
    }
    const gate = typeof confidenceGate === 'number' && confidenceGate >= 0 && confidenceGate <= 1 ? confidenceGate : 0.88;
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'ahs-v42-rover-'));
    try {
      const paths: string[] = [];
      for (let i = 0; i < views.length; i++) {
        const p = path.join(tmpDir, `view_${i + 1}.json`);
        const raw = typeof views[i] === 'string' ? views[i] : JSON.stringify(views[i]);
        if (raw.length > 150000) {
          res.status(400).json({ error: 'אחד מפלטי ה-HTR חורג ממגבלת הגודל.' });
          return;
        }
        await fs.writeFile(p, raw, 'utf-8');
        paths.push(p);
      }
      const { stdout } = await runPython(path.join(SCRIPTS_DIR, 'run_htr.py'), [
        'tta-rover',
        '--htr-views',
        ...paths,
        '--confidence-gate',
        String(gate),
      ]);
      res.json(JSON.parse(stdout));
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'שגיאה בהרצת run_htr.py tta-rover' });
    } finally {
      await fs.rm(tmpDir, { recursive: true, force: true });
    }
  });

  // 6. Gemini Multimodal Paleographic Pipeline — Adaptive Accuracy-First (fast-path on clean pages, auto [?] second pass on hard words)
  app.post('/api/manuscript/analyze', async (req, res) => {
    const { imageBase64, mimeType, traditionHint, inkMode, scribeAnchorBase64, scribeAnchorMimeType, adaptiveSecondPass } = req.body ?? {};
    if (typeof imageBase64 !== 'string' || !imageBase64.trim()) {
      res.status(400).json({ error: 'חסרה תמונת כתב יד לניתוח.' });
      return;
    }
    if (!process.env.GEMINI_API_KEY) {
      res.status(500).json({ error: 'מפתח GEMINI_API_KEY אינו מוגדר בסביבת השרת (Settings > Secrets).' });
      return;
    }
    const ai = await getAiClient();
    const safeMime =
      mimeType === 'image/png' || mimeType === 'image/webp' || mimeType === 'image/jpeg'
        ? mimeType
        : 'image/jpeg';
    const safeInkMode =
      inkMode === 'bled' || inkMode === 'faded' || inkMode === 'brown' || inkMode === 'black'
        ? inkMode
        : 'auto';
    const rawBase64 = imageBase64.replace(/^data:[^;]+;base64,/, '');
    const anchorBase64 =
      typeof scribeAnchorBase64 === 'string' && scribeAnchorBase64.trim()
        ? scribeAnchorBase64.replace(/^data:[^;]+;base64,/, '')
        : null;
    const anchorMime =
      scribeAnchorMimeType === 'image/png' || scribeAnchorMimeType === 'image/webp' || scribeAnchorMimeType === 'image/jpeg'
        ? scribeAnchorMimeType
        : 'image/png';
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'ahs-v41-an-'));

    try {
      const traditionGuide = await loadTraditionGuide(typeof traditionHint === 'string' ? traditionHint : undefined);
      const guideSuffix = traditionGuide
        ? `\nReference paleography guide (${traditionGuide.name}):\n${traditionGuide.excerpt}`
        : '';
      const anchorNote = anchorBase64
        ? '\nA verified visual Scribe Anchor / Confusion-Pairs chart from this SAME scribe is attached first. Compare every ambiguous letter (ב/כ, ד/ר, ה/ח/ת, ו/י/ז/ן, ע/צ, ס/ם) directly against the scribe anchor before deciding.'
        : '';

      // Bit-exact cache lookup for enhanced line_groups/ strips (zero pixel difference)
      const cacheKey = crypto.createHash('sha256').update(`${safeInkMode}|${rawBase64}`).digest('hex');
      let stripFiles: Array<{ name: string; data: string }> = [];
      let hasCatchword = false;
      let cacheHit = false;

      const cached = ENHANCE_STRIP_CACHE.get(cacheKey);
      if (cached) {
        stripFiles = cached.stripFiles;
        hasCatchword = cached.hasCatchword;
        cacheHit = true;
      } else {
        // Cut line_groups/ via enhance_manuscript.py for parallel strip reading (sharper & faster with zero accuracy loss)
        try {
          const ext = safeMime === 'image/png' ? '.png' : safeMime === 'image/webp' ? '.webp' : '.jpg';
          const inputImg = path.join(tmpDir, `folio${ext}`);
          const prepDir = path.join(tmpDir, 'prep');
          await fs.writeFile(inputImg, Buffer.from(rawBase64, 'base64'));
          const enhArgs = [
            '--input',
            inputImg,
            '--out-dir',
            prepDir,
            '--deskew',
            '--lines',
            '--columns',
            'auto',
            '--ink-mode',
            safeInkMode,
            '--bg-normalize',
            'auto',
          ];
          if (safeInkMode === 'bled' || safeInkMode === 'faded') enhArgs.push('--pca');
          await runPython(path.join(SCRIPTS_DIR, 'enhance_manuscript.py'), enhArgs, 30000);
          const groupsDir = path.join(prepDir, 'line_groups');
          const names = (await fs.readdir(groupsDir).catch(() => [])).filter((f) => f.endsWith('.png')).sort().slice(0, 6);
          for (const f of names) {
            const buf = await fs.readFile(path.join(groupsDir, f));
            stripFiles.push({ name: f, data: buf.toString('base64') });
          }
          try {
            const cwBuf = await fs.readFile(path.join(prepDir, 'catchword.png'));
            stripFiles.push({ name: 'catchword.png', data: cwBuf.toString('base64') });
            hasCatchword = true;
          } catch {
            // optional catchword
          }
          if (stripFiles.length > 0) {
            if (ENHANCE_STRIP_CACHE.size >= MAX_STRIP_CACHE_ENTRIES) {
              const oldestKey = ENHANCE_STRIP_CACHE.keys().next().value;
              if (oldestKey) ENHANCE_STRIP_CACHE.delete(oldestKey);
            }
            ENHANCE_STRIP_CACHE.set(cacheKey, { stripFiles, hasCatchword });
          }
        } catch {
          // Graceful fallback to full image if Pillow is unavailable
        }
      }

      const isAshkenaziHint =
        typeof traditionHint === 'string' &&
        /ashkenaz|rashi|mashait|אשכנז|רש"י|משקט/i.test(traditionHint);
      const ashkenaziGuard = isAshkenaziHint
        ? 'שומר כתב אשכנזי (מרובע ורהוט-למחצה): שים לב במיוחד שלא לפצל א׳ רהוטה לשתי אותיות (וי/יו) ולא לקרוא א׳ בתור ו׳; הבחן בקפידה בין מ׳ ל-א׳/ו׳, בין צ׳ ל-ע׳, בין ד׳ ל-ר׳, בין ב׳ ל-כ׳, ושים לב ל-י׳ דקה ולרווחים בין מילים בעמודות צפופות.'
        : '';

      const fullPagePrompt = [
        'אתה פלאוגרף מומחה בכתבי יד עבריים וערבית-יהודית (במתודולוגיית academic-hebrew-scholar v5.1 המאוחדת).',
        'נתח את התמונה בקפדנות מחקרית: לעולם אל תשלים מילים מטושטשות מהזיכרון — סמן כל מילה לא ודאית ב-[?] ולקונה ב-[...].',
        'ב-v5.1 מודל HTR הראשי המומלץ לכל המסורות הוא geniza (MiDRASH_Gen_01) על סגמנטציית biblia-main (או sofer-mahir בצורת הדף עם גלוסות שוליים), ובכתב אשכנזי רהוט-למחצה יש להפעיל את 4 שכבות ashkenazi_pipeline.py.',
        ashkenaziGuard,
        traditionHint ? `רמז מסורת מהחוקר: ${String(traditionHint).slice(0, 60)}` : '',
        'הפק JSON מדויק הכולל:',
        '1. זיהוי מסורת כתב, משלב, טווח מאות משוער, רמת ביטחון ומאפייני אותיות מבחן (א, ל, ש, ם).',
        '2. אזורים שזוהו בדף (למשל Main / Margin / Catchword / Rubric).',
        '3. תעתוק דיפלומטי ממוספר שורה-אחר-שורה עם מוסכמות מדעיות.',
        '4. רשימת מילים מסופקות [?] עם תבנית בלבול מוכנה ל-disambiguate_word.py (למשל ו[בכ]ת[דר]).',
      ]
        .filter(Boolean)
        .join('\n');

      // When multiple enhanced strips exist, read every strip IN PARALLEL (Promise.all) at HIGH thinking level
      if (stripFiles.length >= 2) {
        const stripSchema = {
          type: 'object',
          properties: {
            lines: {
              type: 'array',
              items: {
                type: 'object',
                properties: {
                  zone: { type: 'string' },
                  text: { type: 'string' },
                },
                required: ['zone', 'text'],
              },
            },
            uncertainPatterns: {
              type: 'array',
              items: {
                type: 'object',
                properties: {
                  word: { type: 'string' },
                  pattern: { type: 'string' },
                  note: { type: 'string' },
                },
                required: ['word', 'pattern', 'note'],
              },
            },
          },
          required: ['lines', 'uncertainPatterns'],
        };

        const metaSchema = {
          type: 'object',
          properties: {
            tradition: { type: 'string' },
            scriptRegister: { type: 'string' },
            centuryRange: { type: 'string' },
            confidence: { type: 'string' },
            zonesDetected: { type: 'array', items: { type: 'string' } },
            keyLetterFeatures: { type: 'string' },
            recommendedHtrModel: { type: 'string' },
            recommendedSegModel: { type: 'string' },
          },
          required: [
            'tradition',
            'scriptRegister',
            'centuryRange',
            'confidence',
            'zonesDetected',
            'keyLetterFeatures',
            'recommendedHtrModel',
            'recommendedSegModel',
          ],
        };

        const metaCall = ai.interactions.create({
          model: 'gemini-helium',
          store: false,
          system_instruction:
            `You are an academic Hebrew and Judeo-Arabic paleographer. Classify the manuscript script, zones, and recommended Kraken model in Hebrew JSON.${guideSuffix}`,
          input: [
            { type: 'image', mime_type: safeMime, data: rawBase64 },
            {
              type: 'text',
              text: `זהה מסורת כתב, משלב, מאות, אותיות מבחן, אזורי דף ומודל HTR מומלץ (geniza לערבית-יהודית/מזרחי/קראי/תימני). ${traditionHint ? `רמז: ${String(traditionHint).slice(0, 60)}` : ''}`,
            },
          ],
          generation_config: { thinking_level: 'medium' },
          response_format: { type: 'text', mime_type: 'application/json', schema: metaSchema },
        });

        const stripCalls = stripFiles.map((sf, idx) => {
          const stripInput: Array<{ type: 'image'; mime_type: string; data: string } | { type: 'text'; text: string }> = [];
          if (anchorBase64) {
            stripInput.push({ type: 'image', mime_type: anchorMime, data: anchorBase64 });
          }
          stripInput.push({ type: 'image', mime_type: 'image/png', data: sf.data });
          stripInput.push({
            type: 'text',
            text:
              sf.name === 'catchword.png'
                ? 'זוהי מילת שמירה (שומר דף / Catchword). תעתק אותה בדיוק דיפלומטי תחת zone="Catchword".'
                : `זוהי רצועת שורות מושבחת #${idx + 1} (${sf.name}). תעתק כל שורה ברצועה מלמעלה למטה בדיוק דיפלומטי בלי לדלג על אף שורה.`,
          });
          return ai.interactions.create({
            model: 'gemini-helium',
            store: false,
            system_instruction:
              `You are an academic Hebrew and Judeo-Arabic paleographer. Transcribe EVERY line in this cropped strip diplomatically; never hallucinate blurred words; mark uncertain words with [?].${guideSuffix}${anchorNote}`,
            input: stripInput,
            generation_config: { thinking_level: 'high' },
            response_format: { type: 'text', mime_type: 'application/json', schema: stripSchema },
          });
        });

        const [metaRes, ...stripResults] = await Promise.all([metaCall, ...stripCalls]);
        const metaParsed = JSON.parse(metaRes.output_text?.trim() || '{}');
        const mergedLines: Array<{ lineNo: number; zone: string; text: string }> = [];
        const mergedPatterns: Array<{ word: string; pattern: string; note: string }> = [];
        let lineCounter = 1;
        for (const sr of stripResults) {
          const sp = JSON.parse(sr.output_text?.trim() || '{}');
          if (Array.isArray(sp.lines)) {
            for (const ln of sp.lines) {
              mergedLines.push({
                lineNo: lineCounter++,
                zone: String(ln.zone || 'Main'),
                text: String(ln.text || ''),
              });
            }
          }
          if (Array.isArray(sp.uncertainPatterns)) {
            for (const up of sp.uncertainPatterns) {
              mergedPatterns.push({
                word: String(up.word || ''),
                pattern: String(up.pattern || ''),
                note: String(up.note || ''),
              });
            }
          }
        }
        const enableSecondPass = adaptiveSecondPass !== false;
        const secondPassResolutions: Array<{ original: string; resolvedTo: string; note: string }> = [];
        let secondPassTriggered = false;

        if (enableSecondPass && mergedPatterns.length > 0) {
          secondPassTriggered = true;
          const targets = mergedPatterns.slice(0, 5);
          const safeTrad =
            typeof traditionHint === 'string' && /^[a-z-]+$/i.test(traditionHint.trim())
              ? traditionHint.trim().toLowerCase()
              : 'oriental-karaite';
          const adjSchema = {
            type: 'object',
            properties: {
              resolved: { type: 'boolean' },
              confidence: { type: 'string', enum: ['high', 'medium', 'low'] },
              bestReading: { type: 'string' },
              note: { type: 'string' },
            },
            required: ['resolved', 'confidence', 'bestReading', 'note'],
          };

          const adjResults = await Promise.all(
            targets.map(async (item) => {
              let lexCandidates = '';
              try {
                const pat = (item.pattern || item.word || '').replace(/\[\?\]/g, '').trim();
                if (pat && pat.length <= 40) {
                  const { stdout } = await runPython(
                    path.join(SCRIPTS_DIR, 'disambiguate_word.py'),
                    ['--word', pat, '--tradition', safeTrad, '--language', 'auto', '--max-candidates', '8'],
                    6000
                  );
                  lexCandidates = stdout.trim().slice(0, 900);
                }
              } catch {
                // optional lexicon hint
              }

              // Find the strip containing this uncertain word (fallback to first strip)
              const cleanNeedle = item.word.replace(/\[\?\]/g, '').trim();
              const matchLineIdx = mergedLines.findIndex((l) => cleanNeedle && l.text.includes(cleanNeedle));
              const stripIdx =
                matchLineIdx >= 0
                  ? Math.min(stripFiles.length - 1, Math.floor(matchLineIdx / 5))
                  : 0;
              const targetStrip = stripFiles[stripIdx];

              const adjInput: Array<{ type: 'image'; mime_type: string; data: string } | { type: 'text'; text: string }> = [];
              if (anchorBase64) {
                adjInput.push({ type: 'image', mime_type: anchorMime, data: anchorBase64 });
              }
              adjInput.push({ type: 'image', mime_type: 'image/png', data: targetStrip.data });
              adjInput.push({
                type: 'text',
                text: [
                  `מעבר שני ממוקד למילה מסופקת אחת בלבד: "${item.word}" (תבנית בלבול: ${item.pattern || 'לא צוינה'}).`,
                  matchLineIdx >= 0 ? `שורת ההקשר: "${mergedLines[matchLineIdx].text}"` : '',
                  lexCandidates ? `מועמדים ממילון disambiguate_word.py:\n${lexCandidates}` : '',
                  'בדוק את קווי הדיו בקפדנות. הכרע resolved=true עם confidence="high" רק אם האותיות בתמונה תואמות בוודאות; אם הדיו באמת עמום, החזר resolved=false ושמור [?].',
                ]
                  .filter(Boolean)
                  .join('\n'),
              });

              try {
                const r = await ai.interactions.create({
                  model: 'gemini-helium',
                  store: false,
                  system_instruction: `You are a strict paleographer adjudicating ONE doubtful word. Never guess from context alone—only set resolved=true & confidence="high" if visual ink strokes confirm the reading.${guideSuffix}${anchorNote}`,
                  input: adjInput,
                  generation_config: { thinking_level: 'high' },
                  response_format: { type: 'text', mime_type: 'application/json', schema: adjSchema },
                });
                const parsedAdj = JSON.parse(r.output_text?.trim() || '{}');
                return { item, matchLineIdx, parsedAdj };
              } catch {
                return null;
              }
            })
          );

          for (const resItem of adjResults) {
            if (!resItem || !resItem.parsedAdj) continue;
            const { item, matchLineIdx, parsedAdj } = resItem;
            if (parsedAdj.resolved === true && parsedAdj.confidence === 'high' && typeof parsedAdj.bestReading === 'string' && parsedAdj.bestReading.trim()) {
              const cleaned = parsedAdj.bestReading.trim();
              if (matchLineIdx >= 0) {
                const targetToken = item.word.includes('[?]') ? item.word : `${item.word}[?]`;
                if (mergedLines[matchLineIdx].text.includes(targetToken)) {
                  mergedLines[matchLineIdx].text = mergedLines[matchLineIdx].text.replace(targetToken, cleaned);
                } else if (mergedLines[matchLineIdx].text.includes(item.word)) {
                  mergedLines[matchLineIdx].text = mergedLines[matchLineIdx].text.replace(item.word, cleaned);
                }
              }
              secondPassResolutions.push({
                original: item.word,
                resolvedTo: cleaned,
                note: String(parsedAdj.note || 'אומת במעבר שני ממוקד'),
              });
            }
          }
        }

        const resolvedSet = new Set(secondPassResolutions.map((r) => r.original));
        const remainingPatterns = mergedPatterns.filter((p) => !resolvedSet.has(p.word)).slice(0, 20);

        res.json({
          ...metaParsed,
          diplomaticLines: mergedLines,
          uncertainPatterns: remainingPatterns,
          secondPassResolutions,
          pipelineMeta: {
            enhanced: true,
            parallelStrips: stripFiles.length,
            inkMode: safeInkMode,
            traditionGuide: traditionGuide?.name ?? null,
            hasCatchword,
            cacheHit,
            scribeAnchorUsed: Boolean(anchorBase64),
            thinkingLevel: 'high',
            secondPassTriggered,
            secondPassResolved: secondPassResolutions.length,
          },
        });
        return;
      }

      const fallbackInput: Array<{ type: 'image'; mime_type: string; data: string } | { type: 'text'; text: string }> = [];
      if (anchorBase64) {
        fallbackInput.push({ type: 'image', mime_type: anchorMime, data: anchorBase64 });
      }
      fallbackInput.push({ type: 'image', mime_type: safeMime, data: rawBase64 });
      fallbackInput.push({ type: 'text', text: fullPagePrompt });

      const interaction = await ai.interactions.create({
        model: 'gemini-helium',
        store: false,
        system_instruction:
          `You are an academic Hebrew and Judeo-Arabic paleographer. Follow strict diplomatic transcription rules: never hallucinate blurred text from printed editions; mark every doubtful reading with [?]. Respond strictly in Hebrew JSON matching the schema.${guideSuffix}${anchorNote}`,
        input: fallbackInput,
        generation_config: {
          thinking_level: 'high',
        },
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: {
            type: 'object',
            properties: {
              tradition: { type: 'string' },
              scriptRegister: { type: 'string' },
              centuryRange: { type: 'string' },
              confidence: { type: 'string' },
              zonesDetected: { type: 'array', items: { type: 'string' } },
              keyLetterFeatures: { type: 'string' },
              diplomaticLines: {
                type: 'array',
                items: {
                  type: 'object',
                  properties: {
                    lineNo: { type: 'integer' },
                    zone: { type: 'string' },
                    text: { type: 'string' },
                  },
                  required: ['lineNo', 'zone', 'text'],
                },
              },
              uncertainPatterns: {
                type: 'array',
                items: {
                  type: 'object',
                  properties: {
                    word: { type: 'string' },
                    pattern: { type: 'string' },
                    note: { type: 'string' },
                  },
                  required: ['word', 'pattern', 'note'],
                },
              },
              recommendedHtrModel: { type: 'string' },
              recommendedSegModel: { type: 'string' },
            },
            required: [
              'tradition',
              'scriptRegister',
              'centuryRange',
              'confidence',
              'zonesDetected',
              'keyLetterFeatures',
              'diplomaticLines',
              'uncertainPatterns',
              'recommendedHtrModel',
              'recommendedSegModel',
            ],
          },
        },
      });

      const rawText = interaction.output_text?.trim() || '{}';
      const parsed = JSON.parse(rawText);
      res.json({
        ...parsed,
        pipelineMeta: {
          enhanced: false,
          parallelStrips: 0,
          inkMode: safeInkMode,
          traditionGuide: traditionGuide?.name ?? null,
          hasCatchword: false,
          cacheHit: false,
          scribeAnchorUsed: Boolean(anchorBase64),
          thinkingLevel: 'high',
          secondPassTriggered: false,
          secondPassResolved: 0,
        },
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'שגיאה בקריאה ל-Gemini API.';
      res.status(500).json({ error: msg });
    } finally {
      await fs.rm(tmpDir, { recursive: true, force: true });
    }
  });

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true, version: '5.1' });
  });

  // Allowlisted read-only image proxy for client-side OPenn/IIIF context cropping in scholar review packs
  const ALLOWED_MANUSCRIPT_IMAGE_HOSTS = new Set([
    'openn.library.upenn.edu',
    'api.digitale-sammlungen.de',
    'digi.vatlib.it',
    'images.lib.cam.ac.uk',
  ]);
  app.get('/api/v5/image-proxy', async (req, res) => {
    const rawUrl = typeof req.query.url === 'string' ? req.query.url.trim() : '';
    if (!rawUrl || rawUrl.length > 2048) {
      res.status(400).json({ error: 'Missing or invalid url parameter.' });
      return;
    }
    let parsed: URL;
    try {
      parsed = new URL(rawUrl);
    } catch {
      res.status(400).json({ error: 'Malformed URL.' });
      return;
    }
    if (parsed.protocol !== 'https:' || !ALLOWED_MANUSCRIPT_IMAGE_HOSTS.has(parsed.hostname.toLowerCase())) {
      res.status(403).json({ error: 'Host not permitted by manuscript image allowlist.' });
      return;
    }
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 30_000);
    const fetchOpts: RequestInit = {
      method: 'GET',
      redirect: 'manual',
      signal: controller.signal,
      headers: {
        'User-Agent': 'Mozilla/5.0 (compatible; academic-hebrew-scholar/5.1)',
        Accept: 'image/jpeg,image/png,image/webp,image/*;q=0.8',
      },
    };
    try {
      let upstream = await fetch(parsed.toString(), fetchOpts);
      if (upstream.status >= 300 && upstream.status < 400) {
        const location = upstream.headers.get('location');
        if (!location) {
          res.status(502).json({ error: 'Upstream redirect missing Location header.' });
          return;
        }
        let nextUrl: URL;
        try {
          nextUrl = new URL(location, parsed);
        } catch {
          res.status(502).json({ error: 'Malformed upstream redirect URL.' });
          return;
        }
        // Permit at most ONE redirect and ONLY to the exact same allowlisted HTTPS host (e.g. BSB IIIF 301 -> /full/)
        if (
          nextUrl.protocol !== 'https:' ||
          nextUrl.hostname.toLowerCase() !== parsed.hostname.toLowerCase() ||
          !ALLOWED_MANUSCRIPT_IMAGE_HOSTS.has(nextUrl.hostname.toLowerCase())
        ) {
          res.status(502).json({ error: 'Cross-host or non-HTTPS redirects are not permitted on manuscript image proxy.' });
          return;
        }
        upstream = await fetch(nextUrl.toString(), fetchOpts);
        if (upstream.status >= 300 && upstream.status < 400) {
          res.status(502).json({ error: 'Multiple upstream redirects are not permitted on manuscript image proxy.' });
          return;
        }
      }
      if (!upstream.ok) {
        res.status(upstream.status).json({ error: `Upstream image server returned ${upstream.status}.` });
        return;
      }
      const ct = (upstream.headers.get('content-type') || '').toLowerCase();
      if (!ct.startsWith('image/')) {
        res.status(415).json({ error: 'Upstream response is not an image.' });
        return;
      }
      const cl = Number(upstream.headers.get('content-length') || '0');
      const MAX_BYTES = 25 * 1024 * 1024;
      if (Number.isFinite(cl) && cl > MAX_BYTES) {
        res.status(413).json({ error: 'Upstream image exceeds 25 MB proxy limit.' });
        return;
      }
      const buf = Buffer.from(await upstream.arrayBuffer());
      if (buf.length > MAX_BYTES) {
        res.status(413).json({ error: 'Upstream image exceeds 25 MB proxy limit.' });
        return;
      }
      res.setHeader('Content-Type', ct.split(';')[0]);
      res.setHeader('Cache-Control', 'public, max-age=86400');
      res.setHeader('X-Content-Type-Options', 'nosniff');
      res.send(buf);
    } catch (err) {
      const isAbort = err instanceof Error && err.name === 'AbortError';
      res.status(isAbort ? 504 : 502).json({
        error: isAbort ? 'Upstream manuscript image request timed out.' : 'Failed fetching manuscript image.',
      });
    } finally {
      clearTimeout(timer);
    }
  });

  // Serve per-folio offline scholar review packs directly in the browser (blinding keys live separately in benchmarks/review_keys/)
  const reviewPacksDir = path.resolve(process.cwd(), 'benchmarks', 'review_packs');
  const guardBlindingKey: express.RequestHandler = (req, res, next) => {
    const base = path.basename(req.path).toLowerCase();
    if (base === 'blinding_key.json' || base.endsWith('_blinding_key.json')) {
      res.status(403).json({ error: 'blinding_key.json is private during blind scholar review.' });
      return;
    }
    next();
  };
  app.use('/benchmarks/review_packs', guardBlindingKey, express.static(reviewPacksDir, { index: 'index.html' }));
  app.use('/review-packs', guardBlindingKey, express.static(reviewPacksDir, { index: 'index.html' }));
  const scholarReviewPackDir = path.resolve(process.cwd(), 'benchmarks', 'scholar_review_pack');
  app.use('/benchmarks/scholar_review_pack', guardBlindingKey, express.static(scholarReviewPackDir, { index: 'index.html' }));
  app.use('/scholar-review-pack', guardBlindingKey, express.static(scholarReviewPackDir, { index: 'index.html' }));

  app.get('/health', (_req, res) => {
    res.status(200).json({ ok: true });
  });

  // Mount Vite in dev (bind port 3000 FIRST, then warm up Vite so startup probes never time out)
  const isProd = process.env.NODE_ENV === 'production';
  let viteServer: { close: () => Promise<void> } | null = null;
  let viteReady: Promise<{ middlewares: express.RequestHandler; close: () => Promise<void> }> | null = null;
  const ensureVite = () => {
    if (!viteReady) {
      const hmrDisabled = process.env.DISABLE_HMR === 'true';
      viteReady = import('vite')
        .then(({ createServer: createViteServer }) =>
          createViteServer({
            optimizeDeps: {
              entries: ['index.html'],
            },
            server: {
              middlewareMode: true,
              hmr: !hmrDisabled,
              watch: hmrDisabled
                ? null
                : {
                    ignored: [
                      '**/benchmarks/**',
                      '**/.agents/**',
                      '**/tests/**',
                      '**/notebooks/**',
                      '**/review_bundle/**',
                    ],
                  },
            },
            appType: 'spa',
          }).then((vite) => {
            viteServer = vite;
            return vite;
          })
        )
        .catch((err) => {
          viteReady = null;
          throw err;
        });
    }
    return viteReady;
  };

  if (!isProd) {
    app.use((req, res, next) => {
      ensureVite()
        .then((vite) => vite.middlewares(req, res, next))
        .catch(next);
    });
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const portArgIdx = process.argv.indexOf('--port');
  const cliPort = portArgIdx >= 0 ? Number(process.argv[portArgIdx + 1]) : NaN;
  const port =
    Number.isFinite(cliPort) && cliPort > 0
      ? cliPort
      : isProd
        ? Number(process.env.PORT || 3000)
        : 3000;

  const server = app.listen(port, '0.0.0.0', () => {
    console.log(`Academic Hebrew Scholar v5.1 Studio listening on http://0.0.0.0:${port}`);
    if (!isProd) {
      setImmediate(() => {
        void ensureVite().catch((err) => {
          console.error('Vite warmup failed:', err);
        });
      });
    }
  });

  const shutdown = () => {
    const forceTimer = setTimeout(() => process.exit(0), 1500);
    forceTimer.unref();
    server.close(() => {
      if (viteServer) {
        void viteServer.close().finally(() => process.exit(0));
      } else {
        process.exit(0);
      }
    });
    server.closeAllConnections?.();
  };
  process.once('SIGTERM', shutdown);
  process.once('SIGINT', shutdown);
}

createServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
