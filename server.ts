import 'dotenv/config';
import express from 'express';
import { execFile } from 'node:child_process';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { GoogleGenAI } from '@google/genai';

const execFileAsync = promisify(execFile);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname);
const SCRIPTS_DIR = path.resolve(REPO_ROOT, '.agents/skills/manuscripts-genizah/scripts');
const REFS_DIR = path.resolve(REPO_ROOT, '.agents/skills/manuscripts-genizah/references');

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
});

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
    title: 'enhance_manuscript.py (v3.5)',
    category: 'עיבוד תמונה, דיו מרוחה ו-PCA',
    summary: 'מצב --ink-mode bled (בלי Sauvola), חיתוך גוש טקסט והסרת פסי כיתוב/כריכה, שימור שומר דף (catchword.png), הרחבת ל׳/סופיות, התרעת <2500px ו-PCA',
    baseBranchStatus: 'מאוחד במקור האמת היחיד',
  },
  {
    relPath: '.agents/skills/manuscripts-genizah/scripts/edition_witness.py',
    title: 'edition_witness.py (v3.5)',
    category: 'עד השוואה ממהדורה מדעית',
    summary: 'תעתוק אוטומטי של מהדורה מדעית בערבית (כגון נמוי לכתאב אלאנואר) לערבית-יהודית בעברית + יישור שורות עמיד לקיצורים כעד השוואה בלבד',
    baseBranchStatus: 'מאוחד במקור האמת היחיד',
  },
  {
    relPath: '.agents/skills/manuscripts-genizah/scripts/fetch_iiif.py',
    title: 'fetch_iiif.py (v3.5 — OPenn + IIIF)',
    category: 'הורדה ברזולוציה מלאה',
    summary: 'תמיכה מובנית ב-OPenn (כל כתה״י של הספרייה הבריטית — מעדיף master/ ~4584×6076 על web/ 1358), IIIF --width full והתרעת <2500px',
    baseBranchStatus: 'מאוחד במקור האמת היחיד',
  },
  {
    relPath: '.agents/skills/manuscripts-genizah/scripts/run_htr.py',
    title: 'run_htr.py (v3.5)',
    category: 'HTR, ניתוב אוטומטי וגלוסות',
    summary: 'ניתוב אוטומטי (route-model / --model auto) ל-geniza בכתב מזרחי/קראי/תימני וערבית-יהודית, batch-transcribe, align-glosses ו-sofer_mahir',
    baseBranchStatus: 'מאוחד במקור האמת היחיד',
  },
  {
    relPath: '.agents/skills/manuscripts-genizah/scripts/disambiguate_word.py',
    title: 'disambiguate_word.py (v3.5)',
    category: 'פתיחת עמימות וערבית-יהודית',
    summary: 'מילון ערבית-יהודית מובנה, פירוק תחיליות (ו/ב/כ/ל/פ+אל), טבלת בלבול oriental-karaite וחיבור ל-edition-file בערבית או בעברית',
    baseBranchStatus: 'מאוחד במקור האמת היחיד',
  },
  {
    relPath: '.agents/skills/manuscripts-genizah/references/judeo_arabic_lexicon.json',
    title: 'judeo_arabic_lexicon.json (v3.5)',
    category: 'מילון ערבית-יהודית',
    summary: 'לקסיקון ערבית-יהודית קלאסית וקראית/פילוסופית/הלכתית (פי, מן, אל, עלי, כתאב, קיאס, שריעה, אלקרקסאני ועוד) לאימות מועמדים',
    baseBranchStatus: 'מאוחד במקור האמת היחיד',
  },
  {
    relPath: '.agents/skills/manuscripts-genizah/scripts/triage_manuscript.py',
    title: 'triage_manuscript.py (v3.5)',
    category: 'טריאז׳, למידה פעילה וחילוף סופר',
    summary: 'טריאז׳ דיוק-תחילה וייצוא יעדי word_quad, בורר Active Learning ל-27 אותיות עבור ketos וגלאי חילופי ידיים בין דפים',
    baseBranchStatus: 'מאוחד במקור האמת היחיד',
  },
  {
    relPath: '.agents/skills/manuscripts-genizah/scripts/verify_htr_consensus.py',
    title: 'verify_htr_consensus.py (v3.5)',
    category: 'אימות כפול מודע-בלבול',
    summary: 'הצלבת HTR↔Vision לפי ביטחון + גלאי זוגות אותיות מבלבלות (ב/כ, ד/ר, ה/ח/ת, ע/צ, ס/ם) + ייצוא GT נקי ל-ketos',
    baseBranchStatus: 'מאוחד במקור האמת היחיד',
  },
  {
    relPath: '.agents/skills/manuscripts-genizah/scripts/scribe_anchor.py',
    title: 'scribe_anchor.py (v3.5)',
    category: 'עוגן סופר',
    summary: 'עוגן שורות (27 אותיות) + add-glyph ו-build-pairs ליצירת לוח זוגות אותיות מבלבלות (confusion_pairs.png) + refine ו-prune',
    baseBranchStatus: 'מאוחד במקור האמת היחיד',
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
    relPath: '.agents/skills/manuscripts-genizah/SKILL.md',
    title: 'SKILL.md (v3.5 מאוחד)',
    category: 'מתודולוגיה וסוכן',
    summary: 'נוהל v3.5 המלא: OPenn רזולוציה מלאה, דיו מרוחה בלי Sauvola, ניתוב geniza, עד מהדורה בערבית, מילון ערבית-יהודית, 12 מדריכי מסורות ואימון ketos',
    baseBranchStatus: 'מאוחד במקור האמת היחיד',
  },
  {
    relPath: 'ci_workflow_template.yml',
    title: 'ci_workflow_template.yml (v3.5)',
    category: 'CI ובדיקות',
    summary: 'מגן נגד נתיבים מקומיים, בדיקות fetch_iiif, edition_witness, route-model ל-geniza, דיסאמביגואציה בערבית-יהודית ו-15 בדיקות יחידה',
    baseBranchStatus: 'מאוחד במקור האמת היחיד',
  },
  {
    relPath: 'tests/test_manuscripts_v3_3.py',
    title: 'tests/test_manuscripts_v3_3.py (v3.5)',
    category: 'CI ובדיקות',
    summary: '15 בדיקות יחידה ורגרסיה (כולל תעתוק ויישור כתאב אלאנואר, OPenn master/, התרעת <2500px, ניתוב geniza ודיסאמביגואציה בערבית-יהודית)',
    baseBranchStatus: 'מאוחד במקור האמת היחיד',
  },
  {
    relPath: 'scripts/merge_skills_to_main.sh',
    title: 'scripts/merge_skills_to_main.sh (v3.5)',
    category: 'מיזוג נקי ל-main',
    summary: 'מיזוג נקי של כישורים ובדיקות, חסימת PDF (~72MB) והתרעה על נתיבים מקומיים',
    baseBranchStatus: 'מאוחד במקור האמת היחיד',
  },
  {
    relPath: 'scripts/merge_skills_to_main.ps1',
    title: 'scripts/merge_skills_to_main.ps1 (v3.5)',
    category: 'מיזוג נקי ל-main',
    summary: 'גרסת PowerShell למיזוג נקי עם חסימת PDF והתרעת נתיבים קשיחים',
    baseBranchStatus: 'מאוחד במקור האמת היחיד',
  },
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

async function runPython(scriptPath: string, args: string[], timeoutMs = 25000) {
  const resolved = path.resolve(scriptPath);
  if (!resolved.startsWith(REPO_ROOT + path.sep)) {
    throw new Error('Blocked path outside repository root');
  }
  return execFileAsync('python3', [resolved, ...args], {
    cwd: REPO_ROOT,
    timeout: timeoutMs,
    maxBuffer: 4 * 1024 * 1024,
    env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
  });
}

async function createServer() {
  const app = express();
  app.use(express.json({ limit: '12mb' }));

  // 1. Catalog of real tested v3.5+ unified files on disk (single source of truth)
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
        version: '4.0.0-unified',
        baseBranch: 'main (unified academic-hebrew-scholar + remote skills)',
        files,
      });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to load unified files' });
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
          timeout: 25000,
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
      'tests/test_manuscripts_v3_3.py',
    ];

    await runStep('בדיקת תחביר Python (py_compile)', 'python3', ['-m', 'py_compile', ...pyFiles]);
    await runStep('בדיקת תחביר Shell (bash -n)', 'bash', ['-n', 'scripts/merge_skills_to_main.sh']);
    await runStep('ניתוב אוטומטי לערבית-יהודית/קראי (run_htr.py route-model)', 'python3', [
      '.agents/skills/manuscripts-genizah/scripts/run_htr.py',
      'route-model',
      '--tradition',
      'oriental-karaite',
      '--language',
      'judeo-arabic',
    ]);
    await runStep('מערך 15 בדיקות יחידה ורגרסיה v3.5 (unittest)', 'python3', [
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

  // 5b. Live runner for REAL expand_abbreviations.py (merged from academic-hebrew-scholar-remote)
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

  // 6. Gemini Multimodal Paleographic Pipeline (enhanced strip-by-strip + tradition guide injection)
  app.post('/api/manuscript/analyze', async (req, res) => {
    const { imageBase64, mimeType, traditionHint, inkMode, useEnhancedStrips } = req.body ?? {};
    if (typeof imageBase64 !== 'string' || !imageBase64.trim()) {
      res.status(400).json({ error: 'חסרה תמונת כתב יד לניתוח.' });
      return;
    }
    if (!process.env.GEMINI_API_KEY) {
      res.status(500).json({ error: 'מפתח GEMINI_API_KEY אינו מוגדר בסביבת השרת (Settings > Secrets).' });
      return;
    }
    const safeMime =
      mimeType === 'image/png' || mimeType === 'image/webp' || mimeType === 'image/jpeg'
        ? mimeType
        : 'image/jpeg';
    const allowedInk = new Set(['auto', 'bled', 'black', 'brown', 'red', 'faded']);
    const safeInkMode = typeof inkMode === 'string' && allowedInk.has(inkMode) ? inkMode : 'auto';
    const rawBase64 = imageBase64.replace(/^data:[^;]+;base64,/, '');

    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'ahs-v40-an-'));
    try {
      const traditionGuide = await loadTraditionGuide(typeof traditionHint === 'string' ? traditionHint : undefined);

      // Step 1: Run enhance_manuscript.py to deskew, trim borders, and cut high-res line_groups/ strips
      const stripImages: Array<{ label: string; mime: string; data: string }> = [];
      let hasCatchword = false;
      let enhanced = false;

      if (useEnhancedStrips !== false) {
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
          ];
          if (safeInkMode === 'bled' || safeInkMode === 'faded') {
            enhArgs.push('--pca');
          }
          await runPython(path.join(SCRIPTS_DIR, 'enhance_manuscript.py'), enhArgs, 30000);

          const groupsDir = path.join(prepDir, 'line_groups');
          const groupFiles = (await fs.readdir(groupsDir).catch(() => []))
            .filter((f) => f.endsWith('.png'))
            .sort()
            .slice(0, 6);

          for (const fname of groupFiles) {
            const buf = await fs.readFile(path.join(groupsDir, fname));
            stripImages.push({ label: fname, mime: 'image/png', data: buf.toString('base64') });
          }

          const cwPath = path.join(prepDir, 'catchword.png');
          try {
            const cwBuf = await fs.readFile(cwPath);
            stripImages.push({ label: 'catchword.png', mime: 'image/png', data: cwBuf.toString('base64') });
            hasCatchword = true;
          } catch {
            // no catchword detected
          }
          enhanced = stripImages.length > 0;
        } catch {
          // Graceful fallback to raw image if imaging deps are unavailable
        }
      }

      const prompt = [
        'אתה פלאוגרף מומחה בכתבי יד עבריים וערבית-יהודית (במתודולוגיית academic-hebrew-scholar v4.0 המאוחדת).',
        'נתח את התמונות בקפדנות מחקרית: לעולם אל תשלים מילים מטושטשות מהזיכרון — סמן כל מילה לא ודאית ב-[?] ולקונה ב-[...].',
        enhanced
          ? `צורפו ${stripImages.length} רצועות שורות מושבחות ברזולוציה גבוהה (מתוך enhance_manuscript.py, מצב דיו ${safeInkMode}). קרא כל רצועה מלמעלה למטה ברצף בלי לדלג על אף שורה.`
          : 'קרא את הדף שורה-אחר-שורה בקפדנות בלי לדלג על שורות.',
        'אם זוהה כתב מזרחי/קראי/תימני או שפה ערבית-יהודית, המלץ על מודל HTR בשם geniza (MiDRASH_Gen_01) ועל סגמנטציית sofer-mahir.',
        traditionHint ? `רמז מסורת מהחוקר: ${String(traditionHint).slice(0, 60)}` : '',
        'הפק JSON מדויק הכולל:',
        '1. זיהוי מסורת כתב, משלב, טווח מאות משוער, רמת ביטחון ומאפייני אותיות מבחן (א, ל, ש, ם).',
        '2. אזורים שזוהו בדף (למשל Main / Margin / Catchword / Rubric).',
        '3. תעתוק דיפלומטי ממוספר שורה-אחר-שורה של כל השורות ברצועות עם מוסכמות מדעיות.',
        '4. רשימת מילים מסופקות [?] עם תבנית בלבול מוכנה ל-disambiguate_word.py (למשל ו[בכ]ת[דר]).',
      ]
        .filter(Boolean)
        .join('\n');

      const systemInstruction = [
        'You are an academic Hebrew and Judeo-Arabic paleographer. Follow strict diplomatic transcription rules: never hallucinate blurred text from printed editions; mark every doubtful reading with [?]. Respond strictly in Hebrew JSON matching the schema.',
        traditionGuide
          ? `\nReference paleography guide (${traditionGuide.name}):\n${traditionGuide.excerpt}`
          : '',
      ]
        .filter(Boolean)
        .join('\n');

      const inputParts: Array<{ type: 'image'; mime_type: string; data: string } | { type: 'text'; text: string }> =
        enhanced
          ? [
              ...stripImages.map((s) => ({
                type: 'image' as const,
                mime_type: s.mime,
                data: s.data,
              })),
              { type: 'text' as const, text: prompt },
            ]
          : [
              { type: 'image' as const, mime_type: safeMime, data: rawBase64 },
              { type: 'text' as const, text: prompt },
            ];

      const interaction = await ai.interactions.create({
        model: 'gemini-helium',
        store: false,
        system_instruction: systemInstruction,
        input: inputParts,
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
          enhanced,
          stripsUsed: stripImages.length,
          inkMode: safeInkMode,
          traditionGuide: traditionGuide?.name ?? null,
          hasCatchword,
        },
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'שגיאה בקריאה ל-Gemini API.';
      res.status(500).json({ error: msg });
    } finally {
      await fs.rm(tmpDir, { recursive: true, force: true });
    }
  });

  // Mount Vite in dev or serve static dist/ in production
  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const port = Number(process.env.PORT || 3000);
  app.listen(port, '0.0.0.0', () => {
    console.log(`Academic Hebrew Scholar v3.5 Studio listening on http://0.0.0.0:${port}`);
  });
}

createServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
