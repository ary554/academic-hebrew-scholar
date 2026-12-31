# Academic Hebrew Scholar (Unified v5.1) — מעבדת פלאוגרפיה, מחקר אקדמי והוצאה לאור

ריפוזיטורי מאוחד זה משלב בין **מערכת הכישורים המלאה ל-Antigravity Remote Agents** (`.agents/skills/` + `AGENTS.md`) לבין **מעבדת הפלאוגרפיה הוויזואלית (Web Studio)** על בסיס מקור אמת יחיד (Single Source of Truth).

## מבנה המאגר המאוחד

- `AGENTS.md` — כללי המחקר, היושרה המחקרית ונוהלי העבודה הראשיים.
- `.agents/skills/manuscripts-genizah/` — **מנוע קריאת כתבי היד המלא (`v5.1` — מכויל אמפירית על 18 דפים נקיים / 760 שורות):**
  - **עיבוד תמונה והורדה:** `enhance_manuscript.py` (מצב `bled` לדיו מרוחה ללא Sauvola, הפרדת ערוצי PCA, חיתוך גוש טקסט ושומר דף `catchword.png`, תקריב 4-פאנלים `word_quad_3x.png`), `fetch_iiif.py` (OPenn `master/` + IIIF v2/v3 + התרעת `<2500px`).
  - **HTR וניתוב v5.1 (`run_htr.py`):** ניתוב אוטומטי מבוסס-מדידה ל-`MiDRASH_Gen_01` (ראשי) + `rediscover_codex_biblia_ft` (משני) + `BiblIA_01` (זקיף) על סגמנטציית `BiblIA_main_seg` (`99.54%` F1) או `sofer-mahir` בצורת הדף, כולל רישום וניתוב אוטומטי ל-`Ashkenazi_SemiCursive_v51.mlmodel` ותמיכת `ketos train` ב-Kraken 7.3 (`-f path --base-dir R --resize union`).
  - **קונצנזוס א-סימטרי, Vision סלקטיבי ו-4 שכבות אשכנז:** `selective_adjudicate.py` (נירמול RTL של עמודות וזיהוי היסט תחום), `vision_adjudicate.py` + `vision_bridge.mjs` (הכרעת Gemini Vision ממוקדת עם מגני היסט/עריכה חדשה תלויי-דרגת-מודל וייצוא `ketos`), `ashkenazi_pipeline.py` (חילוץ פערי דיו, עוגן סופר אוטומטי, בניית מאגר `ketos` ותוכנית אימון שכבה 4), `evaluate_pipeline.py` (`B=1000` Bootstrap CI ואימות אפס זיהום).
  - **ערבית-יהודית, קיצורים ואפארט:** `edition_witness.py`, `disambiguate_word.py` + `judeo_arabic_lexicon.json`, `expand_abbreviations.py`, `scribe_anchor.py`, `triage_manuscript.py`, `verify_htr_consensus.py` ו-`collate_witnesses.py` (אפארט, סטמה, `book-json` ו-TEI-XML P5).
  - **12 מדריכי פלאוגרפיה ומאגרים:** `references/script-identification.md`, 8 מדריכי מסורות ב-`references/scripts/`, `paleography-and-judeo-arabic.md`, `rashi-laazim-method.md`, `databases-and-shelfmarks.md`.
- `.agents/skills/hebrew-translation/` — תרגום מדעי, פילולוגי, תורני וספרותי + `restore_citations.py`.
- `.agents/skills/textual-criticism-and-sources/` — ביקורת הנוסח, בירור סוגיות וחיפוש מאגרים (`search_sources.py`).
- `.agents/skills/book-design-edition/` — עריכה, מפתוח ועימוד ספרים מלא (`XeLaTeX`, `Typst`, Word `.docx`, תג, HTML/PDF).
- `.agents/skills/academic-review/` — ביקורת ספרים, שיפוט עמיתים ואימות מראי מקום.
- `notebooks/hebrew_manuscript_gpu_htr.ipynb` — מחברת Google Colab T4 GPU (`v5.1`) להרצת Kraken 7.3, `biblia-main` ואימון `ketos` / `Ashkenazi_SemiCursive_v51`.
- `server.ts` + `src/` — **מעבדת הפלאוגרפיה האינטראקטיבית (React + Express + Gemini + Firebase)** המפעילה ישירות את הסקריפטים ב-`.agents/skills/manuscripts-genizah/` ונקודות `/api/v5/*`.
- `tests/test_eval_v5_*.py` + `tests/test_manuscripts_v3_3.py` + `.github/workflows/ci.yml` — **103 בדיקות יחידה ורגרסיה** + אימות מניפסט ו-CI אוטומטי.

## הפעלת מעבדת ה-Web מקומית

```bash
npm install
cp .env.example .env   # הגדר GEMINI_API_KEY
npm run dev
```

## הרצת בדיקות (Python CI)

```bash
python3 -m unittest discover -s tests -p "test_eval_v5_*.py" -v
python3 -m unittest discover -s tests -p "test_manuscripts_v3_3.py" -v
```

## חיבור ב-Antigravity Remote Agents

1. פתח את https://antigravity.google.com (או Antigravity במצב **Remote**).
2. צור פרויקט חדש ← **Resources** ← **+ Add Resource** ← **GitHub** ← בחר ב-`ary554/academic-hebrew-scholar`.
3. בכל שיחה חדשה בפרויקט, `AGENTS.md` וכל 5 ה-Skills המאוחדים ייטענו אוטומטית.
