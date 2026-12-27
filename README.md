# Academic Hebrew Scholar (Unified v4.0) — מעבדת פלאוגרפיה, מחקר אקדמי והוצאה לאור

ריפוזיטורי מאוחד זה משלב בין **מערכת הכישורים המלאה ל-Antigravity Remote Agents** (`.agents/skills/` + `AGENTS.md`) לבין **מעבדת הפלאוגרפיה הוויזואלית (Web Studio)** על בסיס מקור אמת יחיד (Single Source of Truth).

## מבנה המאגר המאוחד

- `AGENTS.md` — כללי המחקר, היושרה המחקרית ונוהלי העבודה הראשיים.
- `.agents/skills/manuscripts-genizah/` — **מנוע קריאת כתבי היד המלא (v3.5+):**
  - **עיבוד תמונה והורדה:** `enhance_manuscript.py` (מצב `bled` לדיו מרוחה ללא Sauvola, הפרדת ערוצי PCA, חיתוך גוש טקסט ושומר דף `catchword.png`, תקריב 4-פאנלים `word_quad_3x.png`), `fetch_iiif.py` (OPenn `master/` + IIIF v2/v3 + התרעת `<2500px`).
  - **HTR ואימות כפול:** `run_htr.py` (Kraken + `MiDRASH_Gen_01` + `sofer-mahir` + `ketos` fine-tuning), `verify_htr_consensus.py` (הצלבת `HTR↔Vision` וזוגות בלבול), `triage_manuscript.py` (טריאז׳, Active Learning ל-27 אותיות וגלאי חילופי סופרים), `scribe_anchor.py` (עוגן סופר + `confusion_pairs.png`).
  - **ערבית-יהודית, קיצורים ואפארט:** `edition_witness.py` (תעתוק מהדורה מערבית לערבית-יהודית ויישור עמיד לקיצורים), `disambiguate_word.py` + `judeo_arabic_lexicon.json`, `expand_abbreviations.py`, ו-`collate_witnesses.py` (אפארט, סטמה, `book-json` ו-TEI-XML P5).
  - **12 מדריכי פלאוגרפיה ומאגרים:** `references/script-identification.md`, 8 מדריכי מסורות ב-`references/scripts/`, `paleography-and-judeo-arabic.md`, `rashi-laazim-method.md`, `databases-and-shelfmarks.md`.
- `.agents/skills/hebrew-translation/` — תרגום מדעי, פילולוגי, תורני וספרותי + `restore_citations.py`.
- `.agents/skills/textual-criticism-and-sources/` — ביקורת הנוסח, בירור סוגיות וחיפוש מאגרים (`search_sources.py`).
- `.agents/skills/book-design-edition/` — עריכה, מפתוח ועימוד ספרים מלא (`XeLaTeX`, `Typst`, Word `.docx`, תג, HTML/PDF).
- `.agents/skills/academic-review/` — ביקורת ספרים, שיפוט עמיתים ואימות מראי מקום.
- `server.ts` + `src/` — **מעבדת הפלאוגרפיה האינטראקטיבית (React + Express + Gemini + Firebase)** המפעילה ישירות את הסקריפטים ב-`.agents/skills/manuscripts-genizah/` כולל חיתוך רצועות שורות אוטומטי והזרקת מדריך המסורת לפני פענוח Vision.
- `tests/test_manuscripts_v3_3.py` + `.github/workflows/ci.yml` — 15 בדיקות יחידה ורגרסיה + CI אוטומטי.

## הפעלת מעבדת ה-Web מקומית

```bash
npm install
cp .env.example .env   # הגדר GEMINI_API_KEY
npm run dev
```

## הרצת בדיקות (Python CI)

```bash
python3 -m unittest discover -s tests -p "test_manuscripts_v3_3.py" -v
```

## חיבור ב-Antigravity Remote Agents

1. פתח את https://antigravity.google.com (או Antigravity במצב **Remote**).
2. צור פרויקט חדש ← **Resources** ← **+ Add Resource** ← **GitHub** ← בחר ב-`ary554/academic-hebrew-scholar`.
3. בכל שיחה חדשה בפרויקט, `AGENTS.md` וכל 5 ה-Skills המאוחדים ייטענו אוטומטית.
