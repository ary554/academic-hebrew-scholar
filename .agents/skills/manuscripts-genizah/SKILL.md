---
name: manuscripts-genizah
description: >
  Read, transcribe, paleographically classify, enhance, and collate medieval and
  early-modern Hebrew, Aramaic, Judeo-Arabic, Yiddish, or Ladino manuscripts
  across all script traditions — Ashkenazi, Italian, Sephardi/Provençal,
  Byzantine/Romaniote, Maghrebi, Yemenite, Oriental/Persian/Karaite, Yiddish
  Mashait, Ladino Solitreo, and Cairo Genizah fragments — using RGB PCA &
  bled-ink separation, OPenn/IIIF full-resolution fetching, Kraken/Sofer-Mahir
  auto-routed HTR (including MiDRASH Geniza for Judeo-Arabic), Arabic-to-Judeo-Arabic
  scientific edition witness alignment, Judeo-Arabic lexicon disambiguation,
  accuracy-first triage, active-learning ketos fine-tuning, and scribe anchors.
---

# קריאת כתבי יד עתיקים מכל המסורות, ערבית-יהודית, גניזה ומחקר במאגרים (v5.1)

כישור זה מספק מתודולוגיה פלאוגרפית וקודיקולוגית מלאה לכל מסורות הכתב העברי — **אשכנזי, איטלקי, ספרדי ופרובנסלי (כולל סוליטריאו), ביזנטי, מגרבי ("מעאלק"), תימני, מזרחי/פרסי/קראי (ערבית-יהודית), משקט ביידיש וגניזת קהיר** — כולל כתבי יד קשים במיוחד (נייר עם דיו מרוחה/ספוגה, דהויים, מוכתמים, פלימפססט, צנזורה, צורת הדף וקודקסים ארוכים של 100+ דפים).

> **עיקרון-על של v5.1:** כל כלי או האצה נועדו **להגביה דיוק** — לעולם לא מדלגים על אימות עין בשורות קשות ולעולם לא מעתיקים מילה מטושטשת מהזיכרון או ממהדורה מדעית בלי אימות אות-אחר-אות מול הסריקה.
> **הערת פרטיות לכתבי יד שלא פורסמו:** במסלול החינמי של Gemini API, נתוני הבקשות עשויים לשמש את גוגל לשיפור מוצרים. בצילומי מאגרים ציבוריים (כתיב, OPenn / הספרייה הבריטית, CUDL, בודליאנה, DigiVatLib, Gallica) אין מגבלה; לצילומים פרטיים שטרם פורסמו השתמש במפתח API בתשלום או ב-Kraken + `ketos` מקומי (`run_htr.py`).

---

## 1. נוהל חובה לפענוח תמונת כתב יד (6 שלבים — v5.1)

### שלב 0: הורדה ברזולוציה מלאה ובדיקת איכות סריקה (`fetch_iiif.py` — חובה לפני קריאה!)

**לעולם אל תעבוד על גרסת רשת מוקטנת (`data/web/*_web.jpg` ברוחב ~1350 פיקסלים) כשקיים מקור מלא (`data/master/*.tif` ברוחב ~4500+ פיקסלים)!**
- כל כתבי היד העבריים והקראיים של הספרייה הבריטית (כגון קיצורי *כתאב אלאנואר* של אלקרקסאני) זמינים ב-**OPenn** ברזולוציה מלאה (`master/` ≈ פי 3.4 יותר פיקסלים בכל מימד מ-`web/`).
- `fetch_iiif.py` מזהה אוטומטית כתובות OPenn (`openn.library.upenn.edu`), משדרג אוטומטית קישורי `web/` ל-`master/`, מוריד IIIF ב-`--width full`, ומתריע ב-`LOW-RES WARNING` על כל תמונה הקטנה מ-**2500 פיקסלים**:

```bash
# בדיקה והורדה מ-OPenn (מעדיף אוטומטית master/ מלא על פני web/)
python3 "<SKILL_DIR>/scripts/fetch_iiif.py" inspect --manifest "https://openn.library.upenn.edu/Data/.../data/..._TEI.xml"
python3 "<SKILL_DIR>/scripts/fetch_iiif.py" download --manifest "https://openn.library.upenn.edu/Data/.../data/web/..._web.jpg" --out-dir "<OUT_DIR>" --pages 1-10

# בדיקה והורדה ממניפסט IIIF v2/v3 (ברירת מחדל: --width full)
python3 "<SKILL_DIR>/scripts/fetch_iiif.py" inspect --manifest "<IIIF_MANIFEST_URL>"
python3 "<SKILL_DIR>/scripts/fetch_iiif.py" download --manifest "<IIIF_MANIFEST_URL>" --out-dir "<OUT_DIR>" --pages 1-10

# בדיקת רזולוציה של תמונה שכבר צורפה (מתריע אם < 2500px)
python3 "<SKILL_DIR>/scripts/fetch_iiif.py" check-res --image "<PATH_TO_IMAGE>"
```

### שלב 1: השבחת התמונה, טיפול בדיו מרוחה, זיהוי גוש טקסט ושומר דף (`enhance_manuscript.py` v3.5)

**אל תנסה לקרוא דף צפוף מתמונה מוקטנת אחת.** הרץ בתוך הסנדבוקס (אם `PIL` חסר בלינוקס, הרץ תחילה `bash <SKILL_DIR>/scripts/setup_imaging_linux.sh`):

```bash
# ברירת מחדל לקלף / דיו חדה:
python3 "<SKILL_DIR>/scripts/enhance_manuscript.py" \
  --input "<PATH_TO_IMAGE>" \
  --out-dir "<SCRATCH_DIR>/ms_prep" \
  --deskew --lines --columns auto --ink-mode auto --bleed-through --seam-lines

# חובה לכתבי יד על נייר עם דיו מרוחה/ספוגה (למשל כתבי יד קראיים/מזרחיים):
python3 "<SKILL_DIR>/scripts/enhance_manuscript.py" \
  --input "<PATH_TO_IMAGE>" \
  --out-dir "<SCRATCH_DIR>/ms_prep" \
  --deskew --lines --ink-mode bled --pca --channels --seam-lines
```

- **שדרוגי v3.5 לכתבי יד קשים במיוחד:**
  - `--ink-mode bled` (או `--no-binarize`) — **בלי בינאריזציית Sauvola בדיו מרוחה!** Sauvola הופך את הילת הדיו שנספגה בנייר לכתמים שחורים ומחבר אותיות. מצב `bled` מדלג על Sauvola, משווה את כל ערוצי RGB + PCA, בוחר את הערוץ החד ביותר (`03_best_bled_channel.png`) ומציג אותו גם בלוח 4 של `word_quad_3x.png`.
  - **זיהוי גוש הטקסט לפני חיתוך שורות (`--trim-borders` פעיל אוטומטית עם `--lines`):** מסיר פסי רקע שחורים של המצלמה, פסי כיתוב ספרייה (כגון פס שחור עם כיתוב לבן בראש צילומי BL/OPenn) ושולי כריכה לפני סגמנטציה; מסנן פסים כהים אחידים לפי מעברי קווים אופקיים; מרחיב שוליים עליון/תחתון בכל שורה (`--line-pad-ratio 0.38`) כדי שקווי **ל'** ואותיות סופיות (`ך/ן/ף/ץ/ק`) לא ייחתכו; ושומר **מילת שמירה (`catchword.png`)** מתחת לשורה האחרונה (כגון `"עלי"`).
  - `--pca` — הפרדת ערוצים ב-PCA על מרחב RGB (`channels/pca_pc1_parchment.png`, `pca_pc2_primary_ink.png`, `pca_pc3_undertext_faded.png`) לפלימפססט, כתמי מים ודיו צנזורה.
  - `--clahe` — איזון ניגודיות מקומי מבוסס אריחים לכתמי רטיבות ותאורה לא-אחידה.
  - `--binarize` / `--sauvola` — בינאריזציית Sauvola מקומית (`06_binarized.png` — לקלף חד בלבד; אל תפעיל בדיו מרוחה).
  - `--ink-mode black|brown|red|faded|bled` (`red` → `04_red_ink.png` לרובריקות; `faded` מפעיל CLAHE + PCA; `bled` מדלג על בינאריזציה).
  - `--bleed-through`, `--channels`, `--margins [--margin-pct 16]`, `--seam-lines`, `--word-quad "X,Y,W,H"`, `--crop-boxes "<TRIAGE_TARGETS.json>"`, `--input-dir <DIR> --jobs 4`.
  - התרעה אוטומטית `WARNING [LOW-RES]` אם התמונה קטנה מ-2500 פיקסלים.

- קרא תחילה את `07_lines_overview.png` (ודא שאין פסי כיתוב/כריכה בשורות ושה-`CW` הירוק לוכד את מילת השמירה), ואז קרא את רצועות השורות ב-`line_groups/` (או `lines/`).

### שלב 1ב: ניתוב אוטומטי מכויל אמפירית (v5.1) + סגמנטציית `biblia-main` / `sofer-mahir` והסלמה סלקטיבית (`run_htr.py` + `selective_adjudicate.py`)

**ממצאי תחרות המנועים הנקייה (שלב ב׳ — 18 דפים נקיים, 760 שורות, 0 זיהום):**
- **זיהוי HTR (`--model auto`):** המודל **`geniza` (`MiDRASH_Gen_01.mlmodel`, Zenodo `17931017`, ללא בינאריזציה)** ניצח בכל 4 מסורות הכתב (`6.10%` CER כללי: `3.60%` ספרדי, `3.78%` מזרחי/תימני, `6.38%` איטלקי, `11.52%` אשכנזי), והביס פי 2.1–2.5 את מודלי המסורות הישנים מ-2021 (`Ashkenazi_01`, `Sephardi_01`, `Italian_01`) גם במסורת הבית שלהם. לכן ב-v5.1 `--model auto` מנתב את **כל המסורות** אל `geniza`, ומצמיד כשותף קונצנזוס משני את **`rediscover-codex` (`hebrew_codex_biblia_ft.mlmodel`, #2 בכל המסורות — `8.19%` CER)**.
- **סגמנטציה (`--seg-model auto`):** המודל **`biblia-main` (`BiblIA_main_seg`)** ניצח ב-Stage 2A עם **Text Line F1 של `99.54%`** וסדר קריאה **`τ = 0.998`** (16/18 דפים בהתאמה מדויקת), ולכן הוא ברירת המחדל; לדפי צורת הדף עם גלוסות שוליים יש להעביר `--has-margins` (מנתב ל-`sofer-mahir`), ו-`enhance_manuscript.py` משמש כ-Fallback (`τ = 1.000`).
- **שער הסלמה סלקטיבי — ברירת המחדל (`selective_adjudicate.py`, פרופיל `stage3_high_recall`):** טקסט מקונצנזוס Top-2 (`5.28%` CER מול טיוטה) + זקיף שלישי א-סימטרי (`BiblIA_01` לדגלול בלבד, ללא שינוי טקסט) + שומרי זוגות בלבול ומילים מחוברות. בשלב 3 (`stage3_high_recall`, מול טיוטה `draft_agent_gt`) התקבלו **`0.94%` שגיאות שקטות ו-`88.2%` כיסוי סימון (`Flag Recall`)**, בעוד שבניסוי שכתוב אוטומטי של Vision (שלב 4 עם `gemini-helium`) השגיאות השקטות **עלו ל-`1.60%`**, כיסוי הסימון **ירד ל-`65.0%`**, ונרשמו **`135` עריכות מומצאות (`vision_novel_edit`)**.
- **כלל ברזל למודל ראייה (סעיפים 6ב ו-6ג — `witness_flag_only=True`):** מודל ראייה (Gemini Vision או מתאם VLM אחר) משמש **כעד שמסמן ומציע בלבד (`vision_proposal`)**. **אסור לו לנקות סימון קיים או לשנות אות בטקסט הדיפלומטי בלי אישור מפורש של החוקר.**
- **פילוח שקוף לפי מסורת (נמדד מול טיוטה `draft_agent_gt` טרם אימות חוקר — בניסוי השכתוב האוטומטי שנאסר כברירת מחדל):**

| מסורת כתב | ז'אנר בסט הנוכחי | CER (מול טיוטה) | שגיאות שקטות (מול טיוטה) | הערה מתודולוגית |
| :--- | :--- | :---: | :---: | :--- |
| **אשכנזי** | מקרא + פירוש רש"י רהוט-למחצה | `10.1%` | `3.8%` | מדגים מדוע שכתוב Vision אוטומטי אסור; נדרש `stage3_high_recall` + אימון `ketos` |
| **איטלקי** | מקרא ותהילים | `3.4%` | `1.4%` | חורג מיעד `0.3%` שגיאות שקטות בשכתוב אוטומטי |
| **מזרחי / תימני** | מקרא + תרגום + מדרש | `3.4%` | `2.1%` | חורג מיעד `0.3%` שגיאות שקטות בשכתוב אוטומטי |
| **ספרדי** | **מקרא בלבד** (הטיה חריפה!) | `0.14%` | `0.05%` | **אינו מייצג טקסט רבני, גניזה או כתיבה רהוטה** (מודל שפה מכיר מקרא בעל פה) |

```bash
# בדיקת תוכנית הניתוב המלאה v5.1 למסורת ושפה (ברירת מחדל: stage3_high_recall + witness_flag_only)
python3 "<SKILL_DIR>/scripts/run_htr.py" route-model --tradition ashkenazi --language hebrew

# דף בודד עם ניתוב אוטומטי v5.1 (MiDRASH_Gen_01 + biblia-main; הוסף --has-margins לצורת הדף)
python3 "<SKILL_DIR>/scripts/run_htr.py" transcribe \
  --input "<PATH_TO_IMAGE>" --model auto --seg-model auto --tradition oriental-karaite --language judeo-arabic \
  --out-dir "<SCRATCH_DIR>/htr_out"

# קונטרס / ספר שלם (טעינת מודל פעם אחת — מהיר פי 4–5 בדיוק זהה!)
python3 "<SKILL_DIR>/scripts/run_htr.py" batch-transcribe \
  --input-dir "<FOLIOS_DIR>" --model auto --seg-model auto --tradition sephardi --language hebrew \
  --out-dir "<SCRATCH_DIR>/htr_out"

# בניית רשימת מטרות הסלמה סלקטיביות (פרופיל ברירת המחדל: stage3_high_recall)
python3 "<SKILL_DIR>/scripts/selective_adjudicate.py" select-targets \
  --primary "<SCRATCH_DIR>/htr_midrash.json" --secondary "<SCRATCH_DIR>/htr_rediscover.json" \
  --sentinel "<SCRATCH_DIR>/htr_biblia.json" --tradition sephardi --profile stage3_high_recall \
  --out "<SCRATCH_DIR>/vision_escalation_targets.json"

# שלב ד׳ (v5.1 — עד מסמן בלבד! witness_flag_only=True כברירת מחדל):
# מודל הראייה מוסיף סימונים והצעה ב-vision_proposal בלבד; לעולם אינו משנה אות ואינו מנקה סימון ללא אישור חוקר.
python3 "<SKILL_DIR>/scripts/vision_adjudicate.py" benchmark-stage4 \
  --profile stage3_high_recall --model gemini-helium --evaluate-only \
  --out-json "benchmarks/results/stage4_results.json"

python3 "<SKILL_DIR>/scripts/vision_adjudicate.py" export-ketos-pack \
  --stage4-folio-json "<SCRATCH_DIR>/vision_folio.json" --out-dir "<SCRATCH_DIR>/ketos_pack"

# תיקון 4-שכבתי ייעודי לכתבי יד אשכנזיים (מרובע ורהוט-למחצה — v5.1):
# שכבה 1: נירמול RTL של עמודות (פותרת 3/3 שורות מוחמצות ב-BSB Cod. hebr. 5 -> 0/760) + חילוץ פערי דיו.
# שכבה 2: עוגן סופר חזותי אוטומטי (auto_scribe_anchor.jpg) + קריאת דיו-תחילה (למודל Gemini 4 מלא בלבד).
# שכבה 3: חיתוך זוגות .png + .gt.txt עם אוגמנטציה פלאוגרפית ואימון ketos (Kraken 7.3: -f path --base-dir R --resize union).
# שכבה 4: מודל בסיס ייעודי Ashkenazi_SemiCursive_v51.mlmodel (מזוהה אוטומטית ב-run_htr.py כאשר קיים מקומית).
python3 "<SKILL_DIR>/scripts/ashkenazi_pipeline.py" rescue-lines --folio-id bsb-cod-hebr-5-1-72r
python3 "<SKILL_DIR>/scripts/ashkenazi_pipeline.py" prepare-ketos-dataset \
  --folio-json "<SCRATCH_DIR>/vision_folio.json" --image "<FOLIO_FULL.jpg>" --out-dir "<SCRATCH_DIR>/ketos_ashk"
python3 "<SKILL_DIR>/scripts/ashkenazi_pipeline.py" train-ashkenazi-model \
  --dataset-dir "<SCRATCH_DIR>/ketos_ashk" --device cuda:0 --epochs 25

# הצמדת גלוסות שוליים ותיקונים בין-שורתיים לשורת הטקסט העיקרי מקובץ ALTO-XML
python3 "<SKILL_DIR>/scripts/run_htr.py" align-glosses --alto "<FOLIO_HTR.alto.xml>" --output "<READING_ORDER.md>"
```

> **הערת רישיון (`CC-BY-NC-SA-4.0`):** המודלים `geniza` (`MiDRASH_Gen_01.mlmodel`, Zenodo `10.5281/zenodo.17931017`), `rediscover-codex` (`hebrew_codex_biblia_ft.mlmodel`), ומודלי הסגמנטציה של `dstoekl/sofer_mahir` (`sofer-mahir`, `biblia-main`) מופצים ברישיון **לא-מסחרי (`CC-BY-NC-SA-4.0`)** למחקר אקדמי.

### שלב 1ג: טריאז' דיוק-תחילה וחיתוך תקריבים אוטומטי (`triage_manuscript.py`)

```bash
python3 "<SKILL_DIR>/scripts/triage_manuscript.py" triage \
  --htr "<SCRATCH_DIR>/htr_out/<FOLIO>_htr_lines.json" \
  --stage pre-finetune \
  --targets-out "<SCRATCH_DIR>/word_quad_targets.json"

python3 "<SKILL_DIR>/scripts/enhance_manuscript.py" \
  --input "<PATH_TO_IMAGE>" --out-dir "<SCRATCH_DIR>/ms_prep" \
  --crop-boxes "<SCRATCH_DIR>/word_quad_targets.json" --ink-mode bled
```

### שלב 1ד: השוואה למהדורה מדעית קיימת כעד השוואה (`edition_witness.py` — חדש ב-v3.5)

כאשר לחיבור יש מהדורה מדעית — כולל מהדורה ב**אותיות ערביות** (כגון מהדורת ליאון נמוי ל*כתאב אלאנואר* של אלקרקסאני, או מהדורות רס"ג, רמב"ם, אבן ג'נאח) — תעתק אותה לאותיות עבריות (בשיטת יהושע בלאו) והפק מועמדי עד-השוואה לכל שורה, גם בקיצורים (*מוכתצר*):

```bash
# תעתוק מהדורה מכתב ערבי לערבית-יהודית באותיות עבריות
python3 "<SKILL_DIR>/scripts/edition_witness.py" transliterate \
  --input "<NEMOY_ARABIC.txt>" --output "<NEMOY_JUDEO_ARABIC.txt>"

# יישור טיוטת שורות (HTR JSON או טיוטת Vision) מול המהדורה המדעית (עמיד לדילוגים בקיצורים!)
python3 "<SKILL_DIR>/scripts/edition_witness.py" align \
  --edition "<NEMOY_ARABIC.txt>" --draft "<SCRATCH_DIR>/htr_out/<FOLIO>_htr_lines.json" \
  --output "<SCRATCH_DIR>/edition_witness_report.md"
```

> **כלל ברזל של יושרה מחקרית:** פלט `edition_witness.py` הוא **עד השוואה בלבד**! בקיצורים ובכתבי יד יש חילופי נוסח, השמטות וכתיב ייחודי לסופר — **חובה לאמת כל אות ומילה ויזואלית מול הסריקה** (ובמילים קשות מול `word_quad_3x.png`).

### שלב 2: זיהוי מסורת הכתב וקריאת המדריך הייעודי

1. הפעל את עץ ההחלטה ב-[script-identification.md](./references/script-identification.md) ודווח על רמת הביטחון.
2. קרא את מדריך המסורת המתאימה ב-`references/scripts/` (`ashkenazi`, `italian`, `sephardi-provencal`, `byzantine-romaniote`, `maghrebi`, `yemenite`, `persian-and-karaite`, `yiddish-mashait`), וכן `paleography-and-judeo-arabic.md` או `rashi-laazim-method.md` לפי הצורך.

### שלב 3: קריאה מקבילית, עוגן סופר, אימות כפול, פתיחת עמימות בערבית-יהודית ואימון `ketos`

1. **פרוטוקול קריאה מקבילית (לדפים ארוכים ולמניעת עייפות/דילוגים):**
   - בדף של 25+ שורות, קרא את רצועות `line_groups/` (5–6 שורות בקבוצה) במקביל או בשני מעברים עצמאיים; בעמודים קשים במיוחד הפעל קריאה צולבת של שני תתי-סוכנים על רצועות חופפות וסמן כל פער ב-`[?]` לבדיקה בתקריב `word_quad_3x.png`.

2. **עוגן סופר חזותי — שורות + זוגות אותיות מבלבלות (`scribe_anchor.py`):**
   ```bash
   python3 "<SKILL_DIR>/scripts/scribe_anchor.py" add --dir "<ANCHOR_DIR>" \
     --image "<LINE_PNG>" --text "<VERIFIED_TEXT>" --folio "1r" --line 4 --tradition oriental-karaite
   python3 "<SKILL_DIR>/scripts/scribe_anchor.py" add-glyph --dir "<ANCHOR_DIR>" \
     --image "<GLYPH_PNG>" --letter "ב" --anchor-word "באב" --folio "1r" --line 4
   python3 "<SKILL_DIR>/scripts/scribe_anchor.py" refine --dir "<ANCHOR_DIR>"
   python3 "<SKILL_DIR>/scripts/scribe_anchor.py" prune --dir "<ANCHOR_DIR>" --max-lines 8
   ```
   טען את `scribe_anchor.png` ואת `confusion_pairs.png` בכל דף חדש של אותו סופר.

3. **הצלבת `HTR ↔ Vision` מודעת-זוגות-בלבול (`verify_htr_consensus.py`):**
   ```bash
   python3 "<SKILL_DIR>/scripts/verify_htr_consensus.py" compare \
     --htr "<HTR_LINES_JSON>" --vision "<DIPLOMATIC_MD>" --stage pre-finetune
   ```

4. **כוונון-עדין ליד הסופר בקודקס ארוך (למשל 110 דפים של *כתאב אלאנואר*):**
   אחרי ~40 שורות מאומתות היטב (ניתן להיעזר ב-`edition_witness.py` + בדיקת עין מלאה + `select-active-gt` לכיסוי 27 האותיות), אמן את מודל הבסיס (`geniza` לערבית-יהודית/מזרחי/קראי, או `ashkenazi`/`sephardi`/`italian`) על יד הסופר הספציפית, והרץ `batch-transcribe` על שאר 100+ הדפים:
   ```bash
   python3 "<SKILL_DIR>/scripts/triage_manuscript.py" select-active-gt --inputs "<SCRATCH_DIR>/htr_out" --count 40
   python3 "<SKILL_DIR>/scripts/verify_htr_consensus.py" export-ketos-gt \
     --vision "<VERIFIED_MD>" --lines-dir "<PREP_DIR>/lines" --out-dir "<GT_DIR>" --folio "1r"
   python3 "<SKILL_DIR>/scripts/run_htr.py" finetune \
     --gt-dir "<GT_DIR>" --base-model geniza --out-prefix "<MODELS_DIR>/scribe_qirqisani_v1"
   ```
   לאחר האימון עבור ל-`--stage post-finetune` ב-`verify_htr_consensus.py` וב-`triage_manuscript.py`.

5. **פתיחת עמימות פלאוגרפית — עברית, ארמית וערבית-יהודית (`disambiguate_word.py` v3.5):**
   כולל מילון ערבית-יהודית מובנה (`references/judeo_arabic_lexicon.json`), פירוק תחיליות (`ו/ב/כ/ל/פ` + `אל`), טבלת בלבולי אותיות לכתב מזרחי/קראי (`oriental-karaite`), והשוואה לקובץ מהדורה מדעית (`--edition-file`, גם בערבית!):
   ```bash
   # ערבית-יהודית / כתב קראי מזרחי (עם מילון ערבית-יהודית + מהדורת נמוי בערבית):
   python3 "<SKILL_DIR>/scripts/disambiguate_word.py" \
     --word "ואלבתאב" --tradition oriental-karaite --language judeo-arabic \
     --edition-file "<NEMOY_ARABIC.txt>" --context-dir "<DRAFTS_DIR>"

   # עברית/ארמית (אשכנזי/ספרדי/איטלקי):
   python3 "<SKILL_DIR>/scripts/disambiguate_word.py" \
     --pattern "ו[בכ]ת[דר]" --tradition ashkenazi-cursive --language hebrew --context-dir "<DRAFTS_DIR>"
   ```
   אמת כל מועמד בעין מול `word_quad_3x.png` ו-`confusion_pairs.png`.

### שלב 4: פתיחת קיצורים וראשי תיבות (`expand_abbreviations.py`)

```bash
python3 "<SKILL_DIR>/scripts/expand_abbreviations.py" --input "<TRANSCRIPTION.txt>" --tradition ashkenazi
```

### שלב 5: הפקת הפלט המדעי ב-4 שכבות

1. **תעודת זהות קודיקולוגית ופלאוגרפית** (כולל רמת ביטחון, מסורת, רזולוציית סריקה, אזורי דף וזיהוי חילופי ידיים).
2. **תעתוק דיפלומטי שורה-אחר-שורה** (`[...]`, `[מילה]`, `מילה[?]`, `<מילה>`, `{מילה}`, מילת שמירה `[שומר דף: ...]` וגלוסות שוליים מוצמדות).
3. **נוסח ערוך, פתיחת קיצורים ותרגום לעברית** (לערבית-יהודית, ארמית, יידיש, לאדינו, פרסית-יהודית).
4. **הערות פילולוגיות, זיהוי מקורות והשוואת נוסח** (כולל חילופי נוסח מול מהדורה מדעית אם הופעלה).

### שלב 6: השוואת עדי נוסח, אפארט אוטומטי וטיוטת סטמה (`collate_witnesses.py`)

```bash
python3 "<SKILL_DIR>/scripts/collate_witnesses.py" --input "<WITNESSES.json>" --ignore-orthography --stemma --output "<APPARATUS.md>"
python3 "<SKILL_DIR>/scripts/collate_witnesses.py" --input "<WITNESSES.json>" --ignore-orthography --apparatus-style positive --format tei --output "<APPARATUS.xml>"
```

---

## 2. עבודה על כתבי יד מרובי דפים (Codex Workflow) וגילוי חילופי סופרים

בקודקס של 50–200 דפים:
1. הורד קבוצות של 10–20 דפים ברזולוציה מלאה (`fetch_iiif.py download --pages 1-20` מ-OPenn או IIIF), עבד במקביל (`enhance_manuscript.py --input-dir ... --jobs 4`, עם `--ink-mode bled` לנייר עם דיו מרוחה), והרץ `run_htr.py batch-transcribe --model auto`.
2. אמת ~40 שורות נבחרות (בסיוע `select-active-gt` ו-`edition_witness.py` אם יש מהדורה), אמן מודל `ketos` על יד הסופר, והרץ מחדש `batch-transcribe` על כל הקודקס.
3. הרץ **גלאי חילופי ידיים (`detect-hand-shifts`)** כדי לזהות דף שבו מתחלף סופר (יד ב'):
   ```bash
   python3 "<SKILL_DIR>/scripts/triage_manuscript.py" detect-hand-shifts --inputs "<SCRATCH_DIR>/htr_out"
   ```
   כאשר מזוהה `probable-hand-shift`, פתח תיקיית `scribe_anchor` נפרדת ואמן מודל `ketos` נפרד ליד ב'.
4. שמור טיוטה מצטברת של מילון שמות, מונחים וקיצורים ייחודיים של הסופר בתיקיית `<DRAFTS_DIR>` והזן אותה כ-`--context-dir` ל-`disambiguate_word.py`.

---

## 3. חיפוש והורדה ממאגרים בין-לאומיים (OPenn + IIIF + חלופת דפדפן לאתרים דינמיים)

- ראה [databases-and-shelfmarks.md](./references/databases-and-shelfmarks.md) לסימוני מדף תקניים מול כתיב, OPenn (הספרייה הבריטית / אוניברסיטת פנסילבניה), SfarData, FGP, דיקטה, PGP, CUDL, DigiVatLib, Gallica, Bodleian, e-codices ו-MDZ.
- **OPenn (כל כתבי היד העבריים של הספרייה הבריטית):** שלוף תמיד את קובץ `*_TEI.xml` או שדרג אוטומטית `data/web/*_web.jpg` ל-`data/master/*.tif` באמצעות `fetch_iiif.py`.
- **פנייה לדפדפן באתרים דינמיים:** מאגרים מסוימים (כגון פריטים מסוימים ב**כתיב / הספרייה הלאומית**, **FGP — מפעל הגניזה ע"ש פרידברג**, או **SfarData**) טוענים את מציג הדפים או את כתובת ה-IIIF באמצעות JavaScript / התחברות סשן ודוחים בקשות HTTP ישירות. במקרה כזה, פתח את עמוד הפריט בכלי הדפדפן של הסוכן, חלץ מתוך ה-DOM/Network את כתובת המניפסט או הורד את תמונת הרזולוציה המלאה מתוך ה-Viewer לפני הרצת `enhance_manuscript.py`.
