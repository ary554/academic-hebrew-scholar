# Diplomatic Transcription & Evaluation Conventions (`manuscripts-genizah` v5.1)

> **Status:** Normative specification for Stage 1+ ground-truth preparation, HTR evaluation, and scholar verification in `manuscripts-genizah` v5.1.
> **Core Principle:** The primary output is ALWAYS a **diplomatic, character-by-character transcription** of what appears on the manuscript page. Every character belongs to one of two states (`verified` or `flagged`). Linguistic correction, abbreviation expansion, and quotation restoration live strictly in a **separate layer** with explicit confidence scores — they NEVER mutate the diplomatic layer.

---

## 1. Unicode & Character Encoding Rules

1. **Canonical Form (`NFC`):**
   - Ground truth and canonical diplomatic outputs are stored in **Unicode NFC** (UTF-8, no BOM).
   - Models trained on **NFKD** (notably `MiDRASH_Gen_01.mlmodel`, Zenodo `17931017`) MUST be normalized via `unicodedata.normalize("NFC", text)` before alignment, while preserving combining diacritical marks explicitly listed below.
   - Bidirectional control characters (`U+200E`, `U+200F`, `U+202A`–`U+202E`, `U+2066`–`U+2069`) are stripped during evaluation comparison unless explicitly audited.

2. **Base Hebrew / Aramaic / Judeo-Arabic Letters (`U+05D0`–`U+05EA`):**
   - Preserve the scribe's exact orthography (`כתיב מלא וחסר`, `שין`/`סמך`, doubled `וו`/`יי`, defective spellings). NEVER modernize spelling.
   - **Final letters (`ך`, `ם`, `ן`, `ף`, `ץ`) are distinct graphemes** and are NEVER folded to medial forms in the diplomatic layer or primary CER.
   - **Alef-Lamed ligature (`ﭏ`, `U+FB4F`):**
     - In `strict_diplomatic` mode: preserved if present in the scribe's hand and GT.
     - In `letters` channel alignment: normalized to `אל` ONLY when comparing across models whose alphabet lacks `U+FB4F` (documented in `model_provenance.json`).
   - **Judeo-Arabic Diacritical Dots (Upper/Lower Dots for Arabic Phonemes):**
     - Canonical representation uses **Combining Dot Above (`U+0307`)** on the base consonant: `ג̇` (ج/غ), `ד̇` (ذ), `ט̇` (ظ), `כ̇` (خ), `צ̇` (ض), `ת̇` (ث), and **Hebrew Rafe (`U+05BF`)** when scribal rafe marks fricative pronunciation (`בֿ`, `פֿ`, `כֿ`) or Judeo-Arabic soft consonants per tradition.
     - In the **`letters` channel**, base consonants are scored strictly; combining Judeo-Arabic dots are scored in the **diacritics/abbreviations sub-metric** (and included in `strict_diplomatic`).
   - **Vocalization & Cantillation (`U+0591`–`U+05C7`):**
     - Unvocalized / partially vocalized manuscripts: strip `niqqud` and `te'amim` in the base `letters` channel unless the folio is explicitly tagged `vocalized: true` (e.g., Masoretic Bibles when evaluating vocalized models).

3. **Anti-Normalization Rule (Zero Copying from Known Texts):**
   - When aligning a manuscript draft against a known printed/Masoretic/Targum/Rashi/Midrash/Nemoy text, **it is strictly forbidden to copy any letter from the known text when HTR engines read differently** (e.g., normalizing manuscript `אחתם` → `אחותם`, `שלחה` → `שלוחה`, or `דיוי` → `דיי`).
   - **Every plene/defective (`כתיב מלא/חסר`) difference** between the draft, an edition witness, or any HTR engine MUST become a blind visual review item — never silently harmonized.

---

## 2. Abbreviations, Acronyms & Sacred Names

Abbreviations are **NEVER silently expanded** in the diplomatic layer. They are preserved verbatim and evaluated in their own dedicated **`abbreviations` channel**:

| Scribal Phenomenon | Canonical Diplomatic Encoding | Example |
| :--- | :--- | :--- |
| Single-letter / word-end abbreviation mark (geresh, apostrophe, overdot) | `׳` (`U+05F3`) | `וגו׳`, `אמ׳`, `ר׳` |
| Multi-letter acronym / gematria mark (gershayim, double stroke) | `״` (`U+05F4`) | `רש״י`, `שנא״`, `הקב״ה` |
| Overline / macron abbreviation bar above letters (`קיצור בקו`) | Combining overline `U+0305` (`̅`) or macron `U+0304` (`̄`) (or `[קו]`) | `ישר̅`, `הק̅ב̅ה̅` |
| Ascii `'` / `"` / curly `’` / `”` from raw HTR output | Normalized to `׳` (`U+05F3`) / `״` (`U+05F4`) ONLY in the evaluation normalizer (raw model output kept verbatim) | `אמ'` → `אמ׳` |
| Tetragrammaton / Divine Name signs (`סימן השם`: `יי`, `ייי`, `יוי`, triangular 3-yods) | Explicit tag `[שם:יי]`, `[שם:ייי]`, `[שם:יוי]`, `[שם:משולש]` (or graphic trigram `⸫`/`⟁`); un-tagged `ײ` (`U+05F2`) normalized to `יי` in `letters` if model lacks `U+05F2` | `[שם:יי]` (Vat.ebr.30), `[שם:ייי]` (Or 2211), `[שם:יוי]` (Or 1467), `[שם:משולש]` (BSB 2 98r) |

---

## 3. Diplomatic Editorial Marks (`diplomatic_marks` Channel)

To enable apples-to-apples evaluation across **BiblIA** (`Zenodo 5167263`), **MiDRASH** (`Zenodo 17931017`), **FGP**, and **PGP** transcriptions, the pipeline defines a single canonical diplomatic markup set and lossless dialect mappers. **Base `letters` CER is always measured WITHOUT these marks, and every mark is scored separately in `diplomatic_marks` (or `abbreviations`):**

| Phenomenon | Canonical Markup (`v5.1.1`) | BiblIA / Sofer Mahir Equivalent | MiDRASH Geniza Equivalent | Scoring Rule |
| :--- | :--- | :--- | :--- | :--- |
| **Next-line word anticipation (`ראשית מילה הבאה בסוף שורה`)** | `⟦אב⟧` (or `[ראשית:אב]`) | `[אב/]` / custos | `⟦אב⟧` | Scored as `ANTICIPATION` in `diplomatic_marks`; **excluded** from `letters` CER |
| **Line-filler (`מילוי שורה`)** | `~` (canonical) | `x` / `///` / `[filler]` | `[]` / linefiller tag | Scored as `LINEFILLER` in `diplomatic_marks`; **excluded** from `letters` CER |
| **Divine Name sign (`סימן השם`: `יי`, `ייי`, `יוי`, triangular)** | `[שם:יי]` / `[שם:ייי]` / `[שם:יוי]` / `[שם:משולש]` (or `⸫`/`⟁`) | `יי` / `ייי` / `יוי` / trigram | `יי` / `ייי` / `יוי` / trigram | Scored as `DIVINE_NAME:*` in `diplomatic_marks`; **excluded** from `letters` CER |
| **Fused words (`מילים מחוברות` without space)** | `‿` (`U+203F`, e.g., `בני‿ישראל`) | continuous token | continuous token | Scored as `FUSED_WORD` in `diplomatic_marks`; `‿` **excluded** from `letters` CER |
| **Interlinear addition (`תוספת בין השיטים`)** | `<אבג>` | `^אבג^` / `(אבג)` | `(אבג)` | Delimiters scored as `ADD_OPEN`/`ADD_CLOSE` in `diplomatic_marks`; inner visible letters scored in `letters` |
| **Supralinear correction (`תיקון מעל השורה`)** | `⟨אבג⟩` (`U+27E8`/`U+27E9`) or `[תיקון:אבג]` | supralinear correction | supralinear correction | Delimiters scored as `SUPRALINEAR_CORR_OPEN`/`SUPRALINEAR_CORR_CLOSE` in `diplomatic_marks`; inner visible letters scored in `letters` |
| **Overline abbreviation (`קיצור בקו`)** | `U+0305` (`̅`) / `U+0304` (`̄`) / `[קו]` | overbar | overbar | Scored in `abbreviations` (`<host>:̅`) + `ABBREV_OVERLINE` in `diplomatic_marks`; **excluded** from `letters` CER |
| **Scribal Deletion (strikethrough / erasure / cancellation dots)** | `{אבג}` | `{אבג}` / `[[אבג]]` | `[[אבג]]` | Delimiters scored as `DEL_OPEN`/`DEL_CLOSE` in `diplomatic_marks`; inner visible letters scored in `letters` |
| **Lacuna / Physical Damage / Illegible** | `[...]` (or `[...3...]` for estimated width) | `[...]` | `[...]` | Scored as `LACUNA` in `diplomatic_marks`; excluded from `letters` CER |
| **Editorial Restoration (not visible on page)** | `[אבג]` (text inside single brackets) | `[אבג]` | `[אבג]` | Excluded from visual `letters` CER (model cannot see missing ink!); preserved in edition export |
| **Uncertain / Doubtful Reading (`לא ודאי`)** | `[?]` immediately after disputed glyph/word | `?` | `?` | Scored as `UNCERTAIN` in `diplomatic_marks`; triggers automatic `flagged` state |
| **Line / Column / Section Boundary** | Newline (`\n`) per physical line; column metadata in JSON | ALTO `<TextLine>` | ALTO / line-per-row | Evaluated line-by-line (reading order verified separately) |

### 3.1 Masorah Parva, Marginal Qere & Circellus (`marginal_qere` Layer)

Masoretic Bibles (e.g., `BL Add MS 15250 f. 198r`) contain Masorah Parva circelli (`֯`) over main-column Ketiv words (such as `עשר` in L4 and `נשברה` in L7) paired with marginal Qere notes (`עשה ק`, `נשברו ק`):
- **Main-column `gt_text` (`letters` channel):** Records ONLY the **Ketiv** written in the text column (`עשר`, `נשברה`). Marginal Qere notes and Masorah circelli are **explicitly excluded** from the main-column `letters` CER so Ketiv orthography is never conflated with marginal reading instructions.
- **Dedicated `marginal_qere` layer (JSON line field):** When present and verified on the scan, marginal Qere notes and circelli are recorded in a separate per-line `marginal_qere` object (`{"qere_text": "עשה ק", "ketiv_word": "עשר", "circellus_present": true, "margin_side": "right"}`) for scholarly apparatus export and future marginalia segmentation evaluation.

---

## 4. Three-Channel Automatic Evaluation (`CER` / `WER`)

`evaluate_pipeline.py` reports **automatic CER and WER before scholar review** across three separate channels so errors in punctuation or markup NEVER hide letter errors (and vice versa):

1. **`letters` channel (`letters_cer`, `letters_wer`):**
   - Base Hebrew letters (`U+05D0`–`U+05EA`) and single spaces between words.
   - Next-line anticipation `⟦אב⟧`, line-fillers `~`, Divine Name tags `[שם:...]`, fused-word joiner `‿`, overline marks `̅`/`̄`, editorial restorations `[אבג]`, and lacunae `[...]` are stripped so the engine is evaluated strictly on base text letters; inner visible text of additions `<אבג>`, supralinear corrections `⟨אבג⟩`, and deletions `{אבג}` is retained.
2. **`abbreviations` channel (`abbrev_cer`, `abbrev_f1`):**
   - Extracts all abbreviation marks (`׳`, `״`, overline `U+0305`/`U+0304`, overdot `U+02D9`, Judeo-Arabic combining dots `U+0307`, rafe `U+05BF`) anchored to their host character/word.
3. **`diplomatic_marks` channel (`diplomatic_cer`, `diplomatic_f1`):**
   - Extracts structural diplomatic tokens (`ANTICIPATION`, `LINEFILLER`, `DIVINE_NAME:*`, `FUSED_WORD`, `ADD_OPEN`/`ADD_CLOSE`, `SUPRALINEAR_CORR_OPEN`/`SUPRALINEAR_CORR_CLOSE`, `ABBREV_OVERLINE`, `DEL_OPEN`/`DEL_CLOSE`, `LACUNA`, `UNCERTAIN`).

### 4.1 Current Stage 6d Status & Genre Stratification
- **Stage 6d (Diplomatic & Abbreviation Emission — OPEN):** Current off-the-shelf Kraken models (`MiDRASH_Gen_01`, `BiblIA_01`, `rediscover_*`) do not yet emit canonical `v5.1` diplomatic delimiters or consistent Hebrew geresh/gershayim marks; accordingly `abbreviations_f1` and `diplomatic_marks_f1` currently report `0.0%` until Stage 6d post-detection/fine-tuning is implemented.
- **Mandatory Genre Stratification (`by_genre_clean`):** Because LLMs memorize the Hebrew Bible, EVERY evaluation report MUST report `biblical` vs. `non_biblical` separately with 95% bootstrap CIs (never pooling Biblical and Non-Biblical scores without a genre breakdown).

---

## 5. Character Verification States & v5.1 Acceptance Metrics

Every character $c_i$ emitted by the pipeline carries a verification state:
- **`verified`**: High calibrated confidence AND full consensus across engines.
- **`flagged`**: Any disagreement, low confidence, uncertain mark `[?]`, or low-SNR image crop — presented to the scholar alongside its cropped image strip for explicit confirmation.

A page is marked **`approved: true`** ONLY when **zero unresolved `flagged` characters remain**.

### Primary v5.1 Metrics (Computed per Script Tradition with 95% Bootstrap CI, $B=1000$)

1. **Silent Error Rate (`silent_error_rate`) — Primary Accuracy Gate (`target ≤ 0.3%`):**
   $$\text{Silent Error Rate} = \frac{\text{Edit errors among } \texttt{verified} \text{ characters}}{\text{Total } \texttt{verified} \text{ characters}}$$
   *(Measures undetected mistakes that would silently reach the scholar without a warning.)*

2. **Flag Recall (`flag_recall`) — Safety Gate (`target ≥ 95.0%`):**
   $$\text{Flag Recall} = \frac{\text{True character errors marked } \texttt{flagged}}{\text{Total true character errors}}$$

3. **Review Burden (`review_burden_pct` & `minutes_per_page`) — Usability Gate (`target < 10.0%`, `< 10 min/page` on clear square script):**
   $$\text{Review Burden} = \frac{\text{Total } \texttt{flagged} \text{ characters}}{\text{Total predicted characters}}$$

4. **Residual Error Rate After Review (`residual_error_rate`) — Final Quality Audit (`target ≤ 0.2%`):**
   - Measured by full paleographic re-audit of a **10% random sample of approved lines** (drawn deterministically via `evaluate_pipeline.py audit-sample --rate 0.10 --seed <N>`).

---

## 6. Anti-Contamination & Split Isolation Policy

1. **Manuscript-Level Splitting (Zero Page Leakage):**
   - Train / Dev / Test splits are partitioned strictly by **`manuscript_id`** (shelfmark without folio number). Two folios of the same manuscript (e.g., `BL Or 2525 f. 62v` and `BL Or 2525 f. 72v`) MUST NEVER appear in different splits.
2. **Model Provenance Contamination Guard (`model_provenance.json`):**
   - Every model in the evaluation matrix declares its training datasets and known training manuscripts in `model_provenance.json`.
   - Any folio matching a model's training set is automatically flagged **`seen: true`** in the evaluation report and **EXCLUDED** from that model's clean average CER/WER and silent error rate.
   - Any folio from a collection with partial/unindexed training overlap (e.g., Cairo Genizah CUDL/PGP fragments vs `MiDRASH_Gen_01` or `rediscover-hebrew-genizah-nc`) is conservatively flagged **`potential_overlap`** and excluded from clean averages unless explicitly proven out-of-train.
3. **Clean Evaluation Budget:**
   - Stage 1+ clean evaluation requires **150–200 verified diplomatic lines per measured script tradition** (`ashkenazi`, `sephardi`, `italian`, `oriental_genizah_yemenite`) with zero training contamination.
