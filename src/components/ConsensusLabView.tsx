import { BookOpen, Download, Play, Search } from 'lucide-react';
import { useEffect, useState } from 'react';
import type { ConsensusReport, EditionAlignResponse, TriageReport } from '../types';

const SAMPLE_HTR_JSON = JSON.stringify(
  {
    folio: '12r',
    model: 'Ashkenazi_01.mlmodel',
    seg_model: 'SoferMahirCleanFL06Eb_83_tl.mlmodel',
    detailed_lines: [
      {
        line_no: 1,
        zone: 'Main',
        text: 'אמר רבי לולא מותר כדבר',
        mean_conf: 0.75,
        words: [
          { text: 'אמר', conf: 0.94, bbox: [540, 100, 90, 34] },
          { text: 'רבי', conf: 0.91, bbox: [440, 100, 80, 34] },
          { text: 'לולא', conf: 0.35, bbox: [320, 100, 100, 34] },
          { text: 'מותר', conf: 0.91, bbox: [210, 100, 95, 34] },
          { text: 'כדבר', conf: 0.64, bbox: [95, 100, 100, 34] },
        ],
      },
      {
        line_no: 2,
        zone: 'Main',
        text: 'וכתב רשי בשם הגאונים',
        mean_conf: 0.96,
        words: [
          { text: 'וכתב', conf: 0.96, bbox: [520, 160, 105, 34] },
          { text: 'רשי', conf: 0.95, bbox: [410, 160, 90, 34] },
          { text: 'בשם', conf: 0.96, bbox: [310, 160, 85, 34] },
          { text: 'הגאונים', conf: 0.95, bbox: [150, 160, 140, 34] },
        ],
      },
      {
        line_no: 3,
        zone: 'Margin',
        text: 'עיין בתוספות פרק אלו טרפות',
        mean_conf: 0.82,
        words: [
          { text: 'עיין', conf: 0.85, bbox: [740, 158, 70, 28] },
          { text: 'בתוספות', conf: 0.81, bbox: [640, 158, 95, 28] },
          { text: 'פרק', conf: 0.84, bbox: [560, 158, 65, 28] },
          { text: 'אלו', conf: 0.79, bbox: [490, 158, 55, 28] },
          { text: 'טרפות', conf: 0.81, bbox: [390, 158, 85, 28] },
        ],
      },
    ],
  },
  null,
  2
);

const SAMPLE_VISION_MD = `1. אמר רבי יוחנן אסור בדבר
2. וכתב רש״י בשם הגאונים`;

const TRADITIONS = [
  { id: 'oriental-karaite', label: 'מזרחי / קראי (ערבית-יהודית)' },
  { id: 'ashkenazi-cursive', label: 'אשכנזי רהוט' },
  { id: 'ashkenazi', label: 'אשכנזי בינוני/מרובע' },
  { id: 'sephardi', label: 'ספרדי ופרובנסלי' },
  { id: 'solitreo', label: 'סוליטריאו (לאדינו)' },
  { id: 'italian-cursive', label: 'איטלקי רהוט' },
  { id: 'italian', label: 'איטלקי בינוני' },
  { id: 'maghrebi', label: 'מגרבי (מעאלק)' },
  { id: 'oriental', label: 'מזרחי / גניזה' },
  { id: 'yemenite', label: 'תימני' },
  { id: 'yiddish-mashait', label: 'יידיש משקט' },
];

const SAMPLE_ARABIC_EDITION =
  'قال القرقساني في كتاب الأنوار والمراقب في المقالة الأولى على وجوب النظر والقياس فإن الله تعالى أمر بالعلم والبرهان';

const SAMPLE_JA_DRAFT = `1. קאל אלקרקסאני פי בתאב[?] אלאנואר
2. פאן אללה תעאלי אמר באלעלם ואלברהאן`;

interface Props {
  initialVisionText?: string;
  initialPattern?: string;
}

export function ConsensusLabView({ initialVisionText, initialPattern }: Props) {
  const [htrInput, setHtrInput] = useState(SAMPLE_HTR_JSON);
  const [visionText, setVisionText] = useState(initialVisionText || SAMPLE_VISION_MD);
  const [stage, setStage] = useState<'pre-finetune' | 'post-finetune'>('pre-finetune');
  const [minConfidence, setMinConfidence] = useState(0.78);
  const [strictOrtho, setStrictOrtho] = useState(false);
  const [report, setReport] = useState<ConsensusReport | null>(null);
  const [runningConsensus, setRunningConsensus] = useState(false);
  const [consensusError, setConsensusError] = useState('');
  const [triageReport, setTriageReport] = useState<TriageReport | null>(null);
  const [runningTriage, setRunningTriage] = useState(false);

  // Disambiguator state
  const [pattern, setPattern] = useState(initialPattern || 'ואלבתאב');
  const [tradition, setTradition] = useState('oriental-karaite');
  const [language, setLanguage] = useState<'auto' | 'judeo-arabic' | 'hebrew'>('judeo-arabic');
  const [contextText, setContextText] = useState('קאל אלקרקסאני פי כתאב אלאנואר עלי וגוב אלקיאס');
  const [disambigResult, setDisambigResult] = useState('');
  const [runningDisambig, setRunningDisambig] = useState(false);
  const [disambigError, setDisambigError] = useState('');

  // Edition Witness (Arabic -> Judeo-Arabic) state
  const [editionInput, setEditionInput] = useState(SAMPLE_ARABIC_EDITION);
  const [editionDraft, setEditionDraft] = useState(SAMPLE_JA_DRAFT);
  const [editionDiacritics, setEditionDiacritics] = useState(false);
  const [editionResult, setEditionResult] = useState<EditionAlignResponse | null>(null);
  const [runningEdition, setRunningEdition] = useState(false);
  const [editionError, setEditionError] = useState('');

  useEffect(() => {
    if (initialVisionText) setVisionText(initialVisionText);
  }, [initialVisionText]);

  useEffect(() => {
    if (initialPattern) setPattern(initialPattern);
  }, [initialPattern]);

  const handleStageSwitch = (nextStage: 'pre-finetune' | 'post-finetune') => {
    setStage(nextStage);
    setMinConfidence(nextStage === 'pre-finetune' ? 0.78 : 0.55);
  };

  const runConsensus = async () => {
    setRunningConsensus(true);
    setConsensusError('');
    try {
      const res = await fetch('/api/v33/consensus', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          htrInput,
          visionText,
          stage,
          minConfidence,
          strictOrthography: strictOrtho,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'שגיאה בהרצת ההצלבה');
      setReport(data);
    } catch (err) {
      setConsensusError(err instanceof Error ? err.message : 'שגיאה לא ידועה');
    } finally {
      setRunningConsensus(false);
    }
  };

  const runTriage = async () => {
    setRunningTriage(true);
    setConsensusError('');
    try {
      const res = await fetch('/api/v33/triage', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ htrInput, stage }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'שגיאה בהרצת triage_manuscript.py');
      setTriageReport(data);
    } catch (err) {
      setConsensusError(err instanceof Error ? err.message : 'שגיאה לא ידועה');
    } finally {
      setRunningTriage(false);
    }
  };

  const downloadKetosGtDraft = () => {
    if (!report) return;
    const cleanLines = report.lines
      .filter((ln) => ln.ketos_ready)
      .map((ln) => `${ln.line_no}. ${ln.vision_text}`)
      .join('\n');
    const blob = new Blob([cleanLines + '\n'], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'verified_lines_for_ketos.txt';
    a.click();
    URL.revokeObjectURL(url);
  };

  const runDisambiguator = async () => {
    setRunningDisambig(true);
    setDisambigError('');
    try {
      const res = await fetch('/api/v33/disambiguate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ pattern, tradition, language, contextText, editionText: editionInput }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'שגיאה בהרצת disambiguate_word.py');
      setDisambigResult(data.markdown || '');
    } catch (err) {
      setDisambigError(err instanceof Error ? err.message : 'שגיאה לא ידועה');
    } finally {
      setRunningDisambig(false);
    }
  };

  const runEditionWitness = async () => {
    setRunningEdition(true);
    setEditionError('');
    try {
      const res = await fetch('/api/v33/edition-align', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          editionText: editionInput,
          draftText: editionDraft,
          useDiacritics: editionDiacritics,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'שגיאה בהרצת edition_witness.py');
      setEditionResult(data);
    } catch (err) {
      setEditionError(err instanceof Error ? err.message : 'שגיאה לא ידועה');
    } finally {
      setRunningEdition(false);
    }
  };

  return (
    <div className="space-y-12">
      {/* Section 1: Confidence-Gated HTR <-> Vision Consensus */}
      <section className="space-y-6">
        <div className="border-b border-[#E2DBD0] pb-6 space-y-2">
          <div className="text-xs text-[#57534E] flex flex-wrap items-center gap-2">
            <span>הרצה חיה של verify_htr_consensus.py</span>
            <span aria-hidden="true">·</span>
            <span>מקור אמת אחד ב-Python</span>
          </div>
          <h1 className="text-3xl font-serif font-medium text-[#1C1917]">
            הצלבת HTR ↔ Vision לפי רמת ביטחון וייצוא ל-ketos
          </h1>
          <p className="text-sm text-[#57534E] max-w-3xl leading-relaxed">
            במצב <span className="font-mono text-[#1C1917]">pre-finetune</span> (לפני כוונון-עדין של{' '}
            <span className="font-mono text-[#1C1917]">ketos</span> בכתב רהוט), המערכת מסננת רעשי Kraken בביטחון נמוך
            ומתריעה רק על חריגות בעלות ביטחון גבוה או שורות שנשמטו. לאחר אימון המודל לסופר עוברים ל-
            <span className="font-mono text-[#1C1917]">post-finetune</span>.
          </p>
        </div>

        {/* Controls Bar */}
        <div className="flex flex-wrap items-center justify-between gap-4 bg-[#F3EFE8] border border-[#E2DBD0] p-4">
          <div className="flex flex-wrap items-center gap-4">
            <div className="flex items-center gap-1 bg-[#E2DBD0]/60 p-1">
              <button
                type="button"
                onClick={() => handleStageSwitch('pre-finetune')}
                className={`px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                  stage === 'pre-finetune'
                    ? 'bg-[#FBF9F5] text-[#1E3A8A]'
                    : 'text-[#57534E] hover:text-[#1C1917]'
                }`}
              >
                לפני כוונון-עדין (pre-finetune)
              </button>
              <button
                type="button"
                onClick={() => handleStageSwitch('post-finetune')}
                className={`px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                  stage === 'post-finetune'
                    ? 'bg-[#FBF9F5] text-[#1E3A8A]'
                    : 'text-[#57534E] hover:text-[#1C1917]'
                }`}
              >
                אחרי כוונון לסופר (post-finetune)
              </button>
            </div>

            <label className="flex items-center gap-2.5 text-xs text-[#1C1917]">
              <span>סף ביטחון לסימון [?]:</span>
              <input
                type="range"
                min={0.3}
                max={0.95}
                step={0.01}
                value={minConfidence}
                onChange={(e) => setMinConfidence(Number(e.target.value))}
                className="w-28 accent-[#1E3A8A]"
              />
              <span className="font-mono tabular-nums font-medium w-10">{minConfidence.toFixed(2)}</span>
            </label>

            <label className="flex items-center gap-2 text-xs text-[#1C1917] cursor-pointer">
              <input
                type="checkbox"
                checked={strictOrtho}
                onChange={(e) => setStrictOrtho(e.target.checked)}
                className="accent-[#1E3A8A]"
              />
              <span>החמרת כתיב מלא/חסר</span>
            </label>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={runTriage}
              disabled={runningTriage}
              className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium border border-[#1E3A8A] text-[#1E3A8A] hover:bg-[#1E3A8A]/5 transition-colors disabled:opacity-50 whitespace-nowrap"
            >
              <Play className="w-3.5 h-3.5" />
              {runningTriage ? 'מריץ טריאז׳...' : 'הרץ triage_manuscript.py'}
            </button>
            <button
              type="button"
              onClick={runConsensus}
              disabled={runningConsensus}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium bg-[#1E3A8A] text-white hover:bg-[#1E3A8A]/90 transition-colors disabled:opacity-50 whitespace-nowrap"
            >
              <Play className="w-3.5 h-3.5" />
              {runningConsensus ? 'מריץ Python...' : 'הרץ verify_htr_consensus.py'}
            </button>
          </div>
        </div>

        {/* Inputs Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="space-y-2">
            <label className="block text-xs font-medium text-[#1C1917]">
              קלט תעתוק Vision דיפלומטי (שורות ממוספרות)
            </label>
            <textarea
              value={visionText}
              onChange={(e) => setVisionText(e.target.value)}
              rows={9}
              className="w-full p-3.5 text-base font-manuscript leading-relaxed bg-[#FBF9F5] border border-[#E2DBD0] focus:outline-none focus:border-[#1E3A8A]"
              placeholder="1. אמר רבי יוחנן..."
            />
          </div>

          <div className="space-y-2">
            <label className="block text-xs font-medium text-[#1C1917]">
              פלט Kraken HTR (JSON עם ציוני ביטחון / ALTO-XML / Markdown)
            </label>
            <textarea
              dir="ltr"
              value={htrInput}
              onChange={(e) => setHtrInput(e.target.value)}
              rows={9}
              className="w-full p-3.5 text-xs font-mono leading-relaxed bg-[#FBF9F5] border border-[#E2DBD0] focus:outline-none focus:border-[#1E3A8A]"
            />
          </div>
        </div>

        {consensusError && (
          <div className="p-3.5 border border-[#9A3412]/40 bg-[#9A3412]/5 text-sm text-[#9A3412]">
            {consensusError}
          </div>
        )}

        {/* Consensus Report Output */}
        {report && (
          <div className="space-y-4 border border-[#E2DBD0] bg-[#FBF9F5] p-5">
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#E2DBD0] pb-4">
              <div className="flex flex-wrap items-center gap-6 text-sm tabular-nums">
                <div>
                  <span className="text-xs text-[#57534E] block">שורות HTR / Vision</span>
                  <span className="font-mono font-medium text-[#1C1917]">
                    {report.htr_line_count} / {report.vision_line_count}
                  </span>
                </div>
                <div>
                  <span className="text-xs text-[#57534E] block">חריגות לבדיקה [?]</span>
                  <span className="font-mono font-medium text-[#9A3412]">
                    {report.total_flagged_divergences}
                  </span>
                </div>
                <div>
                  <span className="text-xs text-[#57534E] block">רעשי HTR שסוננו</span>
                  <span className="font-mono font-medium text-[#1E3A8A]">
                    {report.total_suppressed_low_conf}
                  </span>
                </div>
                <div>
                  <span className="text-xs text-[#57534E] block">שורות נקיות ל-ketos</span>
                  <span className="font-mono font-medium text-[#14532D]">
                    {report.ketos_ready_lines}
                  </span>
                </div>
              </div>

              <button
                type="button"
                onClick={downloadKetosGtDraft}
                disabled={report.ketos_ready_lines === 0}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium border border-[#1E3A8A] text-[#1E3A8A] hover:bg-[#1E3A8A]/5 disabled:opacity-40 whitespace-nowrap"
              >
                <Download className="w-3.5 h-3.5" />
                ייצא שורות מאומתות ל-ketos
              </button>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-right text-sm border-collapse">
                <thead>
                  <tr className="border-b border-[#E2DBD0] text-xs text-[#57534E]">
                    <th className="py-2 px-3 font-medium">שורה</th>
                    <th className="py-2 px-3 font-medium">אזור</th>
                    <th className="py-2 px-3 font-medium">סטטוס</th>
                    <th className="py-2 px-3 font-medium">תעתוק מסומן לבדיקה</th>
                    <th className="py-2 px-3 font-medium">פירוט מול HTR</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E2DBD0]">
                  {report.lines.map((ln) => (
                    <tr key={ln.line_no} className="hover:bg-[#F3EFE8]/40 align-top">
                      <td className="py-2.5 px-3 font-mono text-xs tabular-nums">{ln.line_no}</td>
                      <td className="py-2.5 px-3 font-mono text-xs text-[#57534E]">{ln.zone}</td>
                      <td className="py-2.5 px-3 text-xs font-medium whitespace-nowrap">
                        {ln.status === 'aligned' && <span className="text-[#14532D]">תואם · מוכן ל-ketos</span>}
                        {ln.status === 'review-needed' && <span className="text-[#9A3412]">דרושה בדיקת עין</span>}
                        {ln.status === 'possible-skipped-line' && <span className="text-[#9A3412]">חשד לשורה שנשמטה</span>}
                        {ln.status === 'vision-only' && <span className="text-[#57534E]">Vision בלבד</span>}
                      </td>
                      <td className="py-2.5 px-3 font-manuscript text-base text-[#1C1917]">
                        {ln.annotated_text}
                      </td>
                      <td className="py-2.5 px-3 text-xs text-[#57534E] space-y-1">
                        {ln.flagged_words.length > 0 ? (
                          ln.flagged_words.map((fw, idx) => (
                            <div key={idx}>
                              Vision <span className="font-manuscript text-[#1C1917]">{fw.vision || '∅'}</span> מול HTR{' '}
                              <span className="font-manuscript text-[#9A3412]">{fw.htr || '∅'}</span>{' '}
                              <span className="font-mono tabular-nums">({fw.conf.toFixed(2)})</span>
                              {fw.paleographic_pair && (
                                <span className="text-[#9A3412] font-medium mr-1.5">
                                  · מלכודת זוג מבלבל ({fw.paleographic_pair})
                                </span>
                              )}
                            </div>
                          ))
                        ) : (
                          <span>
                            ללא חריגות מסומנות
                            {ln.suppressed_low_conf > 0
                              ? ` · סוננו ${ln.suppressed_low_conf} רעשים בביטחון נמוך`
                              : ''}
                          </span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* Accuracy-First Triage Report Output */}
        {triageReport && (
          <div className="space-y-4 border border-[#E2DBD0] bg-[#F3EFE8]/60 p-5">
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#E2DBD0] pb-3">
              <div>
                <h2 className="text-lg font-serif font-medium text-[#1C1917]">
                  דוח טריאז׳ דיוק-תחילה (triage_manuscript.py · {triageReport.stage})
                </h2>
                <p className="text-xs text-[#57534E]">
                  בשלב pre-finetune שום שורה לא מדולגת — כל מילה קשה מיוצאת לחיתוך תקריב 3x אוטומטי (--crop-boxes).
                </p>
              </div>
              <div className="flex items-center gap-5 text-xs font-mono tabular-nums">
                <span className="text-[#9A3412] font-medium">MICRO-QUAD: {triageReport.tier_counts['MICRO-QUAD']}</span>
                <span className="text-[#1E3A8A] font-medium">DEEP-LINE: {triageReport.tier_counts['DEEP-LINE']}</span>
                <span className="text-[#14532D] font-medium">VERIFY-FAST: {triageReport.tier_counts['VERIFY-FAST']}</span>
                <span className="text-[#57534E]">יעדי word_quad: {triageReport.quad_targets_count}</span>
              </div>
            </div>
            <div className="overflow-x-auto bg-[#FBF9F5] border border-[#E2DBD0]">
              <table className="w-full text-right text-sm border-collapse">
                <thead>
                  <tr className="border-b border-[#E2DBD0] bg-[#F3EFE8] text-xs text-[#57534E]">
                    <th className="py-2 px-3 font-medium">שורה</th>
                    <th className="py-2 px-3 font-medium">רמת טיפול</th>
                    <th className="py-2 px-3 font-medium">ביטחון מינ׳</th>
                    <th className="py-2 px-3 font-medium">מילים לתקריב אוטומטי</th>
                    <th className="py-2 px-3 font-medium">הנחיה לסוכן</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E2DBD0]">
                  {triageReport.lines.map((ln) => (
                    <tr key={ln.line_no} className="align-top">
                      <td className="py-2 px-3 font-mono text-xs tabular-nums">{ln.line_no}</td>
                      <td className="py-2 px-3 font-mono text-xs font-medium">
                        <span
                          className={
                            ln.tier === 'MICRO-QUAD'
                              ? 'text-[#9A3412]'
                              : ln.tier === 'VERIFY-FAST'
                                ? 'text-[#14532D]'
                                : 'text-[#1E3A8A]'
                          }
                        >
                          {ln.tier}
                        </span>
                      </td>
                      <td className="py-2 px-3 font-mono text-xs tabular-nums">{ln.min_word_conf.toFixed(2)}</td>
                      <td className="py-2 px-3 text-xs font-manuscript">
                        {ln.hard_words.length > 0
                          ? ln.hard_words.map((h) => `${h.text} (${h.conf.toFixed(2)})`).join(' · ')
                          : '—'}
                      </td>
                      <td className="py-2 px-3 text-xs text-[#57534E]">{ln.recommended_action}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>

      {/* Section 2: Live disambiguate_word.py Runner (Hebrew + Judeo-Arabic v3.5) */}
      <section className="space-y-5 border-t border-[#E2DBD0] pt-10">
        <div className="space-y-1">
          <h2 className="text-2xl font-serif font-medium text-[#1C1917]">
            פותח עמימות פלאוגרפית — עברית וערבית-יהודית (disambiguate_word.py v3.5)
          </h2>
          <p className="text-sm text-[#57534E]">
            הזן תבנית (<span className="font-mono text-[#1C1917]">ו[בכ]ת[דר]</span>) או מילה משוערת (<span className="font-mono text-[#1C1917]">ואלבתאב</span>) לבדיקה מול מילון ערבית-יהודית, פירוק תחיליות (<span className="font-mono text-[#1C1917]">ו/ב/כ/ל/פ+אל</span>), טבלת בלבולי הכתב והמהדורה המדעית. יש לאמת כל מועמד בעין מול <span className="font-mono">word_quad_3x.png</span>.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-12 gap-4 items-end bg-[#F3EFE8] border border-[#E2DBD0] p-4">
          <div className="md:col-span-3 space-y-1.5">
            <label className="block text-xs font-medium text-[#1C1917]">תבנית או מילה משוערת</label>
            <input
              type="text"
              value={pattern}
              onChange={(e) => setPattern(e.target.value)}
              className="w-full px-3 py-2 text-sm font-mono bg-[#FBF9F5] border border-[#D6CEBE] focus:outline-none focus:border-[#1E3A8A]"
              placeholder="ואלבתאב / ו[בכ]ת[דר]"
            />
          </div>
          <div className="md:col-span-3 space-y-1.5">
            <label className="block text-xs font-medium text-[#1C1917]">מסורת כתב</label>
            <select
              value={tradition}
              onChange={(e) => setTradition(e.target.value)}
              className="w-full px-3 py-2 text-sm bg-[#FBF9F5] border border-[#D6CEBE] focus:outline-none focus:border-[#1E3A8A]"
            >
              {TRADITIONS.map((t) => (
                <option key={t.id} value={t.id}>
                  {t.label}
                </option>
              ))}
            </select>
          </div>
          <div className="md:col-span-2 space-y-1.5">
            <label className="block text-xs font-medium text-[#1C1917]">שפה</label>
            <select
              value={language}
              onChange={(e) => setLanguage(e.target.value as 'auto' | 'judeo-arabic' | 'hebrew')}
              className="w-full px-3 py-2 text-sm bg-[#FBF9F5] border border-[#D6CEBE] focus:outline-none focus:border-[#1E3A8A]"
            >
              <option value="judeo-arabic">ערבית-יהודית</option>
              <option value="hebrew">עברית / ארמית</option>
              <option value="auto">אוטומטי</option>
            </select>
          </div>
          <div className="md:col-span-2 space-y-1.5">
            <label className="block text-xs font-medium text-[#1C1917]">הקשר מכתה״י</label>
            <input
              type="text"
              value={contextText}
              onChange={(e) => setContextText(e.target.value)}
              className="w-full px-3 py-2 text-sm font-manuscript bg-[#FBF9F5] border border-[#D6CEBE] focus:outline-none focus:border-[#1E3A8A]"
            />
          </div>
          <div className="md:col-span-2">
            <button
              type="button"
              onClick={runDisambiguator}
              disabled={runningDisambig}
              className="w-full inline-flex items-center justify-center gap-1.5 px-4 py-2 text-xs font-medium bg-[#1E3A8A] text-white hover:bg-[#1E3A8A]/90 disabled:opacity-50 whitespace-nowrap"
            >
              <Search className="w-3.5 h-3.5" />
              {runningDisambig ? 'בודק...' : 'הפק מועמדים'}
            </button>
          </div>
        </div>

        {disambigError && (
          <div className="p-3 border border-[#9A3412]/40 bg-[#9A3412]/5 text-sm text-[#9A3412]">
            {disambigError}
          </div>
        )}

        {disambigResult && (
          <pre
            dir="rtl"
            className="p-4 text-xs font-mono leading-relaxed bg-[#FBF9F5] border border-[#E2DBD0] overflow-x-auto whitespace-pre-wrap"
          >
            {disambigResult}
          </pre>
        )}
      </section>

      {/* Section 3: Live Arabic -> Judeo-Arabic Edition Witness Aligner (v3.5) */}
      <section className="space-y-5 border-t border-[#E2DBD0] pt-10">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="space-y-1 max-w-3xl">
            <h2 className="text-2xl font-serif font-medium text-[#1C1917]">
              עד השוואה ממהדורה מדעית בערבית לערבית-יהודית (edition_witness.py v3.5)
            </h2>
            <p className="text-sm text-[#57534E]">
              מתעתק אוטומטית מהדורה בכתב ערבי (כגון מהדורת נמוי ל<em>כתאב אלאנואר</em> של אלקרקסאני) לערבית-יהודית באותיות עבריות ומיישר שורות טיוטה גם בקיצורים — <strong>כעד השוואה בלבד</strong>; כל אות מאומתת ויזואלית מול הסריקה.
            </p>
          </div>
          <div className="flex items-center gap-4">
            <label className="flex items-center gap-2 text-xs text-[#1C1917] cursor-pointer">
              <input
                type="checkbox"
                checked={editionDiacritics}
                onChange={(e) => setEditionDiacritics(e.target.checked)}
                className="accent-[#1E3A8A]"
              />
              <span>נקודות דיאקריטיות (גׄ/כׄ/צׄ)</span>
            </label>
            <button
              type="button"
              onClick={runEditionWitness}
              disabled={runningEdition}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium bg-[#1E3A8A] text-white hover:bg-[#1E3A8A]/90 disabled:opacity-50 whitespace-nowrap"
            >
              <BookOpen className="w-3.5 h-3.5" />
              {runningEdition ? 'מתעתק ומיישר...' : 'תעתק ויישר מול מהדורה'}
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="space-y-2">
            <label className="block text-xs font-medium text-[#1C1917]">
              קטע ממהדורה מדעית (כתב ערבי או ערבית-יהודית)
            </label>
            <textarea
              dir="rtl"
              value={editionInput}
              onChange={(e) => setEditionInput(e.target.value)}
              rows={5}
              className="w-full p-3.5 text-base font-manuscript leading-relaxed bg-[#FBF9F5] border border-[#E2DBD0] focus:outline-none focus:border-[#1E3A8A]"
            />
          </div>
          <div className="space-y-2">
            <label className="block text-xs font-medium text-[#1C1917]">
              טיוטת שורות מכתב היד (למשל קיצור כתאב אלאנואר)
            </label>
            <textarea
              dir="rtl"
              value={editionDraft}
              onChange={(e) => setEditionDraft(e.target.value)}
              rows={5}
              className="w-full p-3.5 text-base font-manuscript leading-relaxed bg-[#FBF9F5] border border-[#E2DBD0] focus:outline-none focus:border-[#1E3A8A]"
            />
          </div>
        </div>

        {editionError && (
          <div className="p-3 border border-[#9A3412]/40 bg-[#9A3412]/5 text-sm text-[#9A3412]">
            {editionError}
          </div>
        )}

        {editionResult && (
          <div className="space-y-4 border border-[#E2DBD0] bg-[#FBF9F5] p-5">
            <div className="space-y-1.5 border-b border-[#E2DBD0] pb-4">
              <div className="text-xs font-medium text-[#57534E]">
                תעתוק המהדורה לערבית-יהודית באותיות עבריות (שיטת בלאו)
              </div>
              <div className="font-manuscript text-base leading-relaxed text-[#1C1917] bg-[#F3EFE8] p-3 border border-[#E2DBD0]">
                {editionResult.transliterated}
              </div>
            </div>

            {editionResult.alignment && (
              <div className="space-y-3">
                <div className="text-xs text-[#9A3412] font-medium">
                  כלל ברזל: {editionResult.alignment.scholarly_rule}
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-right text-sm border-collapse">
                    <thead>
                      <tr className="border-b border-[#E2DBD0] text-xs text-[#57534E]">
                        <th className="py-2 px-3 font-medium">שורה</th>
                        <th className="py-2 px-3 font-medium">דמיון</th>
                        <th className="py-2 px-3 font-medium">טיוטת כתב היד</th>
                        <th className="py-2 px-3 font-medium">הצעת עד-מהדורה (לבדיקת עין בלבד)</th>
                        <th className="py-2 px-3 font-medium">פערים לאימות</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#E2DBD0]">
                      {editionResult.alignment.lines.map((ln) => (
                        <tr key={ln.line_no} className="align-top">
                          <td className="py-2.5 px-3 font-mono text-xs tabular-nums">{ln.line_no}</td>
                          <td className="py-2.5 px-3 font-mono text-xs tabular-nums text-[#1E3A8A]">
                            {(ln.similarity * 100).toFixed(0)}%
                          </td>
                          <td className="py-2.5 px-3 font-manuscript text-base">{ln.draft_text}</td>
                          <td className="py-2.5 px-3 font-manuscript text-base text-[#14532D]">
                            {ln.edition_candidate || '—'}
                          </td>
                          <td className="py-2.5 px-3 text-xs text-[#57534E]">
                            {ln.word_suggestions.length > 0
                              ? ln.word_suggestions
                                  .map((s) => `${s.draft || '∅'} ← ${s.edition_witness || '∅'}`)
                                  .join(' · ')
                              : 'תואם'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
