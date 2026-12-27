import type { User } from 'firebase/auth';
import { Cloud, Globe, LogIn, LogOut, Save, Sparkles, Trash2, Upload } from 'lucide-react';
import { useEffect, useState } from 'react';
import {
  deleteManuscriptSession,
  listManuscriptSessions,
  saveManuscriptSession,
  signInWithGoogle,
  signOutUser,
  type SavedManuscriptSession,
} from '../lib/firebase';
import type { IiifInspectResult, PaleographicAnalysis } from '../types';

const SAMPLES = [
  {
    id: 'ashkenazi',
    title: 'דף הדגמה אשכנזי — צורת הדף ורובריקה אדומה',
    shelfmark: 'Sample MS · Ashkenazi 14c',
    traditionHint: 'ashkenazi',
    url: '/src/assets/images/sample_ashkenazi_folio_1798398857935.jpg',
  },
  {
    id: 'genizah',
    title: 'קטע גניזת קהיר — ערבית-יהודית ודיו חומה',
    shelfmark: 'Sample MS · Cairo Genizah 12c',
    traditionHint: 'oriental',
    url: '/src/assets/images/sample_genizah_fragment_1798398857525.jpg',
  },
];

interface Props {
  user: User | null;
  authReady: boolean;
  onSendToConsensus: (visionText: string, pattern?: string) => void;
}

export function ManuscriptCheckView({ user, authReady, onSendToConsensus }: Props) {
  const [selectedImageUrl, setSelectedImageUrl] = useState(SAMPLES[0].url);
  const [imageTitle, setImageTitle] = useState(SAMPLES[0].title);
  const [shelfmark, setShelfmark] = useState(SAMPLES[0].shelfmark);
  const [sourceType, setSourceType] = useState<'sample' | 'upload' | 'iiif'>('sample');
  const [traditionHint, setTraditionHint] = useState('ashkenazi');
  const [inkMode, setInkMode] = useState<'auto' | 'bled' | 'faded'>('auto');
  const [adaptiveSecondPass, setAdaptiveSecondPass] = useState(true);
  const [scribeAnchorDataUrl, setScribeAnchorDataUrl] = useState<string>('');
  const [scribeAnchorName, setScribeAnchorName] = useState<string>('');

  const [iiifUrl, setIiifUrl] = useState('');
  const [iiifResult, setIiifResult] = useState<IiifInspectResult | null>(null);
  const [loadingIiif, setLoadingIiif] = useState(false);
  const [iiifError, setIiifError] = useState('');

  const [analysis, setAnalysis] = useState<PaleographicAnalysis | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [analyzeError, setAnalyzeError] = useState('');

  // Optional Firebase saved sessions
  const [sessions, setSessions] = useState<SavedManuscriptSession[]>([]);
  const [savingCloud, setSavingCloud] = useState(false);
  const [cloudNotice, setCloudNotice] = useState('');

  useEffect(() => {
    if (!authReady || !user) {
      setSessions([]);
      return;
    }
    listManuscriptSessions(user.uid)
      .then(setSessions)
      .catch(() => {
        setCloudNotice('לא ניתן היה לטעון פרויקטים שמורים כרגע.');
      });
  }, [authReady, user]);

  const handleFileUpload = (file: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setSelectedImageUrl(reader.result);
        setImageTitle(file.name);
        setShelfmark('סריקה מקומית');
        setSourceType('upload');
        setAnalysis(null);
      }
    };
    reader.readAsDataURL(file);
  };

  const handleInspectIiif = async () => {
    if (!iiifUrl.trim()) return;
    setLoadingIiif(true);
    setIiifError('');
    try {
      const res = await fetch('/api/iiif/inspect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ manifestUrl: iiifUrl.trim() }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'שגיאה בטעינת מניפסט IIIF');
      setIiifResult(data);
    } catch (err) {
      setIiifError(err instanceof Error ? err.message : 'שגיאה בטעינת מניפסט IIIF');
    } finally {
      setLoadingIiif(false);
    }
  };

  const imageUrlToBase64 = async (url: string): Promise<{ base64: string; mimeType: string }> => {
    if (url.startsWith('data:')) {
      const match = url.match(/^data:([^;]+);base64,(.*)$/);
      if (match) return { mimeType: match[1], base64: match[2] };
    }
    const resp = await fetch(url);
    const blob = await resp.blob();
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onloadend = () => {
        const str = String(reader.result || '');
        const match = str.match(/^data:([^;]+);base64,(.*)$/);
        if (match) resolve({ mimeType: match[1], base64: match[2] });
        else reject(new Error('שגיאה בקידוד התמונה'));
      };
      reader.onerror = reject;
      reader.readAsDataURL(blob);
    });
  };

  const handleAnalyze = async () => {
    setAnalyzing(true);
    setAnalyzeError('');
    try {
      const { base64, mimeType } = await imageUrlToBase64(selectedImageUrl);
      const payload: Record<string, unknown> = {
        imageBase64: base64,
        mimeType,
        traditionHint,
        inkMode,
        adaptiveSecondPass,
      };
      if (scribeAnchorDataUrl) {
        const m = scribeAnchorDataUrl.match(/^data:([^;]+);base64,(.*)$/);
        if (m) {
          payload.scribeAnchorMimeType = m[1];
          payload.scribeAnchorBase64 = m[2];
        }
      }
      const res = await fetch('/api/manuscript/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'שגיאה בפענוח');
      setAnalysis(data);
    } catch (err) {
      setAnalyzeError(err instanceof Error ? err.message : 'שגיאה בניתוח התמונה');
    } finally {
      setAnalyzing(false);
    }
  };

  const handleSaveToCloud = async () => {
    if (!user || !analysis) return;
    setSavingCloud(true);
    setCloudNotice('');
    try {
      const diplomaticText = analysis.diplomaticLines
        .map((l) => `${l.lineNo}. ${l.text}`)
        .join('\n');
      await saveManuscriptSession(user.uid, {
        title: imageTitle,
        shelfmark,
        sourceType,
        tradition: analysis.tradition,
        confidence: analysis.confidence,
        htrDraftText: '',
        diplomaticText,
      });
      const updated = await listManuscriptSessions(user.uid);
      setSessions(updated);
      setCloudNotice('התעתוק נשמר בענן (Firestore).');
    } catch {
      setCloudNotice('השמירה בענן נכשלה — ודא שאתה מחובר בחשבון Google מאומת.');
    } finally {
      setSavingCloud(false);
    }
  };

  const handleDeleteSession = async (id: string) => {
    if (!user) return;
    await deleteManuscriptSession(user.uid, id);
    setSessions((prev) => prev.filter((s) => s.id !== id));
  };

  return (
    <div className="space-y-8">
      {/* Privacy & Model Notice (Clean Hairline Box) */}
      <div className="border border-[#E2DBD0] bg-[#F3EFE8] px-5 py-3.5 flex flex-wrap items-center justify-between gap-4 text-xs">
        <div className="text-[#1C1917] leading-relaxed">
          <span className="font-semibold text-[#9A3412]">פרטיות ומודל חינמי:</span>{' '}
          הבדיקה כאן מופעלת על <span className="font-mono">gemini-helium</span> החינמי (עם{' '}
          <span className="font-mono">store: false</span>) ומתאימה לכתבי יד ציבוריים (כתיב, CUDL, בודליאנה, גניזה).
          לצילומים פרטיים שלא פורסמו, הרץ מקומית את <span className="font-mono">run_htr.py</span> (Kraken + ketos) בלי העלאה לענן.
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {user ? (
            <>
              <span className="text-[#57534E]">{user.displayName || user.email}</span>
              <button
                type="button"
                onClick={() => void signOutUser()}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 border border-[#D6CEBE] bg-[#FBF9F5] text-[#1C1917] hover:bg-[#EBE6DF]"
              >
                <LogOut className="w-3.5 h-3.5" />
                התנתק
              </button>
            </>
          ) : (
            <button
              type="button"
              onClick={() => void signInWithGoogle()}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 border border-[#D6CEBE] bg-[#FBF9F5] text-[#1C1917] hover:bg-[#EBE6DF]"
            >
              <LogIn className="w-3.5 h-3.5" />
              התחבר לשמירה בענן (אופציונלי)
            </button>
          )}
        </div>
      </div>

      {/* Main Split: Viewer & Source Controls + Analysis Output */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        {/* Left/Right Manuscript Stage */}
        <div className="lg:col-span-5 space-y-4">
          <div className="flex flex-wrap items-center gap-2">
            {SAMPLES.map((s) => (
              <button
                key={s.id}
                type="button"
                onClick={() => {
                  setSelectedImageUrl(s.url);
                  setImageTitle(s.title);
                  setShelfmark(s.shelfmark);
                  setTraditionHint(s.traditionHint);
                  setSourceType('sample');
                  setAnalysis(null);
                }}
                className={`px-3 py-1.5 text-xs font-medium border transition-colors ${
                  selectedImageUrl === s.url
                    ? 'border-[#1E3A8A] bg-[#1E3A8A] text-white'
                    : 'border-[#D6CEBE] bg-[#FBF9F5] text-[#1C1917] hover:bg-[#F3EFE8]'
                }`}
              >
                {s.id === 'ashkenazi' ? 'דף אשכנזי (צורת הדף)' : 'קטע גניזה (ערבית-יהודית)'}
              </button>
            ))}

            <label className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium border border-[#D6CEBE] bg-[#FBF9F5] text-[#1C1917] hover:bg-[#F3EFE8] cursor-pointer">
              <Upload className="w-3.5 h-3.5" />
              העלאת סריקה
              <input
                type="file"
                accept="image/png,image/jpeg,image/webp"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) handleFileUpload(file);
                }}
              />
            </label>
          </div>

          <div className="bg-[#171513] border border-[#E2DBD0] p-3 flex items-center justify-center min-h-[420px]">
            <img
              src={selectedImageUrl}
              alt={imageTitle}
              referrerPolicy="no-referrer"
              className="max-h-[520px] w-auto object-contain"
            />
          </div>

          <div className="flex items-center justify-between gap-3 text-xs text-[#57534E]">
            <span className="truncate">{imageTitle}</span>
            <span className="font-mono shrink-0">{shelfmark}</span>
          </div>

          {/* Adaptive Accuracy Controls: Ink Mode, Scribe Anchor Sheet & [?]-Only Second Pass */}
          <div className="border border-[#E2DBD0] bg-[#F3EFE8]/60 p-3.5 space-y-2.5 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className="text-[#57534E]">מצב דיו:</span>
                <select
                  value={inkMode}
                  onChange={(e) => setInkMode(e.target.value as 'auto' | 'bled' | 'faded')}
                  className="px-2 py-1 border border-[#D6CEBE] bg-[#FBF9F5] text-[#1C1917] text-xs"
                >
                  <option value="auto">אוטומטי (רגיל)</option>
                  <option value="bled">דיו מרוחה בנייר (PCA בלי Sauvola)</option>
                  <option value="faded">דיו דוהה / כתמי מים</option>
                </select>
              </div>

              <label className="inline-flex items-center gap-1.5 text-[#1C1917] cursor-pointer">
                <input
                  type="checkbox"
                  checked={adaptiveSecondPass}
                  onChange={(e) => setAdaptiveSecondPass(e.target.checked)}
                  className="accent-[#1E3A8A]"
                />
                <span>מעבר שני אוטומטי רק למילים [?]</span>
              </label>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 pt-1 border-t border-[#E2DBD0]/80">
              <label className="inline-flex items-center gap-1.5 px-2.5 py-1 border border-[#D6CEBE] bg-[#FBF9F5] text-[#1C1917] hover:bg-[#EBE6DF] cursor-pointer">
                <Upload className="w-3 h-3" />
                <span>{scribeAnchorName ? `עוגן סופר: ${scribeAnchorName}` : 'הוסף לוח עוגן סופר (אופציונלי)'}</span>
                <input
                  type="file"
                  accept="image/png,image/jpeg,image/webp"
                  className="hidden"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (!file) return;
                    const reader = new FileReader();
                    reader.onload = () => {
                      if (typeof reader.result === 'string') {
                        setScribeAnchorDataUrl(reader.result);
                        setScribeAnchorName(file.name);
                      }
                    };
                    reader.readAsDataURL(file);
                  }}
                />
              </label>
              {scribeAnchorDataUrl && (
                <button
                  type="button"
                  onClick={() => {
                    setScribeAnchorDataUrl('');
                    setScribeAnchorName('');
                  }}
                  className="text-[#9A3412] hover:underline"
                >
                  הסר עוגן
                </button>
              )}
            </div>
          </div>

          {/* IIIF Inspector */}
          <div className="border border-[#E2DBD0] bg-[#F3EFE8]/70 p-4 space-y-3">
            <div className="flex items-center gap-2 text-xs font-medium text-[#1C1917]">
              <Globe className="w-3.5 h-3.5 text-[#1E3A8A]" />
              בדיקת מניפסט IIIF v2/v3 (כתיב, CUDL, בודליאנה, DigiVatLib, Gallica)
            </div>
            <div className="flex gap-2">
              <input
                dir="ltr"
                type="url"
                value={iiifUrl}
                onChange={(e) => setIiifUrl(e.target.value)}
                placeholder="https://iiif.bodleian.ox.ac.uk/iiif/manifest/..."
                className="flex-1 px-3 py-1.5 text-xs font-mono bg-[#FBF9F5] border border-[#D6CEBE] focus:outline-none focus:border-[#1E3A8A]"
              />
              <button
                type="button"
                onClick={handleInspectIiif}
                disabled={loadingIiif}
                className="px-3 py-1.5 text-xs font-medium bg-[#1E3A8A] text-white hover:bg-[#1E3A8A]/90 disabled:opacity-50 whitespace-nowrap"
              >
                {loadingIiif ? 'טוען...' : 'סרוק מניפסט'}
              </button>
            </div>
            {iiifError && <p className="text-xs text-[#9A3412]">{iiifError}</p>}
            {iiifResult && (
              <div className="space-y-2 pt-1">
                <div className="text-xs text-[#57534E]">
                  {iiifResult.title} · {iiifResult.totalCanvases} דפים זמינים
                </div>
                <div className="flex flex-wrap gap-1.5 max-h-28 overflow-y-auto">
                  {iiifResult.canvases.slice(0, 20).map((cv) => (
                    <button
                      key={cv.index}
                      type="button"
                      onClick={() => {
                        setSelectedImageUrl(cv.imageUrl);
                        setImageTitle(`${iiifResult.title} — ${cv.label}`);
                        setShelfmark(`IIIF #${cv.index}`);
                        setSourceType('iiif');
                      }}
                      className="px-2 py-1 text-[11px] font-mono border border-[#D6CEBE] bg-[#FBF9F5] hover:border-[#1E3A8A]"
                    >
                      {cv.label}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Paleographic Pre-Check Results */}
        <div className="lg:col-span-7 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E2DBD0] pb-4">
            <div>
              <h2 className="text-2xl font-serif font-medium text-[#1C1917]">
                אבחון פלאוגרפי ותעתוק דיפלומטי ראשוני
              </h2>
              <p className="text-xs text-[#57534E] mt-0.5">
                מופק דרך <span className="font-mono">gemini-helium</span> ומפיק פקודות CLI מוכנות ל-v3.3
              </p>
            </div>

            <div className="flex items-center gap-2">
              {user && analysis && (
                <button
                  type="button"
                  onClick={handleSaveToCloud}
                  disabled={savingCloud}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium border border-[#D6CEBE] bg-[#FBF9F5] text-[#1C1917] hover:bg-[#F3EFE8] disabled:opacity-50"
                >
                  <Save className="w-3.5 h-3.5" />
                  {savingCloud ? 'שומר...' : 'שמור בענן'}
                </button>
              )}
              <button
                type="button"
                onClick={handleAnalyze}
                disabled={analyzing}
                className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium bg-[#1E3A8A] text-white hover:bg-[#1E3A8A]/90 disabled:opacity-50 whitespace-nowrap"
              >
                <Sparkles className="w-3.5 h-3.5" />
                {analyzing ? 'מפענח דף...' : 'הרץ אבחון פלאוגרפי'}
              </button>
            </div>
          </div>

          {analyzeError && (
            <div className="p-3.5 border border-[#9A3412]/40 bg-[#9A3412]/5 text-sm text-[#9A3412]">
              {analyzeError}
            </div>
          )}

          {cloudNotice && (
            <div className="p-3 border border-[#E2DBD0] bg-[#F3EFE8] text-xs text-[#1C1917] flex items-center gap-2">
              <Cloud className="w-3.5 h-3.5 text-[#1E3A8A]" />
              {cloudNotice}
            </div>
          )}

          {analysis ? (
            <div className="space-y-6">
              {/* Codicological Summary */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 border border-[#E2DBD0] bg-[#F3EFE8]/60 p-4 text-xs">
                <div>
                  <span className="text-[#57534E] block">מסורת כתב</span>
                  <span className="font-medium text-[#1C1917] mt-0.5 block">{analysis.tradition}</span>
                </div>
                <div>
                  <span className="text-[#57534E] block">משלב</span>
                  <span className="font-medium text-[#1C1917] mt-0.5 block">{analysis.scriptRegister}</span>
                </div>
                <div>
                  <span className="text-[#57534E] block">תקופה משוערת</span>
                  <span className="font-medium text-[#1C1917] mt-0.5 block">{analysis.centuryRange}</span>
                </div>
                <div>
                  <span className="text-[#57534E] block">רמת ביטחון</span>
                  <span className="font-medium text-[#1E3A8A] mt-0.5 block">{analysis.confidence}</span>
                </div>
              </div>

              <div className="text-sm text-[#1C1917] leading-relaxed space-y-1.5">
                <div className="text-xs text-[#57534E]">
                  אזורים שזוהו: {analysis.zonesDetected.join(' · ')}
                </div>
                <p>{analysis.keyLetterFeatures}</p>
              </div>

              {/* Ready-to-run v3.3 CLI Command */}
              <div className="border border-[#E2DBD0] bg-[#F3EFE8] p-4 space-y-1.5">
                <div className="text-xs font-medium text-[#1C1917]">
                  פקודת v3.3 מומלצת לדף זה (Single Source of Truth):
                </div>
                <pre dir="ltr" className="text-xs font-mono text-[#1E3A8A] overflow-x-auto whitespace-pre-wrap">
{`python3 .agents/skills/manuscripts-genizah/scripts/run_htr.py transcribe \\
  --input folio.jpg --model ${analysis.recommendedHtrModel || 'ashkenazi'} \\
  --seg-model ${analysis.recommendedSegModel || 'sofer-mahir'} --out-dir htr_out/`}
                </pre>
              </div>

              {/* Diplomatic Lines */}
              <div className="space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <h3 className="text-lg font-serif font-medium text-[#1C1917]">תעתוק דיפלומטי שורה-אחר-שורה</h3>
                  <button
                    type="button"
                    onClick={() => {
                      const txt = analysis.diplomaticLines.map((l) => `${l.lineNo}. ${l.text}`).join('\n');
                      onSendToConsensus(txt, analysis.uncertainPatterns[0]?.pattern);
                    }}
                    className="text-xs font-medium text-[#1E3A8A] hover:underline"
                  >
                    שלח להצלבת HTR ↔ Vision ←
                  </button>
                </div>

                <div className="border border-[#E2DBD0] bg-[#FBF9F5] divide-y divide-[#E2DBD0]">
                  {analysis.diplomaticLines.map((ln) => (
                    <div key={`${ln.zone}-${ln.lineNo}`} className="px-4 py-2.5 flex items-baseline gap-4">
                      <span className="font-mono text-xs tabular-nums text-[#57534E] w-7 shrink-0">
                        {ln.lineNo}.
                      </span>
                      <span className="font-manuscript text-lg text-[#1C1917] leading-relaxed flex-1">
                        {ln.text}
                      </span>
                      <span className="font-mono text-[11px] text-[#78716C] shrink-0">{ln.zone}</span>
                    </div>
                  ))}
                </div>
              </div>

              {/* Uncertain Patterns -> 1-click Disambiguator */}
              {analysis.uncertainPatterns.length > 0 && (
                <div className="space-y-2.5">
                  <h3 className="text-base font-serif font-medium text-[#9A3412]">
                    מילים מסופקות [?] — תבניות מוכנות ל-disambiguate_word.py
                  </h3>
                  <div className="divide-y divide-[#E2DBD0] border border-[#E2DBD0]">
                    {analysis.uncertainPatterns.map((u, idx) => (
                      <div key={idx} className="px-4 py-2.5 flex flex-wrap items-center justify-between gap-3 text-xs">
                        <div>
                          <span className="font-manuscript text-base text-[#1C1917] ml-2">{u.word}</span>
                          <span className="font-mono text-[#9A3412] ml-2">{u.pattern}</span>
                          <span className="text-[#57534E]">{u.note}</span>
                        </div>
                        <button
                          type="button"
                          onClick={() => {
                            const txt = analysis.diplomaticLines.map((l) => `${l.lineNo}. ${l.text}`).join('\n');
                            onSendToConsensus(txt, u.pattern);
                          }}
                          className="text-[#1E3A8A] font-medium hover:underline whitespace-nowrap"
                        >
                          בדוק ב-disambiguate_word.py ←
                        </button>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="border border-[#E2DBD0] bg-[#F3EFE8]/40 p-10 text-center space-y-2">
              <p className="text-base font-serif text-[#1C1917]">בחר דף הדגמה, העלה סריקה או טען מניפסט IIIF</p>
              <p className="text-xs text-[#57534E]">
                לחיצה על "הרץ אבחון פלאוגרפי" תפיק תעתוק דיפלומטי ראשוני ותעביר אותו בקליק אחד להצלבת Python.
              </p>
            </div>
          )}

          {/* Optional Cloud Sessions List */}
          {user && sessions.length > 0 && (
            <div className="border-t border-[#E2DBD0] pt-6 space-y-3">
              <h3 className="text-base font-serif font-medium text-[#1C1917]">
                תעתוקים שמורים בענן ({sessions.length})
              </h3>
              <div className="divide-y divide-[#E2DBD0] border border-[#E2DBD0]">
                {sessions.map((s) => (
                  <div key={s.id} className="px-4 py-2.5 flex items-center justify-between gap-3 text-xs">
                    <div className="min-w-0">
                      <div className="font-medium text-[#1C1917] truncate">{s.title}</div>
                      <div className="text-[#57534E]">
                        {s.tradition} · {s.shelfmark || 'ללא סימון מדף'}
                      </div>
                    </div>
                    <div className="flex items-center gap-3 shrink-0">
                      <button
                        type="button"
                        onClick={() => onSendToConsensus(s.diplomaticText)}
                        className="text-[#1E3A8A] hover:underline"
                      >
                        טען להצלבה
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleDeleteSession(s.id)}
                        className="text-[#57534E] hover:text-[#9A3412]"
                        aria-label="מחק"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
