import { Check, Copy, Download, Play, Terminal } from 'lucide-react';
import { useState } from 'react';
import type { CiRunResult, V33FileItem } from '../types';

interface Props {
  files: V33FileItem[];
  loadingFiles: boolean;
  ciResult: CiRunResult | null;
  runningCi: boolean;
  onRunCi: () => void;
  onDownloadZip: () => void;
}

const MODEL_REGISTRY = [
  { key: 'general', file: 'BiblIA_01.mlmodel', source: '10.5281/zenodo.5468286', scope: 'כתב ספרים עברי כללי', license: 'CC-BY-SA-4.0', kind: 'HTR' },
  { key: 'ashkenazi', file: 'Ashkenazi_01.mlmodel', source: '10.5281/zenodo.5468478', scope: 'כתב ספרים אשכנזי', license: 'CC-BY-SA-4.0', kind: 'HTR' },
  { key: 'italian', file: 'Italian_01.mlmodel', source: '10.5281/zenodo.5468573', scope: 'כתב ספרים איטלקי', license: 'CC-BY-SA-4.0', kind: 'HTR' },
  { key: 'sephardi', file: 'Sephardi_01.mlmodel', source: '10.5281/zenodo.5468665', scope: 'כתב ספרים ספרדי', license: 'CC-BY-SA-4.0', kind: 'HTR' },
  { key: 'geniza', file: 'MiDRASH_Gen_01.mlmodel', source: '10.5281/zenodo.17931017', scope: 'גניזת קהיר (עברית/ארמית/ערבית-יהודית)', license: 'CC-BY-NC-SA-4.0 (לא-מסחרי)', kind: 'HTR · חדש' },
  { key: 'sofer-mahir', file: 'SoferMahirCleanFL06Eb_83_tl.mlmodel', source: 'dstoekl/sofer_mahir', scope: 'אזורים: Main / Margin / Paratext / Correction', license: 'CC-BY-NC-SA-4.0 (לא-מסחרי)', kind: 'סגמנטציה · חדש' },
  { key: 'biblia-main', file: 'BiblIAlong02_se3_2_tl.mlmodel', source: 'dstoekl/sofer_mahir', scope: 'בידוד טור עיקרי והתעלמות מגלוסות', license: 'CC-BY-NC-SA-4.0 (לא-מסחרי)', kind: 'סגמנטציה · חדש' },
];

export function UpgradePackView({
  files,
  loadingFiles,
  ciResult,
  runningCi,
  onRunCi,
  onDownloadZip,
}: Props) {
  const [selectedPath, setSelectedPath] = useState<string>(
    '.agents/skills/manuscripts-genizah/scripts/enhance_manuscript.py'
  );
  const [copied, setCopied] = useState(false);

  const activeFile = files.find((f) => f.relPath === selectedPath) || files[0] || null;

  const handleCopy = async () => {
    if (!activeFile) return;
    await navigator.clipboard.writeText(activeFile.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleDownloadSingle = () => {
    if (!activeFile) return;
    const blob = new Blob([activeFile.content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = activeFile.relPath.split('/').pop() || 'file.txt';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-10">
      {/* Lead Editorial Intro & Primary Actions */}
      <section className="flex flex-col lg:flex-row lg:items-end justify-between gap-6 border-b border-[#E2DBD0] pb-8">
        <div className="space-y-2 max-w-3xl">
          <div className="text-xs text-[#57534E] flex flex-wrap items-center gap-2">
            <span>בסיס הייחוס: ענף sefer-issur-ve-heter (4c7d9bc)</span>
            <span aria-hidden="true">·</span>
            <span>מקור אמת יחיד ב-Python</span>
            <span aria-hidden="true">·</span>
            <span>ללא שבירת דגלי CLI קיימים</span>
          </div>
          <h1 className="text-3xl lg:text-4xl font-serif font-medium tracking-tight text-[#1C1917] [text-wrap:balance]">
            חבילת השדרוג v3.6 — תיקוני Or 2525, CI ירוק ומחברת Colab GPU
          </h1>
          <p className="text-[15px] text-[#57534E] leading-relaxed">
            כולל את כל תיקוני הבדיקה על <span className="font-mono text-[#1C1917]">BL Or. 2525</span>: תיקון באג ה-<span className="font-mono text-[#1C1917]">%</span> ב-<span className="font-mono text-[#1C1917]">scribe_anchor.py</span> ו-<span className="font-mono text-[#1C1917]">verify_htr_consensus.py</span>, שחזור <span className="font-mono text-[#1C1917]">setup_htr_linux.sh</span> ותיקיית <span className="font-mono text-[#1C1917]">visual_charts/</span>, סינון שולי דף ריקים מדיו, תיקון גלאי מילת השמירה (<span className="font-mono text-[#1C1917]">catchword.png</span>) ב-4584×6076, ניסיונות חוזרים בהורדת OPenn ומחברת <span className="font-mono text-[#1C1917]">Google Colab T4 GPU</span> חינמית לאימון סופר מהיר.
          </p>
        </div>

        <div className="flex items-center gap-3 shrink-0">
          <button
            type="button"
            onClick={onRunCi}
            disabled={runningCi}
            className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-medium border border-[#1E3A8A] text-[#1E3A8A] hover:bg-[#1E3A8A]/5 transition-colors disabled:opacity-50 whitespace-nowrap shrink-0"
          >
            <Play className="w-4 h-4" />
            {runningCi ? 'מריץ בדיקות CI...' : 'הרץ בדיקות CI בשרת'}
          </button>
          <button
            type="button"
            onClick={onDownloadZip}
            disabled={files.length === 0}
            className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-medium bg-[#1E3A8A] text-white hover:bg-[#1E3A8A]/90 transition-colors disabled:opacity-50 whitespace-nowrap shrink-0"
          >
            <Download className="w-4 h-4" />
            הורד חבילת v3.6 (ZIP)
          </button>
        </div>
      </section>

      {/* Live CI Results Strip */}
      {ciResult && (
        <section className="border border-[#E2DBD0] bg-[#F3EFE8] p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#E2DBD0] pb-3">
            <div className="flex items-center gap-2.5">
              <Terminal className="w-4 h-4 text-[#1E3A8A]" />
              <h2 className="text-lg font-serif font-medium text-[#1C1917]">
                תוצאות הרצת CI חיה על קובצי v3.6 (17 בדיקות)
              </h2>
            </div>
            <div className="text-xs text-[#57534E] font-mono tabular-nums flex items-center gap-2">
              <span className={ciResult.allPassed ? 'text-[#14532D] font-medium' : 'text-[#9A3412] font-medium'}>
                {ciResult.allPassed ? 'כל הבדיקות עברו בהצלחה' : 'נמצאו כשלים'}
              </span>
              <span aria-hidden="true">·</span>
              <span>{new Date(ciResult.ranAt).toLocaleTimeString('he-IL')}</span>
            </div>
          </div>

          <div className="divide-y divide-[#E2DBD0]">
            {ciResult.checks.map((chk) => (
              <div key={chk.name} className="py-3 space-y-2">
                <div className="flex items-center justify-between gap-4 text-sm">
                  <span className="font-medium text-[#1C1917]">{chk.name}</span>
                  <div className="flex items-center gap-3 text-xs font-mono tabular-nums shrink-0">
                    <span className="text-[#57534E]">{chk.durationMs}ms</span>
                    <span className={chk.status === 'pass' ? 'text-[#14532D] font-medium' : 'text-[#9A3412] font-medium'}>
                      {chk.status === 'pass' ? 'עבר' : 'נכשל'}
                    </span>
                  </div>
                </div>
                <pre
                  dir="ltr"
                  className="text-xs font-mono bg-[#FBF9F5] border border-[#E2DBD0] p-3 text-[#292524] overflow-x-auto max-h-40 whitespace-pre-wrap"
                >
                  {chk.output}
                </pre>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Real Files Split Inspector */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        <div className="lg:col-span-4 space-y-1 border border-[#E2DBD0] bg-[#F3EFE8]/60">
          <div className="px-4 py-3 border-b border-[#E2DBD0] flex items-center justify-between text-xs text-[#57534E]">
            <span className="font-medium text-[#1C1917]">קובצי השדרוג v3.6 ({files.length} + לוח PNG)</span>
            <span className="font-mono tabular-nums">
              {files.reduce((acc, f) => acc + f.lineCount, 0)} שורות
            </span>
          </div>
          {loadingFiles ? (
            <div className="p-6 text-sm text-[#57534E]">טוען קבצים מהשרת...</div>
          ) : (
            <div className="divide-y divide-[#E2DBD0]">
              {files.map((item) => {
                const isSelected = activeFile?.relPath === item.relPath;
                return (
                  <button
                    key={item.relPath}
                    type="button"
                    onClick={() => setSelectedPath(item.relPath)}
                    className={`w-full text-right px-4 py-3.5 transition-colors block ${
                      isSelected ? 'bg-[#FBF9F5]' : 'hover:bg-[#FBF9F5]/60'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className={`text-sm font-medium truncate ${
                          isSelected ? 'text-[#1E3A8A]' : 'text-[#1C1917]'
                        }`}
                      >
                        {item.title}
                      </span>
                      <span className="text-xs font-mono tabular-nums text-[#57534E] shrink-0">
                        {item.lineCount}L
                      </span>
                    </div>
                    <div className="text-xs text-[#57534E] mt-1 leading-snug">{item.summary}</div>
                    <div className="text-[11px] text-[#78716C] mt-1.5 flex items-center gap-1.5">
                      <span>{item.category}</span>
                      <span aria-hidden="true">·</span>
                      <span>{item.baseBranchStatus}</span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        <div className="lg:col-span-8 border border-[#E2DBD0] bg-[#FBF9F5]">
          {activeFile ? (
            <>
              <div className="px-5 py-3.5 border-b border-[#E2DBD0] bg-[#F3EFE8] flex flex-wrap items-center justify-between gap-3">
                <div className="min-w-0">
                  <div dir="ltr" className="text-xs font-mono text-[#1C1917] truncate">
                    {activeFile.relPath}
                  </div>
                  <div className="text-xs text-[#57534E] mt-0.5">{activeFile.summary}</div>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <button
                    type="button"
                    onClick={handleCopy}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium border border-[#D6CEBE] bg-[#FBF9F5] text-[#1C1917] hover:bg-[#EBE6DF] transition-colors whitespace-nowrap"
                  >
                    {copied ? <Check className="w-3.5 h-3.5 text-[#14532D]" /> : <Copy className="w-3.5 h-3.5" />}
                    {copied ? 'הועתק' : 'העתק'}
                  </button>
                  <button
                    type="button"
                    onClick={handleDownloadSingle}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium border border-[#D6CEBE] bg-[#FBF9F5] text-[#1C1917] hover:bg-[#EBE6DF] transition-colors whitespace-nowrap"
                  >
                    <Download className="w-3.5 h-3.5" />
                    הורד קובץ
                  </button>
                </div>
              </div>
              <pre
                dir="ltr"
                className="p-5 text-xs font-mono leading-relaxed text-[#1C1917] overflow-auto max-h-[540px] bg-[#FBF9F5]"
              >
                {activeFile.content}
              </pre>
            </>
          ) : (
            <div className="p-8 text-sm text-[#57534E]">בחר קובץ להצגה.</div>
          )}
        </div>
      </section>

      {/* Verified Kraken & Sofer Mahir Models Table */}
      <section className="space-y-4 pt-2">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-xl font-serif font-medium text-[#1C1917]">
            מרשם מודלי HTR וסגמנטציית אזורים מאומתים ב-run_htr.py
          </h2>
          <span className="text-xs text-[#57534E]">
            אומתו ישירות מול Zenodo REST API ו-github.com/dstoekl/sofer_mahir
          </span>
        </div>

        <div className="overflow-x-auto border border-[#E2DBD0] bg-[#FBF9F5]">
          <table className="w-full text-right text-sm border-collapse">
            <thead>
              <tr className="border-b border-[#E2DBD0] bg-[#F3EFE8] text-xs text-[#57534E]">
                <th className="py-2.5 px-4 font-medium">מפתח CLI</th>
                <th className="py-2.5 px-4 font-medium">סוג</th>
                <th className="py-2.5 px-4 font-medium">קובץ מודל</th>
                <th className="py-2.5 px-4 font-medium">מקור / DOI</th>
                <th className="py-2.5 px-4 font-medium">תחום</th>
                <th className="py-2.5 px-4 font-medium">רישיון</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E2DBD0]">
              {MODEL_REGISTRY.map((m) => (
                <tr key={m.key} className="hover:bg-[#F3EFE8]/50">
                  <td className="py-2.5 px-4 font-mono text-xs font-medium text-[#1E3A8A]">{m.key}</td>
                  <td className="py-2.5 px-4 text-xs text-[#57534E] whitespace-nowrap">{m.kind}</td>
                  <td dir="ltr" className="py-2.5 px-4 font-mono text-xs text-[#1C1917] text-right">
                    {m.file}
                  </td>
                  <td dir="ltr" className="py-2.5 px-4 font-mono text-xs text-[#57534E] text-right">
                    {m.source}
                  </td>
                  <td className="py-2.5 px-4 text-xs text-[#1C1917]">{m.scope}</td>
                  <td
                    className={`py-2.5 px-4 text-xs font-medium whitespace-nowrap ${
                      m.license.includes('NC') ? 'text-[#9A3412]' : 'text-[#14532D]'
                    }`}
                  >
                    {m.license}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="text-xs text-[#57534E]">
          הערה טכנית מאומתת: ב-Zenodo, רשומת <span className="font-mono">18732245</span> של MiDRASH Geniza 01 כוללת רק קובץ metadata JSON, ואילו קובץ המודל עצמו (<span className="font-mono">MiDRASH_Gen_01.mlmodel</span>, 23MB) נמצא ברשומת <span className="font-mono">10.5281/zenodo.17931017</span> — לכן מפתח <span className="font-mono">geniza</span> מכוון אליה ישירות.
        </p>
      </section>
    </div>
  );
}
