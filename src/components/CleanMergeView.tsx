import { Check, Copy, Download, ShieldCheck } from 'lucide-react';
import { useState } from 'react';
import type { V33FileItem } from '../types';

interface Props {
  files: V33FileItem[];
}

export function CleanMergeView({ files }: Props) {
  const [osMode, setOsMode] = useState<'bash' | 'ps1'>('bash');
  const [copied, setCopied] = useState(false);

  const scriptFile = files.find((f) =>
    osMode === 'bash'
      ? f.relPath === 'scripts/merge_skills_to_main.sh'
      : f.relPath === 'scripts/merge_skills_to_main.ps1'
  );

  const handleCopy = async () => {
    if (!scriptFile) return;
    await navigator.clipboard.writeText(scriptFile.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleDownload = () => {
    if (!scriptFile) return;
    const blob = new Blob([scriptFile.content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = osMode === 'bash' ? 'merge_skills_to_main.sh' : 'merge_skills_to_main.ps1';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-8 max-w-4xl">
      <section className="border-b border-[#E2DBD0] pb-6 space-y-2">
        <div className="text-xs text-[#57534E]">
          מיזוג סלקטיבי מ-<span className="font-mono">sefer-issur-ve-heter</span> אל <span className="font-mono">main</span>
        </div>
        <h1 className="text-3xl font-serif font-medium text-[#1C1917]">
          מיזוג נקי ל-main ללא קובצי PDF כבדים (~72MB)
        </h1>
        <p className="text-sm text-[#57534E] leading-relaxed">
          ענף <span className="font-mono text-[#1C1917]">sefer-issur-ve-heter</span> כולל הן את שדרוגי הכישורים והן את
          תיקיית המהדורה (<span className="font-mono text-[#1C1917]">issur_veheter_edition/</span>, כולל 12 קובצי PDF ולוגי
          עבודה). הסקריפט להלן שולף אל <span className="font-mono text-[#1C1917]">main</span> אך ורק את{' '}
          <span className="font-mono text-[#1C1917]">.agents/skills</span>,{' '}
          <span className="font-mono text-[#1C1917]">ci_workflow_template.yml</span> ו-
          <span className="font-mono text-[#1C1917]">tests/test_manuscripts_v3_3.py</span>, ונעצר אוטומטית אם מזוהה קובץ
          מהמהדורה או PDF.
        </p>
      </section>

      {/* Include vs Exclude Clarity Grid */}
      <section className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="border border-[#E2DBD0] bg-[#FBF9F5] p-5 space-y-3">
          <div className="flex items-center gap-2 text-sm font-medium text-[#14532D]">
            <ShieldCheck className="w-4 h-4" />
            עובר אל main (נקי ומאומת ב-CI)
          </div>
          <ul className="space-y-1.5 text-xs font-mono text-[#1C1917]" dir="ltr">
            <li>.agents/skills/manuscripts-genizah/SKILL.md (v3.6)</li>
            <li>.agents/skills/manuscripts-genizah/scripts/enhance_manuscript.py</li>
            <li>.agents/skills/manuscripts-genizah/scripts/edition_witness.py</li>
            <li>.agents/skills/manuscripts-genizah/scripts/fetch_iiif.py</li>
            <li>.agents/skills/manuscripts-genizah/scripts/run_htr.py + setup_htr_linux.sh</li>
            <li>.agents/skills/manuscripts-genizah/scripts/triage_manuscript.py</li>
            <li>.agents/skills/manuscripts-genizah/scripts/verify_htr_consensus.py</li>
            <li>.agents/skills/manuscripts-genizah/scripts/scribe_anchor.py</li>
            <li>.agents/skills/manuscripts-genizah/scripts/disambiguate_word.py</li>
            <li>.agents/skills/manuscripts-genizah/references/judeo_arabic_lexicon.json</li>
            <li>.agents/skills/manuscripts-genizah/references/visual_charts/**</li>
            <li>notebooks/hebrew_manuscript_gpu_htr.ipynb (Colab T4 GPU)</li>
            <li>ci_workflow_template.yml + tests/test_manuscripts_v3_3.py (17 tests)</li>
          </ul>
        </div>

        <div className="border border-[#E2DBD0] bg-[#F3EFE8] p-5 space-y-3">
          <div className="text-sm font-medium text-[#9A3412]">
            נחסם ומוחרג מ-main (נשאר אך ורק בענף המהדורה)
          </div>
          <ul className="space-y-1.5 text-xs font-mono text-[#57534E]" dir="ltr">
            <li>issur_veheter_edition/pdfs/*.pdf (~72MB)</li>
            <li>issur_veheter_edition/.agents/teamwork/**</li>
            <li>issur_veheter_edition/a_pp*.md &amp; p1-p4_*.md</li>
            <li>issur_veheter_edition/uploaded_base/**</li>
          </ul>
        </div>
      </section>

      {/* Merge Script Viewer */}
      <section className="border border-[#E2DBD0] bg-[#FBF9F5]">
        <div className="px-4 py-3 bg-[#F3EFE8] border-b border-[#E2DBD0] flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-1 bg-[#E2DBD0]/60 p-1">
            <button
              type="button"
              onClick={() => setOsMode('bash')}
              className={`px-3 py-1 text-xs font-medium transition-colors ${
                osMode === 'bash' ? 'bg-[#FBF9F5] text-[#1E3A8A]' : 'text-[#57534E]'
              }`}
            >
              Linux / macOS (Bash)
            </button>
            <button
              type="button"
              onClick={() => setOsMode('ps1')}
              className={`px-3 py-1 text-xs font-medium transition-colors ${
                osMode === 'ps1' ? 'bg-[#FBF9F5] text-[#1E3A8A]' : 'text-[#57534E]'
              }`}
            >
              Windows (PowerShell)
            </button>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium border border-[#D6CEBE] bg-[#FBF9F5] hover:bg-[#EBE6DF]"
            >
              {copied ? <Check className="w-3.5 h-3.5 text-[#14532D]" /> : <Copy className="w-3.5 h-3.5" />}
              {copied ? 'הועתק' : 'העתק סקריפט'}
            </button>
            <button
              type="button"
              onClick={handleDownload}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-[#1E3A8A] text-white hover:bg-[#1E3A8A]/90"
            >
              <Download className="w-3.5 h-3.5" />
              הורד סקריפט
            </button>
          </div>
        </div>

        <pre dir="ltr" className="p-5 text-xs font-mono leading-relaxed text-[#1C1917] overflow-x-auto">
          {scriptFile?.content || 'טוען סקריפט...'}
        </pre>
      </section>
    </div>
  );
}
