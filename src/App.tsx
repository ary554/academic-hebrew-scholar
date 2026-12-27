import { onAuthStateChanged, type User } from 'firebase/auth';
import JSZip from 'jszip';
import { Download } from 'lucide-react';
import { useEffect, useState } from 'react';
import { CleanMergeView } from './components/CleanMergeView';
import { ConsensusLabView } from './components/ConsensusLabView';
import { ErrorBoundary } from './components/ErrorBoundary';
import { ManuscriptCheckView } from './components/ManuscriptCheckView';
import { UpgradePackView } from './components/UpgradePackView';
import { auth } from './lib/firebase';
import type { CiRunResult, V33FileItem } from './types';

type TabId = 'upgrade' | 'consensus' | 'manuscript' | 'merge';

const NAV_TABS: Array<{ id: TabId; label: string }> = [
  { id: 'upgrade', label: 'חבילת v3.6, Colab ו-CI' },
  { id: 'consensus', label: 'הצלבה, עמימות ומהדורה' },
  { id: 'manuscript', label: 'בדיקת כתב יד ו-IIIF' },
  { id: 'merge', label: 'מיזוג נקי ל-main' },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('upgrade');
  const [files, setFiles] = useState<V33FileItem[]>([]);
  const [loadingFiles, setLoadingFiles] = useState(true);
  const [ciResult, setCiResult] = useState<CiRunResult | null>(null);
  const [runningCi, setRunningCi] = useState(false);

  const [user, setUser] = useState<User | null>(null);
  const [authReady, setAuthReady] = useState(false);

  const [sharedVisionText, setSharedVisionText] = useState<string | undefined>(undefined);
  const [sharedPattern, setSharedPattern] = useState<string | undefined>(undefined);

  useEffect(() => {
    const unsub = onAuthStateChanged(auth, (u) => {
      setUser(u);
      setAuthReady(true);
    });
    return unsub;
  }, []);

  useEffect(() => {
    fetch('/api/v33/files')
      .then((r) => r.json())
      .then((d) => {
        if (Array.isArray(d.files)) setFiles(d.files);
      })
      .finally(() => setLoadingFiles(false));
  }, []);

  const handleRunCi = async () => {
    setRunningCi(true);
    try {
      const res = await fetch('/api/v33/run-ci', { method: 'POST' });
      const data = await res.json();
      setCiResult(data);
    } finally {
      setRunningCi(false);
    }
  };

  const handleDownloadZip = async () => {
    if (files.length === 0) return;
    const zip = new JSZip();
    for (const f of files) {
      zip.file(f.relPath, f.content);
    }
    try {
      const binRes = await fetch('/api/v33/binary-assets');
      if (binRes.ok) {
        const binData = await binRes.json();
        if (Array.isArray(binData.assets)) {
          for (const asset of binData.assets) {
            zip.file(asset.relPath, asset.base64, { base64: true });
          }
        }
      }
    } catch {
      // keep text bundle even if binary endpoint is unavailable
    }
    const blob = await zip.generateAsync({ type: 'blob' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'academic-hebrew-scholar-manuscripts-v3.6.zip';
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleSendToConsensus = (visionText: string, pattern?: string) => {
    setSharedVisionText(visionText);
    if (pattern) setSharedPattern(pattern);
    setActiveTab('consensus');
  };

  return (
    <ErrorBoundary>
      <div className="min-h-screen flex flex-col bg-[#FBF9F5] text-[#1C1917]">
        {/* Strict 3-Zone Top Bar Contract */}
        <header className="sticky top-0 z-30 bg-[#FBF9F5]/95 backdrop-blur border-b border-[#E2DBD0]">
          <div className="max-w-[1360px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
            {/* Zone 1: Single-element display wordmark */}
            <button
              type="button"
              onClick={() => setActiveTab('upgrade')}
              className="text-xl font-serif font-bold tracking-tight text-[#1C1917] whitespace-nowrap shrink-0"
            >
              מעבדת פלאוגרפיה
            </button>

            {/* Zone 2: 4 clean single-line text nav links */}
            <nav className="hidden md:flex items-center gap-7 text-sm">
              {NAV_TABS.map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`py-1 transition-colors whitespace-nowrap shrink-0 border-b-2 ${
                    activeTab === tab.id
                      ? 'border-[#1E3A8A] text-[#1E3A8A] font-medium'
                      : 'border-transparent text-[#57534E] hover:text-[#1C1917]'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </nav>

            {/* Zone 3: 1 primary CTA */}
            <button
              type="button"
              onClick={handleDownloadZip}
              disabled={files.length === 0}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium bg-[#1E3A8A] text-white hover:bg-[#1E3A8A]/90 transition-colors disabled:opacity-50 whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" />
              הורדת חבילת v3.6
            </button>
          </div>

          {/* Mobile compact nav row */}
          <div className="md:hidden border-t border-[#E2DBD0] px-4 py-2 flex items-center gap-4 overflow-x-auto text-xs">
            {NAV_TABS.map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`whitespace-nowrap shrink-0 pb-0.5 border-b ${
                  activeTab === tab.id
                    ? 'border-[#1E3A8A] text-[#1E3A8A] font-medium'
                    : 'border-transparent text-[#57534E]'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </header>

        {/* Main Workspace */}
        <main className="flex-1 max-w-[1360px] w-full mx-auto px-6 py-8">
          {activeTab === 'upgrade' && (
            <UpgradePackView
              files={files}
              loadingFiles={loadingFiles}
              ciResult={ciResult}
              runningCi={runningCi}
              onRunCi={handleRunCi}
              onDownloadZip={handleDownloadZip}
            />
          )}

          {activeTab === 'consensus' && (
            <ConsensusLabView
              initialVisionText={sharedVisionText}
              initialPattern={sharedPattern}
            />
          )}

          {activeTab === 'manuscript' && (
            <ManuscriptCheckView
              user={user}
              authReady={authReady}
              onSendToConsensus={handleSendToConsensus}
            />
          )}

          {activeTab === 'merge' && <CleanMergeView files={files} />}
        </main>

        <footer className="border-t border-[#E2DBD0] py-5 mt-12">
          <div className="max-w-[1360px] mx-auto px-6 flex flex-wrap items-center justify-between gap-4 text-xs text-[#57534E]">
            <span>Academic Hebrew Scholar · חבילת שדרוג manuscripts-genizah v3.6 + מחברת Colab GPU</span>
            <span>מודל חינמי gemini-helium · עברית וערבית-יהודית · מקור אמת יחיד ב-Python</span>
          </div>
        </footer>
      </div>
    </ErrorBoundary>
  );
}
