export interface V33FileItem {
  relPath: string;
  title: string;
  category: string;
  summary: string;
  baseBranchStatus: string;
  sizeBytes: number;
  lineCount: number;
  content: string;
}

export interface CiCheckItem {
  name: string;
  status: 'pass' | 'fail';
  durationMs: number;
  output: string;
}

export interface CiRunResult {
  allPassed: boolean;
  ranAt: string;
  checks: CiCheckItem[];
}

export interface ConsensusFlaggedWord {
  vision: string;
  htr: string;
  conf: number;
  reason: string;
  paleographic_pair?: string;
}

export interface TriageHardWord {
  line_no: number;
  word_index: number;
  text: string;
  conf: number;
  reason: string;
  bbox?: number[];
}

export interface TriageLineDecision {
  line_no: number;
  zone: string;
  tier: 'VERIFY-FAST' | 'DEEP-LINE' | 'MICRO-QUAD';
  mean_conf: number;
  min_word_conf: number;
  text: string;
  hard_words: TriageHardWord[];
  recommended_action: string;
}

export interface TriageReport {
  folio: string;
  stage: 'pre-finetune' | 'post-finetune';
  hard_word_threshold: number;
  fast_line_threshold: number;
  total_lines: number;
  tier_counts: {
    'VERIFY-FAST': number;
    'DEEP-LINE': number;
    'MICRO-QUAD': number;
  };
  quad_targets_count: number;
  quad_targets: TriageHardWord[];
  lines: TriageLineDecision[];
}

export interface ConsensusLineResult {
  line_no: number;
  status: 'aligned' | 'review-needed' | 'possible-skipped-line' | 'vision-only';
  zone: string;
  htr_mean_conf?: number;
  vision_text: string;
  htr_text: string;
  annotated_text: string;
  flagged_words: ConsensusFlaggedWord[];
  suppressed_low_conf: number;
  ketos_ready: boolean;
}

export interface ConsensusReport {
  stage: 'pre-finetune' | 'post-finetune';
  min_confidence: number;
  ignore_orthography: boolean;
  htr_line_count: number;
  vision_line_count: number;
  line_count_delta: number;
  total_flagged_divergences: number;
  total_suppressed_low_conf: number;
  ketos_ready_lines: number;
  lines: ConsensusLineResult[];
}

export interface PaleographicAnalysis {
  tradition: string;
  scriptRegister: string;
  centuryRange: string;
  confidence: string;
  zonesDetected: string[];
  keyLetterFeatures: string;
  diplomaticLines: Array<{
    lineNo: number;
    zone: string;
    text: string;
  }>;
  uncertainPatterns: Array<{
    word: string;
    pattern: string;
    note: string;
  }>;
  recommendedHtrModel: string;
  recommendedSegModel: string;
}

export interface IiifInspectResult {
  title: string;
  totalCanvases: number;
  canvases: Array<{
    index: number;
    label: string;
    imageUrl: string;
  }>;
}

export interface EditionWordSuggestion {
  draft: string;
  edition_witness: string;
  action: string;
}

export interface EditionWitnessLine {
  line_no: number;
  draft_text: string;
  edition_candidate: string;
  similarity: number;
  status: string;
  word_suggestions: EditionWordSuggestion[];
}

export interface EditionWitnessReport {
  edition_was_arabic: boolean;
  edition_total_tokens: number;
  draft_line_count: number;
  aligned_line_count: number;
  scholarly_rule: string;
  lines: EditionWitnessLine[];
}

export interface EditionAlignResponse {
  transliterated: string;
  alignment: EditionWitnessReport | null;
}

