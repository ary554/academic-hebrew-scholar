# Blind Agent Reviews (`benchmarks/agent_reviews/`)

This directory stores archived blind agent review decision JSON files (such as `for_antigravity/*.json` from `hark_agent_review.zip`), separated from human scholar verification.

## Governance Rules
1. **Reviewer Attribution:** Decisions here are attributed to their agent `verified_by` identifier (`agent_custom_edits` / `custom_edits_by_reviewer`), never `scholar_custom_edits`.
2. **Double-Read Gate (`agent_double_read`):** A draft line is updated ONLY when two independent blind agent reads agree with high confidence. Every other item (single read, disagreement, or uncertain/low confidence) is routed to `escalated_to_scholar`.
3. **Draft Status Preserved:** `gt_status` remains `draft_agent_gt` until a human scholar signs off.

## Importing `hark_agent_review.zip` & Side-by-Side Recompute
Place `hark_agent_review.zip` locally and run:

```bash
python3 .agents/skills/manuscripts-genizah/scripts/evaluate_pipeline.py import-agent-reviews \
  --zip hark_agent_review.zip \
  --agent-reviews-dir benchmarks/agent_reviews \
  --out-json benchmarks/results/agent_review_recomputed_comparison.json \
  --out-md benchmarks/results/agent_review_recomputed_comparison.md
```

Pass `--apply-to-drafts` if you also want high-confidence double-read agreements applied to `eval_gt/*.json` (preserving `gt_status = "draft_agent_gt"`).
