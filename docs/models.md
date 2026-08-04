# Models

Three models make up the system, each with a different role and a different
relationship to training. See `docs/architecture.md` for how they fit
together in the pipeline and `docs/papers_summary.md` for why each was
chosen from the three source papers.

| Role | Model | Params | Trained? | Serving format | Disk size |
|---|---|---|---|---|---|
| Orchestrator (schema linking) | `Qwen/Qwen2.5-7B-Instruct` | 7.61B | No — training-free, prompted only | AWQ 4-bit (`Qwen2.5-7B-Instruct-AWQ`) | 5.2GB |
| Writer (SQL generation) | `Qwen/Qwen2.5-Coder-7B-Instruct` | 7.61B | Yes — Phase 5 (SFT then RFT/DPO) | AWQ 4-bit (`Qwen2.5-Coder-7B-Instruct-AWQ`) for inference/baseline; QLoRA on the full-precision checkpoint for training | 5.2GB (AWQ) |
| Schema embedding retriever | `BAAI/bge-small-en-v1.5` | 33M | Yes — Phase 5 (HN-SupCon contrastive fine-tune) | full precision, served via `sentence-transformers` (no LLM-style quantized serving needed at this size) | 129MB |

Both 7B models share the same architecture shape (28 transformer layers,
3584 hidden size) — they're the general-purpose and code-specialized
variants of the same Qwen2.5 7B base, not different sizes. Both are capped
at 7B by explicit project constraint (fits one role per 16GB GPU; keeps the
deployability story honest — no larger model quietly doing the real work).

## Orchestrator — Qwen2.5-7B-Instruct

- **Why this one, not the Coder variant**: its job is logical planning,
  structured JSON pruning decisions, and role reasoning, with only simple
  exploratory SQL along the way (`SELECT DISTINCT ... LIMIT 10`-style
  profiling queries) — general instruction-following matters more than code
  specialization here.
- **Why not trained**: APEX-SQL's hypothesis-verification loop, which this
  role implements, is designed training-free in the source paper.
- Served via `scripts/serve_orchestrator.sh`, vLLM, GPU 0, port 8001.

## Writer — Qwen2.5-Coder-7B-Instruct

- **Why this one**: matches exactly what LitE-SQL itself fine-tunes, so its
  published recipe (SFT input template, DPO/RFT loss) applies directly
  without adaptation.
- **What gets trained on it** (Phase 5, not yet run): two stages —
  1. **SFT** on (question, schema, evidence) → SQL pairs built from
     BIRD-train / Spider 1.0-train, using LitE-SQL's exact input template.
  2. **RFT/DPO** on top of the SFT checkpoint: generate candidate SQL,
     execute it for real, label success/failure, build preference pairs
     (correct preferred over incorrect), DPO-tune.
  3. QLoRA throughout (rank sized for 16GB VRAM), not full fine-tuning —
     the paper trained at 4xA100 scale, this project runs on 2x16GB.
- The **base** (untrained) checkpoint is what's currently serving the
  Phase 4 baseline run — Phase 6 compares base-vs-fine-tuned writer inside
  the otherwise-identical pipeline, to isolate what the fine-tuning itself
  contributes.
- Served via `scripts/serve_writer.sh`, vLLM, GPU 1, port 8000.

## Schema embedding retriever — BAAI/bge-small-en-v1.5

- **Why this one**: off-the-shelf stand-in for LitE-SQL's own retriever
  base, before their contrastive fine-tuning. **Kept deliberately after
  measuring alternatives**: bge-base, bge-large and e5-base were all tried on
  the same 50-question BIRD sample and were *worse* (bge-large scored 28% SRR
  vs bge-small's 46% at top-25). Retrieval quality here was limited by what
  went into the indexed document, not by model capacity — adding BIRD's
  column/value descriptions (`src/execution/bird_descriptions.py`) more than
  tripled SRR on this same 33M model at no extra inference cost. See
  `experiments.md`, Phase 4.
- **Current (untrained) measured performance**: 73.3% Strict Recall Rate /
  91.3% mean Non-Strict Recall on a 30-question BIRD sample (Phase 2).
- **What gets trained on it** (Phase 5, not yet run): HN-SupCon
  (hard-negative supervised contrastive loss) fine-tuning, which
  specifically penalizes confusing semantically-similar-but-irrelevant
  columns — targeting the exact miss pattern already observed (odd/
  abbreviated column names, ID-style columns that share no vocabulary with
  the question).
- Used directly via `sentence-transformers`, no separate serving process —
  loaded in-process by `src/schema_index/embedding_index.py`.

## Serving notes (apply to both 7B models)

Both hit the same two infrastructure issues on this hardware (2x RTX 4070
Ti SUPER, 16GB each), worth keeping in mind for any future model swap:

1. Full bf16 weights for a 7B model (~15.2GB) leave no headroom on a 16GB
   card for any KV cache — both models are served via their official AWQ
   4-bit quantized checkpoint instead (~5.2GB weights each).
2. vLLM's flashinfer sampler JIT-compiles a CUDA kernel on first use and
   needs a full CUDA toolkit (`nvcc`), which isn't installed on this
   machine (only torch's bundled CUDA runtime is). Both serve scripts set
   `VLLM_USE_FLASHINFER_SAMPLER=0` and `--enforce-eager` to work around it.

See `docs/experiments.md` (Phase 3) for the full failure/fix trail.
