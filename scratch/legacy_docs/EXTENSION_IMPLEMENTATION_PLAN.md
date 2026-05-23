# Major Extension Implementation Plan: Low-Resource Indic Word Alignment

Source note: the user requested `EXTENSION_PLAN.md` in the project root, but no such root file is present in this checkout. This plan is derived from `scratch/EXTENSION_PLAN.md` and mapped onto the current `BilingualEmbeddings` package after the BhaashikKit-style refactor.

## 1. Goal

Implement a reproducible low-resource Indic word-alignment pipeline using ISO 639-3
language codes internally for:

- Awadhi (`awa`)
- Bhojpuri (`bho`)
- Braj (`bra`)
- Magahi (`mag`)
- Maithili (`mai`)
- Marwari (`mwr`)
- Nepali variant (`npi`)
- Hindi (`hin`) as the primary bridge language

The target system combines:

- Indic-focused transformer backbone, preferably IndicBERTv2 after verifying the exact Hugging Face checkpoint IDs.
- Tokenizer extension and embedding transplant for low-resource Indic varieties.
- Continued pretraining with MLM and TLM.
- Bilingual embedding anchors trained from monolingual and parallel data.
- Lexical alignment loss for explicit word-level grounding.
- Optional mBERT teacher distillation for cross-lingual stability.
- Alignment fine-tuning and extraction compatible with the existing `biembed`/`bhaashik.embeddings` framework.

## 2. Design Constraints

- Preserve current public namespaces: `bhaashik.embeddings`, `biembed`, `bi_embed`, and `bilingual_embeddings`.
- Keep `biembed` as the primary CLI prefix; retain existing `be-*` aliases for compatibility.
- Do not vendor or mix external repositories into this repository. External projects such as GlotLID and BhaashiPyAlign must remain optional sibling or environment dependencies.
- Keep large corpora, checkpoints, and generated model artifacts out of git.
- Make heavy model functionality optional through extras and pytest markers.
- Keep the minimal pipeline usable on CPU with tiny fixtures; full experiments can require GPU.

## 3. Current Baseline To Extend

The repository already includes:

- Domain-adaptive MLM pretraining in `bilingual_embeddings/pretrain/`.
- NMT fine-tuning in `bilingual_embeddings/nmt/`.
- Dedicated alignment-layer training in `bilingual_embeddings/alignment/alignment_trainer.py`.
- Alignment extraction in `bilingual_embeddings/alignment/dedicated_layer.py`.
- Shared vocabulary utilities in `bilingual_embeddings/vocab/shared_vocab.py`.
- End-to-end orchestration in `scripts/train_bilingual_transformer.py`.
- CLI entry points for training, alignment, evaluation, corpus cleaning, language ID, and word alignment.

The extension should evolve these modules rather than adding a separate, incompatible pipeline.

## 3.1 Implementation Status

Completed in the current extension branch:

- ISO 639-3 Indic language registry and alias canonicalization.
- Indic normalization package and `biembed indic-normalize` / `biembed-indic-normalize` CLIs.
- Seed lexicon extraction, merge, filter, and stats modules with `biembed lexicon` / `biembed-lexicon`.
- Supervised bilingual anchor mapping and nearest-neighbor mining with `biembed anchors` / `biembed-anchors`.
- Tokenizer candidate selection and tokenizer extension planning with `biembed tokenizer select`.
- Embedding transplant artifact generation with `biembed tokenizer transplant`.
- MLM/TLM pretraining data helpers and objective selection.
- Lexical anchor loss utilities.
- `mlm_tlm_lexical` Trainer integration that adds weighted lexical-anchor loss to the mixed MLM/TLM objective.
- Optional teacher distillation utilities and Trainer integration with hidden-state MSE, hidden-state cosine, and logits KL losses.
- Alignment fine-tuning lexical supervision that encourages lexicon-linked target tokens to attend to matching source tokens.
- End-to-end training script flags for alignment lexical supervision.
- Alignment evaluation package with Pharaoh parsing, sure/possible AER, precision, recall, and F1.
- Lexicon precision/coverage/MRR evaluation, tokenization fertility/UNK evaluation, and Markdown ablation report helpers.
- `biembed-evaluate --task alignment`, `lexicon`, `tokenization`, and `ablation-report` for JSON/Markdown reports.
- Lexicon rescoring with `biembed-lexicon score`.
- Anchor-vector smoke training and transformer loss-data export with `biembed-anchors train-fasttext` and `export-loss-data`.
- Config-driven orchestration in `scripts/train_bilingual_transformer.py` for Indic profiles, tokenizer modes, MLM/TLM objectives, teacher distillation, anchor artifacts, lexical supervision, phase selection, parallel-corpus mode, checkpointing, and ablation labels.
- Script/module-first CLI usage documented for notebooks and future Bhaashik workflows while retaining installed executable aliases.
- Documentation, example configs, optional dependency metadata, environment notes, and v5 release notes.

Current validation:

- `pytest -q`: 330 passed, 24 skipped after checkpointing phase.
- Focused extension completion tests: 62 passed before docs/notebook updates.
- `pytest -q`: 340 passed, 24 skipped after repository-local extension completion.

## 4. Target Architecture

### 4.1 Indic Language Profiles

Add `bilingual_embeddings/indic/`:

- `languages.py`: canonical language metadata, aliases, script expectations, bridge-language defaults, and supported low-resource profiles.
- `normalization.py`: Devanagari normalization, punctuation cleanup, nukta/diacritic policy, whitespace normalization, and configurable spelling variants.
- `pipeline.py`: reusable normalization and filtering pipeline for corpora before lexicon extraction, tokenizer adaptation, and training.

CLI:

- Add `biembed-indic-normalize` or a `normalize` subcommand under the main `biembed` CLI.
- Include examples for normalizing NLLB-style parallel files and monolingual files from `BHAASHIK_LOWRES_DATA_ROOT`.

### 4.2 Lexicon Construction

Add `bilingual_embeddings/lexicon/`:

- `extract.py`: extract candidate word pairs from parallel sentence pairs using co-occurrence, positional heuristics, and optional existing alignments.
- `merge.py`: merge mined lexicons with dictionaries and user-provided TSV files.
- `score.py`: score candidates with frequency, normalized edit distance, cognate/script similarity, bilingual embedding similarity, and alignment confidence.
- `io.py`: read/write TSV/JSONL lexicons with metadata and provenance.

CLI:

- Add `biembed-lexicon` with subcommands:
  - `extract`
  - `merge`
  - `score`
  - `filter`
  - `stats`

Output format:

- Prefer TSV for interoperability: `src_word`, `tgt_word`, `score`, `src_lang`, `tgt_lang`, `source`, `metadata`.
- Support JSONL when metadata is too rich for TSV.

### 4.3 Bilingual Embedding Anchors

Extend existing embedding and alignment modules:

- Reuse `bilingual_embeddings/models/fasttext.py` for subword-aware embeddings.
- Reuse and extend `bilingual_embeddings/alignment/mapping.py` for Procrustes/VecMap-style mapping.
- Add `bilingual_embeddings/anchors/` if the anchor logic becomes large enough:
  - `train.py`: train monolingual fastText embeddings.
  - `map.py`: learn bilingual mapping from seed lexicons.
  - `neighbors.py`: mine nearest-neighbor lexical anchors.
  - `losses.py`: convert anchors into training targets for transformer adaptation.

CLI:

- Add `biembed-anchors` with subcommands:
  - `train-fasttext`
  - `map`
  - `mine`
  - `export-loss-data`

Dependency policy:

- Keep fastText optional under a new or existing extra.
- Do not require MUSE/VecMap as a hard dependency; implement a lightweight supervised Procrustes baseline first.

### 4.4 Tokenizer Extension And Embedding Transplant

Add or extend `bilingual_embeddings/vocab/`:

- `token_selection.py`: select candidate tokens from low-resource corpora and lexicons.
- `tokenizer_extension.py`: add selected tokens to a Hugging Face tokenizer while preserving existing IDs.
- `embedding_transplant.py`: initialize new embeddings from:
  - identical normalized Hindi or Sanskritized forms,
  - edit-distance/cognate nearest neighbors,
  - bilingual embedding mapped vectors projected into the model embedding space,
  - fallback average/random initialization.

Expected config additions:

- `tokenizer_mode`: `reuse`, `shared`, `extend`.
- `max_added_tokens`.
- `min_token_frequency`.
- `lexicon_path`.
- `embedding_init_strategy`: `neighbor`, `average`, `random`, `bilingual_anchor`.

Tests:

- Use toy tokenizers and tiny embedding matrices.
- Verify no existing token IDs change.
- Verify added embeddings are initialized deterministically when a seed is set.

### 4.5 MLM/TLM Continued Pretraining

Extend `bilingual_embeddings/pretrain/`:

- `config.py`: add Indic extension fields while preserving current DAPT behavior.
- `data.py`: keep current MLM dataset support.
- `tlm_data.py`: concatenate parallel sentence pairs for TLM with segment/language metadata.
- `losses.py`: lexical anchor loss and optional alignment consistency loss.
- `mlm_trainer.py`: generalize to MLM-only, TLM-only, and combined MLM+TLM.

Training modes:

- `mlm`: monolingual continued pretraining.
- `tlm`: translation language modeling on parallel pairs.
- `mlm_tlm`: mixed batches.
- `mlm_tlm_lexical`: mixed batches plus lexical anchor loss.

The existing `PretrainConfig` defaults should remain backward compatible. The Indic profile can override the default base model after the exact IndicBERTv2 checkpoint is verified.

### 4.6 Teacher Distillation

Add `bilingual_embeddings/pretrain/distillation.py`:

- Load optional teacher model, initially mBERT.
- Compute distillation targets from hidden states and/or attention maps.
- Support loss types:
  - hidden-state cosine/MSE,
  - token-level KL divergence over masked positions,
  - attention consistency if stable enough.

Config additions:

- `teacher_model_name`.
- `distillation_weight`.
- `distillation_layers`.
- `distillation_loss`.
- `teacher_device`.

Default behavior:

- Disabled unless explicitly requested.
- Teacher loading must be lazy so ordinary imports do not load `torch` or `transformers`.

### 4.7 Alignment Fine-Tuning

Extend `bilingual_embeddings/alignment/alignment_trainer.py`:

- Add optional lexical supervision from lexicon or mined anchors.
- Add optional teacher/alignment consistency terms.
- Add configurable bridge-language handling for Hindi-centric pairs.
- Keep existing NMT + concentration-loss training as the default path.

Config additions:

- `lexicon_path`.
- `alignment_supervision_path`.
- `lexical_loss_weight`.
- `teacher_alignment_path`.
- `teacher_loss_weight`.
- `extract_alignment_method`: `argmax`, `inter`, `grow_diag`, `softmax_threshold`.

Extend `bilingual_embeddings/alignment/dedicated_layer.py`:

- Support loading tokenizer-extended checkpoints.
- Expose confidence scores and alignment probabilities for evaluation and lexicon mining.

### 4.8 Evaluation

Add or extend `bilingual_embeddings/evaluation/`:

- `alignment.py`: AER, precision, recall, F1, sure/possible alignment handling.
- `lexicon.py`: precision@k, coverage, MRR, and dictionary overlap.
- `tokenization.py`: fertility, OOV/UNK rates, average subwords per word, coverage by language.
- `reports.py`: JSON and Markdown experiment summaries.

CLI:

- Add `biembed-align-eval` or extend `biembed-evaluate` with:
  - `alignment`
  - `lexicon`
  - `tokenization`
  - `ablation-report`

Minimum reports:

- Zero-shot baseline.
- Fine-tuned baseline.
- IndicBERTv2 + MLM/TLM.
- Tokenizer extension ablation.
- Bilingual-anchor ablation.
- Teacher-distillation ablation.

### 4.9 Orchestration

Extend `scripts/train_bilingual_transformer.py` first, then consider moving orchestration into a package module once stable.

New script/CLI behavior:

- Add `--profile indic-lowres`.
- Add `--base-model` support for IndicBERTv2, with current default preserved until migration is validated.
- Add `--tokenizer-mode reuse|shared|extend`.
- Add `--lexicon-path`.
- Add `--anchor-embeddings-dir`.
- Add `--pretrain-objective mlm|tlm|mlm_tlm|mlm_tlm_lexical`.
- Add `--teacher-model`.
- Add `--distillation-weight`.
- Add `--alignment-supervision-path`.
- Add `--ablation-name`.
- Add examples for `bho-hin`, `mai-hin`, and CPU smoke tests.

Add config-file support:

- `configs/indic_lowres_alignment.example.yaml`.
- `configs/indic_lowres_alignment.minimal.yaml`.
- `configs/indic_lowres_alignment.strong.yaml`.

## 5. Implementation Phases

### Phase 0: Verification And Experiment Design

Tasks:

- Verify exact IndicBERTv2 Hugging Face checkpoint IDs before coding defaults.
- Enforce canonical ISO 639-3 language codes in configs, reports, and metadata. Accept
  shorter forms such as `hi` and `ne` only as input aliases.
- Inventory available monolingual, parallel, dictionary, and gold-alignment data.
- Define baseline language pairs for initial experiments, preferably `bho-hin` and `mai-hin`.

Deliverables:

- `configs/indic_lowres_alignment.example.yaml`.
- Dataset path conventions documented in README or a new docs page.
- Baseline experiment matrix.

Exit criteria:

- Every path and model ID required by the first baseline run is explicit.

### Phase 1: Baselines And Evaluation Harness

Tasks:

- Implement alignment evaluation metrics.
- Add tokenization coverage metrics.
- Add CLI/reporting support.
- Run current zero-shot and fine-tuned baselines with the existing alignment path.

Deliverables:

- `bilingual_embeddings/evaluation/alignment.py`.
- `bilingual_embeddings/evaluation/tokenization.py`.
- CLI help and examples.
- Baseline Markdown/JSON report format.

Exit criteria:

- Baseline runs produce comparable metrics without manual spreadsheet work.
- Unit tests cover AER/F1 edge cases.

### Phase 2: Indic Normalization And Lexicon Builder

Tasks:

- Add Indic language profiles.
- Implement normalization pipeline.
- Implement lexicon extraction, merging, scoring, filtering, and stats.
- Add CLI commands and examples.

Deliverables:

- `bilingual_embeddings/indic/`.
- `bilingual_embeddings/lexicon/`.
- `biembed-lexicon`.
- Tests with toy Devanagari and parallel fixtures.

Exit criteria:

- A seed lexicon can be generated from parallel data and dictionaries.
- Lexicon outputs are deterministic and documented.

### Phase 3: Bilingual Embedding Anchors

Tasks:

- Train or load fastText-style monolingual embeddings.
- Learn supervised bilingual mapping from seed lexicons.
- Mine nearest-neighbor anchors.
- Export anchor targets for transformer training.

Deliverables:

- Anchor training/mining modules.
- `biembed-anchors`.
- Tests for Procrustes mapping and nearest-neighbor mining on toy vectors.

Exit criteria:

- Anchor quality can be reported with precision@k and coverage.

### Phase 4: Tokenizer Extension And Embedding Transplant

Tasks:

- Select candidate tokens from corpora and lexicons.
- Extend Hugging Face tokenizers without changing existing IDs.
- Initialize new embeddings from lexical/cognate/bilingual-anchor neighbors.
- Save adapted tokenizer and model checkpoint.

Deliverables:

- Token selection and tokenizer extension modules.
- Embedding transplant module.
- CLI options integrated into training.
- Tests using tiny tokenizer/model fixtures.

Exit criteria:

- Tokenizer coverage improves on target language corpora.
- Existing model imports and non-transformer paths remain lazy.

### Phase 5: MLM/TLM Continued Pretraining

Tasks:

- Add TLM dataset support.
- Extend pretraining trainer to support mixed MLM/TLM batches.
- Add lexical anchor loss.
- Add checkpoint metadata recording objective mix and tokenizer changes.

Deliverables:

- Extended `PretrainConfig`.
- `tlm_data.py` and `losses.py`.
- CLI flags for pretraining objectives.
- CPU smoke test with a tiny model.

Exit criteria:

- Existing DAPT-only workflow remains compatible.
- New pretraining objectives run end-to-end on a tiny fixture.

### Phase 6: Optional Teacher Distillation

Tasks:

- Add lazy teacher-model loading.
- Implement hidden-state and/or token-level distillation losses.
- Integrate distillation into pretraining as an optional loss.
- Add safeguards for mismatched tokenizer outputs.

Deliverables:

- `pretrain/distillation.py`.
- Config and CLI flags.
- Tests with mocked tiny teacher/student models.

Exit criteria:

- Distillation is disabled by default.
- Enabling distillation changes the loss composition and is visible in logs/metadata.

### Phase 7: Alignment Fine-Tuning Extension

Tasks:

- Add lexical supervision to alignment trainer.
- Add extraction methods and confidence outputs.
- Integrate tokenizer-extended checkpoints.
- Keep dedicated alignment-layer API stable.

Deliverables:

- Extended `AlignmentTrainerConfig`.
- Updated `TransformerWordAligner`.
- Evaluation integration.
- CLI examples for minimal and strong setups.

Exit criteria:

- The minimal Indic pipeline trains and extracts alignments.
- The strong pipeline can include anchors and teacher losses.

### Phase 8: Documentation, Packaging, And Release

Tasks:

- Update `README.md`, `CHANGELOG.md`, and status docs.
- Add new extras to `pyproject.toml` only when dependencies are actually used.
- Add CLI help examples for all new commands.
- Add pytest markers for slow, model, GPU, GlotLID, and external-dependency tests.
- Build wheel/sdist and run import checks.

Deliverables:

- Updated docs and packaging.
- Passing unit and smoke tests.
- Release notes with known limitations.

Exit criteria:

- Existing tests continue to pass.
- New deterministic tests cover non-model logic.
- Optional heavy tests are marked and documented.

## 6. Minimal Pipeline

Implement this first:

1. Normalize low-resource Indic text.
2. Generate seed lexicon from parallel data and dictionaries.
3. Extend tokenizer with high-value low-resource tokens.
4. Continue pretraining with MLM/TLM.
5. Fine-tune alignment layer with concentration loss.
6. Evaluate against tokenization and alignment baselines.

This path avoids teacher distillation and bilingual-anchor losses until the baseline is measurable.

## 7. Strong Pipeline

Add after the minimal pipeline is stable:

1. Train fastText embeddings for each language side.
2. Map embeddings with supervised Procrustes using seed lexicons.
3. Mine bilingual lexical anchors.
4. Initialize added token embeddings from anchor neighbors.
5. Add lexical anchor loss during MLM/TLM.
6. Add optional mBERT teacher distillation.
7. Re-run ablations and compare against minimal setup.

## 8. Testing Strategy

Unit tests:

- Indic normalization idempotence and script handling.
- Lexicon extraction, merge precedence, score filtering, and deterministic output.
- Procrustes mapping on toy matrices.
- Token selection and tokenizer extension with stable original IDs.
- Embedding transplant fallback behavior.
- AER/F1/precision/recall metrics.
- CLI parser help for every new command.

Integration tests:

- Tiny tokenizer/model smoke tests for tokenizer extension and pretraining.
- Tiny parallel corpus run for alignment trainer.
- Optional model downloads only under explicit markers.

Markers:

- `slow`
- `requires_model`
- `requires_torch`
- `requires_transformers`
- `requires_gpu`
- `requires_glotlid`
- `requires_bhaashipyalign`

Expected command set:

- `pytest`
- `pytest -m "not slow and not requires_model"`
- `pytest -m requires_model`
- `python -m build`
- `pip check`

## 9. Dependency And Packaging Plan

Likely optional extras:

- `indic-align`: transformer training, tokenizers, datasets, accelerate, sentencepiece.
- `anchors`: fastText and optional nearest-neighbor utilities.
- `eval`: richer reporting dependencies if needed.

Policy:

- Do not move heavy transformer dependencies into core requirements.
- Do not make BhaashiPyAlign a hard dependency.
- Keep GlotLID as an external/repo-backed optional dependency.
- Update conda YAML files only after dependency choices are confirmed by implementation.

## 10. Data And Artifact Layout

Recommended external layout:

```text
$BHAASHIK_LOWRES_DATA_ROOT/
  corpora/
    nllb/{pair}/
    monolingual/{lang}/
  dictionaries/{pair}/
  alignments/gold/{pair}/
  models/
    biembed/
      {pair}/
        tokenizer/
        pretrain/
        nmt/
        alignment/
        anchors/
  reports/
    biembed/{pair}/
```

Repository layout:

```text
configs/
  indic_lowres_alignment.example.yaml
  indic_lowres_alignment.minimal.yaml
  indic_lowres_alignment.strong.yaml
docs/
  indic_lowres_alignment.md
```

No corpora or large model artifacts should be checked in.

## 11. Experiment Matrix

Initial pairs:

- `bho-hin`
- `mai-hin`

Ablations:

- Zero-shot mBERT/Awesome-Align style baseline.
- Existing fine-tuned alignment pipeline.
- Indic backbone + MLM/TLM.
- Indic backbone + tokenizer extension.
- Tokenizer extension + bilingual anchors.
- Tokenizer extension + bilingual anchors + teacher distillation.

Metrics:

- Alignment AER.
- Alignment precision, recall, F1.
- Lexicon precision@k and coverage.
- Tokenization fertility and OOV/UNK rate.
- Training/inference time and memory.

## 12. Risks

- IndicBERTv2 checkpoint names and variants must be verified before hard-coding defaults.
- Tokenizer extension can hurt high-resource bridge-language behavior if token selection is too aggressive.
- Low-resource corpora may be noisy; normalization and language ID filtering must be measurable.
- Parallel data may be translationese or partially misaligned, causing noisy lexical anchors.
- Teacher distillation can add substantial compute and can reinforce mBERT weaknesses for unsupported languages.
- Alignment metrics require gold data; without gold data, lexicon and tokenization metrics are only proxies.

## 13. Acceptance Criteria

The extension is ready for release when:

- Minimal pipeline runs end-to-end for at least one low-resource Indic pair.
- Evaluation reports compare at least baseline, MLM/TLM, and tokenizer-extension variants.
- New CLIs have useful `--help` text and runnable examples.
- Core imports remain lightweight and do not import `torch`, `transformers`, or plotting libraries unnecessarily.
- Existing tests pass, and new deterministic tests cover the added non-model logic.
- Heavy tests are opt-in and documented.
- README, changelog, status notes, requirements, TOML, and environment files reflect the new functionality.

## 14. Suggested PR/Commit Sequence

1. Evaluation harness and baseline reporting.
2. Indic language profiles and normalization.
3. Lexicon builder CLI.
4. Anchor embedding training/mapping/mining.
5. Tokenizer extension and embedding transplant.
6. MLM/TLM trainer extension.
7. Optional teacher distillation.
8. Alignment trainer supervision extensions.
9. End-to-end CLI/config integration.
10. Documentation, packaging, tests, and release cleanup.
