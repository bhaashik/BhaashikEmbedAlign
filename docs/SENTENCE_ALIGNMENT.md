# Sentence alignment for parallel corpus preparation

Use [PyAlign's importer](https://github.com/bhaashik/BhaashikPyAlign/blob/refactor/reconcile-pyalign/docs/PARALLEL.md)
to prepare `bhaashik.parallel/1` JSONL. This step needs NumPy and no model
downloads. After installing EmbedAlign use a new output filename per run.

```sh
biembed-sentence-align prepared/proposals.jsonl line.jsonl --method line
biembed-sentence-align prepared/proposals.jsonl dp.jsonl --method dp
```

From a source checkout the equivalent module is
`PYTHONPATH=src python -m bilingual_embeddings.corpus_repair.proposals`.

- **Preserve** keeps existing pairs and word links. Use this for previously
  annotated input. Realignment refuses rows with word links or predictions.
- **Line** is the default. It pairs segments in order and records any gaps.
- **DP** uses the existing global aligner for 1:1, 1:2, 2:1, 1:0 and 0:1
  proposals. Explicit blank fields form boundaries. Optional `--reversals`
  enables contiguous block reversal detection. The path records original
  target positions even after reordering. Batches split on document, paragraph,
  corpus, language or provenance changes. The default matrix cap is one
  million cells per block.

DP starts with the ratio of shorter to longer character length. An optional
`--glossary glossary.json` maps individual source words to target words.
With dictionary hits, lexical overlap contributes 65% and length 35%.
Without hits the glossary scorer halves the length score. To use trained
embeddings, pass a loaded BilingualSentenceScorer as
`SentenceScores(embeddings=scorer)` to `align(rows, "dp", scorer=...)`
in `bilingual_embeddings.corpus_repair.proposals`. That blend gives cosine
similarity 70% weight. You can also inject a custom scorer implementing
`compute_similarity_matrix`. Record the model revision with each experiment.

Scores are heuristic, not calibrated translation probabilities. The
`--threshold` option (default 0.55) flags weak matches for review. No
proposals are approved here. Realigned IDs derive from ordered segment IDs.
Keep the original preparation bundle for raw files and extra input metadata.
The command reports diagnostic counts and records its input and glossary
hashes. Open the output in PyAlign and inspect the review queues.

The original `DPSentenceAligner.align` API is unchanged. Use `align_path`
for ordered steps with gaps and original indices. The pipeline's
`bilingual_embeddings.data.loaders` readers return whitespace-tokenized
training data. Parallel input accepts JSONL, two-column TSV/CSV, spaced
triple bars or a source/target path mapping. Incomplete pairs raise an
error before training. Comparable text uses a line per document or one
text file per document in a directory.

## Checking direction and recovering omissions

```sh
biembed-sentence-align prepared/proposals.jsonl checked.jsonl --method preserve --check-direction
biembed-sentence-align prepared/proposals.jsonl gaps.jsonl --method dp --gap-aware --band 24 --check-direction
```

Start with preserve for human-aligned data. For Hindi paired with Bhojpuri,
Maithili or Magahi in either order (hin, bho, mai, mag with optional script
suffix), distinct marker votes are recorded under `parallel.direction`.
Both sides must agree with at least three total votes for a confident label.
Reversed, mixed and uncertain results add review flags. Short text, names
and shared vocabulary often give insufficient evidence. Unsupported pairs
pass through. No text or language tags are swapped.

Gap-aware DP scores neighbouring joins and explicit one-sided omissions
using length, character overlap, numerals and the configured sentence scorer.
It is monotonic and incompatible with reversals. Review gap rows before
export. Shared spelling can favour incorrect matches, especially in noisy
documents. The band follows relative position and is limited to one million
cells. Split long documents at known boundaries. Both checks are opt-in.

## Calibrated direction and assisted alignment

Collect independent labels with PyAlign's direction_review module. Use
representative documents with both orientations. Keep evaluation documents
separate. Fit on calibration labels only.

```sh
python -m biembed.corpus_repair.calibration labels.jsonl profile.json --minimum 10 --precision 0.95
biembed-sentence-align prepared/proposals.jsonl assisted.jsonl --method dp --gap-aware --direction-profile profile.json --dictionary words.json --vectors vectors.json
```

The profile selects the lowest marker threshold meeting the requested
fraction correct among decisive calls for each ordered language pair.
The minimum counts decisive calls across both orientations. This measures
in-sample agreement. Check each orientation on held-out labels before use.
A null threshold abstains. A missing supported pair raises an error.
Use --direction-profile with preserve to check existing pairs separately.

All three resources are optional. Use one language pair per dictionary
and vector file. A dictionary maps a source word to one string or a list
of alternatives, e.g. `{"रउआ":["आप","आप लोग"]}`. Matching uses NFC and
whitespace token boundaries. Unknown words leave length scoring intact.
The existing --glossary option retains its original behaviour.

Vectors are JSON in a shared bilingual space, e.g.
`{"source":{"रउआ":[1,0]},"target":{"आप":[1,0]}}`. Keep dimensions equal.
The scorer averages normalized known word vectors and blends positive
cosine similarity (70%) with lexical scoring (30%). When either side has
no usable vector, lexical scoring receives full weight. Gap-aware DP also
uses its existing length, overlap and number features. Resource hashes
travel with proposals. Recheck approval thresholds when changing resources.

## Validate direction and compare resources

PyAlign's **Calibrate direction** dialog accepts preserve proposals with
markers-v1 evidence. It can export labels and fit a profile locally.
For independent evaluation, label a second sample from different documents.
Run the following with the same minimum and precision as in the browser.

```sh
python -m biembed.corpus_repair.calibration labels.jsonl checked-profile.json --minimum 10 --precision 0.95 --validation heldout.jsonl
python -m biembed.corpus_repair.benchmark source.txt target.txt dictionary.json vectors.json --blocks 100 --seed 42
```

Validation rejects shared IDs, document IDs or normalized texts between
samples. Check calls / samples for coverage and correct / calls for
agreement. Zero calls means no precision estimate. Inspect missed and
false reversals separately. Validation labels never influence the fit.

The benchmark expects equal line counts and one sentence per line.
It samples ten-line blocks without replacement from complete blocks.
It compares all four resource settings on the same blocks before and
after deleting one internal target per block. Results include exact
source-only gap recovery, all proposed source-only gaps, intact 1:1
positions and surviving 1:1 positions. Output includes file hashes.
Keep evaluation material out of resource construction. The tool cannot
infer training provenance. Positional agreement cannot establish translation
quality. See the [BMM investigation](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/docs/BMM-CORPUS-REPAIR.md).

## Recover original documents before assigning splits

```sh
python -m biembed.corpus_repair.trace documents.jsonl pairs.jsonl trace.jsonl
python -m biembed.corpus_repair.cohorts reserved-proposals.jsonl queues --limit 100 --seed 42
```

Trace one language pair at a time. Each document object has a unique
document_id and arrays of source and target lines including blanks. Each
pair has id, source and target strings. The report lists one-based line
numbers for both orientations using NFC and collapsed whitespace. Require
one document, one occurrence per side, listed orientation and matching
line numbers for same-line. Offset, reversed, ambiguous and missing results
need inspection. A match locates a record. It cannot verify translation.

Recover the original document IDs in PyAlign before constructing the
reserved proposal pool. Keep entire reserved documents and any overlapping
sentences outside the training split. Cohorts samples independently by
document with one quota per ordered language pair. It excludes identical
sides and repeated normalized case-folded texts. A quota failure leaves
the output absent. Freeze the inputs, seed and software version. Give
identical copies of the calibration and validation files to independent
reviewers and adjudicate each queue separately in PyAlign.

## Recover ambiguous original positions

Run one complete trace per language pair, in unmodified archive order.

```sh
python -m biembed.corpus_repair.recovery trace.jsonl hints.jsonl
```

For each ambiguous pair, intersect source and target line numbers in
each candidate document. A single common position yields a provisional
suggestion. With multiple positions, require exactly one whose immediate
neighbours also match both sides at the preceding and following lines
in that document. Keep every alternative document in the evidence.
Exclude reversed candidates, missing records, ties and positions claimed
by multiple suggestions or already occupied by an exact match.

The method assumes contiguous input. Never apply it to shuffled samples
or traces filtered to just the ambiguous rows. These suggestions do not
prove semantic alignment. Pass the hints and original unresolved records
to the MT recovery screen before creating PyAlign review batches.

## Repeated bilingual blocks

```sh
python -m biembed.corpus_repair.blocks ordered-trace.jsonl ordered-pairs.jsonl repeated.jsonl
```

Run separately per pair with all original rows in archive order. Use
the exact same revision for both inputs. The procedure groups repeated
NFC and whitespace-normalized pairs and excludes prior recovery suggestions,
reversed candidates and uniquely located rows. Require a common set of
matching positions with as many positions as copies, and a consecutive
three-line run supported at every proposed location in every copy.
Runs may occur in different archive order.

The output is one provisional representative, including every member ID,
possible location and document. The first sorted location is a display
anchor. The true origin remains unresolved. Screen with the MT recovery
command using all reserves before human review. Keep the evidence with
the group, verify both translations and provenance, and count at most
one copy in a subsequent reviewed release.

## Development prediction diagnostics

```sh
python -m biembed.corpus_repair.mt_diagnostics predictions.jsonl
python -m biembed.corpus_repair.mt_diagnostics predictions.jsonl --nllb /path/to/local/nllb --limit 128
```

The report counts empty outputs, normalized copies, exact reference
matches and changes to digit sequences. Compare numeral changes against
those in the reference. An equivalent number in a different script
can trigger the check. Direction labels and proposal warnings define
overlapping diagnostic groups. Sum only disjoint groups. Rows without
proposal metadata are grouped separately.

With a local NLLB tokenizer and Transformers installed, compare source
pieces per whitespace word, unknown pieces and over-limit sequences per
direction. The limit includes language and other special tokens. Counts
use normalized source text. No checkpoint weights or remote code are needed.

## Phase 5.6 R1

Use the [R1 replay protocol](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/docs/phase56-r1.md) for the
reconstructed cohort. Preserve the original archive and manifest separately
if recovered. Historical membership cannot be verified from row counts.

From the parent directory of the three repositories, run

```sh
python BhaashikMTFinetuning/scripts/ui/launch.py trace --guide
python BhaashikMTFinetuning/scripts/ui/launch.py platform-audit nllb /private/colab/nllb /private/kaggle/nllb
```

Use the same cohort and settings on both hosts. A mismatch requires
investigation before combining any scores.
