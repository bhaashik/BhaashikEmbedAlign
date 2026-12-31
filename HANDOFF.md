# EmbedAlign handoff for Phase 5.6 R1

## Lightning automation

Start with the [CPU-to-GPU quickstart](scripts/lightning/README.md). It includes regression testing, persistent path restoration, private backups at both pauses and final worksheet import. Use one toolkit for all three repositories. Preserve the original run directory and store reviewed exports separately. Keep hosted wake, CUDA, charges and G05 pending until independently verified.

Local quickstart rehearsal with synthetic fixtures and preconfigured CPU dependencies passed 810 regression tests with 24 conditional skips. All four toy notebooks ran. After a process restart, full and LoRA training recovered from step 6 and reached 72. Chromium verified worksheet import and export across all three projects. The GPU preflight correctly blocked without CUDA. These checks leave the hosted campaign open.

Use the same lab and run ID on CPU and GPU. Only pass `--confirm-wake` after a real stop and wake on the corresponding machine.

Import `private/automation/<run>/results.json` into the [Lightning worksheet](docs/lightning-checklist-interactive.html). Keep lab files, logs, checkpoints and browser exports outside Git. The runner checks synthetic examples. Paid resource controls, private R1 authorization, hosted validation and final integration decisions remain manual.

The local CPU rehearsal passed all four toy notebooks and both training modes reached step 72. The dashboard, synthetic rating export, two-pass LaTeX build and worksheet JSON round trip passed. The GPU preflight recorded BLOCKED without CUDA and retained CPU evidence. A process restart does not test Studio storage or billing. Run `python3.12 scripts/lightning/selftest.py` for the eight offline toolkit checks.

C03 permits this toolkit and the listed documentation updates. Keep executable copies synchronized. Check the exact proposed diff with D01 before merging.

## D01 rerun and Lightning testing

[Lightning AI checklist](docs/lightning-checklist.md) · [Interactive Lightning worksheet](docs/lightning-checklist-interactive.html)

PyAlign `6a301b9`, EmbedAlign `a99cd8b` and MT `7b1fb60` passed D01. The
remote revisions matched, the whitespace checks were clean and the simulated
merges had no conflicts. The local record now has 14 passes, eight blocked
checks and no failures. This is a review of the listed baselines.

Review CPU proposals, traceability and exchange together with the matching sibling versions. Require G03 and representative workload measurements for GPU performance claims.

Use the blank 16-check worksheet for a separate hosted run. Record the actual
commit IDs in C03. Verify CPU recovery before allocating a GPU and confirm
shutdown in G06. Keep worksheet exports, evidence and private data outside
Git. Refresh D01 and D02 on the proposed integration before merging.

## Manual testing before merge

Use the [22-step checklist](docs/manual-testing.md) or download the [offline worksheet](docs/manual-testing-interactive.html). Start a new record for each set of three commit IDs. Inspect the DP proposals, segment IDs, gaps and duplicates in C06–C08. Check the embedding loss on both devices in C10 and G03.

Record failures and skipped work explicitly. Complete D01–D02 for each repository before recommending a merge. Hosted checks remain pending until a tester records evidence. Keep exported JSON, logs, credentials and private artifacts outside all checkouts. The blank checklist is shared across all three repositories. Keep the Markdown and HTML copies synchronized.

Use `refactor/corpus-alignment` for this checkout. Verify with `git branch --show-current` before running setup or refreshing an existing clone. Keep private inputs, outputs and checkpoints outside Git.

Before considering a merge to main, record the tested commit, host, device, commands, results and any failures. Review the diff and select only changes that passed manual testing.

Run the generated Colab and Kaggle setup cells in fresh sessions. Check that the local folder is BilingualEmbeddings and the active branch is refactor/corpus-alignment. Validate a synthetic alignment export before using private files.

For CPU training and GPU recovery exercises, follow the [MT terminal guide](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/docs/lightning-terminal.md). Toy03 and Toy04 use invented examples. Keep their scores separate from alignment and translation experiments.

Use the [MT notebook guide](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/docs/publication.md#from-a-notebook)
for the new publication ZIP. Phase 5.6 step 12 collects aggregate Markdown
and LaTeX tables plus two figures. Toy02 step 6 demonstrates the same
workflow with synthetic inputs. Exclude toy results from R1 evidence.
Retain the step 8 trial archive for cross-host comparisons and the step 10
analysis for diagnostics. Aggregate charts cannot recover original document
locations or establish sentence alignment quality.

[Host setup](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/docs/phase56-quickstart.md) · [Lightning accounts](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/docs/lightning-setup.md) · [Local troubleshooting](docs/TROUBLESHOOTING.md)

Only the verified private R1 development bundle goes to an authorized GPU host.
Keep alignment sources, predictions, review ZIPs and judgments out of Git.
Step 8 saves the trial. Steps 9–10 create a separate diagnostic ZIP.
Step 11 accepts independent reviewer exports. Review flags never change alignment labels automatically.

Work on `refactor/corpus-alignment`. The
[MT handoff](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/HANDOFF.md) tracks the shared experiment.
Use the [task menu](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/scripts/ui/README.md) or call the native
commands in the [workflow guide](docs/SENTENCE_ALIGNMENT.md). The menu is maintained in
BhaashikMTFinetuning so the three projects can use separate environments.

## Trace and compare

Materialize the plain-text reference documents with Git LFS. The MT
replay uses DocumentIndex to match both sides without changing the text.
Preserve ambiguous and missing positions for review. A same-line match
does not approve direction or translation quality. The R1 cohort is
development-only. Historical reservation membership remains unknown.

After matched GPU runs, compare extracted system folders with
platform_audit. Keep native Maithili separate from IndicTrans2's Maithili
proxy results for Bhojpuri and Magahi. Preserve model revisions, prediction
hashes and runtime reports privately. Never commit private inputs, traces,
holdout lists, model outputs or review decisions.

## Connect platform checks to error review

Use platform-audit for the same system across hosts. After verifying
the cohort, model revisions and decoding settings, use the
[MT evaluation guide](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/docs/analysis.md)
to compare systems within a host. The compare-runs action expects
extracted model folders. Select one language route at a time and inspect
the largest sentence-level losses. Use the paired GPU evaluator for the
formal comparison. Review signals can also reflect source alignment or
reference defects. Record those separately before changing any corpus.

## Regression checks

Use a dedicated environment with project dependencies, fastText and
the PyAlign sibling available. From this root run

```sh
PYTHONPATH=src:../BhaashikPyAlign/src python -m pytest -o addopts='' -q -rs
```

The CPU regression run passed 454 tests. The 24 skips were conditional
notebook checks for other hardware or host profiles. No hosted inference
results were produced by these tests.
