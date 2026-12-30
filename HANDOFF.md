# EmbedAlign handoff for Phase 5.6 R1

See [local troubleshooting](docs/TROUBLESHOOTING.md) and the
[publication summary workflow](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/docs/publication.md).
Use matched MT outputs for the summary. Keep proposal and review evidence separate.

[CPU lessons and GPU setup](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/docs/phase56-quickstart.md)
and [Lightning account guidance](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/docs/lightning-setup.md)
are maintained in MT. Practice interpreting numeric warnings in Toy02 before tracing real disagreements.
Toy results use invented English and Hindi text. Keep them separate from R1 evidence.

See the [GPU quickstarts](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/docs/phase56-quickstart.md)
and [host and review guide](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/docs/phase56-colab-kaggle.md).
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
