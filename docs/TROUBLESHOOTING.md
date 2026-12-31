# Troubleshooting sentence alignment and tracing

Use the [manual testing checklist](manual-testing.md) to reproduce an issue with the public pilot or invented examples. Record the step ID, branch, commit, device and sanitized error. Keep detailed logs private.

See the [sentence alignment guide](SENTENCE_ALIGNMENT.md) for command examples.

| Problem | Recovery |
|---|---|
| biembed-sentence-align is unavailable | Activate the EmbedAlign environment, verify the checkout and install its project before running the command with --help. |
| Realignment rejects annotated input | Return to the original prepared proposals. Keep reviewed word links and predictions in their own version. Use preserve mode for checks on fixed boundaries. |
| Source and target direction looks wrong | Check language tags, original segment order and neighboring lines. Treat the direction signal as a reason for manual review. Never swap automatically. |
| Multiple original lines match one row | Retain all candidate locations and check document context. Mark unresolved provenance explicitly. Avoid selecting a location by score alone. |
| Translation results differ across hosts | Match the input digest, revisions, batch, beams, token limit, processor tags and row IDs. Compare predictions separately for each route. |

Keep traces and candidates private. For translation scoring and reviewer
reports see the [MT recovery guide](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/docs/troubleshooting.md).
