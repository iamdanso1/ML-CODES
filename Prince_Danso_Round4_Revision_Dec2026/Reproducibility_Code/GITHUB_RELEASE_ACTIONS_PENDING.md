# GitHub release actions pending

The Round 4 code and outputs have been prepared locally. They have **not** yet been pushed to GitHub, and no public release tag or Zenodo DOI has been created.

Before publishing:

1. Obtain co-author agreement on a software licence. MIT is one possible permissive option, but no licence is applied in this archive pending author approval.
2. Confirm whether the NPA workbook and derived processed data may be redistributed. The raw workbook is excluded from the public release archive pending that decision.
3. Commit the revised notebook, source modules, pinned environment, execution log and non-restricted outputs to `https://github.com/iamdanso1/ML-CODES`.
4. Create an annotated version tag (proposed: `v0.4.0-round4`) only after both authors approve the content and licence.
5. Archive the tagged release with Zenodo and insert the DOI in the manuscript’s Data Availability statement.

Example commands (after review and licence approval):

```bash
git status
git add README.md DATA_ACCESS.md run_full_notebook_windows.bat requirements-audit-lock.txt notebooks/ src/ outputs/
git commit -m "Complete Round 4 reproducibility run and reviewer revisions"
git tag -a v0.4.0-round4 -m "Round 4 full-pipeline reproduction"
git push origin HEAD
git push origin v0.4.0-round4
```
