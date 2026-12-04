# Submission package — Team BoP

Prepared 4 December 2026.

## Submit

1. The report: `docs/EventFlow_Final_Report_8pages.pdf` (9 pages total; cover + 8 pages including references).
2. The Git repository URL: https://github.com/dondurmaB/FinalProjectAI2210
3. `submission.zip` if the submission portal accepts or requests a code archive.

The course brief explicitly requires the PDF and Git repository URL. Ensure the teaching team can access the repository; publishing the final files does not change repository visibility or access permissions. The presentation and oral examination are separate deliverables/events. No slide deck was found in this folder; presentation figures are in `results/figures/presentation/`.

## Included

Source, configurations, notebooks, tests, local/cluster launchers, pinned dependencies, the final PDF and report source, validation splits, experiment records, results tables/figures, and design/generation documentation. `PACKAGE_MANIFEST.sha256` inside the ZIP lists the included files and their hashes.

Raw CSVs are supplied separately through the course LMS. Local study materials, older reports, private workspace settings, Git history, caches, predictions and checkpoints are excluded. The owner's original local CSVs and prediction files are retained.

## Checks performed during preparation

- All 62 project tests passed after integrating the latest main branch, including the reporting smoke test.
- Installed project dependency versions matched `requirements.txt`.
- Final report has the team names, student IDs, results, references and AI-use statement; no TODO placeholders were found.
- Dataset checksums, frozen split structure and experiment records are checked during packaging validation.
- The ZIP is checked for integrity and matched against its file manifest.

No new full training run or final-test evaluation was performed for packaging. The supplied scores remain the recorded project results. See `README.md` to check the installation, retrain locally or reproduce the full analysis.
