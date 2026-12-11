# Repository Guidelines

## Project Structure

`AGENTS.md` holds contributor instructions. `phase1.md` records the assignment and links to the completed analysis. The `analysis/` directory contains the Python scripts, source records, corpus, tables, and graphs. See [the report](analysis/report.md) for the offline analysis command and dependencies. Put first-phase project notes in `phase1.md` and update this guide when contributors have a new workflow to follow. If you introduce source code, tests, or assets, document their locations here so the next contributor can find them.

The root `README.md` is the public project overview, and its screenshots are in `docs/screenshots/`.

## Experiments for Phases 2–5

The experiments folder contains the embedding, language modelling, neural network, and application code. The [experiment guide](experiments/README.md) links each report and gives training and demo commands. Generated metrics are stored in the output directory alongside the local model checkpoints.

## Local Development and Review

Markdown edits require no installation or build step. From the workspace root, use these PowerShell commands to inspect a change:

- `Get-ChildItem -Force` lists the top-level files, including hidden configuration files.
- `Get-Content -Raw .\phase1.md` reads the phase document. Substitute `AGENTS.md` to review this guide.

Open the edited file in a Markdown preview to check heading levels, lists, and code blocks. Follow any relative links you added and verify that command examples work from the directory named in the instructions.

## Markdown Style

Use one top-level heading for each populated document and descriptive second-level headings for major sections. Use backticks for paths and commands. When adding another phase document, follow the existing lowercase naming pattern, such as `phase2.md`.

## Change Submissions

This workspace has no Git history or pull request template. If you submit a change through Git, use a short, imperative subject such as `Document phase one objectives`. In the pull request description, identify the affected file, explain the change, and mention any commands or links you verified.
