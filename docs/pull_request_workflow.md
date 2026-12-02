# Contributing with a pull request

Start from a real reproducible bug or a feature that solves a user need. For a larger change, discuss the expected behavior in a GitHub issue first. Do not create fake bugs for contribution counts.

1. Fork the repository on GitHub. Clone your fork and install the project with `python -m pip install -e .`.
2. Create a branch named after the task, for example `git switch -c batch-recursive-inputs`.
3. Change the smallest relevant modules and add a test demonstrating the behavior. Use the bundled tiny JSON and PNG samples when possible; do not commit model weights.
4. Run `python -m unittest discover -s tests -v` plus the CLI command your change affects.
5. Commit and push the branch to your fork. Open a PR against the original repository's `main` branch. Describe the behavior change, the commands you tested, and any limitations. Link the issue if there is one.

`src/visionforge/processing.py` is the shared annotation path, `dataset.py` aggregates image scores, and `reports.py` writes CSV/JSON. See [architecture.md](architecture.md) for the module boundaries.

