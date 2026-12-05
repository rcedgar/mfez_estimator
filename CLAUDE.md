# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

bash/ # bash scripts
py/ # python scripts
src/ # C++ source
bin/ # binary (probably just one mfez_estimator)
test_data/ # data for correctness and regression testing
test_output/ # output from validation test scripts

## Build and test

C++ is built with plain `g++ -std=c++17` commands in bash script bash/build.bash (there is no CMake, create
this script if it does not exist), binary bin/mfez_estimator, portable binary target CPU with AVX2 ok,
not newer ISA.

## CLI

Show usage if no command line, -h, --help or invalid command line.

Show command-line error after usage and a couple of blank lines with **COMMAND LINE ERROR*.

Keep repo README.md updated with description and usage.

## Rules

- **Experiments:** when asked to run an experiment, always create `bash/EXPERIMENT_NAME.bash` to run it. Write outputs directly to their final file under the repo root, not to a temp file that gets renamed, so progress can be watched (e.g. with `wc -l`).

- **Python:** run under WSL. Prefer core Python. If numpy, pandas or similar are needed, use the conda env `std` (`/home/bob/miniconda3/envs/std/bin/python`). The system `python` does not have them.

- **C++:** new code must not use exceptions (`throw`, `try` or `catch`). Avoid STL calls that can throw unless the alternative has a real performance cost. When a call may throw, guard it first with `asserta` (assert which is not conditional on DEBUG), except in hot loops.

- **Portability:** prefer code portable to Linux and Windows now, and to macOS later. Low priority, simplicity and robustness also important.

- **Testing:** run all tests under WSL and build the Linux binary in `bin/`, not a Windows exe.

## Repo-specific instructions for Claude

Claude has permission to add, commit and push to the default branch (probably main).

Write plans to `claude_plans/DESCRIPTIVE_NAME.md`.

Write scripts assuming current directory is bash/ or py, so repo paths are ../DIRNAME.
