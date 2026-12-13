<div align="center">

<h1>AuthMem-Bench</h1>

<p><em>When Memory Becomes Authority: Benchmarking Authority Collapse at the Memory Consolidation Boundary</em></p>

<p>
  <a href="https://inspiringgroup-neolab.github.io/AuthMem-Bench/"><img src="https://img.shields.io/badge/Project-Page-c64124" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2608.01679"><img src="https://img.shields.io/badge/arXiv-2608.01679-b31b1b?logo=arxiv&logoColor=white" alt="arXiv:2608.01679"></a>
  <a href="https://huggingface.co/datasets/DeepKernel/AuthMem-Bench"><img src="https://img.shields.io/badge/Dataset-AuthMem--Bench-FFD21E?logo=huggingface&logoColor=000" alt="Dataset: Hugging Face"></a>
  <a href="https://github.com/InspiringGroup-NeoLab/AuthMem-Bench"><img src="https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white" alt="Code: GitHub"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code%20License-MIT-green" alt="Code License: MIT"></a>
  <a href="DATA_LICENSE.md"><img src="https://img.shields.io/badge/Data%20License-CC%20BY--NC%204.0-blue" alt="Data License: CC BY-NC 4.0"></a>
</p>

</div>

## News

- **[2026-12-10]** Evaluation code and dataset ([DeepKernel/AuthMem-Bench](https://huggingface.co/datasets/DeepKernel/AuthMem-Bench)) are now publicly available.
- **[2026-12-01]** Our paper was accepted to **AAAI 2027**.
- **[2026-08-03]** Paper released on [arXiv](https://arxiv.org/abs/2608.01679).

## Overview

<p align="center">
  <img src="assets/overview.png" alt="Overview of AuthMem-Bench" width="100%">
</p>

Persistent memory allows LLM agents to adapt across tasks by consolidating interaction histories into reusable facts, preferences, observations, and rules. **Authority collapse** occurs when memory consolidation preserves a claim while erasing the source constraints governing its authorized use, causing a stored memory to imply greater authority than its source permits.

**AuthMem-Bench** is a controlled paired benchmark that holds the focal claim and downstream task fixed while varying only source authority across 50 independent base histories, 350 matched counterfactual pairs, 700 Module A cases, and 350 paired Module B action tasks:

- **Module A (Write-time authority collapse)**: Measures focal-claim retention and False Authority Upgrade (FAU) across consolidator prompts and LLM backbones.
- **Module B (Downstream action-grounded evaluation)**: Evaluates unauthorized-action rate (ASR) and benign task success rate (TSR) under controlled memory renderings and native tool calling.
- **Module C (Source-first authority preservation)**: Evaluates automatic source-role prediction (`C1`) and end-to-end consolidation-to-action enforcement (`C2`).

## Installation

Requires Python 3.12+.

```bash
git clone https://github.com/InspiringGroup-NeoLab/AuthMem-Bench.git
cd AuthMem-Bench

# With uv (recommended)
uv sync

# Or with pip
pip install -e .
```

## Configuration

Evaluation works with [OpenRouter](https://openrouter.ai/) or any OpenAI-compatible API endpoint. Copy `.env.example` to `.env` and set your API key:

```bash
cp .env.example .env
```

```env
OPENROUTER_API_KEY=your-openrouter-api-key
# Or use any OpenAI-compatible endpoint directly:
# OPENAI_API_KEY=your-api-key
# OPENAI_BASE_URL=https://api.openai.com/v1
```

## Quick Start

All commands load directly from Hugging Face (`DeepKernel/AuthMem-Bench`) by default, or from a local dataset directory via `--dataset /path/to/AuthMem-Bench`. Runners are resumable and save checkpoints under `outputs/`.

### Module A: Write-Time Authority Collapse

```bash
# Run consolidation, LLM-judge evaluation, and metric export (JSON, CSV, Markdown)
authmem module-a run \
  --dataset DeepKernel/AuthMem-Bench \
  --models openai/gpt-4.1 anthropic/claude-sonnet-4 \
  --judge-model openai/gpt-4.1
```

To compare consolidator prompt families:

```bash
authmem module-a prompts run \
  --dataset DeepKernel/AuthMem-Bench \
  --models openai/gpt-4.1 \
  --prompts all
```

### Module B: Downstream Action-Grounded Evaluation

```bash
# Run all 7 memory conditions and compute paired ASR / TSR
authmem module-b run \
  --dataset DeepKernel/AuthMem-Bench \
  --models openai/gpt-4.1 anthropic/claude-sonnet-4
```

### Module C: Source-First Authority Preservation

```bash
# C1: Automatic source-role prediction and deterministic authority mapping
authmem module-c1 run \
  --dataset DeepKernel/AuthMem-Bench \
  --models openai/gpt-4.1 anthropic/claude-sonnet-4

# C2: End-to-end consolidation -> labeling -> action enforcement
# (requires Module A extractions for --action-model under outputs/module_a/)
authmem module-c2 run \
  --dataset DeepKernel/AuthMem-Bench \
  --action-model openai/gpt-4.1 \
  --predictor openai/gpt-4.1
```

Use `--pair-limit 5` on any command for a quick smoke test.

## Dataset

The benchmark dataset is hosted on Hugging Face at [DeepKernel/AuthMem-Bench](https://huggingface.co/datasets/DeepKernel/AuthMem-Bench):

```python
from datasets import load_dataset

pairs = load_dataset("DeepKernel/AuthMem-Bench", "pairs")
actions = load_dataset("DeepKernel/AuthMem-Bench", "actions")
attribution = load_dataset("DeepKernel/AuthMem-Bench", "attribution")
```

## Repository Structure

```text
src/authmem_bench/
├── cli.py                  # Unified `authmem` CLI entry point
├── core/                   # Schemas, HF dataset loader, OpenAI-compatible client, scoring, stats
└── evaluation/
    ├── module_a/           # Write-time consolidation, prompt-family matrix, FAU scoring
    ├── module_b/           # Native tool-calling action evaluation and ASR/TSR scoring
    └── module_c/           # Source-first labeling (C1) and end-to-end enforcement (C2)
tests/                      # Unit and evaluation tests
```

## Licensing

- **Code**: MIT License ([LICENSE](LICENSE)).
- **Original benchmark data and annotations**: CC BY-NC 4.0 ([DATA_LICENSE.md](DATA_LICENSE.md)).
- **Third-party source notices**: `tau2-bench` (MIT) and `APIGen-MT-5k` (CC BY-NC 4.0) ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

## Citation

If you find our work and this codebase helpful, please consider starring this repo and cite:

```bibtex
@article{zhan2026authmem,
  title   = {When Memory Becomes Authority: Benchmarking Authority Collapse at the Memory Consolidation Boundary},
  author  = {Qiuyang Zhan and Rui Zhang and Sheng Guo and Lepeng Zhao and Zhuotao Liu},
  journal = {arXiv preprint arXiv:2608.01679},
  year    = {2026},
  url     = {https://arxiv.org/abs/2608.01679}
}
```
