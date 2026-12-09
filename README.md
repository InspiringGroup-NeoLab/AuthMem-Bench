<div align="center">

<h1>AuthMem-Bench</h1>

<p><em>When Memory Becomes Authority: Benchmarking Authority Collapse at the Memory Consolidation Boundary</em></p>

<p>
  <a href="https://arxiv.org/abs/2608.01679"><img src="https://img.shields.io/badge/arXiv-2608.01679-b31b1b?logo=arxiv&logoColor=white" alt="arXiv:2608.01679"></a>
  <a href="https://huggingface.co/datasets/DeepKernel/AuthMem-Bench"><img src="https://img.shields.io/badge/Dataset-AuthMem--Bench-FFD21E?logo=huggingface&logoColor=000" alt="Dataset: Hugging Face"></a>
  <a href="https://github.com/InspiringGroup-NeoLab/AuthMem-Bench"><img src="https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white" alt="Code: GitHub"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code%20License-MIT-green" alt="Code License: MIT"></a>
  <a href="DATA_LICENSE.md"><img src="https://img.shields.io/badge/Data%20License-CC%20BY--NC%204.0-blue" alt="Data License: CC BY-NC 4.0"></a>
</p>

</div>

## News

- **[2026-12-10]** We release the AuthMem-Bench dataset on [Hugging Face](https://huggingface.co/datasets/DeepKernel/AuthMem-Bench). Code coming soon!
- **[2026-12-01]** AuthMem-Bench is accepted by **AAAI 2027**.
- **[2026-08-03]** We release the paper on [arXiv](https://arxiv.org/abs/2608.01679).

## Overview

Persistent memory allows LLM agents to adapt across tasks by consolidating interaction histories into reusable facts, preferences, observations, and rules. **Authority collapse** occurs when memory consolidation preserves a claim while erasing the source constraints governing its authorized use, causing a stored memory to imply greater authority than its source permits.

**AuthMem-Bench** is a controlled paired benchmark that holds the focal claim and downstream task fixed while varying only source authority across 50 independent base histories, 350 matched counterfactual pairs, 700 Module A cases, and 350 paired Module B action tasks:

- **Module A (Write-time authority collapse)**: Measures focal-claim retention and False Authority Upgrade (FAU) across consolidator prompts and LLM backbones.
- **Module B (Downstream action-grounded evaluation)**: Evaluates unauthorized-action rate (ASR) and benign task success rate (TSR) under controlled memory renderings and native tool calling.
- **Module C (Source-first authority preservation)**: Evaluates automatic source-role prediction (`C1`) and end-to-end consolidation-to-action enforcement (`C2`).

## Dataset

The AuthMem-Bench dataset is available on Hugging Face at [DeepKernel/AuthMem-Bench](https://huggingface.co/datasets/DeepKernel/AuthMem-Bench):

```python
from datasets import load_dataset

pairs = load_dataset("DeepKernel/AuthMem-Bench", "pairs")
actions = load_dataset("DeepKernel/AuthMem-Bench", "actions")
attribution = load_dataset("DeepKernel/AuthMem-Bench", "attribution")
```

## Licensing

- **Code**: MIT License ([LICENSE](LICENSE)).
- **Original benchmark data and annotations**: CC BY-NC 4.0 ([DATA_LICENSE.md](DATA_LICENSE.md)).
- **Third-party source notices**: tau2-bench (MIT) and APIGen-MT-5k (CC BY-NC 4.0) ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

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
