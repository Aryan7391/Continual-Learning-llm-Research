<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="Website/logo-dark.png">
  <img src="Website/logo.png" alt="Project logo" width="140">
</picture>

# Continual Learning in Large Language Models

**Causal identification of behaviour-associated components and a path towards selective model updating**

[![Live page](https://img.shields.io/badge/Live_Research_Page-Open-141413?style=for-the-badge)](https://aryan7391.github.io/Continual-Learning-llm-Research/)
[![Report](https://img.shields.io/badge/Phase_1_Report-PDF-C85A3F?style=for-the-badge)](Website/downloads/IOI_Circuit_Validation_Paper.pdf)
[![Open in Colab](https://img.shields.io/badge/Notebook-Open_in_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Aryan7391/Continual-Learning-llm-Research/blob/main/Phase_1_Identification/gpt_2_small/ps_1_gpt_2_small_150prompts.ipynb)
[![Video](https://img.shields.io/badge/Abstract-Video-3A76A8?style=for-the-badge)](Website/abstract.mp4)

**Aryan Chand** (`Aryan7391`) · MCA Final-Year Research Project · Birla Global University

[Overview](#overview) · [Results](#phase-1-results) · [Qwen](#qwen25-05b-results-early) · [Framework](#framework) · [Roadmap](#roadmap) · [Reproduce](#reproduce-phase-1) · [Cite](#citation)

</div>

---

## Overview

Fine-tuning a language model can overwrite what it already knows (**catastrophic forgetting**). Retrieval (RAG) adds new context but does not change the model's weights.

This project asks: **can we find the parts of a model responsible for a behaviour, and then update only what is needed?**

> [!IMPORTANT]
> The work so far is about **localization**: finding which parts matter and how they connect. It does not yet edit weights or reduce forgetting.

## Phase 1 results

Activation patching on all **144 attention heads** of GPT-2-small, on the Indirect Object Identification (IOI) task.

| | 6 prompt pairs | 150 prompt pairs |
| :--- | :---: | :---: |
| Top 15 heads found in the published circuit | **14 / 15** | **15 / 15** |
| Published head categories recovered | 6 of 7 | 6 of 7 |

**Previous Token heads**, the seventh category in [Wang et al.](https://arxiv.org/abs/2211.00593), do not appear in the top 15.

<details>
<summary><b>📊 Top 15 heads (150 prompts, all positions)</b></summary>

<br>

| Rank | Head | $\Delta$ Restoration | Published Role (Wang et al., 2022) |
| :---: | :---: | :---: | :--- |
| 1 | `L10H7` | `-0.5284` | Negative Name Mover |
| 2 | `L5H5` | `+0.2980` | Induction |
| 3 | `L8H6` | `+0.2724` | S-Inhibition |
| 4 | `L11H10` | `-0.2610` | Negative Name Mover |
| 5 | `L8H10` | `+0.2483` | S-Inhibition |
| 6 | `L7H9` | `+0.2311` | S-Inhibition |
| 7 | `L9H9` | `+0.1684` | Name Mover |
| 8 | `L3H0` | `+0.1253` | Duplicate Token |
| 9 | `L11H2` | `-0.1067` | Backup Name Mover |
| 10 | `L7H3` | `+0.1056` | S-Inhibition |
| 11 | `L10H0` | `+0.1049` | Name Mover |
| 12 | `L9H7` | `+0.0994` | Backup Name Mover |
| 13 | `L6H9` | `+0.0902` | Induction |
| 14 | `L9H6` | `-0.0592` | Name Mover *(negative score, unexpected)* |
| 15 | `L10H10` | `+0.0581` | Backup Name Mover |

On the 6-prompt run, `L6H0` (`+0.0502`) was the one head outside the published circuit. It drops out with 150 prompts.

</details>

<details>
<summary><b>⚙️ Experimental setup</b></summary>

- **Model:** `gpt2-small` (124M parameters, 12 layers × 12 heads)
- **Library:** `transformer_lens<4.0`
- **Patch hook:** `blocks.{L}.attn.hook_z`
- **Hardware:** Google Colab T4 GPU
- **Data:** 40 single-token names, 15 templates, 75/75 split on which listed name is correct
- **Example logit difference (first prompt pair):** clean `+3.3616`, corrupted `-2.4787`

$$\text{restoration} = \frac{\text{patched} - \text{corrupted}}{\text{clean} - \text{corrupted}}$$

</details>

<details>
<summary><b>🧪 Methodology lesson: corruption design matters</b></summary>

<br>

| Design | Change in the corrupted prompt | Effect |
| :--- | :--- | :--- |
| **Superseded** | Add a third name (`Mary and John` → `Alice and John`) | `John` still repeats, so repetition-tracking heads stay hidden |
| **Corrected** | Swap which name repeats (`John gave` → `Mary gave`) | S-Inhibition, Induction and Duplicate Token heads appear |

</details>

<details>
<summary><b>🚧 Limitations</b></summary>

- A replication of a published circuit, not a new discovery.
- Only `hook_z` was patched; no query/key/value or MLP patching.
- No position-by-position analysis.
- The official MIB benchmark split was not used.

</details>

## Qwen2.5-0.5B results (early)

The same patching method, applied to `Qwen/Qwen2.5-0.5B` (24 layers, 14 heads each). For maths and facts, a set of 8 parts (heads and MLPs) was picked on a few prompts, then tested **unchanged** on new prompts.

| New prompts | Pairs | Recovered by 8 parts | Left if muted | Random 8: recovered / left |
| :--- | :---: | :---: | :---: | :---: |
| Maths | 19 | **97%** | **5%** | 7% / 76% |
| Simple facts | 15 | **78%** | **26%** | 1% / 89% |

**Path patching** (direct links between the 8 parts, last position; a link counts at 5% or more):

| | Links found | Links among random parts | Pattern |
| :--- | :---: | :---: | :--- |
| Maths | 14 of 35 | 1 of 36 | Mostly a chain from head `16.8` through MLPs 16-20; MLP 20 has the strongest link to the answer (61%) |
| Simple facts | 4 of 32 | 0 of 36 | Parts feed the answer side by side (`21.6`, MLP 21, `21.1`, MLP 20) |

<details>
<summary><b>🚧 Limitations</b></summary>

- One small model, fewer than 20 pairs per task.
- The facts filter was changed after the first run (only 1 pair survived it). The parts and pass mark were not changed.
- Only maths and facts were tested on new prompts, not names, logic or grammar.
- It does not show where a single fact is stored, or that knowledge can be added without forgetting.

</details>

Full numbers: [results document](Phase_1_Identification/Qwen_2.5_0.5B/test_2/Qwen2.5-0.5B_domain_results.md).

## Framework

<p align="center">
  <img src="Website/framework.svg" width="460" alt="Framework: 1 Analyzer (active), 2 Modifier (proposed), 3 Monitor (proposed). If tests pass, commit the update. If they fail, 4 Rollback restores the old checkpoint.">
</p>

<details>
<summary><b>Guardrails</b></summary>

- **An activation is not a weight.** Claims about parameters need direct parameter experiments (Phase 3).
- **Separation of duties.** The Analyzer never changes weights, and the Modifier cannot approve its own edit.

</details>

## Roadmap

- [x] **Phase 0:** literature review and setup
- [x] **Phase 1:** IOI activation patching (6 and 150 prompts)
- [ ] **Phase 2:** MIB benchmark, position-resolved and path patching, SAEs *(in progress: first path patching done on Qwen2.5-0.5B)*
- [ ] **Phase 3:** parameter-level validation
- [ ] **Phase 4:** Modifier prototype
- [ ] **Phase 5:** Monitor and Rollback loop
- [ ] **Phase 6:** Task A → Task B evaluation and thesis draft

## Reproduce Phase 1

**GPT-2-small (IOI)**

Click **Open in Colab** above, choose a **T4 GPU** runtime, then **Run all**. Or install locally:

```bash
pip install "transformer_lens<4.0" einops torch matplotlib
```

**Qwen2.5-0.5B**

Run [`qwen-test-3.ipynb`](Phase_1_Identification/Qwen_2.5_0.5B/test_2/qwen-test-3.ipynb) on a T4 GPU, then paste the two cells from [`path_patching_cells.py`](Phase_1_Identification/Qwen_2.5_0.5B/test_2/path_patching_cells.py) into the same session.

<details>
<summary><b>📁 Repository contents</b></summary>

| Path | Contents |
| :--- | :--- |
| [`Phase_1_Identification/gpt_2_small/`](Phase_1_Identification/gpt_2_small/) | Phase 1 notebooks, script and earlier report |
| [`Phase_1_Identification/Qwen_2.5_0.5B/test_1/`](Phase_1_Identification/Qwen_2.5_0.5B/test_1/) | Qwen domain patching, switch-off and top-8 sets |
| [`Phase_1_Identification/Qwen_2.5_0.5B/test_2/`](Phase_1_Identification/Qwen_2.5_0.5B/test_2/) | Fresh-prompt test, path patching and results |
| [`Website/`](Website/) | Research page, video and downloads |
| [`research_papers_reference_list.html`](research_papers_reference_list.html) | Reading list |
| [`LICENSE`](LICENSE) | License |

</details>

## Citation

<details>
<summary><b>BibTeX</b></summary>

```bibtex
@misc{chand2026continual,
  author       = {Aryan Chand},
  title        = {Continual Learning in Large Language Models: Causal Identification of Behaviour-Associated Components and a Path Towards Selective Model Updating},
  year         = {2026},
  month        = {December},
  institution  = {Birla Global University},
  note         = {MCA Final-Year Research Project (Working Version 1.0, Phase 1 IOI Validation)},
  url          = {https://aryan7391.github.io/Continual-Learning-llm-Research/}
}
```

</details>

---

<div align="center"><i>— Aryan7391</i></div>
