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

[Overview](#overview) · [Results](#phase-1-results) · [Framework](#framework) · [Roadmap](#roadmap) · [Reproduce](#reproduce-phase-1) · [Cite](#citation)

</div>

---

## Overview

Fine-tuning a language model can overwrite what it already knows (**catastrophic forgetting**). Retrieval (RAG) adds new context but does not change the model's weights.

This project asks: **can we find the parts of a model responsible for a behaviour, and then update only what is needed?**

> [!IMPORTANT]
> Only **Phase 1 (localization)** is done. It validates the method on a known circuit. It does not yet edit weights or reduce forgetting.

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

## Framework

```mermaid
flowchart LR
    A["1 · Analyzer<br/>find responsible parts<br/><b>active</b>"] --> M["2 · Modifier<br/>constrained update<br/>proposed"]
    M --> O["3 · Monitor<br/>test new and old skills<br/>proposed"]
    O -->|passes| C["Commit update"]
    O -->|fails| R["4 · Rollback<br/>restore checkpoint<br/>proposed"]
```

<details>
<summary><b>Guardrails</b></summary>

- **An activation is not a weight.** Claims about parameters need direct parameter experiments (Phase 3).
- **Separation of duties.** The Analyzer never changes weights, and the Modifier cannot approve its own edit.

</details>

## Roadmap

- [x] **Phase 0:** literature review and setup
- [x] **Phase 1:** IOI activation patching (6 and 150 prompts)
- [ ] **Phase 2:** MIB benchmark, position-resolved and path patching, SAEs *(next)*
- [ ] **Phase 3:** parameter-level validation
- [ ] **Phase 4:** Modifier prototype
- [ ] **Phase 5:** Monitor and Rollback loop
- [ ] **Phase 6:** Task A → Task B evaluation and thesis draft

## Reproduce Phase 1

Click **Open in Colab** above, choose a **T4 GPU** runtime, then **Run all**. Or install locally:

```bash
pip install "transformer_lens<4.0" einops torch matplotlib
```

<details>
<summary><b>📁 Repository contents</b></summary>

| Path | Contents |
| :--- | :--- |
| [`Phase_1_Identification/gpt_2_small/`](Phase_1_Identification/gpt_2_small/) | Phase 1 notebooks, script and earlier report |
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
