# Continual Learning in Large Language Models

**Causal Identification of Behaviour-Associated Components and a Path Towards Selective Model Updating**

[![Live Research Page](https://img.shields.io/badge/Research_Page-Live_on_Vercel-141413?style=flat-square)](https://continual-learning-llm-7391.vercel.app/)
[![Status](https://img.shields.io/badge/Status-Phase_1_Validated-4D774E?style=flat-square)](#research-roadmap)
[![Model](https://img.shields.io/badge/Model-GPT--2--small_(124M)-3A76A8?style=flat-square)](#phase-1-ioi-circuit-validation)
[![Framework](https://img.shields.io/badge/Library-TransformerLens_<4.0-C85A3F?style=flat-square)](#reproducing-phase-1)

**Author:** Aryan Chand (`Aryan7391`)  
**Affiliation:** MCA Final-Year Research Project · Birla Global University, Bhubaneswar  
**Live Page:** [continual-learning-llm-7391.vercel.app](https://continual-learning-llm-7391.vercel.app/)

---

## Overview

Conventional fine-tuning updates parameters across a language model, frequently overwriting computations that support previously learned tasks (*catastrophic forgetting*). Conversely, retrieval and external memory (RAG) supply new context without integrating knowledge into the model's parameterized computation.

This project investigates an evidence-driven localization workflow—beginning with a reproducible **Phase 1 validation** of activation patching on GPT-2-small's Indirect Object Identification (IOI) circuit—to establish whether causal component identification can guide selective, regression-protected model updates.

---

## System Architecture

The project is organized around a four-stage closed-loop framework that separates causal localization from parameter modification and regression verification:

| Stage | Component | Status | Responsibility |
| :--- | :--- | :--- | :--- |
| **01** | **Analyzer** | **Active · Phase 1** | Runs activation patching (`blocks.{L}.attn.hook_z`), causal tracing, path patching, and SAEs to rank layers, heads, and features with reproducible intervention logs. |
| **02** | **Modifier** | Proposed | Applies a restricted parameter delta ($\Delta W$) or small versioned update module while saving a pre-update checkpoint and edit diff. Cannot self-approve its own edit. |
| **03** | **Monitor** | Proposed | Evaluates both target-task improvement and a separate prior-capability retention suite against pre-declared regression thresholds. |
| **04** | **Rollback** | Proposed | Commits passing updates to a versioned audit trail or deterministically restores the saved checkpoint when forgetting exceeds tolerance. |

### Scientific Guardrails
* **An activation is not a weight:** Activation patching demonstrates that replacing an internal activation causally shifts output under a defined prompt distribution; parameter-level claims require direct parameter interventions (Phase 3). No one-to-one mapping from facts to single neurons is assumed.
* **Strict separation of duties:** The Analyzer never silently modifies weights, and the Modifier cannot self-approve edits.

---

## Phase 1: IOI Circuit Validation

Phase 1 validates causal activation patching across all **144 attention heads** ($12\text{ layers} \times 12\text{ heads}$) of GPT-2-small on the Indirect Object Identification (IOI) task, progressing from 6 hand-written sentence pairs to **150 counterbalanced prompts** across 40 verified single-token names (ABB and ABA name orders).

### Experimental Setup
* **Model:** `gpt2-small` (124M parameters, 12L × 12H)
* **Library:** `transformer_lens<4.0`
* **Patch Hook:** `blocks.{L}.attn.hook_z` (all token positions patched)
* **Hardware:** Google Colab T4 GPU
* **Baseline Logit Difference:** Clean `+3.3616` · Corrupted `-2.4787`
* **Metric:** Normalized Logit-Diff Restoration:
  $$\text{restoration} = \frac{\text{patched\_diff} - \text{corrupted\_diff}}{\text{clean\_diff} - \text{corrupted\_diff}}$$

### Top Localized Attention Heads (150 Counterbalanced Prompts · All Positions)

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
| 14 | `L9H6` | `-0.0592` | Name Mover *(slight negative sign under all-position patching)* |
| 15 | `L10H10` | `+0.0581` | Backup Name Mover |

> **Key Note:** On the 6-prompt report run, `L6H0` (`+0.0502`, unlisted in Wang et al.) appeared at rank 15 (`14/15` matched). Scaling to 150 counterbalanced prompts drops `L6H0` out of the top 15 and brings `L9H6` (`-0.0592`) into the top 15 across all six functional head categories.

### Methodology Lesson: Corruption Design
* **Corrected Design (Swapped Repetition):** Swapping which name repeats (`"...John gave a drink to ___"` vs. `"...Mary gave a drink to ___"`) disrupts the repetition signal, exposing S-Inhibition, Induction, and Duplicate Token heads.
* **Superseded Design (3rd-Name Swap):** Introducing a third name (`"Mary and John"` $\rightarrow$ `"Alice and John"`) kept `John` as the repeating subject in both runs, hiding early- and mid-layer circuit heads.

---

## Scope Boundaries

### What Phase 1 Demonstrates
* Activation patching causally locates specific internal heads responsible for a well-defined behaviour in GPT-2-small.
* Independently reproduces the published IOI circuit across all six functional head categories on both 6-prompt and 150-prompt counterbalanced runs.
* Confirms that corruption design must disrupt the exact signal a component tracks, or real components will be under-reported.

### What Phase 1 Does Not Yet Claim
* Does not yet discover an unmapped circuit—IOI serves as a known ground-truth check of the localization pipeline.
* Does not yet demonstrate weight editing, new knowledge acquisition, or catastrophic forgetting reduction (Modifier, Monitor, and Rollback remain future phases).
* Does not yet benchmark against the full standardized MIB leaderboard split or run per-token position-resolved sweeps.

---

## Research Roadmap

| Phase | Milestone | Status |
| :---: | :--- | :--- |
| **Phase 0** | Preparation, literature matrix, pinned `transformer_lens<4.0` setup | Completed |
| **Phase 1** | GPT-2-small 144-head IOI activation patching (6 & 150 prompts) | **Active · Validated** |
| **Phase 2** | Official MIB benchmark split, position-resolved patching, causal tracing, path patching, SAEs | Next |
| **Phase 3** | Parameter-level causal validation (bridging activations to direct weight ablations) | Planned |
| **Phase 4** | Modifier prototype (constrained selective update + saved checkpoint & diff) | Planned |
| **Phase 5** | Monitor & Rollback loop (target vs. retention suites + deterministic revert) | Planned |
| **Phase 6** | Sequential Task A $\rightarrow$ Task B evaluation, ablations, and MCA thesis draft | Planned |

---

## Reproducing Phase 1

1. Install the pinned dependency in a Python / Google Colab (T4 GPU) environment:
   ```bash
   pip install "transformer_lens<4.0" torch
   ```
2. Run the 150-prompt counterbalanced patching notebook (`ps_1_gpt_2_small_150prompts.ipynb`), which scans `blocks.{L}.attn.hook_z` across all 12 layers and 12 heads and logs normalized logit-diff restoration scores.

---

## Citation

If you reference this working project or interactive research page, please cite:

```bibtex
@misc{chand2026continual,
  author       = {Aryan Chand},
  title        = {Continual Learning in Large Language Models: Causal Identification of Behaviour-Associated Components and a Path Towards Selective Model Updating},
  year         = {2026},
  month        = {December},
  institution  = {Birla Global University},
  note         = {MCA Final-Year Research Project (Working Version 1.0, Phase 1 IOI Validation)},
  url          = {https://continual-learning-llm-7391.vercel.app/}
}
```

---

*— Aryan7391*
