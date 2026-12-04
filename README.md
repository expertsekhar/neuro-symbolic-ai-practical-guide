# Neuro-Symbolic AI — Practical Guide

**Companion repository for _Neuro-Symbolic AI: Bridging Neural Networks and Symbolic Reasoning_**  
Author: **Satya Sekhar Das Mandal**

A practical learning repository for understanding, building and deploying systems that combine neural learning with symbolic knowledge and reasoning.

## Learning path

1. **Understand** — concepts, mathematics, knowledge representation and architectures.
2. **Build** — Python examples, notebooks, labs, tests and a capstone project.
3. **Deploy** — APIs, evaluation, governance, monitoring and MLOps.

## Repository map

- `chapters/` — chapter-by-chapter learning guides for all 25 chapters.
- `labs/` — guided practical labs.
- `notebooks/` — interactive Jupyter notebooks.
- `projects/` — capstone application.
- `docs/` — reader guide, architecture notes and companion site.
- `src/` — reusable Python utilities.
- `tests/` — automated checks for core examples.

## Quick start

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/expertsekhar/neuro-symbolic-ai-practical-guide.git
cd neuro-symbolic-ai-practical-guide
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
python -m pytest
```

Run the first symbolic rules example:

```bash
python -m labs.lab01_symbolic_rules.main
```

Launch notebooks:

```bash
pip install jupyter
jupyter lab
```

## Practical labs

1. Symbolic rules and forward chaining
2. Knowledge graph construction and querying
3. Neural score with rule-based validation
4. Differentiable and fuzzy logic
5. LLM output validation with symbolic constraints
6. Retrieval-augmented knowledge grounding
7. Planning and constraint solving
8. Explainability and decision tracing
9. Evaluation and robustness testing
10. End-to-end neuro-symbolic application

## Capstone

The capstone in `projects/enterprise_risk_assistant/` demonstrates a small, auditable decision-support workflow: structured inputs, a numerical signal, explicit rules, traceable decisions and a FastAPI interface.

This is an educational example only, not a real credit, compliance or risk decision product.

## Reproducibility and responsible use

- Examples use synthetic data unless explicitly documented otherwise.
- Do not place secrets, personal data or confidential business information in notebooks or commits.
- Validate model outputs and rule sets before consequential use.
- Review and pin dependencies before production deployment.
- Treat `TODO` and guided-lab markers as planned work, not completed implementations.

## Companion website

The static companion site is in `docs/`. Enable GitHub Pages from **Settings → Pages**, selecting **Deploy from a branch**, branch `main`, folder `/docs`.

## Citation

Das Mandal, Satya Sekhar. _Neuro-Symbolic AI: Bridging Neural Networks and Symbolic Reasoning_. Practical Guide.

## Repository status

The companion currently includes 25 chapter study guides, 10 runnable labs, two notebooks, an enterprise-risk-assistant teaching capstone, architecture documentation and automated tests. The examples are educational baselines rather than production-ready decision systems.
