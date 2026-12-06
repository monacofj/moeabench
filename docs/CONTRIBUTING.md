<!--
SPDX-FileCopyrightText: 2025 Monaco F. J. <monaco@usp.br>
SPDX-FileCopyrightText: 2025 Silva F. F. <fernandoferreira.silva42@usp.br>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Contributing to moeabench

Thank you for your interest in moeabench! This document outlines the process for contributing to the framework and the coding standards we maintain to ensure quality and consistency.

## 1. Contributor Workflow

To ensure a smooth collaboration, we follow a structured workflow for all contributions:

1.  **Open an Issue**: Before implementing any significant changes, please open an issue in the [official repository](https://github.com/monacofj/moeabench) to discuss your proposal.
2.  **Fork**: Fork the repository if you haven't already.
3.  **Branching**: Create a new branch with the following naming pattern:
    *   `feature|fix/<issue-number>/<short-description>`
    *   Example: `feature/42/add-new-metric`
5.  **Implement**: Before writing non-trivial code, read our [Architectural Constitution](design.md). Then write your code adhering to our [Code Conventions](#2-code-conventions) and architectural principles.
6.  **Verify (Mandatory)**: Ensure your changes satisfy the automated test suite. See [Verification and Testing](#3-verification-and-testing) for details.
7.  **Pull Request**: Submit a Pull Request targeting the `main` branch. Briefly describe your changes and link the relevant issue.

---

## 2. Code Conventions

We strive for high-quality, "Pythonic" code that is efficient and easy to maintain.

### Style and Formatting
- **PEP 8**: We strictly follow the PEP 8 style guide. Use tools like `black` or `ruff` to ensure consistent formatting.
- **Pythonicness**: Avoid verbose, non-idiomatic code. Use list comprehensions, decorators, and context managers where appropriate.

### Type Hints
- **Mandatory Type Hints**: All public functions and classes MUST include type hints. 
- Use the `typing` module (or built-in types for Python 3.10+) to ensure clarity and enable better static analysis for users.

### Documentation (Docstrings)
- **Standard Format**: Use the NumPy/Google docstring format.
- **Clarity**: Docstrings should explain parameters, return values, and any exceptions raised. 
- **The Analytical Tone**: Since moeabench is an analysis-driven tool, avoid overly cryptic language. Explain the "why" in complex functions.

### Performance and Data Handling
- **Vectorization**: This is our core technical style. Never iterate over populations in Python loops. Use **NumPy** vectorized operations exclusively.
- **Smart Containers**: Use `SmartArray` for numerical data to ensure label consistency and easy plotting integration.

### Licensing
Ensure all new files include the SPDX header and respect the terms of the **GPL-3.0-or-later** license (see the `COPYING` file for details).

### Developer Documentation
Before contributing, please read the following technical resources to understand our core principles and evolution:
- **[Architectural Constitution](design.md)**: This is the normative design manifesto of MoeaBench. It defines our design principles, compliance rules, public API philosophy, polymorphism policy, rich-result architecture, and the separation between analysis and visualization. New contributors should read it before implementing any substantial change.
- **[API Sheet](api_sheet.md)**: Thematic map of the canonical public API.
- **[Architecture Decision Records (ADRs)](adr/)**: Registry of the fundamental design choices that shaped the framework.

---

## 3. Verification and Testing

We maintain a rigorous scope/level testing architecture using `pytest` and a central orchestrator. No contribution will be accepted if it breaks the core logic, canonical workflows, or numerical stability. For the normative test architecture and command guide, please refer to [test.md](test.md).

### Test Orchestrator
Use the `test.py` script in the root directory to run the test suite. 

**Always run the base tests before committing:**
```bash
./test.py  # Runs all scopes at smoke level
```

### Test Invocation
- `python3 test.py --unit`: full unit coverage. The unit scope ignores level flags and always runs the complete unit suite.
- `python3 test.py --integration --basic`: integration validation only.
- `python3 test.py --integration --smoke`: central integration pipelines only.
- `python3 test.py --stability --deep`: stability validation only, including expensive stability checks.
- `python3 test.py --deep`: all scopes at deep level where applicable; `integration` still runs at its full `basic` reach because that scope has no separate deep tier.
- `python3 test.py --smoke`: all scopes at smoke level.
- `python3 test.py --list`: list collected tests by scope and level.

### Contribution Rules for Tests
- If you add a new benchmark, you MUST classify its tests coherently in the `unit`, `integration`, or `stability` scopes and assign the appropriate level markers.
- If you modify core logic, ensure the relevant `unit`, `integration`, and `stability` scopes retain coherent coverage.
- Remember that `stability` protects both numerical stability of analytical measurements and numerical stability of produced algorithm fronts.
- Avoid adding tests that depend on heavy CPU usage or GUI backends.

## 4. AI Usage Disclosure

While we don't rule out the use of auxiliary AI assistance tools in this project, contributors must explicitly disclose such usage, take full responsibility for the intellectual work, and ensure all submissions strictly adhere to our performance requirements and licensing compatibility.

---

## 5. Communication

Feel free to contact the authors for questions, collaboration ideas, or architectural discussions. See the [AUTHORS.md](../AUTHORS.md) file for contact details.

## CI maintenance and research workflow lifecycle

Review CI duplication, runtime and relevance at research milestones and before adding expensive experiments. Keep one canonical automatic full unit/integration and pinned numerical-reference execution, plus distinct focused contracts. Avoid repeating identical full suites in specialist workflows; preserve optional cross-environment replays on manual dispatch. Move superseded exploratory experiments to manual dispatch once their evidence is archived, retaining scripts and regression assertions. Preserve automatic checks of actual production membership, active research and independent numerical contracts. Before release, rerun relevant full historical scientific evidence where needed; CI success is not release certification. Check ADRs and required branch-protection contexts before changing or removing workflow/job identities, and record the rationale and coverage implications in the research notebook. Never weaken regression assertions merely to save runtime.
