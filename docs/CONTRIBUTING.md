<!--
SPDX-FileCopyrightText: 2025 Monaco F. J. <monaco@usp.br>
SPDX-FileCopyrightText: 2025 Silva F. F. <fernandoferreira.silva42@usp.br>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Contributing to moeabench

Thank you for your interest in contributing to MoeaBench!

This document describes the contribution process and the conventions that help maintain the quality and consistency of the codebase.

## 1. Contributor Workflow

To ensure a smooth collaboration, we follow a structured workflow for all contributions:

1.  **Open an Issue**: Before implementing any code or documentation contribution, please open an issue in the [official repository](https://github.com/monacofj/moeabench) to discuss your proposal.
2.  **Fork**: Fork the repository if you haven't already.
3.  **Branching**: Reuse the existing task branch when appropriate. For a distinct task, create a branch using `<purpose>/<issue-number>-<short-description>` when an issue number is available. Use `feature`, `fix`, `docs`, `infra`, `research`, or `qualification` according to the purpose.
    *   Example: `docs/275-readme-review`
4. **Implement**: Before writing non-trivial code, take a look at the rest of this guide.
5.  **Verify (Mandatory)**: Verify your changes with the checks appropriate to their scope. See [Verification and Testing](#3-verification-and-testing) for details.
6.  **Pull Request**: Submit a Pull Request targeting the appropriate branch (usually `main`). Briefly describe your changes and link the relevant issue.

---

## 2. Code Conventions

The following conventions help us keep the code efficient and maintainable. 

They are not intended to discourage contributions, though: if any of them presents a technical challenge, please contribute anyway—we will be happy to help refine or refactor your code. Following these suggestions whenever possible simply makes collaboration and maintenance easier.

### Style and Formatting
- **PEP 8**: We follow the PEP 8 style guide. You may use tools like `black` or `ruff` to ensure consistent formatting.
- **Pythonicness**: Avoid verbose, non-idiomatic code. Use list comprehensions, decorators, and context managers where appropriate.

### Type Hints
- **Mandatory Type Hints**: All public functions and classes MUST include type hints. 
- Use the `typing` module (or built-in types for Python 3.10+) to ensure clarity and enable better static analysis for users.

### Documentation (Docstrings)
- **Standard Format**: Use the NumPy/Google docstring format.
- **Clarity**: Docstrings should explain parameters, return values, and any exceptions raised. 
- **Didactic tone** : Write code and documentation with newcomers in mind. Explain not only what the code does, but also why the chosen approach is appropriate. Make concepts understandable to contributors who may be unfamiliar with the underlying methods.

### Performance and Data Handling
- **Vectorization**: This is our core technical style. Never iterate over populations in Python loops. Use **NumPy** vectorized operations exclusively.
- **Smart Containers**: Use `SmartArray` for numerical data to ensure label consistency and easy plotting integration.

### Licensing

By submitting a contribution, you agree to license it under the same terms as the project, **GPL-3.0-or-later** (see the `COPYING` file for details). Please ensure that all new files include the appropriate SPDX identifiers and that your contribution is [REUSE](https://reuse.software)-compliant.

### Developer Documentation

The following resources describe our architectural principles and design decisions. If you can take a look at them, it will help us review your PR more quickly and smoothly. But, once again, please don't let this become an obstacle to contributing. We're happy to help!

- **[API Sheet](api_sheet.md)**: An overview of the canonical public API and its organization.
- **[Architecture Decision Records (ADRs)](adr/)**: This registry documents the fundamental design decisions that shaped the framework. Review the relevant ADRs to understand their rationale and ensure that your contribution is consistent with existing decisions. If a proposed change conflicts with an ADR, discuss it before proceeding.

---

## 3. Verification and Testing

For changes that affect executable behavior, we recommend running the BASIC suite from the repository root:

```bash
make test
```

For Markdown-only pull requests, automated PR workflows do not start. Check the changed documentation against the current API and verify affected links and anchors. Before merging, the maintainer confirms that applicable BASIC evidence remains valid for the unchanged executable inputs and explicitly requests any missing scope. For other pull requests, see the [CI and evidence reuse policy](test.md#63-adaptive-verification-and-evidence-reuse).

MoeaBench's verification procedures cover functional correctness, numerical stability, performance stability, and scientific conformity. For further details, please refer to our [Testing Guide](test.md).

## 4. AI Usage Disclosure

While we don't rule out the use of auxiliary AI assistance tools in this project, contributors must explicitly disclose such usage, take full responsibility for the intellectual work, and ensure all submissions strictly adhere to our performance requirements and licensing compatibility.

---

## 5. Communication

Feel free to contact the authors for questions, collaboration ideas, or architectural discussions. See the [AUTHORS.md](../AUTHORS.md) file for contact details.
