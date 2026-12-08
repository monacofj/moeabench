# Release 1.0.0 — Architecture and dependency review

Scope: #246 and #55, 2026-12-08. One bounded review, no general refactoring.

| Path / boundary | Principle / impact | Disposition |
|---|---|---|
| certification.py, source_identity.py | Runtime independence from Git and development tree | Resolved by #255; read-only history remains in package; issuance and source identity in scripts; existing certificates preserved. |
| pyproject.toml | Unused direct runtime dependencies | Remove PyGithub, deepdiff, ordered_set; preserve qualified runner locks. |
| system.check_dependencies | Public diagnostic incomplete | Report all twelve declared runtime dependencies. |
| system.export_variables | ndarray dispatch before NumPy import | Move import before dispatch; no change to CSV format. |
| mops/_dtlz56_proof | Research/runtime boundary | Production higher-dimensional reference steering imports constructive coverage, which in turn imports proof helpers. Retain scientific implementation; no unqualified mathematical relocation. |
| __init__.py, core/display.py | Matplotlib compatibility | Existing workaround for mixed system/user installations and backend compatibility retained; removal requires portability evidence, not a release-blocking defect established here. |
| system.version, pyproject.toml | Duplicate version value | Existing version consistency regression enforces agreement. Consolidating version authority deferred as optional refactoring; avoid introducing checkout/install assumptions. |
| Package discovery and resources | Production isolation | setuptools discovers only moeabench packages; packaged certificates and numerical reference resources intentionally retained. Clean wheel/install verification required. |
| stats/tests.py | Runtime statistics module | Statistical comparison functions, not development regression tests. Retain. |

## Direct dependency classification

All remaining dependencies are required for the supported default full-feature installation, not necessarily for every individual operation.

| Distribution | Category | Rationale |
|---|---|---|
| numpy | Runtime | Arrays and numerical operations |
| scipy | Runtime | Statistics, optimization, distances and reference generation |
| pymoo | Runtime | Evolutionary engines |
| deap | Runtime | NSGA-II engine |
| moocore | Runtime | Hypervolume indicators |
| pandas | Runtime | CSV export; tracked scientific environment under ADR 0050 |
| joblib | Runtime | Experiment persistence |
| matplotlib | Runtime | Static plotting; eager imports |
| plotly | Runtime | Interactive plotting; eager imports |
| ipython | Runtime | Display integration; eager scatter imports |
| ipywidgets | Runtime | Notebook plotting; eager imports |
| tqdm | Runtime | Progress reporting |
| PyGithub | Not required directly | No production import; historical runner lock retained |
| deepdiff | Not required directly | No production import; historical runner lock retained |
| ordered_set | Not required directly | No production import; removed direct declaration; transitive dependencies remain resolver-managed |

No new optional extras, no dependency version changes, no modifications to existing regressions or frozen scientific evidence. Formal release certification remains #248. Validate actual wheel installation in isolation from the checkout and runner's preinstalled libraries; ordinary editable BASIC alone does not establish this.
