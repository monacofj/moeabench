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

## #55 — Final classification review and installation acceptance

Reviewed source: `dcb26aa86d866a143a68c1e06ba6f147657736eb`. The table above is the controlling classification, not the historical 15-dependency list in #55. PR #259 already implemented the justified metadata changes. No further metadata change or extras are warranted for 1.0.0.

Direct source witnesses: `core/experiment.py` (NumPy), `stats/tests.py` (SciPy), `moeas/_base_pymoo.py` (pymoo), `moeas/NSGA2deap.py` (DEAP), `metrics/GEN_mc_hypervolume.py` (moocore), `system.py` (pandas CSV export), `core/save.py` and `core/loader.py` (joblib), `core/display.py` and `view/topo.py` (Matplotlib), `plotting/scatter2d.py` and `plotting/scatter3d.py` (Plotly, IPython, ipywidgets), and `progress.py` (tqdm). Paths are relative to `moeabench/`. The package facade imports view, metrics and MOEA namespaces eagerly; optionalizing visualization or engines would require a separate compatibility decision. pandas is a lazy feature import but CSV export is part of the supported default API and its version is tracked by ADR 0050.

Development/verification dependencies include pytest, threadpoolctl (reference runtime diagnostics), and build tooling setuptools/wheel; nbformat is used by the separate notebook smoke environment. These are not additional declared application runtime requirements. The historical lock also retains PyGithub, deepdiff and ordered-set; lock membership is not proof of a current direct development or runtime need. Preserve the qualified locks and let pip resolve transitive requirements.

Reuse #259 BASIC 797/797 and the later #247 evidence F1 (814/814) for unchanged functional contracts; neither proves isolated wheel installation. Remaining #55 acceptance: install the built wheel in a new virtual environment without system packages or preinstalled runner dependencies, outside the source checkout, run pip check, import the package and check version 1.0.0 and presence of all twelve direct requirements. Record the execution and exact revision before closure. Full distribution/resource checks, ndarray CSV smoke and formal release certification remain #248. No ADR, existing regression, baseline, certificate or dependency version change.
