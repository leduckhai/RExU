# License coverage

This repository contains original RExU code and upstream-derived components.

| Component | Applicable license |
| --- | --- |
| Original RExU-owned source code in `r2u_moe/`, `tools/`, and `compat/` | [MIT](../LICENSE) |
| Upstream-derived LLaMA-Factory/SEUF code in `src/` and its packaging files (`setup.py`, `pyproject.toml`, `MANIFEST.in`) | [Apache License 2.0](Apache-2.0.txt), subject to any separate third-party notices |

The MIT grant applies only to the original contributions that the RExU
contributors are entitled to license. It does not relicense any third-party
code, override existing copyright or license notices, or remove obligations
under the Apache License 2.0. The original Apache license text is retained here
unchanged. Prior grants under the Apache License 2.0 remain unaffected.

The Python package defined in `setup.py` installs the upstream-derived
`src/llamafactory` package; its package license metadata therefore remains
Apache-2.0. The source distribution includes both license texts and this scope
statement.

The paper, figures, other non-code assets, datasets and model checkpoints are
not newly licensed under MIT by this change. Third-party datasets, models,
dependencies, and the separately obtained RWKU evaluator remain subject to
their respective license terms.
