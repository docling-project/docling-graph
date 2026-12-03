# CHANGELOG

<!-- version list -->

## v1.10.0 (2026-12-03)

### Bug Fixes

- **chunker**: Keep markdown tables as tables with repeated headers
  ([`02e1487`](https://github.com/docling-project/docling-graph/commit/02e1487c5a3e1ea8a275bb3dd6d320379da07988))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **core**: Keep digit groups distinct and ignore word-edge punctuation in identity keys
  ([`bc1f2ef`](https://github.com/docling-project/docling-graph/commit/bc1f2ef68a173cfc7ed73b4c8d8c6b9e5391fa8f))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **dense**: Link orphan children, fit fill context to the model window, repair split tables
  ([`52ea726`](https://github.com/docling-project/docling-graph/commit/52ea726fc13edce1eb2b6cf94d239262cb064652))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **extraction**: Size auto contract on expected output and escalate failed direct calls to dense
  ([`e466802`](https://github.com/docling-project/docling-graph/commit/e466802076bc223ec7b41595f72209a74e7d37f9))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **llm**: Pass max_tokens per call and keep call diagnostics per thread
  ([`f8fb750`](https://github.com/docling-project/docling-graph/commit/f8fb75039bed7403e326a1d856e4e8d6e5304867))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **merge**: Join cross-document splits that describe the same instance
  ([`ac12361`](https://github.com/docling-project/docling-graph/commit/ac123610c27fab273f132a94c2d3691945d786e0))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **provenance**: Match whole terms and locate only on values unique to a node
  ([`2599811`](https://github.com/docling-project/docling-graph/commit/2599811f126d4161b2ab36d3c28d49bdbadb1c2d))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **templategen**: Isolate per-unit induction failures
  ([`d231c77`](https://github.com/docling-project/docling-graph/commit/d231c7735f260b956c60d29077181757da70ecc7))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **templategen**: Unicode-safe names, nullable refs and single agreed identity
  ([`3d092af`](https://github.com/docling-project/docling-graph/commit/3d092afe692e5f70f87b2520d4e926f9da7e8f47))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Chores

- **deps**: Bump mail-parser from 4.4.0 to 4.6.3
  ([`0fa7f1b`](https://github.com/docling-project/docling-graph/commit/0fa7f1b57c15a02ae78c0d12bc522666a0489795))

Bumps [mail-parser](https://github.com/SpamScope/mail-parser) from 4.4.0 to 4.6.3. - [Release
  notes](https://github.com/SpamScope/mail-parser/releases) -
  [Commits](https://github.com/SpamScope/mail-parser/compare/4.4.0...4.6.3)

--- updated-dependencies: - dependency-name: mail-parser dependency-version: 4.6.3

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump mistune from 3.3.3 to 3.3.4
  ([`f6e023e`](https://github.com/docling-project/docling-graph/commit/f6e023e360ed0a3cb2b3895a2bad7b2b831c36c8))

Bumps [mistune](https://github.com/lepture/mistune) from 3.3.3 to 3.3.4. - [Release
  notes](https://github.com/lepture/mistune/releases) -
  [Changelog](https://github.com/lepture/mistune/blob/main/docs/changes.rst) -
  [Commits](https://github.com/lepture/mistune/compare/v3.3.3...v3.3.4)

--- updated-dependencies: - dependency-name: mistune dependency-version: 3.3.4

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

### Documentation

- **install**: Describe optional docling extra, batched cypher, usage tracking and node id stability
  ([`3633fa6`](https://github.com/docling-project/docling-graph/commit/3633fa6b9ddda0a52fb91e1def543c8dba62c7e8))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **readme**: Condense capabilities and add docling extra upgrade notice
  ([`947dfd2`](https://github.com/docling-project/docling-graph/commit/947dfd251a46d18e73a73af665013773969e90bb))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **readme**: List html and office files as supported by the base install
  ([`2f6132f`](https://github.com/docling-project/docling-graph/commit/2f6132f0fa2c5ab81510a7e60ca005df12382b48))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **usage**: Document large merges, fill recovery and template vocabulary sharing
  ([`2e469d5`](https://github.com/docling-project/docling-graph/commit/2e469d5cc4a52ea3447dcedd65d0f316103bd15e))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Features

- **dense**: Align fills by identity and recover failed fills
  ([`a40d577`](https://github.com/docling-project/docling-graph/commit/a40d577703549785e9a0582224933431595c669a))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **dense**: Merge mention excerpts and recheck fields missed for a minority of siblings
  ([`42f3c14`](https://github.com/docling-project/docling-graph/commit/42f3c14965d54f63676a4de6da2a63c7aa33f87b))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **deps**: Make local docling conversion an optional extra
  ([`888b996`](https://github.com/docling-project/docling-graph/commit/888b996f726c72501074d4a98d7d80888e7d70a5))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **deps**: Read html and office files without the docling extra
  ([`0dbdaa6`](https://github.com/docling-project/docling-graph/commit/0dbdaa64ac7f609df0957d9b477c36d5e0d2fb8c))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **evaluation**: Add token accounting, replay client and regression harness
  ([`fa1c97c`](https://github.com/docling-project/docling-graph/commit/fa1c97c92c2f40d57cacc862ef527ad30eb758ad))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **merge**: Add batched cypher export, inputs manifest and html toggle
  ([`2c20f93`](https://github.com/docling-project/docling-graph/commit/2c20f93179183c21d507134c036441bfbdfaa0b0))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **templategen**: Share vocabulary across documents and gate enum members and quotes
  ([`da146a8`](https://github.com/docling-project/docling-graph/commit/da146a8417a208b720285ee34466ce4d5f6b67b1))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Performance Improvements

- **dense**: Prune unused schema defs and send fill schema once
  ([`3db09c2`](https://github.com/docling-project/docling-graph/commit/3db09c250efdaa8ed146893cc55613c32a6a1d07))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **merge**: Index alias containment candidates and propose them once
  ([`a21e391`](https://github.com/docling-project/docling-graph/commit/a21e3914523b7b535f7ab78d337510661676d919))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Refactoring

- **core**: Move template loader to core, drop dead code, classify provider errors
  ([`75a7968`](https://github.com/docling-project/docling-graph/commit/75a796881fa689f91cf7355c08db00f6dc9e7638))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Testing

- **config**: Use a single pytest configuration
  ([`741b79b`](https://github.com/docling-project/docling-graph/commit/741b79b331590b442a98ca778416771edaa095e6))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **evaluation**: Cover graph scoring and auto contract escalation
  ([`813a659`](https://github.com/docling-project/docling-graph/commit/813a659eb0d1d526bdea0a87dca7deb872a94ac9))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>


## v1.9.2 (2026-11-08)

### Bug Fixes

- **core**: Keep non-Latin letters in identity dedup keys
  ([#140](https://github.com/docling-project/docling-graph/pull/140),
  [`b15de72`](https://github.com/docling-project/docling-graph/commit/b15de7215e4544b6b39d37dacee5bbc3a32cd531))

* fix(core): keep non-Latin letters in identity dedup keys

canonicalize_identity_for_dedup filtered non-name identity values to [a-z0-9], so every Chinese,
  Cyrillic, Greek or Arabic value canonicalized to an empty string and distinct entities shared one
  node ID.

Fold only the generic combining diacritic blocks, then recompose with NFC, so Latin accents still
  fold while kana voicing marks, Indic vowel signs, Thai tone marks and Arabic harakat stay part of
  the letter. Identifier keys keep letters, numbers and marks in any script; normalize_entity_name
  uses the same folding so both dedup paths agree.

Node IDs change for identity values containing non-ASCII letters or script-specific marks (e.g.
  "Łódź", "Ølsen", CJK/Cyrillic/Greek values, kana/Indic/Thai/Arabic/Hebrew names). Graphs built
  before this fix will not share node IDs with graphs built after it for those entities.

Fixes #139

Signed-off-by: Raphael Fakhri <153192858+RaphaelFakhri@users.noreply.github.com>

Co-authored-by: Ayoub El Bouchtili <Ayoub.elbouchtili@fr.ibm.com>

### Chores

- **deps**: Bump aiohttp from 3.14.1 to 3.14.3
  ([`efb67d8`](https://github.com/docling-project/docling-graph/commit/efb67d8458d693d3a6b3490f7471441669c05b2d))

Bumps [aiohttp](https://github.com/aio-libs/aiohttp) from 3.14.1 to 3.14.3. -
  [Changelog](https://github.com/aio-libs/aiohttp/blob/master/CHANGES.rst) -
  [Commits](https://github.com/aio-libs/aiohttp/compare/v3.14.1...v3.14.3)

--- updated-dependencies: - dependency-name: aiohttp dependency-version: 3.14.3

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump aiohttp from 3.14.3 to 3.14.4
  ([`a06cf8b`](https://github.com/docling-project/docling-graph/commit/a06cf8b94aaad04a022fe10610119aafbfb33eb9))

--- updated-dependencies: - dependency-name: aiohttp dependency-version: 3.14.4

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump anyio from 4.14.1 to 4.14.2
  ([`bbcd0e4`](https://github.com/docling-project/docling-graph/commit/bbcd0e4846fadfcadac2800784783e59cd2722a9))

Bumps [anyio](https://github.com/agronholm/anyio) from 4.14.1 to 4.14.2. - [Release
  notes](https://github.com/agronholm/anyio/releases) -
  [Commits](https://github.com/agronholm/anyio/compare/4.14.1...4.14.2)

--- updated-dependencies: - dependency-name: anyio dependency-version: 4.14.2

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump datasets from 5.0.0 to 5.0.1
  ([`c466898`](https://github.com/docling-project/docling-graph/commit/c466898a85630da44137c94eb8f58d38a3767f95))

Bumps [datasets](https://github.com/huggingface/datasets) from 5.0.0 to 5.0.1. - [Release
  notes](https://github.com/huggingface/datasets/releases) -
  [Commits](https://github.com/huggingface/datasets/compare/5.0.0...5.0.1)

--- updated-dependencies: - dependency-name: datasets dependency-version: 5.0.1

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump docling from 2.110.0 to 2.132.0
  ([`add4906`](https://github.com/docling-project/docling-graph/commit/add4906c9cd94ec46f7aaf957de377f7ba23421e))

Bumps [docling](https://github.com/docling-project/docling) from 2.110.0 to 2.132.0. - [Release
  notes](https://github.com/docling-project/docling/releases) -
  [Changelog](https://github.com/docling-project/docling/blob/main/CHANGELOG.md) -
  [Commits](https://github.com/docling-project/docling/compare/v2.110.0...v2.132.0)

--- updated-dependencies: - dependency-name: docling dependency-version: 2.132.0

dependency-type: direct:production ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump fsspec from 2026.4.0 to 2026.6.0
  ([`1bf79ae`](https://github.com/docling-project/docling-graph/commit/1bf79ae6cd64a6a60d8859a0965c6098222afde6))

Bumps [fsspec](https://github.com/fsspec/filesystem_spec) from 2026.4.0 to 2026.6.0. -
  [Commits](https://github.com/fsspec/filesystem_spec/compare/2026.4.0...2026.6.0)

--- updated-dependencies: - dependency-name: fsspec dependency-version: 2026.6.0

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump gitpython from 3.1.50 to 3.1.52
  ([`4274df4`](https://github.com/docling-project/docling-graph/commit/4274df4741b91f565539292eae8c4128b499dcbe))

Bumps [gitpython](https://github.com/gitpython-developers/GitPython) from 3.1.50 to 3.1.52. -
  [Release notes](https://github.com/gitpython-developers/GitPython/releases) -
  [Changelog](https://github.com/gitpython-developers/GitPython/blob/main/CHANGES) -
  [Commits](https://github.com/gitpython-developers/GitPython/compare/3.1.50...3.1.52)

--- updated-dependencies: - dependency-name: gitpython dependency-version: 3.1.52

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump gitpython from 3.1.52 to 3.1.54
  ([`eeafced`](https://github.com/docling-project/docling-graph/commit/eeafced6e62f91cdfd0cea71fd0d0af630f8ce36))

Bumps [gitpython](https://github.com/gitpython-developers/GitPython) from 3.1.52 to 3.1.54. -
  [Release notes](https://github.com/gitpython-developers/GitPython/releases) -
  [Changelog](https://github.com/gitpython-developers/GitPython/blob/main/CHANGES) -
  [Commits](https://github.com/gitpython-developers/GitPython/compare/3.1.52...3.1.54)

--- updated-dependencies: - dependency-name: gitpython dependency-version: 3.1.54

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump gitpython from 3.1.54 to 3.1.57
  ([`f846ce9`](https://github.com/docling-project/docling-graph/commit/f846ce9b15134ba35dcfd631174227de8b640b83))

Bumps [gitpython](https://github.com/gitpython-developers/GitPython) from 3.1.54 to 3.1.57. -
  [Release notes](https://github.com/gitpython-developers/GitPython/releases) -
  [Changelog](https://github.com/gitpython-developers/GitPython/blob/main/CHANGES) -
  [Commits](https://github.com/gitpython-developers/GitPython/compare/3.1.54...3.1.57)

--- updated-dependencies: - dependency-name: gitpython dependency-version: 3.1.57

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump gitpython from 3.1.57 to 3.1.58
  ([`7940927`](https://github.com/docling-project/docling-graph/commit/7940927770c08ed36857e943b2f4ddf33e6e65d3))

Bumps [gitpython](https://github.com/gitpython-developers/GitPython) from 3.1.57 to 3.1.58. -
  [Release notes](https://github.com/gitpython-developers/GitPython/releases) -
  [Changelog](https://github.com/gitpython-developers/GitPython/blob/main/CHANGES) -
  [Commits](https://github.com/gitpython-developers/GitPython/compare/3.1.57...3.1.58)

--- updated-dependencies: - dependency-name: gitpython dependency-version: 3.1.58

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump gitpython from 3.1.58 to 3.1.59
  ([`ab5c15d`](https://github.com/docling-project/docling-graph/commit/ab5c15da92f0485ef587ab353c6e55222879ebc9))

Bumps [gitpython](https://github.com/gitpython-developers/GitPython) from 3.1.58 to 3.1.59. -
  [Release notes](https://github.com/gitpython-developers/GitPython/releases) -
  [Changelog](https://github.com/gitpython-developers/GitPython/blob/main/CHANGES) -
  [Commits](https://github.com/gitpython-developers/GitPython/compare/3.1.58...3.1.59)

--- updated-dependencies: - dependency-name: gitpython dependency-version: 3.1.59

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump gitpython from 3.1.59 to 3.2.1
  ([`52c4d14`](https://github.com/docling-project/docling-graph/commit/52c4d1441426f188e073f81921ae6ee93af0a193))

Bumps [gitpython](https://github.com/gitpython-developers/GitPython) from 3.1.59 to 3.2.1. -
  [Release notes](https://github.com/gitpython-developers/GitPython/releases) -
  [Changelog](https://github.com/gitpython-developers/GitPython/blob/main/doc/source/changes.rst) -
  [Commits](https://github.com/gitpython-developers/GitPython/compare/3.1.59...3.2.1)

--- updated-dependencies: - dependency-name: gitpython dependency-version: 3.2.1

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump jupyterlab from 4.6.1 to 4.6.2
  ([`e10816c`](https://github.com/docling-project/docling-graph/commit/e10816ce74b742e084894c75c5e2c072b1fbad2a))

Bumps [jupyterlab](https://github.com/jupyterlab/jupyterlab) from 4.6.1 to 4.6.2. - [Release
  notes](https://github.com/jupyterlab/jupyterlab/releases) -
  [Changelog](https://github.com/jupyterlab/jupyterlab/blob/main/RELEASE.md) -
  [Commits](https://github.com/jupyterlab/jupyterlab/compare/@jupyterlab/lsp@4.6.1...@jupyterlab/lsp@4.6.2)

--- updated-dependencies: - dependency-name: jupyterlab dependency-version: 4.6.2

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump jupyterlab from 4.6.2 to 4.6.4
  ([`e714d88`](https://github.com/docling-project/docling-graph/commit/e714d88dd33180d49547651ecec3e1e44b665115))

Bumps [jupyterlab](https://github.com/jupyterlab/jupyterlab) from 4.6.2 to 4.6.4. - [Release
  notes](https://github.com/jupyterlab/jupyterlab/releases) -
  [Changelog](https://github.com/jupyterlab/jupyterlab/blob/main/RELEASE.md) -
  [Commits](https://github.com/jupyterlab/jupyterlab/compare/@jupyterlab/lsp@4.6.2...@jupyterlab/lsp@4.6.4)

--- updated-dependencies: - dependency-name: jupyterlab dependency-version: 4.6.4

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump litellm from 1.90.3 to 1.108.2
  ([`cd76be8`](https://github.com/docling-project/docling-graph/commit/cd76be88e88b848271e84d12403184b59bad731e))

Supersedes the Dependabot bump to 1.100.4 (#138): that release imports typing.NotRequired at module
  level, which breaks the LiteLLM client on Python 3.10. 1.108.2 has no such import and adds the
  async-timeout and typing-extensions backports for Python < 3.11.

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **deps**: Bump mistune from 3.3.2 to 3.3.3
  ([`47b2a42`](https://github.com/docling-project/docling-graph/commit/47b2a42111eda197579192488d2f3888b22bf194))

Bumps [mistune](https://github.com/lepture/mistune) from 3.3.2 to 3.3.3. - [Release
  notes](https://github.com/lepture/mistune/releases) -
  [Changelog](https://github.com/lepture/mistune/blob/main/docs/changes.rst) -
  [Commits](https://github.com/lepture/mistune/compare/v3.3.2...v3.3.3)

--- updated-dependencies: - dependency-name: mistune dependency-version: 3.3.3

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump multidict from 6.7.1 to 6.9.1
  ([`406c9c7`](https://github.com/docling-project/docling-graph/commit/406c9c7757398542569c031ca046235c59f389cb))

Bumps [multidict](https://github.com/aio-libs/multidict) from 6.7.1 to 6.9.1. - [Release
  notes](https://github.com/aio-libs/multidict/releases) -
  [Changelog](https://github.com/aio-libs/multidict/blob/master/CHANGES.rst) -
  [Commits](https://github.com/aio-libs/multidict/compare/v6.7.1...v6.9.1)

--- updated-dependencies: - dependency-name: multidict dependency-version: 6.9.1

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump nbconvert from 7.17.1 to 7.17.2
  ([`ec9ae4e`](https://github.com/docling-project/docling-graph/commit/ec9ae4ef2741544971b2ba96896984a5faf3e783))

Bumps [nbconvert](https://github.com/jupyter/nbconvert) from 7.17.1 to 7.17.2. - [Release
  notes](https://github.com/jupyter/nbconvert/releases) -
  [Changelog](https://github.com/jupyter/nbconvert/blob/main/CHANGELOG.md) -
  [Commits](https://github.com/jupyter/nbconvert/compare/v7.17.1...v7.17.2)

--- updated-dependencies: - dependency-name: nbconvert dependency-version: 7.17.2

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump soupsieve from 2.8.4 to 2.9
  ([`de9b1f9`](https://github.com/docling-project/docling-graph/commit/de9b1f9008fbdb29d0c820539df6d60e9060ec5c))

Bumps [soupsieve](https://github.com/facelessuser/soupsieve) from 2.8.4 to 2.9. - [Release
  notes](https://github.com/facelessuser/soupsieve/releases) -
  [Commits](https://github.com/facelessuser/soupsieve/compare/2.8.4...2.9)

--- updated-dependencies: - dependency-name: soupsieve dependency-version: '2.9'

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump the dev-dependencies group with 2 updates
  ([`a9fa545`](https://github.com/docling-project/docling-graph/commit/a9fa5450703b3304205c8da6baf9f72f2295b722))

Updates the requirements on [types-setuptools](https://github.com/python/typeshed) and
  [pytest-durations](https://github.com/blake-r/pytest-durations) to permit the latest version.

Updates `types-setuptools` to 84.0.0.20260812 -
  [Commits](https://github.com/python/typeshed/commits)

Updates `pytest-durations` to 1.9.0 - [Release
  notes](https://github.com/blake-r/pytest-durations/releases) -
  [Commits](https://github.com/blake-r/pytest-durations/compare/v1.6.1...1.9.0)

--- updated-dependencies: - dependency-name: types-setuptools dependency-version: 84.0.0.20260812

dependency-type: direct:development

dependency-group: dev-dependencies

- dependency-name: pytest-durations dependency-version: 1.9.0

dependency-group: dev-dependencies ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump torch from 2.12.1 to 2.13.0
  ([`e6c9f26`](https://github.com/docling-project/docling-graph/commit/e6c9f26bf8a8982718b2bc3609f6b52946313525))

Bumps [torch](https://github.com/pytorch/pytorch) from 2.12.1 to 2.13.0. - [Release
  notes](https://github.com/pytorch/pytorch/releases) -
  [Changelog](https://github.com/pytorch/pytorch/blob/main/RELEASE.md) -
  [Commits](https://github.com/pytorch/pytorch/compare/v2.12.1...v2.13.0)

--- updated-dependencies: - dependency-name: torch dependency-version: 2.13.0

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump tornado from 6.5.7 to 6.5.8
  ([`ddc6cc3`](https://github.com/docling-project/docling-graph/commit/ddc6cc3254f91f60dffd101583a678c36ab3ee5c))

Bumps [tornado](https://github.com/tornadoweb/tornado) from 6.5.7 to 6.5.8. -
  [Changelog](https://github.com/tornadoweb/tornado/blob/master/docs/releases.rst) -
  [Commits](https://github.com/tornadoweb/tornado/compare/v6.5.7...v6.5.8)

--- updated-dependencies: - dependency-name: tornado dependency-version: 6.5.8

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump tornado from 6.5.8 to 6.5.9
  ([`40f121d`](https://github.com/docling-project/docling-graph/commit/40f121d16bbfab57578f239e9db54513ad563d6e))

Bumps [tornado](https://github.com/tornadoweb/tornado) from 6.5.8 to 6.5.9. -
  [Changelog](https://github.com/tornadoweb/tornado/blob/master/docs/releases.rst) -
  [Commits](https://github.com/tornadoweb/tornado/compare/v6.5.8...v6.5.9)

--- updated-dependencies: - dependency-name: tornado dependency-version: 6.5.9

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump urllib3 from 2.7.0 to 2.8.0
  ([`e15e7a8`](https://github.com/docling-project/docling-graph/commit/e15e7a8cf36df8147a6ff4e5d31715d574541f2e))

Bumps [urllib3](https://github.com/urllib3/urllib3) from 2.7.0 to 2.8.0. - [Release
  notes](https://github.com/urllib3/urllib3/releases) -
  [Changelog](https://github.com/urllib3/urllib3/blob/main/CHANGES.rst) -
  [Commits](https://github.com/urllib3/urllib3/compare/2.7.0...2.8.0)

--- updated-dependencies: - dependency-name: urllib3 dependency-version: 2.8.0

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump virtualenv from 21.14.9 to 21.14.13
  ([`0657ec7`](https://github.com/docling-project/docling-graph/commit/0657ec7061163927a43929dc24850625736adb28))

Bumps [virtualenv](https://github.com/pypa/virtualenv) from 21.14.9 to 21.14.13. - [Release
  notes](https://github.com/pypa/virtualenv/releases) -
  [Changelog](https://github.com/pypa/virtualenv/blob/main/docs/changelog.rst) -
  [Commits](https://github.com/pypa/virtualenv/compare/21.14.9...21.14.13)

--- updated-dependencies: - dependency-name: virtualenv dependency-version: 21.14.13

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump virtualenv from 21.5.1 to 21.14.9
  ([`99408c1`](https://github.com/docling-project/docling-graph/commit/99408c1ca40e48dfde914a7bf7bf36b2fedcc9aa))

Bumps [virtualenv](https://github.com/pypa/virtualenv) from 21.5.1 to 21.14.9. - [Release
  notes](https://github.com/pypa/virtualenv/releases) -
  [Changelog](https://github.com/pypa/virtualenv/blob/main/docs/changelog.rst) -
  [Commits](https://github.com/pypa/virtualenv/compare/21.5.1...21.14.9)

--- updated-dependencies: - dependency-name: virtualenv dependency-version: 21.14.9

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Update mypy requirement
  ([`1ed0dce`](https://github.com/docling-project/docling-graph/commit/1ed0dce6ba1bb4ca0033850c3b38a6af06c0fbd8))

Updates the requirements on [mypy](https://github.com/python/mypy) to permit the latest version.

Updates `mypy` to 2.4.0 - [Changelog](https://github.com/python/mypy/blob/master/CHANGELOG.md) -
  [Commits](https://github.com/python/mypy/compare/v1.10.0...v2.4.0)

--- updated-dependencies: - dependency-name: mypy dependency-version: 2.4.0

dependency-type: direct:development

dependency-group: dev-dependencies ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Update pytest-durations requirement
  ([`19815e3`](https://github.com/docling-project/docling-graph/commit/19815e3147503f78a06e263255667e237830bab9))

Updates the requirements on [pytest-durations](https://github.com/blake-r/pytest-durations) to
  permit the latest version.

Updates `pytest-durations` to 1.8.0 - [Release
  notes](https://github.com/blake-r/pytest-durations/releases) -
  [Commits](https://github.com/blake-r/pytest-durations/compare/v1.6.1...1.8.0)

--- updated-dependencies: - dependency-name: pytest-durations dependency-version: 1.8.0

dependency-type: direct:development

dependency-group: dev-dependencies ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps)(deps**: Bump actions/labeler in the all-actions group
  ([`dabfc9f`](https://github.com/docling-project/docling-graph/commit/dabfc9f90ff739996feb8be3a799bc88c94da544))

Bumps the all-actions group with 1 update: [actions/labeler](https://github.com/actions/labeler).

Updates `actions/labeler` from 6 to 7 - [Release notes](https://github.com/actions/labeler/releases)
  - [Commits](https://github.com/actions/labeler/compare/v6...v7)

--- updated-dependencies: - dependency-name: actions/labeler dependency-version: '7'

dependency-type: direct:production

update-type: version-update:semver-major

dependency-group: all-actions ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps)(deps**: Bump actions/setup-python in the all-actions group
  ([`799f4c6`](https://github.com/docling-project/docling-graph/commit/799f4c652cc3d269ee984389c705e0f3f9dec7cd))

Bumps the all-actions group with 1 update:
  [actions/setup-python](https://github.com/actions/setup-python).

Updates `actions/setup-python` from 6 to 7 - [Release
  notes](https://github.com/actions/setup-python/releases) -
  [Commits](https://github.com/actions/setup-python/compare/v6...v7)

--- updated-dependencies: - dependency-name: actions/setup-python dependency-version: '7'

dependency-type: direct:production

update-type: version-update:semver-major

dependency-group: all-actions ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps-dev**: Bump mkdocs-material from 9.7.6 to 9.7.7
  ([`a5368f9`](https://github.com/docling-project/docling-graph/commit/a5368f959aefd91d777c0a0c30e47b3e0f7374df))

Bumps [mkdocs-material](https://github.com/squidfunk/mkdocs-material) from 9.7.6 to 9.7.7. -
  [Release notes](https://github.com/squidfunk/mkdocs-material/releases) -
  [Changelog](https://github.com/squidfunk/mkdocs-material/blob/master/CHANGELOG) -
  [Commits](https://github.com/squidfunk/mkdocs-material/compare/9.7.6...9.7.7)

--- updated-dependencies: - dependency-name: mkdocs-material dependency-version: 9.7.7

dependency-type: direct:development ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps-dev**: Bump notebook from 7.6.0 to 7.6.3
  ([`b56c51f`](https://github.com/docling-project/docling-graph/commit/b56c51ff343bb1bbfe966ff9b006da44c51d8877))

Bumps [notebook](https://github.com/jupyter/notebook) from 7.6.0 to 7.6.3. - [Release
  notes](https://github.com/jupyter/notebook/releases) -
  [Changelog](https://github.com/jupyter/notebook/blob/@jupyter-notebook/tree@7.6.3/CHANGELOG.md) -
  [Commits](https://github.com/jupyter/notebook/compare/@jupyter-notebook/tree@7.6.0...@jupyter-notebook/tree@7.6.3)

--- updated-dependencies: - dependency-name: notebook dependency-version: 7.6.3

dependency-type: direct:development ...

Signed-off-by: dependabot[bot] <support@github.com>


## v1.9.1 (2026-07-17)

### Bug Fixes

- **exporters**: Make Cypher export idempotent, typed and executable
  ([`c40957d`](https://github.com/docling-project/docling-graph/commit/c40957d1b4f9e7da45fe2a61e60429608847aa7b))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Code Style

- **exporters**: Use PEP 604 unions in isinstance checks
  ([`97a38ba`](https://github.com/docling-project/docling-graph/commit/97a38ba743282c160aa136ed36f7df4c22b514d6))

Caught by the repo's pinned ruff (UP038) via pre-commit, not by ruff run standalone.

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Continuous Integration

- **test**: Run Neo4j-backed tests in a dedicated service-container job
  ([`f727dc4`](https://github.com/docling-project/docling-graph/commit/f727dc45f3ffdd11033ce439e039abe0fc719b74))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Documentation

- **exporters**: Document MERGE-based Cypher output and style knob
  ([`4443e1e`](https://github.com/docling-project/docling-graph/commit/4443e1e329383117802e5c38bcf939dca4aa9903))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Testing

- **exporters**: Verify Cypher scripts against a real Neo4j
  ([`eac0cd4`](https://github.com/docling-project/docling-graph/commit/eac0cd491b7388cfff9ee2215f1cff6a592f9066))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>


## v1.9.0 (2026-07-17)

### Bug Fixes

- **security**: Validate every resolved IP in the URL SSRF guard
  ([`50cb9e5`](https://github.com/docling-project/docling-graph/commit/50cb9e59bad5f01cb8cc767df43971b478ba82bf))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **templategen**: Enforce identifier security gate at render time
  ([`052fa28`](https://github.com/docling-project/docling-graph/commit/052fa28cca53bab2b6047ec3f4554c3e9517a5f9))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Chores

- **deps**: Sync uv.lock
  ([`0cb30fe`](https://github.com/docling-project/docling-graph/commit/0cb30fe7a9a73e06e54f1aec24bf1e5831834317))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **docs**: Document build_llm_call_fn and the file-free graph round-trip
  ([`8e85cf2`](https://github.com/docling-project/docling-graph/commit/8e85cf2c759fde8c90d2be9f35101f4dbee06d0e))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Features

- **core**: Add file-free graph.json round-trip helpers
  ([`7175f4a`](https://github.com/docling-project/docling-graph/commit/7175f4a85a80c67740c8b53e6124da3e57f61ef0))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **core**: Widen json_serializable for template value types
  ([`4d3b5c6`](https://github.com/docling-project/docling-graph/commit/4d3b5c620c7608aaa8ac873d8d73b4284a9bc99a))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **pipeline**: Add gc_collect gate and propagate typed pipeline errors
  ([`dc02587`](https://github.com/docling-project/docling-graph/commit/dc02587e8befcfd0f4463f4348fbd32313afd987))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **templategen**: Add public build_llm_call_fn constructor
  ([`f31c558`](https://github.com/docling-project/docling-graph/commit/f31c55800c7fb377941506b6fe193ee3f1b4673f))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>


## v1.8.0 (2026-07-17)

### Bug Fixes

- **extraction**: Default parallel_workers to 4 and hint to lower it on failure
  ([`61bd9ca`](https://github.com/docling-project/docling-graph/commit/61bd9ca98aaa02f30caa0d9f4ce7eacfa15ec156))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **llm-clients**: Suppress litellm's redundant stderr banner on errors
  ([`9ba3117`](https://github.com/docling-project/docling-graph/commit/9ba31177ceccac7217a646e868de10f2da21f122))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **strategies**: Surface ExtractionError instead of swallowing it
  ([`363094c`](https://github.com/docling-project/docling-graph/commit/363094c03a0f8174badb885391e1df8774921581))

Signed-off-by: Ayoub El Bouchtili <ayoub.elbouchtili@fr.ibm.com>

- **templategen**: Handle recursive roots, component-owned edges, and cyclic nesting in the
  verification gates
  ([`6210007`](https://github.com/docling-project/docling-graph/commit/621000713b61b2d998a26ebcfc7efbf58964b502))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **templategen**: Import Self from typing_extensions for the 3.10 floor
  ([`a7eb089`](https://github.com/docling-project/docling-graph/commit/a7eb0893ef4f9e70d4b3e32a8af9e9c825470424))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **templategen**: Trim the generated template's verification footer to a short note
  ([`78f65c5`](https://github.com/docling-project/docling-graph/commit/78f65c51165b729609e449cc2987a35a040804a8))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Chores

- **deps**: Update pytest-durations requirement
  ([`d7b361e`](https://github.com/docling-project/docling-graph/commit/d7b361e31ba258ddba21b6803d457a347c1b941c))

Updates the requirements on [pytest-durations](https://github.com/blake-r/pytest-durations) to
  permit the latest version.

Updates `pytest-durations` to 1.7.0 - [Release
  notes](https://github.com/blake-r/pytest-durations/releases) -
  [Commits](https://github.com/blake-r/pytest-durations/compare/v1.6.1...v1.7.0)

--- updated-dependencies: - dependency-name: pytest-durations dependency-version: 1.7.0

dependency-type: direct:development

dependency-group: dev-dependencies ...

Signed-off-by: dependabot[bot] <support@github.com>

### Documentation

- **cli**: Add merge and template commands to README and navigation
  ([`1701aa4`](https://github.com/docling-project/docling-graph/commit/1701aa471bc2c2b2c2c3824b5e7e1dbc320d090c))

Signed-off-by: Ayoub El Bouchtili <ayoub.elbouchtili@fr.ibm.com>

- **docling-serve**: Document async conversion, custom headers, and timeouts
  ([`0dde73a`](https://github.com/docling-project/docling-graph/commit/0dde73a902562bec22d7d93b2a04a6ed7513e32e))

Signed-off-by: Ayoub El Bouchtili <ayoub.elbouchtili@fr.ibm.com>

- **readme**: Document from-docs template generation and ignore templates output
  ([`b74db6f`](https://github.com/docling-project/docling-graph/commit/b74db6fabc9a09e178443bd4f88a8baf65b5ad35))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **templategen**: Document the one-shot strategy and generation report
  ([`0c18c7a`](https://github.com/docling-project/docling-graph/commit/0c18c7a45071186cd375b1c59d257b2dab8c14d9))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Features

- **cli**: Add --strategy flag and switch template generation to metric logs with a report sidecar
  ([`5e87bdf`](https://github.com/docling-project/docling-graph/commit/5e87bdfc385bc0ae012c5f7b3c60a773bb75c651))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **core**: Add self-describing graph exports and CLI plumbing for graph fusion and template
  generation
  ([`116e472`](https://github.com/docling-project/docling-graph/commit/116e4727ccc1760eb86c8934dbd7842d72827b49))

Signed-off-by: Ayoub El Bouchtili <ayoub.elbouchtili@fr.ibm.com>

- **extractors**: Convert via the official docling service client
  ([`4cd548d`](https://github.com/docling-project/docling-graph/commit/4cd548da2809e644b36c8083230b156959ff3478))

Signed-off-by: Ayoub El Bouchtili <ayoub.elbouchtili@fr.ibm.com>

- **merge**: Add deterministic knowledge graph merge library and command
  ([`4ec90b3`](https://github.com/docling-project/docling-graph/commit/4ec90b36827a2b9aa718ab5747bc4ea3d0cc5248))

Signed-off-by: Ayoub El Bouchtili <ayoub.elbouchtili@fr.ibm.com>

- **merge**: Fix conflict detection and add queryable conflict-variant nodes
  ([`2db2446`](https://github.com/docling-project/docling-graph/commit/2db2446169c8505cc1542bed26833eaf4608a58f))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **templategen**: Add one-shot induction strategy as the default
  ([`256e4db`](https://github.com/docling-project/docling-graph/commit/256e4db344cee7ed42f24243b39e138127f8dd10))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **templategen**: Generate, lint, and evaluate extraction templates
  ([`5611953`](https://github.com/docling-project/docling-graph/commit/5611953c24e8721c892dd646c47d8e4a8bbe4cc3))

Signed-off-by: Ayoub El Bouchtili <ayoub.elbouchtili@fr.ibm.com>

- **templategen**: Scale induction with windowing, concurrency, and truncation-safe retries
  ([`4dda718`](https://github.com/docling-project/docling-graph/commit/4dda7183a8058bf26849e357c5e7d1cad92d9742))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>


## v1.7.1 (2026-07-10)

### Bug Fixes

- **alias**: Veto merges of same-label co-children, sibling lists are never aliases
  ([`0679e98`](https://github.com/docling-project/docling-graph/commit/0679e984c33df34ed860634eccdc8d7179d7976b))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **dense**: Rescue orphaned children via text anchors, chunk attribution, and emission adjacency
  ([`81e202a`](https://github.com/docling-project/docling-graph/commit/81e202a8d88b963d90bc50e194f868eb9b56eb60))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **dense**: Restrict derivable-summary license to short fields, long source stays verbatim
  ([`14fe1c0`](https://github.com/docling-project/docling-graph/commit/14fe1c0f25e68ec36966b2fd6a16078a94598919))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **dense**: Root-identity resolution over page furniture, per-batch emission adjacency rescue
  ([`b39aaee`](https://github.com/docling-project/docling-graph/commit/b39aaee1da79fa207017e52b8c6e196435b6e4f6))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **dense**: Scope discovery to entity-naming rows, batch reconciliation at scale, cap coverage-pass
  growth
  ([`a3e0c91`](https://github.com/docling-project/docling-graph/commit/a3e0c91588ca779d7b644e287257fcf462b614f2))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **salvage**: Coerce bare-string references into identity-only instances
  ([`d264ef6`](https://github.com/docling-project/docling-graph/commit/d264ef6ad3f27b69e32bad77a3ef79f9640fc2a2))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **templates**: Align schemas with ground truth, front-load discovery steering
  ([`6c2b1d8`](https://github.com/docling-project/docling-graph/commit/6c2b1d889f59e5b79ebdc3409a83d7110d214491))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **templates**: Businesssegment cardinality bound, closed-catalog biens_exclus
  ([`c7a0893`](https://github.com/docling-project/docling-graph/commit/c7a0893f115e62919f7c0ae5d20fd02539b39b03))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **templates**: Split board/officer cues, one dataset per rheometry run, verbatim texte
  ([`8ac8eb4`](https://github.com/docling-project/docling-graph/commit/8ac8eb441c4fb2baa4084ff6866871a026064b03))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Chores

- **deps**: Sync lockfile with types-setuptools constraint bump
  ([`27f3ab5`](https://github.com/docling-project/docling-graph/commit/27f3ab523c39a2c2a3738cf6a6ddea08f9253a5f))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **deps**: Update types-setuptools requirement
  ([`a80f002`](https://github.com/docling-project/docling-graph/commit/a80f002e4cb32ef703699ab02d4b218ceedafca1))

Updates the requirements on [types-setuptools](https://github.com/python/typeshed) to permit the
  latest version.

Updates `types-setuptools` to 83.0.0.20260706 -
  [Commits](https://github.com/python/typeshed/commits)

--- updated-dependencies: - dependency-name: types-setuptools dependency-version: 83.0.0.20260706

dependency-type: direct:development

dependency-group: dev-dependencies ...

Signed-off-by: dependabot[bot] <support@github.com>

### Documentation

- **config**: Document new default auto setting for llm_input_format
  ([`f38fef7`](https://github.com/docling-project/docling-graph/commit/f38fef7fcb5130480bfbb731d48d0fb1be51dbe1))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **fundamentals**: Cardinality bounds, closed catalogs, root-identity pass, full rescue ladder
  ([`875be9d`](https://github.com/docling-project/docling-graph/commit/875be9dfe495d82c906960df3280e25f18936f15))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Refactoring

- **bench**: Surface aligned micro in aggregation, stage-aware failure labels, SKIP_CELLS
  ([`c96fef4`](https://github.com/docling-project/docling-graph/commit/c96fef4f5bb8c299146b355b942e56c168cbfd63))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **config**: Default llm_input_format to auto
  ([`68ea0ce`](https://github.com/docling-project/docling-graph/commit/68ea0ce23d616cf3c41968e8903328c5d5f6149c))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **converter**: Enforce graph_max_instances bounds and closed-catalog reference guard
  ([`7c6777b`](https://github.com/docling-project/docling-graph/commit/7c6777ba4ccd59ff210cfefa8f108f782ded5f8c))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Testing

- **alias**: Sibling co-occurrence veto and edge-union invariant
  ([`1e3f9dc`](https://github.com/docling-project/docling-graph/commit/1e3f9dc2ff8b6fc8d763f30c0d39bfbde36f6299))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **bench**: Aggregation aligned rung, skeleton sizes, and skipped-cell rendering
  ([`7c2ca6c`](https://github.com/docling-project/docling-graph/commit/7c2ca6c21b8497d2bc68282373a55c8e0e84a6fb))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **cli**: Cover invalid-enum fallbacks, dense tuning log, and llm overrides in convert
  ([`cc60acc`](https://github.com/docling-project/docling-graph/commit/cc60acc1e95fd4c76cb60c0ef2cbc321fe4a7c64))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **config**: Update unit and integration tests for auto llm_input_format
  ([`08ae15f`](https://github.com/docling-project/docling-graph/commit/08ae15fbf2f9e82a2732e9258ad9b9cecc8a2792))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **converter**: Cardinality bound and closed-catalog guard coverage
  ([`cb2704e`](https://github.com/docling-project/docling-graph/commit/cb2704e7bd5728a3dd9218536c46b91762023889))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **dense**: Add test coverage for orphaned children rescue logic
  ([`b2d5121`](https://github.com/docling-project/docling-graph/commit/b2d51215067d828f5b86cd73435a05dd464555e2))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **dense**: Cover reconciliation chunking, over-discovery warning, and eval relaxations
  ([`ba6657c`](https://github.com/docling-project/docling-graph/commit/ba6657c73db4c2dcae3f16a8439d5abb179cbd43))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **dense**: Per-batch emission adjacency and root-identity micro-pass coverage
  ([`0833c8d`](https://github.com/docling-project/docling-graph/commit/0833c8d4434f34f76a64f36d7ed07da30441cc21))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>


## v1.7.0 (2026-07-06)

### Bug Fixes

- **cli**: Derive init wizard defaults from PipelineConfig
  ([`ae12531`](https://github.com/docling-project/docling-graph/commit/ae12531b735588497e8c7fb9581bd8410f33d558))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **core**: Enhance salvage loop coercion, prevent debug clobbering, and optimize token defaults
  ([`dd0a9c8`](https://github.com/docling-project/docling-graph/commit/dd0a9c8bef89c17d3e6da835381f60df690d2908))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **core**: Implement strict reference edges, tier-guarded containment, and post-cleanup alias
  reconciliation
  ([`072ad06`](https://github.com/docling-project/docling-graph/commit/072ad063b8258cb0923892fbaf3c70605709afbf))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **core**: Resolve nested entity dropping and structural child loss in graph converter
  ([`16743ff`](https://github.com/docling-project/docling-graph/commit/16743ff8fab52c77a056ccfae5f795412c31ce2d))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **normalizer**: Fold accent and separator variants in entity name dedup
  ([`0d972a1`](https://github.com/docling-project/docling-graph/commit/0d972a13047fa206c3308ddb56ac54baafe27987))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Chores

- **config**: Add .env template for provider credentials
  ([`9ee2633`](https://github.com/docling-project/docling-graph/commit/9ee26332c565ea8a26d7706c05e267a8b0ccc75d))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **config**: Add docling-serve variables to env template
  ([`f131614`](https://github.com/docling-project/docling-graph/commit/f13161409962685eed133cbd6885699ced8f70fe))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **deps**: Add requests as an explicit runtime dependency
  ([`22be220`](https://github.com/docling-project/docling-graph/commit/22be2203258c8beb31fe0e3ea4d1cfd16b6cf6e5))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **deps**: Bump upstream docling stack constraints and lock environment
  ([`d8480d6`](https://github.com/docling-project/docling-graph/commit/d8480d6b131b2337197f219cd52b966298af54f1))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **deps**: Update lock to synchronize project dependencies
  ([`8575554`](https://github.com/docling-project/docling-graph/commit/8575554c9fad13c20fc7bd9f7dd2d5b1095d0b85))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **docs**: Document auto-contract resolution mechanics and new CLI parameters
  ([`64ca09d`](https://github.com/docling-project/docling-graph/commit/64ca09d3b38ba2da80b4d3a66e140f6e32d8bd8b))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **docs**: Standardize hyperlink formatting across project documentation
  ([`643db66`](https://github.com/docling-project/docling-graph/commit/643db660e951a6599aa8ca5fc74b9858c994f166))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **examples**: Add comprehensive annual report pydantic template
  ([`da92412`](https://github.com/docling-project/docling-graph/commit/da92412939e6ce88b4b28969496b0f448cc39c2d))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **git**: Update gitignore to exclude local environment configurations
  ([`c613af9`](https://github.com/docling-project/docling-graph/commit/c613af9449a2c9843d995faebda6c5de34eda5e2))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **lint**: Fix ruff syntax and formatting drift
  ([`6a8da94`](https://github.com/docling-project/docling-graph/commit/6a8da94e4bee5b8b15ed23e0f2558ce2e395329a))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Documentation

- **doclang**: Document DocLang specifications, pipeline configurations, and benchmarks
  ([`9f57985`](https://github.com/docling-project/docling-graph/commit/9f57985966ba35b57d59b8e68e15f07be999ba26))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **docling-serve**: Document remote conversion setup and CLI usage
  ([`955127b`](https://github.com/docling-project/docling-graph/commit/955127b7c5c6983e0c7f76f35ff0aff24789c0f7))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **extraction**: Document auto contract/format resolution and dense updates
  ([`ac6be92`](https://github.com/docling-project/docling-graph/commit/ac6be92b38f608458b15ac20b92f93f54568e16a))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **installation**: Correct VLM extra requirement in install guides
  ([`4092f0a`](https://github.com/docling-project/docling-graph/commit/4092f0a8f5e4801f98827f978c51fd3493597ef4))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **manual**: Update schema definition best practices and guidelines
  ([`5332a29`](https://github.com/docling-project/docling-graph/commit/5332a297e2874b96f8920765c960abf6db7b6162))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **providers**: Document Amazon Bedrock setup across provider guides and examples
  ([`9455806`](https://github.com/docling-project/docling-graph/commit/94558061c1347563826a1abf973e9de429b0c1f8))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **readme**: Highlight docling-serve integration in latest changes
  ([`822e0ea`](https://github.com/docling-project/docling-graph/commit/822e0eae01182f0d2e54cb5f766332fddf47dbd1))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **readme**: Refresh provider list, env setup, and installation guidance
  ([`3426737`](https://github.com/docling-project/docling-graph/commit/34267373db6a7bb41afaf62cd14500bb5d4c41d7))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **schema-definition**: Codify structural assembly mechanics and multi-path entity patterns
  ([`050da78`](https://github.com/docling-project/docling-graph/commit/050da78d57a97aec11dcd5495972ccfb9078495c))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **templates**: Add comprehensive structural metadata and design intent headers to schemas
  ([`ea8c10a`](https://github.com/docling-project/docling-graph/commit/ea8c10aeca41f2e74b515049debeddde65260750))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Features

- **contract**: Implement dynamic auto-contract mode for context-aware routing
  ([`bc4d0e9`](https://github.com/docling-project/docling-graph/commit/bc4d0e9a73d7451ecb89adfe6dcea0e5e50652a7))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **core**: Implement XML-safe sanitizer utility for DocLang serialization
  ([`43ca3c8`](https://github.com/docling-project/docling-graph/commit/43ca3c82ab0436682da304d8ba516e33a89b500e))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **dense**: Stabilize cross-batch parent linkage and skeleton discovery
  ([`2b3c981`](https://github.com/docling-project/docling-graph/commit/2b3c981646177edfa6049f22b90050b9560808c0))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **docling-serve**: Add remote conversion client and pipeline integration, closes #3
  ([`5f22963`](https://github.com/docling-project/docling-graph/commit/5f229635201ec30f14d44658c14064781a8c977b))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **eval**: Add structural alignment, micro metrics, and benchmark aggregation
  ([`0722226`](https://github.com/docling-project/docling-graph/commit/072222604e3a1dabb8894b693366392413f555f6))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **examples**: Introduce extraction evaluation harness
  ([`c7b5326`](https://github.com/docling-project/docling-graph/commit/c7b5326451df28b14f549985edd2fce415f8fcc6))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **export**: Generate sanitized .dclg artifacts during pipeline export stage
  ([`4fd38af`](https://github.com/docling-project/docling-graph/commit/4fd38af5cac02863688824da3daa1c5e05d2184c))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **input**: Add support for native DocLang (.dclg, .dclx) document ingestion
  ([`4feb7a0`](https://github.com/docling-project/docling-graph/commit/4feb7a0b9e63041e42217835fb90d8208d775725))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **logging**: Introduce unified ANSI color pipeline formatter and TTY auto-detection
  ([`78b68b8`](https://github.com/docling-project/docling-graph/commit/78b68b8b6a07387555ccf505b46cc5167b910ef4))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **pipeline**: Resolve extraction contract and LLM format automatically
  ([`2e3b52e`](https://github.com/docling-project/docling-graph/commit/2e3b52eaebc64fd902c8ae77e9b9816c9fd13a1b))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **provenance**: Capture page-level element geometry in chunk ledger records
  ([`dcba033`](https://github.com/docling-project/docling-graph/commit/dcba0336165c025b2795e16a4cfb52fe4acc542a))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **providers**: Add Amazon Bedrock provider support via LiteLLM, closes #2
  ([`849903b`](https://github.com/docling-project/docling-graph/commit/849903bdb5bf0e5b54e1d348f2c5a493845d0ec2))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **templates**: Align insurance and billing templates with document structure
  ([`3f7e7df`](https://github.com/docling-project/docling-graph/commit/3f7e7dfaab4c9f5b2f24e0353bb8d4eb2d2da3d0))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Refactoring

- **backend**: Replace language-specific block hints with structural complexity heuristics
  ([`5e628e5`](https://github.com/docling-project/docling-graph/commit/5e628e537356809c8b63390258a5a17573d4377d))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **core**: Migrate pipeline subcomponents from direct print statements to system logger
  ([`05024ef`](https://github.com/docling-project/docling-graph/commit/05024ef7347106eefe921da72f35f9470fa513df))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **templates**: Apply reference edge constraints and enhance schema classification context
  ([`fc84382`](https://github.com/docling-project/docling-graph/commit/fc843826ece75ba5c0ddeefda902bbba8f056fb1))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Testing

- **backend**: Update extraction fixtures and add boundary tests for structural block rules
  ([`2a1320e`](https://github.com/docling-project/docling-graph/commit/2a1320e3d9f88b559273f3d20ea355f571a32916))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **contract**: Add unit and regression test suite for auto-routing and salvage loops
  ([`03e3e2a`](https://github.com/docling-project/docling-graph/commit/03e3e2a2e2d37167203ac2e34b406374b6455171))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **core**: Convert rich_print test mocks to native caplog standard assertions
  ([`ab78059`](https://github.com/docling-project/docling-graph/commit/ab78059244cdd8a7be5fbb75c03f981b7673b10e))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **docling-serve**: Add unit tests for remote conversion client and config plumbing
  ([`7f84523`](https://github.com/docling-project/docling-graph/commit/7f84523615d4b5ff50b1dafc2d97ce51ff60fcd9))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **pipeline**: Add comprehensive test suite for DocLang ingestion, export, and serialization
  ([`a7e76ea`](https://github.com/docling-project/docling-graph/commit/a7e76eaa3070164ef87fd358a26769174a138edf))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **pipeline**: Introduce structural evaluation script and dense routing regression tests
  ([`15c4262`](https://github.com/docling-project/docling-graph/commit/15c4262f4ac0b95bcd25fb08c68ec8ace40186f7))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **providers**: Add coverage for Amazon Bedrock resolution and validation
  ([`6a28980`](https://github.com/docling-project/docling-graph/commit/6a2898027812e086c4f62910600e051cd9ffb366))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>


## v1.6.0 (2026-07-04)

### Bug Fixes

- **core**: Optimize docling graph extraction resilience and token economics
  ([`e2bd17a`](https://github.com/docling-project/docling-graph/commit/e2bd17a766d018fac3856236786d244434debc62))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **docs**: Rename WatsonX to watsonx per official branding, closes #72
  ([`2a1c375`](https://github.com/docling-project/docling-graph/commit/2a1c375742bec203efaea425c5f17356437bd5aa))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **orchestrator**: Resolve canonical key fallback divergence to prevent edge-attachment collapse
  ([`eef791a`](https://github.com/docling-project/docling-graph/commit/eef791a0230ce3348dd5e55e166b3597f6fea307))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **pipeline**: Resolve sparse root-id drift, enforce specific instance labels, and add direct-mode
  hints
  ([`186386e`](https://github.com/docling-project/docling-graph/commit/186386e4c87f9a0172b04df8d63dc44358178565))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **pipeline**: Resolve telemetry edge-cases, enhance entity-resolution, and export chunks
  ([`32e7569`](https://github.com/docling-project/docling-graph/commit/32e75692a204316f0ee5aaa2eee7c415fdbaa61e))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **ruff**: Clean up dead type guards and resolve mypy warnings
  ([`1ecc28f`](https://github.com/docling-project/docling-graph/commit/1ecc28fd37e95ee0f949a57c884e0a9dc675df73))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Chores

- **deps**: Bump aiohttp from 3.13.4 to 3.14.1
  ([`8aff564`](https://github.com/docling-project/docling-graph/commit/8aff5640ea2715a610cdf8ca7845763ed222ea98))

--- updated-dependencies: - dependency-name: aiohttp dependency-version: 3.14.1

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump bleach from 6.3.0 to 6.4.0
  ([`b35afeb`](https://github.com/docling-project/docling-graph/commit/b35afebbcc9a43943b19fce956fabc8990baee5b))

Bumps [bleach](https://github.com/mozilla/bleach) from 6.3.0 to 6.4.0. -
  [Changelog](https://github.com/mozilla/bleach/blob/main/CHANGES) -
  [Commits](https://github.com/mozilla/bleach/compare/v6.3.0...v6.4.0)

--- updated-dependencies: - dependency-name: bleach dependency-version: 6.4.0

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump docling from 2.90.0 to 2.94.0
  ([`285ee42`](https://github.com/docling-project/docling-graph/commit/285ee42a3b0132b20b2b92a182391327c599e9af))

Bumps [docling](https://github.com/docling-project/docling) from 2.90.0 to 2.94.0. - [Release
  notes](https://github.com/docling-project/docling/releases) -
  [Changelog](https://github.com/docling-project/docling/blob/main/CHANGELOG.md) -
  [Commits](https://github.com/docling-project/docling/compare/v2.90.0...v2.94.0)

--- updated-dependencies: - dependency-name: docling dependency-version: 2.94.0

dependency-type: direct:production ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump docling-core from 2.74.0 to 2.74.1
  ([`7b862fd`](https://github.com/docling-project/docling-graph/commit/7b862fd1d10962780f67fd71c8c076ff6dda48b0))

Bumps [docling-core](https://github.com/docling-project/docling-core) from 2.74.0 to 2.74.1. -
  [Release notes](https://github.com/docling-project/docling-core/releases) -
  [Changelog](https://github.com/docling-project/docling-core/blob/main/CHANGELOG.md) -
  [Commits](https://github.com/docling-project/docling-core/compare/v2.74.0...v2.74.1)

--- updated-dependencies: - dependency-name: docling-core dependency-version: 2.74.1

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump gitpython from 3.1.47 to 3.1.50
  ([`8f5d263`](https://github.com/docling-project/docling-graph/commit/8f5d263752dbb6a788bed699bc8fdd2f58f3e94d))

Bumps [gitpython](https://github.com/gitpython-developers/GitPython) from 3.1.47 to 3.1.50. -
  [Release notes](https://github.com/gitpython-developers/GitPython/releases) -
  [Changelog](https://github.com/gitpython-developers/GitPython/blob/main/CHANGES) -
  [Commits](https://github.com/gitpython-developers/GitPython/compare/3.1.47...3.1.50)

--- updated-dependencies: - dependency-name: gitpython dependency-version: 3.1.50

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump idna from 3.11 to 3.15
  ([`a05fc0a`](https://github.com/docling-project/docling-graph/commit/a05fc0a0b50450d011390e7183c071d7c592ca00))

Bumps [idna](https://github.com/kjd/idna) from 3.11 to 3.15. - [Release
  notes](https://github.com/kjd/idna/releases) -
  [Changelog](https://github.com/kjd/idna/blob/master/HISTORY.md) -
  [Commits](https://github.com/kjd/idna/compare/v3.11...v3.15)

--- updated-dependencies: - dependency-name: idna dependency-version: '3.15'

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump jupyter-server from 2.17.0 to 2.18.0
  ([`99d416f`](https://github.com/docling-project/docling-graph/commit/99d416f5c348083f2317f5cb3b218057133bf5e7))

Bumps [jupyter-server](https://github.com/jupyter-server/jupyter_server) from 2.17.0 to 2.18.0. -
  [Release notes](https://github.com/jupyter-server/jupyter_server/releases) -
  [Changelog](https://github.com/jupyter-server/jupyter_server/blob/main/CHANGELOG.md) -
  [Commits](https://github.com/jupyter-server/jupyter_server/compare/v2.17.0...v2.18.0)

--- updated-dependencies: - dependency-name: jupyter-server dependency-version: 2.18.0

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump jupyter-server from 2.18.0 to 2.20.0
  ([`4190502`](https://github.com/docling-project/docling-graph/commit/419050269edc0d3296930aac25b3eebec2e1d04f))

Bumps [jupyter-server](https://github.com/jupyter-server/jupyter_server) from 2.18.0 to 2.20.0. -
  [Release notes](https://github.com/jupyter-server/jupyter_server/releases) -
  [Changelog](https://github.com/jupyter-server/jupyter_server/blob/main/CHANGELOG.md) -
  [Commits](https://github.com/jupyter-server/jupyter_server/compare/v2.18.0...v2.20.0)

--- updated-dependencies: - dependency-name: jupyter-server dependency-version: 2.20.0

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump jupyterlab from 4.5.7 to 4.5.9
  ([`cffc317`](https://github.com/docling-project/docling-graph/commit/cffc31720d99e1fe602c0d50c368421f53d48a7f))

Bumps [jupyterlab](https://github.com/jupyterlab/jupyterlab) from 4.5.7 to 4.5.9. - [Release
  notes](https://github.com/jupyterlab/jupyterlab/releases) -
  [Changelog](https://github.com/jupyterlab/jupyterlab/blob/main/RELEASE.md) -
  [Commits](https://github.com/jupyterlab/jupyterlab/compare/@jupyterlab/lsp@4.5.7...@jupyterlab/lsp@4.5.9)

--- updated-dependencies: - dependency-name: jupyterlab dependency-version: 4.5.9

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump mistune from 3.2.0 to 3.2.1
  ([`4be2a6c`](https://github.com/docling-project/docling-graph/commit/4be2a6c2a1f80a3a6844a5aca583b7406d7ee8c4))

Bumps [mistune](https://github.com/lepture/mistune) from 3.2.0 to 3.2.1. - [Release
  notes](https://github.com/lepture/mistune/releases) -
  [Changelog](https://github.com/lepture/mistune/blob/main/docs/changes.rst) -
  [Commits](https://github.com/lepture/mistune/compare/v3.2.0...v3.2.1)

--- updated-dependencies: - dependency-name: mistune dependency-version: 3.2.1

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump pydantic-settings from 2.14.1 to 2.14.2
  ([`2eeb6d1`](https://github.com/docling-project/docling-graph/commit/2eeb6d12150ba7451e9df56796d2f58c36c1eb1e))

Bumps [pydantic-settings](https://github.com/pydantic/pydantic-settings) from 2.14.1 to 2.14.2. -
  [Release notes](https://github.com/pydantic/pydantic-settings/releases) -
  [Commits](https://github.com/pydantic/pydantic-settings/compare/v2.14.1...v2.14.2)

--- updated-dependencies: - dependency-name: pydantic-settings dependency-version: 2.14.2

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump starlette from 1.0.0 to 1.3.1
  ([`ece99bc`](https://github.com/docling-project/docling-graph/commit/ece99bc531fa34083ad6f99c2962950d4a5c3588))

Bumps [starlette](https://github.com/Kludex/starlette) from 1.0.0 to 1.3.1. - [Release
  notes](https://github.com/Kludex/starlette/releases) -
  [Changelog](https://github.com/Kludex/starlette/blob/main/docs/release-notes.md) -
  [Commits](https://github.com/Kludex/starlette/compare/1.0.0...1.3.1)

--- updated-dependencies: - dependency-name: starlette dependency-version: 1.3.1

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump tornado from 6.5.5 to 6.5.7
  ([`068a8b9`](https://github.com/docling-project/docling-graph/commit/068a8b94007125a45006227915a7635db182b42e))

Bumps [tornado](https://github.com/tornadoweb/tornado) from 6.5.5 to 6.5.7. -
  [Changelog](https://github.com/tornadoweb/tornado/blob/master/docs/releases.rst) -
  [Commits](https://github.com/tornadoweb/tornado/compare/v6.5.5...v6.5.7)

--- updated-dependencies: - dependency-name: tornado dependency-version: 6.5.7

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump urllib3 from 2.6.3 to 2.7.0
  ([`d7ac8d9`](https://github.com/docling-project/docling-graph/commit/d7ac8d98d33b36cd24ed8752fc09ec791e0957a2))

Bumps [urllib3](https://github.com/urllib3/urllib3) from 2.6.3 to 2.7.0. - [Release
  notes](https://github.com/urllib3/urllib3/releases) -
  [Changelog](https://github.com/urllib3/urllib3/blob/main/CHANGES.rst) -
  [Commits](https://github.com/urllib3/urllib3/compare/2.6.3...2.7.0)

--- updated-dependencies: - dependency-name: urllib3 dependency-version: 2.7.0

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Remove obsolete extraction dependencies
  ([`2d619e8`](https://github.com/docling-project/docling-graph/commit/2d619e81484151400467d307ccb5816a61f47442))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **deps**: Upgrade dependencies and fix security vulnerabilities
  ([`7aa6c8a`](https://github.com/docling-project/docling-graph/commit/7aa6c8aa45a8567cca577c454c9db701cf7971c2))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **deps)(deps**: Bump actions/dependency-review-action
  ([`13a4eaa`](https://github.com/docling-project/docling-graph/commit/13a4eaacec28c1007c386bf12550346e5c3fe6c2))

Bumps the all-actions group with 1 update:
  [actions/dependency-review-action](https://github.com/actions/dependency-review-action).

Updates `actions/dependency-review-action` from 4 to 5 - [Release
  notes](https://github.com/actions/dependency-review-action/releases) -
  [Commits](https://github.com/actions/dependency-review-action/compare/v4...v5)

--- updated-dependencies: - dependency-name: actions/dependency-review-action dependency-version:
  '5'

dependency-type: direct:production

update-type: version-update:semver-major

dependency-group: all-actions ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps)(deps**: Bump the all-actions group across 1 directory with 2 updates
  ([`b97bc92`](https://github.com/docling-project/docling-graph/commit/b97bc92d4340fea198d7226379a697b90c719998))

Bumps the all-actions group with 2 updates in the / directory:
  [actions/checkout](https://github.com/actions/checkout) and
  [codecov/codecov-action](https://github.com/codecov/codecov-action).

Updates `actions/checkout` from 6 to 7 - [Release
  notes](https://github.com/actions/checkout/releases) -
  [Changelog](https://github.com/actions/checkout/blob/main/CHANGELOG.md) -
  [Commits](https://github.com/actions/checkout/compare/v6...v7)

Updates `codecov/codecov-action` from 6 to 7 - [Release
  notes](https://github.com/codecov/codecov-action/releases) -
  [Changelog](https://github.com/codecov/codecov-action/blob/main/CHANGELOG.md) -
  [Commits](https://github.com/codecov/codecov-action/compare/v6...v7)

--- updated-dependencies: - dependency-name: actions/checkout dependency-version: '7'

dependency-type: direct:production

update-type: version-update:semver-major

dependency-group: all-actions

- dependency-name: codecov/codecov-action dependency-version: '7'

dependency-group: all-actions ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps-dev**: Bump pymdown-extensions from 10.21.2 to 10.21.3
  ([`4b3d9f9`](https://github.com/docling-project/docling-graph/commit/4b3d9f91e5ffd3b67740bd014a2f34f7888f0f6e))

Bumps [pymdown-extensions](https://github.com/facelessuser/pymdown-extensions) from 10.21.2 to
  10.21.3. - [Release notes](https://github.com/facelessuser/pymdown-extensions/releases) -
  [Commits](https://github.com/facelessuser/pymdown-extensions/compare/10.21.2...10.21.3)

--- updated-dependencies: - dependency-name: pymdown-extensions dependency-version: 10.21.3

dependency-type: direct:development ...

Signed-off-by: dependabot[bot] <support@github.com>

- **docs**: Migrate relative file paths to official documentation URLs
  ([`c16194a`](https://github.com/docling-project/docling-graph/commit/c16194a5fb446da84c8bf3fa8448dfb372f34d3f))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Documentation

- **pipeline**: Document chunk schemas, advanced reporting, and extraction templates
  ([`fa907d7`](https://github.com/docling-project/docling-graph/commit/fa907d7daff1f6e7dd5348692935b463d68528e2))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **provenance**: Document data grounding architecture and provenance schema contracts
  ([`ef69c6b`](https://github.com/docling-project/docling-graph/commit/ef69c6bd65195d397d807aeb58caa42bf743aa7c))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **readme**: Refresh mentioned capabilities, document provenance, and prune dead links
  ([`8207139`](https://github.com/docling-project/docling-graph/commit/8207139b190660e16a87cb837c32b2120f35fa03))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **readme**: Refresh roadmap and documented capabilities
  ([`190c1bd`](https://github.com/docling-project/docling-graph/commit/190c1bd98bcfeb100cfcb873bdca1b647d159dab))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **schemas**: Optimize pydantic templates for pipeline mechanisms and overhaul best practices
  ([`4c734ea`](https://github.com/docling-project/docling-graph/commit/4c734ea9110e4858774160ca0964a1c76104c438))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Features

- **dense**: Add autonomous skeleton-then-flesh contract and wire dense into backend, CLI & Python
  API
  ([`2475a85`](https://github.com/docling-project/docling-graph/commit/2475a85ad8a818b2efaf437463d178efa68d8d97))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **dense**: Add opt in barren-branch pruning
  ([`9d0669f`](https://github.com/docling-project/docling-graph/commit/9d0669fdfe32ff9293a4e329fcd44cd362d72d61))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **dense**: Add series & conditional schema primitives and refine skeleton prompt for granularity
  and global & singleton entities
  ([`cc476d5`](https://github.com/docling-project/docling-graph/commit/cc476d5a55d68162feb7e48685bad9b9b0acea2b))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **provenance**: Implement deterministic data grounding and document lineage tracking
  ([`c21efc0`](https://github.com/docling-project/docling-graph/commit/c21efc02a09225098ae24599d0a091e8d1d38523))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Refactoring

- **config**: Collapse dense extraction surface to intent primitives and fix core telemetry leaks
  ([`bb18f0c`](https://github.com/docling-project/docling-graph/commit/bb18f0cc4c9e49c72a449f8881f7c9e14a6da6a5))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **contracts**: Remove delta and staged extraction code base and refrences
  ([`25b7e3c`](https://github.com/docling-project/docling-graph/commit/25b7e3c56f74efe3eabd33919561854b9ef6fa4c))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **core**: Remove dead code, fix dense config propagation and improve performance
  ([`7e85841`](https://github.com/docling-project/docling-graph/commit/7e85841520d9cae1f3d2c54e9aa8aacacc99e45a))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Testing

- **coverage**: Expand test suite to boost coverage for dense extraction codebase
  ([`46184ca`](https://github.com/docling-project/docling-graph/commit/46184ca5fbfad2a8ba778c55fdada9aa6a622938))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **input**: Improve SSRF test coverage and fix formatting
  ([`e071867`](https://github.com/docling-project/docling-graph/commit/e071867c0ab66a2d4a8b4e1abee9389cca0bc8e4))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **pipeline**: Fix non-deterministic glob order in exporter integration test
  ([`cc9200d`](https://github.com/docling-project/docling-graph/commit/cc9200d570a33575571a18c51b13681d819ae004))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **pipeline**: Validate chunk exports, metric telemetry, and fuzzy resolution ladders
  ([`13ebbd9`](https://github.com/docling-project/docling-graph/commit/13ebbd9bffcf6c1b0fd08d8a7cf9db37ddca3ac2))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **provenance**: Add end-to-end and unit test suite for data grounding validation
  ([`cf7f9f6`](https://github.com/docling-project/docling-graph/commit/cf7f9f600591e0fa99ecbb3d46150f4252bd86dc))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>


## v1.5.1 (2026-05-01)

### Security

- **CRITICAL**: Fixed Server-Side Request Forgery (SSRF) vulnerability in URL handling (GHSA-fqph-j6v6-jvgx, CVE pending)
  - Added IP address validation to block access to internal/private networks
  - Implemented safe redirect handling with validation
  - Blocked access to cloud metadata endpoints (169.254.169.254)
  - Prevented access to private IP ranges (RFC 1918: 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16)
  - Prevented access to loopback and link-local addresses
  - Thanks to Anisto Mejin for responsible disclosure

## v1.5.0 (2026-04-19)

### Chores

- **deps**: Bump aiohttp from 3.13.3 to 3.13.4
  ([`216026a`](https://github.com/docling-project/docling-graph/commit/216026a4a4d7c3e155f92a457bab6263c7906380))

--- updated-dependencies: - dependency-name: aiohttp dependency-version: 3.13.4

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump litellm from 1.81.3 to 1.83.0
  ([`a78f9a1`](https://github.com/docling-project/docling-graph/commit/a78f9a140208e4655a4a8464f7be94c2c182113f))

Bumps [litellm](https://github.com/BerriAI/litellm) from 1.81.3 to 1.83.0. - [Release
  notes](https://github.com/BerriAI/litellm/releases) -
  [Commits](https://github.com/BerriAI/litellm/commits)

--- updated-dependencies: - dependency-name: litellm dependency-version: 1.83.0

dependency-type: direct:production ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump pillow from 12.1.1 to 12.2.0
  ([`f4dd5cb`](https://github.com/docling-project/docling-graph/commit/f4dd5cbcb7a4309d9970487faaf1e1c48cdda6de))

Bumps [pillow](https://github.com/python-pillow/Pillow) from 12.1.1 to 12.2.0. - [Release
  notes](https://github.com/python-pillow/Pillow/releases) -
  [Changelog](https://github.com/python-pillow/Pillow/blob/main/CHANGES.rst) -
  [Commits](https://github.com/python-pillow/Pillow/compare/12.1.1...12.2.0)

--- updated-dependencies: - dependency-name: pillow dependency-version: 12.2.0

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump pygments from 2.19.2 to 2.20.0
  ([`3361b85`](https://github.com/docling-project/docling-graph/commit/3361b85c4a62904a0fa425e28d663b1dcf08e663))

Bumps [pygments](https://github.com/pygments/pygments) from 2.19.2 to 2.20.0. - [Release
  notes](https://github.com/pygments/pygments/releases) -
  [Changelog](https://github.com/pygments/pygments/blob/master/CHANGES) -
  [Commits](https://github.com/pygments/pygments/compare/2.19.2...2.20.0)

--- updated-dependencies: - dependency-name: pygments dependency-version: 2.20.0

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump requests from 2.32.5 to 2.33.0
  ([`bb35933`](https://github.com/docling-project/docling-graph/commit/bb35933a26182651a9c3fe38fb6b4d836e569a85))

Bumps [requests](https://github.com/psf/requests) from 2.32.5 to 2.33.0. - [Release
  notes](https://github.com/psf/requests/releases) -
  [Changelog](https://github.com/psf/requests/blob/main/HISTORY.md) -
  [Commits](https://github.com/psf/requests/compare/v2.32.5...v2.33.0)

--- updated-dependencies: - dependency-name: requests dependency-version: 2.33.0

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Bump tornado from 6.5.4 to 6.5.5
  ([`92e68cd`](https://github.com/docling-project/docling-graph/commit/92e68cd9d85795a54148abebbfa403958b2845e2))

Bumps [tornado](https://github.com/tornadoweb/tornado) from 6.5.4 to 6.5.5. -
  [Changelog](https://github.com/tornadoweb/tornado/blob/master/docs/releases.rst) -
  [Commits](https://github.com/tornadoweb/tornado/compare/v6.5.4...v6.5.5)

--- updated-dependencies: - dependency-name: tornado dependency-version: 6.5.5

dependency-type: indirect ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps**: Update rich requirement in the dev-dependencies group
  ([`a8d0eeb`](https://github.com/docling-project/docling-graph/commit/a8d0eeb774b48bf393d8b15b55ee42d67ee60a69))

Updates the requirements on [rich](https://github.com/Textualize/rich) to permit the latest version.

Updates `rich` to 15.0.0 - [Release notes](https://github.com/Textualize/rich/releases) -
  [Changelog](https://github.com/Textualize/rich/blob/master/CHANGELOG.md) -
  [Commits](https://github.com/Textualize/rich/compare/v13.0.0...v15.0.0)

--- updated-dependencies: - dependency-name: rich dependency-version: 15.0.0

dependency-type: direct:production

dependency-group: dev-dependencies ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps)(deps**: Bump the all-actions group across 1 directory with 2 updates
  ([`7b48a58`](https://github.com/docling-project/docling-graph/commit/7b48a58a7cb6f3b814f1ea72cc4964567f5f249d))

Bumps the all-actions group with 2 updates in the / directory:
  [codecov/codecov-action](https://github.com/codecov/codecov-action) and
  [actions/create-github-app-token](https://github.com/actions/create-github-app-token).

Updates `codecov/codecov-action` from 5 to 6 - [Release
  notes](https://github.com/codecov/codecov-action/releases) -
  [Changelog](https://github.com/codecov/codecov-action/blob/main/CHANGELOG.md) -
  [Commits](https://github.com/codecov/codecov-action/compare/v5...v6)

Updates `actions/create-github-app-token` from 2 to 3 - [Release
  notes](https://github.com/actions/create-github-app-token/releases) -
  [Commits](https://github.com/actions/create-github-app-token/compare/v2...v3)

--- updated-dependencies: - dependency-name: codecov/codecov-action dependency-version: '6'

dependency-type: direct:production

update-type: version-update:semver-major

dependency-group: all-actions

- dependency-name: actions/create-github-app-token dependency-version: '3'

dependency-group: all-actions ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps)(deps**: Bump the all-actions group across 1 directory with 4 updates
  ([`117fe7c`](https://github.com/docling-project/docling-graph/commit/117fe7c6505d5b205031195e300d02728985ec49))

Bumps the all-actions group with 4 updates in the / directory:
  [actions/checkout](https://github.com/actions/checkout),
  [actions/upload-artifact](https://github.com/actions/upload-artifact),
  [actions/download-artifact](https://github.com/actions/download-artifact) and
  [actions/create-github-app-token](https://github.com/actions/create-github-app-token).

Updates `actions/checkout` from 4 to 6 - [Release
  notes](https://github.com/actions/checkout/releases) -
  [Changelog](https://github.com/actions/checkout/blob/main/CHANGELOG.md) -
  [Commits](https://github.com/actions/checkout/compare/v4...v6)

Updates `actions/upload-artifact` from 6 to 7 - [Release
  notes](https://github.com/actions/upload-artifact/releases) -
  [Commits](https://github.com/actions/upload-artifact/compare/v6...v7)

Updates `actions/download-artifact` from 7 to 8 - [Release
  notes](https://github.com/actions/download-artifact/releases) -
  [Commits](https://github.com/actions/download-artifact/compare/v7...v8)

Updates `actions/create-github-app-token` from 1 to 2 - [Release
  notes](https://github.com/actions/create-github-app-token/releases) -
  [Commits](https://github.com/actions/create-github-app-token/compare/v1...v2)

--- updated-dependencies: - dependency-name: actions/checkout dependency-version: '6'

dependency-type: direct:production

update-type: version-update:semver-major

dependency-group: all-actions

- dependency-name: actions/upload-artifact dependency-version: '7'

- dependency-name: actions/download-artifact dependency-version: '8'

- dependency-name: actions/create-github-app-token dependency-version: '2'

dependency-group: all-actions ...

Signed-off-by: dependabot[bot] <support@github.com>

- **deps-dev**: Bump pytest from 9.0.2 to 9.0.3
  ([`94ff305`](https://github.com/docling-project/docling-graph/commit/94ff3054e51e7ee4a20e0ee2bdf8151ba8c2a6ef))

Bumps [pytest](https://github.com/pytest-dev/pytest) from 9.0.2 to 9.0.3. - [Release
  notes](https://github.com/pytest-dev/pytest/releases) -
  [Changelog](https://github.com/pytest-dev/pytest/blob/main/CHANGELOG.rst) -
  [Commits](https://github.com/pytest-dev/pytest/compare/9.0.2...9.0.3)

--- updated-dependencies: - dependency-name: pytest dependency-version: 9.0.3

dependency-type: direct:development ...

Signed-off-by: dependabot[bot] <support@github.com>

### Features

- **deps**: Add optional vlm installation mode
  ([`46f1ebb`](https://github.com/docling-project/docling-graph/commit/46f1ebbb1b0462eeb9051ff1f6a10f737fe07c36))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **llm-client**: Add streaming support for LiteLLM responses
  ([`311c28e`](https://github.com/docling-project/docling-graph/commit/311c28e3c163d254bc14c855a70beec929d15a36))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

- **visualizer**: Embed Cytoscape library for offline HTML generation
  ([`00c3f27`](https://github.com/docling-project/docling-graph/commit/00c3f27b82b081c7984fd2bdcc79fa1735f62a06))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>

### Testing

- **core**: Improve coverage for untested paths and edge cases
  ([`39d9d5e`](https://github.com/docling-project/docling-graph/commit/39d9d5e734c47e3c76593c4ab6e3cb0d45ff377b))

Signed-off-by: Ayoub EL BOUCHTILI <ayoub.elbouchtili@fr.ibm.com>


## v1.4.4 (2026-02-18)

### Bug Fixes

- **staged**: Canonicalize IDs, improve parent lookup and node discovery
  ([`a551d38`](https://github.com/docling-project/docling-graph/commit/a551d38c2af2ed4f6a353de8f51f03ecc3ac5a92))

### Documentation

- **staged**: Document many-to-many behavior for nested list paths
  ([`876c943`](https://github.com/docling-project/docling-graph/commit/876c94391eb8597156b5b31fc7b026ec3dee558b))

### Refactoring

- **staged**: Apply ruff formatting to staged backend ops test
  ([`b83a20c`](https://github.com/docling-project/docling-graph/commit/b83a20cdc3d3ad517691c5d26939cd5445143b3d))

- **staged**: Support nested paths with parent-aware dedup, and shared fill reuse
  ([`f210be9`](https://github.com/docling-project/docling-graph/commit/f210be9286058997014f1b81e9c3d0263dc959d6))

### Testing

- **staged**: Add coverage for backend_ops and orchestrator quality gates
  ([`eba5445`](https://github.com/docling-project/docling-graph/commit/eba5445f39bd7eb979536f68e869663fe1432b26))

- **staged**: Cover list-under-list dedup, merge, and fill reuse semantics
  ([`34e59ce`](https://github.com/docling-project/docling-graph/commit/34e59ce555a4f99f5856398c62a9e99cd9c79df2))


## v1.4.3 (2026-02-18)

### Bug Fixes

- **ci**: Preserve release tag across rebase in semantic-release
  ([`84b4e51`](https://github.com/docling-project/docling-graph/commit/84b4e512feddfe2f0af85a6d1ceb10b90ab94aee))


## v1.4.2 (2026-02-18)

### Bug Fixes

- **ci**: Reset working tree before rebase in semantic-release push step
  ([`e31c29b`](https://github.com/docling-project/docling-graph/commit/e31c29b3d120d0ae25c4c427bf9e8d733edc4783))


## v1.4.1 (2026-02-18)

### Bug Fixes

- **ci**: Ensure GitHub release gets notes and assets in Release workflow
  ([`485b875`](https://github.com/docling-project/docling-graph/commit/485b87571214d2f284b23c1513e3a17dc2013c91))

### Chores

- **docs**: Refresh install steps and GitHub Pages content
  ([`07e1136`](https://github.com/docling-project/docling-graph/commit/07e11362cc02a8031b8755c10c5ed385b6382d77))


## v1.4.0 (2026-02-18)

### Bug Fixes

- **ci**: Allow semantic-release on protected main
  ([`9291bf5`](https://github.com/docling-project/docling-graph/commit/9291bf5df13575189d285aae5b03f16f658ebbfd))

- **ci**: Refactor semantic release workflow
  ([`7480a3e`](https://github.com/docling-project/docling-graph/commit/7480a3e735c63135ea65932f2af813f9f550dac8))

- **ci**: Simplify semantic release to single job
  ([`b10041f`](https://github.com/docling-project/docling-graph/commit/b10041ff904fb5d0e99f121789ea77001963a412))

- **ci**: Use inline DCO check to satisfy org action allowlist
  ([`3bfd298`](https://github.com/docling-project/docling-graph/commit/3bfd29816ee572b9aac2031e317c00ed7967417e))

- **delta**: Improve parent lookup quality gate handling with -1 disable and adaptive adjustment
  ([`d25567d`](https://github.com/docling-project/docling-graph/commit/d25567d393583d3fa67c69800ca6b374177720c0))

- **logs**: Add extraction-phase progress and move raw extracted payloads to trace only
  ([`dd32f66`](https://github.com/docling-project/docling-graph/commit/dd32f663d98fc9267769abb61b303a24c43a8da1))

- **schema**: Strengthen schema validation, guidance and deduplication; add string coercion fallback
  in backend
  ([`61e7520`](https://github.com/docling-project/docling-graph/commit/61e7520e99d13670a93e3f4f83100c01f3624905))

### Chores

- **ci**: Run ruff-format to fix pre-commit failure in delta runtime tests
  ([`ab1469c`](https://github.com/docling-project/docling-graph/commit/ab1469c705b5b90820961c55819ddd1012fa42f9))

- **deps**: Update types-setuptools requirement
  ([`15e7fa8`](https://github.com/docling-project/docling-graph/commit/15e7fa8c1915c7f6054ecab81ec426a79d5ad4f8))

- **refs**: Update documentation to new repository URL
  ([`f14fcd9`](https://github.com/docling-project/docling-graph/commit/f14fcd9b2a87ae3f76e797e24fbb930183b0eb79))

### Documentation

- **schema**: Update guides on descriptive IDs, enum synonyms, and deduplication patterns
  ([`7db205d`](https://github.com/docling-project/docling-graph/commit/7db205d6188e22166ecb79c67eb9a1e320ffb95a))

### Features

- **core**: Add entity name normalizer, description merge helper, and gleaning retry logic
  ([`8e5858a`](https://github.com/docling-project/docling-graph/commit/8e5858a425daf1bc20ee0ec3b647d555fe3fb7de))

- **delta**: Persist orphan parent_ids and reattach orphans by id match when multiple parent
  candidates exist
  ([`ead9096`](https://github.com/docling-project/docling-graph/commit/ead90968ac1e900ba4c98e0ab3f709ed73c93daf))

- **llm**: Support LM Studio as a local inference provider
  ([`d317459`](https://github.com/docling-project/docling-graph/commit/d31745914291d917760cb75f2e2b4a8ace62491d))

### Testing

- **coverage**: Add targeted unit tests to raise Codecov patch coverage
  ([`c39e02c`](https://github.com/docling-project/docling-graph/commit/c39e02cedc12e5e9cf2650e984699e2837d31c1a))

- **coverage**: Cover remaining patch lines in llm_backend, catalog, and convert
  ([`e09998d`](https://github.com/docling-project/docling-graph/commit/e09998da851f6880758b542ac420e1b76570d053))

- **coverage**: Further extend test coverage
  ([`5ec1562`](https://github.com/docling-project/docling-graph/commit/5ec156214c49b99599af284d8d9fa8acfd6d1b2f))


## v1.3.1 (2026-02-16)

### Bug Fixes

- **delta**: Backfill root ids, normalize paths, and repair scalar id fields before validation
  ([`6877b38`](https://github.com/docling-project/docling-graph/commit/6877b380673f553a8c10cd598d143ea9a3132992))

### Chores

- **deps**: Bump pillow from 11.3.0 to 12.1.1
  ([`9faa614`](https://github.com/docling-project/docling-graph/commit/9faa614b681559f234531640f596a949cbc374ea))


## v1.3.0 (2026-02-15)

### Bug Fixes

- **ci**: Remove unused mypy ignores for rapidfuzz and spacy imports
  ([`9fa8f75`](https://github.com/docling-project/docling-graph/commit/9fa8f75a453ec8f42c5aaa9f4174e42cbcb7344d))

- **delta**: Improve entity ID quality, limiting index-based ID inference, and enabling
  content-based dedup
  ([`4767e26`](https://github.com/docling-project/docling-graph/commit/4767e26e9bf5ffba10a094edc97a767d1ebc852d))

- **delta**: Prevent spurious list-entity nodes by adding identity allowlists and post-merge
  filtering
  ([`f45f790`](https://github.com/docling-project/docling-graph/commit/f45f790b670437d74d6bebb9ce22eaf402b39683))

### Chores

- **docs**: Update staged extraction docs, schema definition and performance tuning guides
  ([`bfabcbb`](https://github.com/docling-project/docling-graph/commit/bfabcbbf9d8a76cff5ff075407bffb9a004f13ad))

- **tests**: Update staged extraction tests and remove obsolete structure-only coverage
  ([`2483a4b`](https://github.com/docling-project/docling-graph/commit/2483a4b4027082ad85ca8c1b5e8064f356304771))

### Documentation

- **delta**: Document delta extraction contract (flat graph IR), config/CLI flags, and migration
  notes
  ([`66aa6be`](https://github.com/docling-project/docling-graph/commit/66aa6bee837a1211fa6879d76b16c8157cffab7b))

- **traces**: Refresh pages with updated output handling and debug artifacts
  ([`07e0cbc`](https://github.com/docling-project/docling-graph/commit/07e0cbc985727e7c9502493d09c52aba3532b855))

### Features

- **contracts**: Harden llm pipeline w/ contract dispatch, staged extraction, deterministic merge &
  observability
  ([`92a5089`](https://github.com/docling-project/docling-graph/commit/92a50895a6f3ec94c1036bc56149afc3c78ee949))

- **contracts**: Improve catalog definition, flatten ID discovery & add validation retries
  ([`a1aba89`](https://github.com/docling-project/docling-graph/commit/a1aba893f4fd0527f1164b047c228628d9bddc00))

- **delta**: Add opt-in delta contract with flat graph IR batching, global merge/dedup, and template
  projection controls
  ([`0b19e08`](https://github.com/docling-project/docling-graph/commit/0b19e089bda1ce1c47b4e0b6022c479a82bab155))

- **llm**: Enable default schema-enforced structured output via LiteLLM with prompt-schema fallback
  ([`6e96f54`](https://github.com/docling-project/docling-graph/commit/6e96f543db9c0f24b8ff8db38e4055fdcd9ec004))

- **llm_clients**: Support custom OpenAI-compatible endpoints via env-based auth and init
  scaffolding
  ([`0bebc44`](https://github.com/docling-project/docling-graph/commit/0bebc44beb2030e05eebcacb7ea366b7dcfe427f))

### Refactoring

- **input**: Unify ingestion via Docling conversion with DoclingDocument passthrough
  ([`689426b`](https://github.com/docling-project/docling-graph/commit/689426b085c78cfcefa65f969745f3cc463926fa))

- **trace**: Improve stage naming and split serializer into helpers
  ([`0378f65`](https://github.com/docling-project/docling-graph/commit/0378f651a46ebd4fd59d693a03018ad8043e0e0c))

- **trace**: Revamp debug trace_data into a chronological event log
  ([`4ba4b5b`](https://github.com/docling-project/docling-graph/commit/4ba4b5bd3df54a5052e523d8456784c97b922267))

### Testing

- **delta**: Update unit + integration coverage for delta batching/merge/projection and contract
  routing
  ([`8150def`](https://github.com/docling-project/docling-graph/commit/8150defb14bbb56f158f090164836c534b2e8254))


## v1.2.4 (2026-02-10)

### Bug Fixes

- **ci**: Use typing_extensions.Self in Pydantic templates for Python 3.10 compatibility
  ([`912e16c`](https://github.com/docling-project/docling-graph/commit/912e16c62d4267c405f0b7a6126967a530e17c84))

### Chores

- **deps**: Bump nbconvert from 7.16.6 to 7.17.0
  ([`1485e5d`](https://github.com/docling-project/docling-graph/commit/1485e5d0828f3f538d5ecf52ef20e854110fd8a2))

- **deps**: Update types-setuptools requirement
  ([`6e4fc37`](https://github.com/docling-project/docling-graph/commit/6e4fc37086bf7a923e9cf8eb013211ad2ac8cd9b))

- **docs**: Document and exemplify custom LLM client (BYO URL/auth)
  ([`87e730a`](https://github.com/docling-project/docling-graph/commit/87e730a5652a363efadfa82e8d9c13b709f2ce6b))

### Refactoring

- **llm_clients**: Use LiteLLM as single gateway for local and remote providers
  ([`94cad99`](https://github.com/docling-project/docling-graph/commit/94cad99ef4bd86f8832180a784c84fc20a323bdf))

- **trace**: Unify TraceData and debug flow
  ([`d25ef06`](https://github.com/docling-project/docling-graph/commit/d25ef06a46d216e4a86a6ad7f2e03d6ebea4485f))


## v1.2.3 (2026-01-26)

### Documentation

- **pages**: Update references and examples related to rheology template
  ([`35a9243`](https://github.com/docling-project/docling-graph/commit/35a9243e59bad9f0ed084269c27670e8aee19bd3))

- **templates**: Fix broken references to ScholarlyRheologyPaper template
  ([`a6d994b`](https://github.com/docling-project/docling-graph/commit/a6d994b1dec497d39f1a61de8c824500fd5c2a0f))

### Refactoring

- **templates**: Improve slurry-battery rheology Pydantic schema
  ([`b737343`](https://github.com/docling-project/docling-graph/commit/b737343db31433f6be64fb437750a6e044aa3d92))


## v1.2.2 (2026-01-26)

### Bug Fixes

- **converters**: Preserve component data during graph pruning
  ([`8552ea5`](https://github.com/docling-project/docling-graph/commit/8552ea55aa5ce76d9b284f4582217ba15ae39dcc))

- **converters**: Tighten error logging, and improve node-id collision detection
  ([`bafab02`](https://github.com/docling-project/docling-graph/commit/bafab024238fd59adfa5153611d8643abdf8794f))

- **input**: Add User-Agent header for URL downloads to avoid 403 and add tests
  ([`77dbd02`](https://github.com/docling-project/docling-graph/commit/77dbd029351741354c4d6c2c21cbb19002b98df2))

- **pipeline**: Auto-clean empty output directories on failure when dump_to_disk is enabled
  ([`9e4c031`](https://github.com/docling-project/docling-graph/commit/9e4c0312528fc1352fa403dc34a17403e952447c))

- **release**: Restore default semantic-release templates and regenerate changelog
  ([`59b2f43`](https://github.com/docling-project/docling-graph/commit/59b2f43caa4541140579eba5bedf4da73e9fd91f))

- **validation**: Make billing template validators lenient with coercion logging
  ([`fb1bb37`](https://github.com/docling-project/docling-graph/commit/fb1bb3707e16b5282a17f308d249718efbd92c33))

- **visualization**: Render nested node/edge details as formatted JSON
  ([`014778a`](https://github.com/docling-project/docling-graph/commit/014778ac9fc6cc8609d476d6f6e2ff7a098f1ceb))

### Chores

- **deps**: Update aiofiles requirement
  ([`afc6d52`](https://github.com/docling-project/docling-graph/commit/afc6d52a1371c45fc879e914215a68a60691723a))

- **docs**: Refine wording and improve styling
  ([`e7b7f0a`](https://github.com/docling-project/docling-graph/commit/e7b7f0af509958b8bb48e27ac21553eff2671e32))

- **docs**: Update examples and navigation to align with BillingDocument schema references
  ([`c254825`](https://github.com/docling-project/docling-graph/commit/c254825ffd17cab7f88f9c9ca35f2f823ca2d6e7))

### Documentation

- **problem-statement**: Update content to reflect recent docling-graph improvements
  ([`872a3a3`](https://github.com/docling-project/docling-graph/commit/872a3a37d11a6c89fd11df91bec604a34c6b60b9))

### Refactoring

- **templates**: Add comprehensive billing document Pydantic extraction template
  ([`21a2200`](https://github.com/docling-project/docling-graph/commit/21a22002520f113a3ba2c8f17a67cdcec05a1232))

- **templates**: Simplify BillingDocument schema and prompts for better extraction
  ([`81fdbc9`](https://github.com/docling-project/docling-graph/commit/81fdbc912ce3164f979b37e06aaada73aec906d9))


## v1.2.1 (2026-01-25)

### Bug Fixes

- **ci**: Apply ruff formatter to codebase
  ([`a224192`](https://github.com/docling-project/docling-graph/commit/a2241925b9cc0410916c34d954fe651e03ef5406))

- **ci**: Remove invalid dependabot commit-message include property
  ([`f4c9cff`](https://github.com/docling-project/docling-graph/commit/f4c9cff47787934a7fd8d840a752effc7f062aad))

### Chores

- **mkdocs**: Streamline structure, align API refs, and convert notes to admonitions
  ([`3b03b63`](https://github.com/docling-project/docling-graph/commit/3b03b63c740971ea87dccc9746fc38e2d6e9d403))

### Documentation

- **examples**: Replace legacy content with updated scripts and CLI recipes guide
  ([`005597d`](https://github.com/docling-project/docling-graph/commit/005597d79b40678380d533d097c535c56a835d5f))

- **examples**: Replace legacy content with updated scripts and CLI recipes guide
  ([`84bf728`](https://github.com/docling-project/docling-graph/commit/84bf728763ca12aec449818688bf407b6b7df242))


## v1.2.0 (2026-01-25)

### Bug Fixes

- **llm**: Restore accurate model capability detection and provider resolution
  ([`5efd6bc`](https://github.com/docling-project/docling-graph/commit/5efd6bccefd76e46f874a5c324b240d102e1d966))

- **llm_clients**: Handle Mistral SDK timeout incompatibility and model attribute access
  ([`6691be4`](https://github.com/docling-project/docling-graph/commit/6691be43c8bc591e4eba0f1c888fc98d5b43f50d))

- **pipeline**: Correct trace data table detection and visualization directory handling
  ([`38b1e0b`](https://github.com/docling-project/docling-graph/commit/38b1e0b0a51eb9974d1ee150f3423012b8574ed4))

- **pipeline**: Prevent unwanted disk exports in API mode with dump_to_disk control
  ([`ffb4264`](https://github.com/docling-project/docling-graph/commit/ffb4264ca9bbe02fdc164e78c9a013b7de10fa1c))

- **pipeline**: Resolve trace collection & output dir structure
  ([`35d1f0f`](https://github.com/docling-project/docling-graph/commit/35d1f0f536c57d1eaa31ec2082f09088c822fa6b))

### Chores

- **build**: Stop tracking generated mkdocs dir
  ([`e0b8f7e`](https://github.com/docling-project/docling-graph/commit/e0b8f7ea27a217fa09fda7f665241a554fc9a77b))

### Features

- **export**: Add trace data system, unified exports, and optimized io ops
  ([`b52e342`](https://github.com/docling-project/docling-graph/commit/b52e342759a2e51773969a3dc260b0849dd19fd3))

### Refactoring

- **metadata**: Add source for intermediate graphs info to trace_summary
  ([`3a90796`](https://github.com/docling-project/docling-graph/commit/3a907962d5f69b97b6126123777239d2e822aa57))

- **metadata**: Use dynamic version and improve json layout
  ([`6d431d8`](https://github.com/docling-project/docling-graph/commit/6d431d817b4413a89a3debc8f22ecb9f9e1b1a28))

- **pipeline**: Streamline output structure and content
  ([`2ee6d42`](https://github.com/docling-project/docling-graph/commit/2ee6d4261c468991d7184e3e30143f29850799a8))


## v1.1.0 (2026-01-24)

### Bug Fixes

- **llm**: Handle max_tokens truncation with partial recovery and clear warnings
  ([`f0b2f53`](https://github.com/docling-project/docling-graph/commit/f0b2f530692f42d7a8af02411cf38fc2f8adde94))

- **llm**: Prevent vLLM hanging with max token limits and request timeouts
  ([`605bc99`](https://github.com/docling-project/docling-graph/commit/605bc9977872b4dde89daa1bbe8c80e5d4e3d0cb))

### Chores

- **docs**: Improve GitHub Pages styling and layout
  ([`78d6a02`](https://github.com/docling-project/docling-graph/commit/78d6a022ceadd47e83dc55be0eaaadfdae96dc2b))

- **docs**: Update docs with latest features and changes
  ([`8994f72`](https://github.com/docling-project/docling-graph/commit/8994f72323dacd94959e33b0051582d9c13b486f))

- **docs**: Update Python badge to remove pre-release notation
  ([`4588eb0`](https://github.com/docling-project/docling-graph/commit/4588eb0cc1837737c18ee0a642841c0fc6c58a9a))

### Documentation

- **structure**: Reorganize documentation into minimalist layout
  ([`d705039`](https://github.com/docling-project/docling-graph/commit/d7050394219e3302813624471271af5b1b9fd4c7))

### Features

- **docs**: Enable dynamic Mermaid flowchart loading with custom styling
  ([`2c16d25`](https://github.com/docling-project/docling-graph/commit/2c16d25899f2581d3bbb3dcf7766aed84d051a72))

- **extraction**: Overhaul extraction layer with adaptive prompting, batching optimization, and
  robust recovery
  ([`1507dec`](https://github.com/docling-project/docling-graph/commit/1507dec68363df4b84e71cd2ed8c8bebefd910a4))


## v1.0.0 (2026-01-23)

### Chores

- **docling**: Bump docling dependency to version 2.70
  ([#34](https://github.com/docling-project/docling-graph/pull/34),
  [`023841f`](https://github.com/docling-project/docling-graph/commit/023841fec00cdcdc92689048e0416e94a8ca66c8))

### Documentation

- Review and polish documentation for GitHub Pages
  ([#34](https://github.com/docling-project/docling-graph/pull/34),
  [`023841f`](https://github.com/docling-project/docling-graph/commit/023841fec00cdcdc92689048e0416e94a8ca66c8))

- **flowcharts**: Update diagrams and add multi-input logic
  ([#34](https://github.com/docling-project/docling-graph/pull/34),
  [`023841f`](https://github.com/docling-project/docling-graph/commit/023841fec00cdcdc92689048e0416e94a8ca66c8))

### Features

- **input**: Add multi-format input support and normalization layer
  ([#34](https://github.com/docling-project/docling-graph/pull/34),
  [`023841f`](https://github.com/docling-project/docling-graph/commit/023841fec00cdcdc92689048e0416e94a8ca66c8))

- **input**: Complete multi-format input extension for Docling Graph pipeline
  ([#34](https://github.com/docling-project/docling-graph/pull/34),
  [`023841f`](https://github.com/docling-project/docling-graph/commit/023841fec00cdcdc92689048e0416e94a8ca66c8))


## v0.4.1 (2026-01-22)

### Bug Fixes

- **ci**: Fix -exec syntax in GitHub release workflow
  ([`f40d189`](https://github.com/docling-project/docling-graph/commit/f40d18931055df5286013ecc61b32a909c7a574b))


## v0.4.0 (2026-01-22)

### Chores

- **ci**: Correct PyPI deployment in release workflow
  ([`c985d25`](https://github.com/docling-project/docling-graph/commit/c985d25059629fa5b63e36f9b283678158c392b7))

### Documentation

- **module**: Refactor complete documentation suite for docling-graph
  ([`7b8cd6c`](https://github.com/docling-project/docling-graph/commit/7b8cd6c8bb92e3c10b6bc105d4888ad9a90f6a67))

### Features

- **cli**: Align CLI with refactored core and improve performance
  ([`d87f8c8`](https://github.com/docling-project/docling-graph/commit/d87f8c835d8314a2a2661e21064e55b5b8513bd0))

### Refactoring

- **core**: Major LLM client and pipeline simplification
  ([`20b904c`](https://github.com/docling-project/docling-graph/commit/20b904c8695146a5e1803480d720ee674c41816f))

### Testing

- **core**: Update unit and integration tests for refactored architecture
  ([`7d61dd7`](https://github.com/docling-project/docling-graph/commit/7d61dd734af22243738329f5d146fc71a61408f7))


## v0.3.0 (2026-01-22)

### Bug Fixes

- **release**: Resolve semantic-release changelog config deprecation
  ([`aa64dab`](https://github.com/docling-project/docling-graph/commit/aa64dab707daf5225569edce98286a1702781c37))

### Chores

- **ci**: Exclude attestation files from GitHub releases
  ([`1ae2685`](https://github.com/docling-project/docling-graph/commit/1ae2685ccba1234ed99d6eb95e5f8f39525237bf))

- **deps**: Bump the all-actions group with 5 updates
  ([#30](https://github.com/docling-project/docling-graph/pull/30),
  [`e7eace5`](https://github.com/docling-project/docling-graph/commit/e7eace5eb73ef3cb2a4ddb155e1698710986b16b))

### Documentation

- **deps**: Add MkDocs and documentation dependencies
  ([`c4378d3`](https://github.com/docling-project/docling-graph/commit/c4378d39b347aee266642c270f41fb9756e19d05))

- **readme**: Fix PyPI badge to include prereleases
  ([`ca3b14f`](https://github.com/docling-project/docling-graph/commit/ca3b14fa7f960348f2d3a257173843a7dc9f81ec))

- **readme**: Update documentation section with MkDocs links
  ([`87e0990`](https://github.com/docling-project/docling-graph/commit/87e09906718ac14b77dfd1a48c4161919efd6ab7))

- **repo**: Move community health files to .github and update links
  ([`2ab0471`](https://github.com/docling-project/docling-graph/commit/2ab04714f85bbe24f26c0b9ef931674ce22c90ee))

### Refactoring

- **core**: Remove document caching for stateless operation
  ([#32](https://github.com/docling-project/docling-graph/pull/32),
  [`3cf8bd0`](https://github.com/docling-project/docling-graph/commit/3cf8bd0cbe855b022ecb9a7b056468c8fcc98b17))


## v0.2.5 (2026-01-21)

### Bug Fixes

- **ci**: Disable attestations for TestPyPI to prevent conflict
  ([`2f2d79b`](https://github.com/docling-project/docling-graph/commit/2f2d79bc44e9419453332be0b7bf02adf8be6aa4))


## v0.2.4 (2026-01-21)

### Bug Fixes

- **ci**: Disable attestations for TestPyPI to prevent conflict
  ([`0cb6022`](https://github.com/docling-project/docling-graph/commit/0cb6022a7df5a113dc1399c8d78f293653443206))


## v0.2.3 (2026-01-21)

### Bug Fixes

- **ci**: Skip TestPyPI installation test due to dependency issues
  ([`da001fd`](https://github.com/docling-project/docling-graph/commit/da001fd8de88c0cc82f07ed1888f8e4945ad3498))

### Chores

- **whitesource**: Update policies and scanning rules
  ([`211d55e`](https://github.com/docling-project/docling-graph/commit/211d55e6ead84c5b7a77750a3275802609a6154b))


## v0.2.2 (2026-01-21)

### Bug Fixes

- **ci**: Add retry logic for TestPyPI package availability
  ([`d9b9bd7`](https://github.com/docling-project/docling-graph/commit/d9b9bd736bb9e81ed4ce91b5c380bf4b9d4549df))

- **ci**: Improve release workflow and commit message
  ([`2ce1ac6`](https://github.com/docling-project/docling-graph/commit/2ce1ac6f5c6082e29fb52636b0056dd7cec2c4dc))

### Chores

- **deps**: Clean up Dependabot commit message configuration
  ([`1a4b46d`](https://github.com/docling-project/docling-graph/commit/1a4b46df97d72fd83b108f7d7de30b1fc4c41306))

- **deps)(deps**: Bump the all-actions group across 1 directory with 7 updates
  ([#29](https://github.com/docling-project/docling-graph/pull/29),
  [`0a26352`](https://github.com/docling-project/docling-graph/commit/0a26352e656bacee444be753bb9786a24bfe49c7))

- **deps)(deps**: Bump the dev-dependencies group with 6 updates
  ([#27](https://github.com/docling-project/docling-graph/pull/27),
  [`1bcdd58`](https://github.com/docling-project/docling-graph/commit/1bcdd5850a1bed61ffb249cd1ac0761b5504e19c))

- **lint**: Update Ruff linter configuration
  ([`c452d5d`](https://github.com/docling-project/docling-graph/commit/c452d5df17e658bd8b28014bd38661329a200dad))


## v0.2.1 (2026-01-21)

### Bug Fixes

- **ci**: Strip 'v' prefix from tag for TestPyPI installation
  ([`2ddfb42`](https://github.com/docling-project/docling-graph/commit/2ddfb420f23678d781d9e869c3afe8374cdccda5))

### Chores

- **docs**: Update code of conduct
  ([`ff06127`](https://github.com/docling-project/docling-graph/commit/ff0612709687c77c8f9d35b29c8ba243f8dd14a5))

- **docs**: Update contributing guidelines
  ([`0d9061d`](https://github.com/docling-project/docling-graph/commit/0d9061d8cc3c41bf04a4ae261d3b8d803510e762))

- **docs**: Update governance
  ([`797261a`](https://github.com/docling-project/docling-graph/commit/797261ad1f254d78eaad35b8b8e8a11bf6739d78))

- **docs**: Update maintainers
  ([`ddb40a7`](https://github.com/docling-project/docling-graph/commit/ddb40a7003fc680a3df0eb853df1ea0bea942df9))

- **docs**: Update maintainers
  ([`02ff051`](https://github.com/docling-project/docling-graph/commit/02ff05162e0996ad9a53d0bc944f736102301801))


## v0.2.0 (2026-01-21)

### Features

- Configure automated semantic versioning
  ([`bdace4c`](https://github.com/docling-project/docling-graph/commit/bdace4c318b5f8362ce04d9a6bb199c74f846815))


## v0.1.0 (2026-01-21)

- Initial Release
