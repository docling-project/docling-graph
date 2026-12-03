<p align="center"><br>
  <a href="https://github.com/docling-project/docling-graph">
    <img loading="lazy" alt="Docling Graph" src="docs/assets/logo.png" width="280"/>
  </a>
</p>

# Docling Graph

[![Docs](https://img.shields.io/badge/docs-live-brightgreen)](https://docling-project.github.io/docling-graph/)
[![PyPI version](https://img.shields.io/pypi/v/docling-graph?cacheSeconds=300)](https://pypi.org/project/docling-graph/)
[![Python 3.10 | 3.11 | 3.12](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org/downloads/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License MIT](https://img.shields.io/github/license/docling-project/docling-graph)](https://opensource.org/licenses/MIT)
[![Pydantic v2](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/pydantic/pydantic/main/docs/badge/v2.json)](https://pydantic.dev)
[![Docling](https://img.shields.io/badge/Docling-VLM-red)](https://github.com/docling-project/docling)
[![NetworkX](https://img.shields.io/badge/NetworkX-3.0+-red)](https://networkx.org/)
[![Typer](https://img.shields.io/badge/Typer-CLI-purple)](https://typer.tiangolo.com/)
[![Rich](https://img.shields.io/badge/Rich-terminal-purple)](https://github.com/Textualize/rich)
[![vLLM](https://img.shields.io/badge/vLLM-compatible-brightgreen)](https://vllm.ai/)
[![Ollama](https://img.shields.io/badge/Ollama-compatible-brightgreen)](https://ollama.ai/)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/11598/badge)](https://www.bestpractices.dev/projects/11598)
[![LF AI & Data](https://img.shields.io/badge/LF%20AI%20%26%20Data-003778?logo=linuxfoundation&logoColor=fff&color=0094ff&labelColor=003778)](https://lfaidata.foundation/projects/)



Docling-Graph turns documents into validated **Pydantic** objects, then builds a **directed knowledge graph** with explicit semantic relationships.

This transformation enables high-precision use cases in **chemistry, finance, and legal** domains, where AI must capture exact entity connections (compounds and reactions, instruments and dependencies, properties and measurements) **rather than rely on approximate text embeddings**.

This toolkit supports two extraction paths: **local VLM extraction** via Docling, and **LLM-based extraction** routed through **LiteLLM** for local runtimes (vLLM, Ollama) and API providers (OpenAI, Gemini, IBM watsonx, Mistral and more), all orchestrated through a flexible, config-driven pipeline.



## Key Capabilities

- **✍🏻 Ingest:** [Docling-supported formats](https://docling-project.github.io/docling/usage/supported_formats/?utm_source=chatgpt.com) and [DocLang](https://github.com/doclang-project/doclang?utm_source=chatgpt.com), with local or remote conversion via [docling-serve](https://docling-project.github.io/docling-graph/fundamentals/pipeline-configuration/docling-serve/?utm_source=chatgpt.com).

- **🧠 Extract:** LLM and VLM [backends](https://docling-project.github.io/docling-graph/fundamentals/pipeline-configuration/backend-selection/?utm_source=chatgpt.com), [chunking](https://docling-project.github.io/docling-graph/fundamentals/extraction-process/chunking-strategies/?utm_source=chatgpt.com) and [dense extraction](https://docling-project.github.io/docling-graph/fundamentals/extraction-process/dense-extraction/?utm_source=chatgpt.com) for complex documents.

- **💎 Build:** Pydantic to [NetworkX](https://docling-project.github.io/docling-graph/fundamentals/graph-management/graph-conversion/?utm_source=chatgpt.com) directed graphs with stable IDs and deterministic [provenance](https://docling-project.github.io/docling-graph/fundamentals/graph-management/provenance/?utm_source=chatgpt.com).

- **🔗 Merge:** [Fuse multiple graphs](https://docling-project.github.io/docling-graph/usage/cli/merge-command/?utm_source=chatgpt.com) deterministically, with full auditability and no additional LLM calls.

- **📦 Export & inspect:** [CSV, Cypher](https://docling-project.github.io/docling-graph/fundamentals/graph-management/export-formats/?utm_source=chatgpt.com) and other KG-friendly formats, as well as [debug traces](https://docling-project.github.io/docling-graph/usage/advanced/trace-data-debugging/?utm_source=chatgpt.com).

- **🧩 Generate templates:** [Induce](https://docling-project.github.io/docling-graph/usage/cli/template-command/?utm_source=chatgpt.com) Pydantic templates from documents or ontologies (OWL, LinkML, etc).

### Latest Changes

- **🪶 Lightweight install:** No PyTorch by default. Local document conversion is available via [docling extra](https://docling-project.github.io/docling-graph/fundamentals/installation/basic-setup/?utm_source=chatgpt.com).

- **✨ Reliable dense extraction:** [Fill recovery](https://docling-project.github.io/docling-graph/fundamentals/extraction-process/dense-extraction/?utm_source=chatgpt.com) preserves failed instances, fixes parent-child links, and more.

- **🚀 Merging at scale:** [Merge](https://docling-project.github.io/docling-graph/usage/cli/merge-command/?utm_source=chatgpt.com) thousands of graphs, batched Cypher export and scalable alias detection.


## Quick Start

### Requirements

- Python 3.10 or higher

### Installation

#### Lightweight installation (recommended)

If your documents are already converted into a supported format (`DoclingDocument`, `DocLang`, Markdown, or plain text), are HTML pages or Word, PowerPoint and Excel files, or you use a remote [docling-serve](https://github.com/docling-project/docling-serve) instance for document conversion, install the base package:

```bash
pip install docling-graph
```

This avoids installing PyTorch and Docling conversion models, keeping the installation lightweight (approximately 500 MB instead of several GB).

#### Full installation (local document conversion)

To process PDFs and images locally, which needs Docling's layout, OCR and table models, install the optional Docling dependencies:

```bash
pip install "docling-graph[docling]"
```

This includes the Docling stack required for local document conversion, along with LiteLLM support for local and remote LLM providers.

#### Optional VLM support

To enable Vision-Language Model (VLM) capabilities for document processing, install the additional `vlm` extra:

```bash
pip install "docling-graph[vlm]"
```

#### Remote document conversion

Alternatively, you can process PDFs and images using a remote [docling-serve](https://docling-project.github.io/docling-graph/fundamentals/pipeline-configuration/docling-serve/) instance without installing the full Docling stack locally.

For example:

```bash
docling-graph convert doc.pdf --docling-serve-url http://localhost:5001 ...
```

> [!NOTE]
> **Upgrading from v1.9 or earlier?**
>
> Starting with this version, Docling is an optional dependency. The base installation reads pre-converted documents (`DoclingDocument`, `DocLang`, Markdown, or plain text), HTML, and Word, PowerPoint and Excel files.
>
> To process PDFs or images, install `docling-graph[docling]` or configure a remote `docling-serve` instance. Attempting local conversion without either configuration raises a `ConfigurationError`.

For comprehensive installation instructions, including all available optional extras and GPU configuration, see the [Installation Guide](https://docling-project.github.io/docling-graph/fundamentals/installation/).

### API Key Setup (Remote Inference)

Copy [`.env.example`](.env.example) to `.env` and fill in the values for the provider(s) you use:

```bash
cp .env.example .env
```

See [API Keys Setup](https://docling-project.github.io/docling-graph/fundamentals/installation/api-keys/) for provider-specific instructions (including Amazon Bedrock's AWS credential chain).

### Basic Usage

#### CLI

```bash
# Initialize configuration
docling-graph init

# Convert document from URL (each line except the last must end with \)
docling-graph convert "https://arxiv.org/pdf/2207.02720" \
    --template "docs.examples.templates.rheology_research.ScholarlyRheologyPaper" \
    --processing-mode "many-to-one" \
    --extraction-contract "dense" \
    --debug

# Visualize results
docling-graph inspect outputs

# Merge the graphs of several runs into one
docling-graph merge outputs/run_a outputs/run_b -o merged/
```

#### Python API - Default Behavior

```python
from docling_graph import run_pipeline, PipelineContext
from docs.examples.templates.rheology_research import ScholarlyRheologyPaper

# Create configuration
config = {
    "source": "https://arxiv.org/pdf/2207.02720",
    "template": ScholarlyRheologyPaper,
    "backend": "llm",
    "inference": "remote",
    "processing_mode": "many-to-one",
    "extraction_contract": "auto",
    "provider_override": "mistral",
    "model_override": "mistral-medium-latest",
    "structured_output": True,  # default
    "use_chunking": True,
}

# Run pipeline - returns data directly, no files written to disk
context: PipelineContext = run_pipeline(config)

# Access results
graph = context.knowledge_graph
models = context.extracted_models
metadata = context.graph_metadata

print(f"Extracted {len(models)} model(s)")
print(f"Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
```

Every node above also carries a deterministic `__provenance__` attribute by default (`provenance="standard"`), pointing back to the source chunk and page it was extracted from — no extra LLM calls involved. See [Data Grounding & Provenance](https://docling-project.github.io/docling-graph/fundamentals/graph-management/provenance/).

For debugging, use `--debug` with the CLI to save intermediate artifacts to disk; see [Trace Data & Debugging](https://docling-project.github.io/docling-graph/usage/advanced/trace-data-debugging/). For more examples, see [Examples](https://docling-project.github.io/docling-graph/usage/examples/).



## Pydantic Templates

Templates define both the **extraction schema** and the resulting **graph structure**.

```python
from pydantic import BaseModel, Field
from docling_graph.utils import edge

class Person(BaseModel):
    """Person entity with stable ID."""
    model_config = {
        'is_entity': True,
        'graph_id_fields': ['last_name', 'date_of_birth']
    }
    
    first_name: str = Field(description="Person's first name")
    last_name: str = Field(description="Person's last name")
    date_of_birth: str = Field(description="Date of birth (YYYY-MM-DD)")

class Organization(BaseModel):
    """Organization entity."""
    model_config = {'is_entity': True}
    
    name: str = Field(description="Organization name")
    employees: list[Person] = edge("EMPLOYS", description="List of employees")
```

### Generating a template from documents

Instead of writing the template by hand, you can induce one from a few example documents:

```bash
docling-graph template from-docs invoice1.pdf invoice2.pdf \
    --output templates/invoices.py \
    --name InvoiceDocument \
    --trial-run
```

The documents are converted with Docling, then LLM passes propose classes, fields, and relationships **as structured data** — a deterministic renderer turns that into the Python module, so no LLM ever writes code. Candidates are filtered by deterministic gates (identity examples, enum members and evidence quotes must appear verbatim in the source) and merged across documents, which share one vocabulary so the same concept gets the same name everywhere. `--trial-run` then runs a real extraction on the first document and prints an advisory quality report.

Each generator also writes an editable SPEC YAML next to the template (`templates/invoices.spec.yaml`). Rename an edge or flip an entity to a component with a one-line YAML edit and re-render, rather than hand-patching generated code:

```bash
docling-graph template from-spec templates/invoices.spec.yaml -o templates/invoices.py
```

Templates can also be compiled from an existing ontology — OWL/RDFS/SKOS, LinkML, or JSON Schema — with no LLM involved at all (needs the `templategen` extra: `pip install 'docling-graph[templategen]'`). Any template, generated or hand-written, can be checked against the rulebook:

```bash
docling-graph template from-ontology schema.ttl --root ex:InsurancePolicy -o templates/policy.py
docling-graph template lint templates.invoices.InvoiceDocument
```

For complete guidance, see:
- [template Command](https://docling-project.github.io/docling-graph/usage/cli/template-command/) — generating, linting, and evaluating templates
- [Schema Definition Guide](https://docling-project.github.io/docling-graph/fundamentals/schema-definition/)
- [Template Basics](https://docling-project.github.io/docling-graph/fundamentals/schema-definition/template-basics/)
- [Example Templates](docs/examples/README.md)



## Documentation

Comprehensive documentation can be found on [Docling Graph's Page](https://docling-project.github.io/docling-graph/).

### Documentation Structure

The documentation follows the docling-graph pipeline stages:

1. [Introduction](https://docling-project.github.io/docling-graph/introduction/) - Overview and core concepts
2. [Installation](https://docling-project.github.io/docling-graph/fundamentals/installation/) - Setup and environment configuration
3. [Schema Definition](https://docling-project.github.io/docling-graph/fundamentals/schema-definition/) - Creating Pydantic templates
4. [Pipeline Configuration](https://docling-project.github.io/docling-graph/fundamentals/pipeline-configuration/) - Configuring the extraction pipeline
5. [Extraction Process](https://docling-project.github.io/docling-graph/fundamentals/extraction-process/) - Document conversion and extraction
6. [Graph Management](https://docling-project.github.io/docling-graph/fundamentals/graph-management/) - Converting, grounding, exporting, and visualizing graphs
7. [CLI Reference](https://docling-project.github.io/docling-graph/usage/cli/) - Command-line interface guide
8. [Python API](https://docling-project.github.io/docling-graph/usage/api/) - Programmatic usage
9. [Examples](https://docling-project.github.io/docling-graph/usage/examples/) - Working code examples
10. [Advanced Topics](https://docling-project.github.io/docling-graph/usage/advanced/) - Performance, testing, error handling
11. [API Reference](https://docling-project.github.io/docling-graph/reference/) - Detailed API documentation
12. [Community](https://docling-project.github.io/docling-graph/community/) - Contributing and development guide



## Contributing

We welcome contributions! Please see:

- [Contributing Guidelines](.github/CONTRIBUTING.md) - How to contribute
- [Development Guide](https://docling-project.github.io/docling-graph/community/) - Development setup

### Development Setup

```bash
# Clone and setup
git clone https://github.com/docling-project/docling-graph
cd docling-graph

# Install with dev dependencies
uv sync --all-extras --dev

# Run Execute pre-commit checks
uv run pre-commit run --all-files
```



## License

MIT License - see [LICENSE](LICENSE) for details.



## Acknowledgments

Docling Graph builds on outstanding open-source projects:

- [Docling](https://github.com/docling-project/docling) - document conversion and VLM extraction
- [Pydantic](https://pydantic.dev) - schema definition and validation
- [NetworkX](https://networkx.org/) - graph construction and analysis
- [LiteLLM](https://github.com/BerriAI/litellm) - unified LLM provider interface
- [Cytoscape](https://js.cytoscape.org/) - interactive graph visualization



## IBM ❤️ Open Source AI

Docling Graph has been brought to you by IBM.
