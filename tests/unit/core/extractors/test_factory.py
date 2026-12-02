from unittest.mock import MagicMock, patch

import pytest

from docling_graph.core.extractors.factory import ExtractorFactory
from docling_graph.core.extractors.strategies.many_to_one import ManyToOneStrategy
from docling_graph.core.extractors.strategies.one_to_one import OneToOneStrategy


@patch("docling_graph.core.extractors.factory.LlmBackend")
@patch("docling_graph.core.extractors.factory.ManyToOneStrategy")
def test_create_llm_many_to_one(mock_strategy, mock_backend):
    """Test creating LLM backend with many-to-one strategy."""
    mock_llm_client = MagicMock()
    mock_llm_client.__class__.__name__ = "MockLLMClient"

    ExtractorFactory.create_extractor(
        processing_mode="many-to-one",
        backend_name="llm",
        llm_client=mock_llm_client,
        docling_config="ocr",
        dense_config={"parallel_workers": 2},
    )

    mock_backend.assert_called_once_with(
        llm_client=mock_llm_client,
        extraction_contract="direct",
        dense_config={"parallel_workers": 2},
        structured_output=True,
        structured_sparse_check=True,
    )
    mock_strategy.assert_called_once()


@patch("docling_graph.core.extractors.backends.vlm_backend.VlmBackend")
@patch("docling_graph.core.extractors.factory.ManyToOneStrategy")
def test_create_vlm_many_to_one(mock_strategy, mock_backend):
    """Test creating VLM backend with many-to-one strategy."""
    ExtractorFactory.create_extractor(
        processing_mode="many-to-one",
        backend_name="vlm",
        model_name="docling-vlm",
        docling_config="vision",
    )

    mock_backend.assert_called_once_with(model_name="docling-vlm")
    mock_strategy.assert_called_once()


@patch("docling_graph.core.extractors.factory.LlmBackend")
@patch("docling_graph.core.extractors.factory.OneToOneStrategy")
def test_create_one_to_one(mock_strategy, mock_backend):
    """Test creating one-to-one strategy."""
    mock_llm_client = MagicMock()

    ExtractorFactory.create_extractor(
        processing_mode="one-to-one",
        backend_name="llm",
        llm_client=mock_llm_client,
        docling_config="ocr",
    )

    mock_backend.assert_called_once_with(
        llm_client=mock_llm_client,
        extraction_contract="direct",
        dense_config=None,
        structured_output=True,
        structured_sparse_check=True,
    )
    mock_strategy.assert_called_once()


@patch("docling_graph.core.extractors.factory.LlmBackend")
@patch("docling_graph.core.extractors.factory.ManyToOneStrategy")
def test_docling_serve_config_forwarded_to_strategy(mock_strategy, mock_backend):
    """The docling-serve settings reach the strategy (and thus DocumentProcessor)."""
    serve_config = {"base_url": "http://serve:5001", "api_key": None, "timeout": 300}

    ExtractorFactory.create_extractor(
        processing_mode="many-to-one",
        backend_name="llm",
        llm_client=MagicMock(),
        docling_config="ocr",
        docling_serve_config=serve_config,
    )

    assert mock_strategy.call_args.kwargs["docling_serve_config"] == serve_config


def test_create_vlm_without_model_name():
    """Test that VLM without model_name raises error."""
    with pytest.raises(ValueError, match="VLM requires model_name"):
        ExtractorFactory.create_extractor(
            processing_mode="many-to-one",
            backend_name="vlm",
        )


def test_create_llm_without_client():
    """Test that LLM without llm_client raises error."""
    with pytest.raises(ValueError, match="LLM requires llm_client"):
        ExtractorFactory.create_extractor(
            processing_mode="many-to-one",
            backend_name="llm",
        )


def test_unknown_backend():
    """Test that unknown backend raises error."""
    with pytest.raises(ValueError, match="Unknown backend"):
        ExtractorFactory.create_extractor(
            processing_mode="many-to-one",
            backend_name="unknown",
            llm_client=MagicMock(),
        )


def test_unknown_processing_mode():
    """Test that unknown processing mode raises error."""
    mock_client = MagicMock()
    mock_client.context_limit = 8192  # Set as integer to avoid TypeError
    mock_client._max_new_tokens = None  # Set to None to avoid TypeError in comparison
    with pytest.raises(ValueError, match="Unknown processing_mode"):
        ExtractorFactory.create_extractor(
            processing_mode="unknown",
            backend_name="llm",
            llm_client=mock_client,
        )


def test_vlm_backend_without_local_models_gives_an_actionable_error():
    """The VLM backend is imported on demand; a missing torch stack is explained."""
    import sys

    from docling_graph.exceptions import ConfigurationError

    with patch.dict(sys.modules, {"docling_graph.core.extractors.backends.vlm_backend": None}):
        with pytest.raises(ConfigurationError, match="VLM backend needs local docling models"):
            ExtractorFactory.create_extractor(
                processing_mode="many-to-one", backend_name="vlm", model_name="docling-vlm"
            )


@pytest.mark.timeout(180)
def test_importing_the_factory_does_not_import_the_vlm_backend():
    import subprocess
    import sys

    code = (
        "import sys, docling_graph.core.extractors.factory;"
        "sys.exit(int('docling_graph.core.extractors.backends.vlm_backend' in sys.modules))"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False, timeout=120).returncode == 0
