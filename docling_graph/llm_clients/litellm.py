"""
LiteLLM-backed client implementation.

This client standardizes chat/completion calls through LiteLLM's OpenAI-style
API surface while implementing the LLMClientProtocol directly.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Dict, Iterator, Literal, Mapping, cast

from ..exceptions import ClientError, ConfigurationError
from .config import EffectiveModelConfig
from .response_handler import ResponseHandler
from .schema_utils import normalize_schema_for_response_format
from .usage import UsageTracker

logger = logging.getLogger(__name__)

_litellm_import_error: ImportError | None

try:
    import litellm
except ImportError as e:  # pragma: no cover - handled by configuration checks
    litellm = None  # type: ignore[assignment]
    _litellm_import_error = e
else:
    _litellm_import_error = None


# Provider exception class names (anywhere in the MRO) -> failure kind. These
# are failures of transport, credentials or capacity; none is fixed by
# resending the request in a different output mode.
_PROVIDER_ERROR_KINDS: dict[str, str] = {
    "AuthenticationError": "authentication",
    "PermissionDeniedError": "authentication",
    "RateLimitError": "rate_limit",
    "APITimeoutError": "timeout",
    "Timeout": "timeout",
    "ContextWindowExceededError": "context_window",
    "NotFoundError": "not_found",
    "ServiceUnavailableError": "server",
    "InternalServerError": "server",
    "BadGatewayError": "server",
    "APIConnectionError": "connection",
}


def classify_provider_error(error: BaseException) -> str | None:
    """Kind of a transport/credential/capacity failure, or None for anything else.

    ``None`` covers request-shape problems (bad request, unsupported params),
    which a caller may reasonably retry in another output mode. The most
    specific class wins: a timeout is reported as a timeout even though it
    also derives from the connection error class.
    """
    for cls in type(error).__mro__:
        kind = _PROVIDER_ERROR_KINDS.get(cls.__name__)
        if kind is not None:
            return kind
    return None


class LiteLLMClient:
    """LiteLLM client implementation using OpenAI-style calls."""

    def __init__(self, model_config: EffectiveModelConfig, **kwargs: Any) -> None:
        self._config = model_config
        self.model = model_config.model_id
        self.model_id = model_config.model_id
        self._context_limit = model_config.context_limit
        self._max_output_tokens = model_config.max_output_tokens
        self._generation = model_config.generation
        self._reliability = model_config.reliability
        self._connection = model_config.connection
        self.streaming = model_config.streaming
        # Per-thread: one client is shared by the dense extraction worker pool,
        # and a shared dict would attribute one call's truncation flag to another.
        self._thread_state = threading.local()
        self.last_call_diagnostics = {}
        # Calls and token counts for the lifetime of this client, by call type.
        self.usage = UsageTracker()

        self._setup_client(**kwargs)
        logger.info("%s initialized for model: %s", self.__class__.__name__, self.model)

    @property
    def last_call_diagnostics(self) -> dict[str, Any]:
        """Diagnostics of the calling thread's most recent call."""
        diagnostics = getattr(self._thread_state, "diagnostics", None)
        if diagnostics is None:
            diagnostics = {}
            self._thread_state.diagnostics = diagnostics
        return cast("dict[str, Any]", diagnostics)

    @last_call_diagnostics.setter
    def last_call_diagnostics(self, value: dict[str, Any]) -> None:
        self._thread_state.diagnostics = value

    def _setup_client(self, **_kwargs: Any) -> None:
        if litellm is None:
            raise ConfigurationError(
                "LiteLLM client requires 'litellm' package",
                details={"install_command": "pip install litellm"},
                cause=_litellm_import_error,
            )
        # LiteLLM prints a "Give Feedback / Get Help" banner to stderr on every
        # exception; our handlers already log the error through logging_utils.
        litellm.suppress_debug_info = True

    def get_json_response(
        self,
        prompt: str | Mapping[str, str],
        schema_json: str,
        structured_output: bool = True,
        response_top_level: Literal["object", "array"] = "object",
        response_schema_name: str = "extraction_result",
        max_tokens: int | None = None,
    ) -> Dict[str, Any] | list[Any]:
        """Call the model and return parsed JSON.

        ``max_tokens`` overrides the configured output budget for THIS call
        only (e.g. a truncation retry); the client's shared generation config
        is never mutated, so concurrent calls cannot see each other's budget.
        """
        self.last_call_diagnostics = {
            "structured_attempted": bool(structured_output),
            "structured_failed": False,
            "fallback_used": False,
            "fallback_error_class": None,
            "provider": self._config.provider_id,
            "model": self.model,
        }
        messages = self._prepare_messages(prompt)
        try:
            raw_response, metadata = self._call_api(
                messages,
                schema_json=schema_json,
                structured_output=structured_output,
                response_top_level=response_top_level,
                response_schema_name=response_schema_name,
                max_tokens=max_tokens,
            )
        except Exception:
            self.usage.record(response_schema_name, failed=True)
            raise
        self.last_call_diagnostics["raw_response"] = raw_response
        truncated = self._check_truncation(metadata)
        self.usage.record(response_schema_name, metadata.get("usage"), truncated=truncated)
        self.last_call_diagnostics["usage"] = metadata.get("usage")
        # Record truncation even when partial JSON is recovered, so callers (e.g. the
        # dense orchestrator) can react to dropped content rather than silently keeping it.
        self.last_call_diagnostics["truncated"] = truncated
        parsed = ResponseHandler.parse_json_response(
            raw_response,
            self.__class__.__name__,
            aggressive_clean=self._needs_aggressive_cleaning(),
            truncated=truncated,
            max_tokens=max_tokens or self.max_tokens,
        )
        self.last_call_diagnostics["parsed_json"] = parsed
        return parsed

    def get_json_response_stream(
        self,
        prompt: str | Mapping[str, str],
        schema_json: str,
        structured_output: bool = True,
        response_top_level: Literal["object", "array"] = "object",
        response_schema_name: str = "extraction_result",
    ) -> Iterator[Dict[str, Any] | list[Any]]:
        """Stream JSON responses from LiteLLM.

        This method accumulates streaming chunks and yields the final parsed result.
        """
        messages = self._prepare_messages(prompt)

        request = self._build_request(
            messages,
            schema_json=schema_json,
            structured_output=structured_output,
            response_top_level=response_top_level,
            response_schema_name=response_schema_name,
        )
        request["stream"] = True

        accumulated_content = ""
        finish_reason = None
        model_used = None

        try:
            for chunk in litellm.completion(**request):
                # Extract delta content
                if hasattr(chunk, "choices") and chunk.choices:
                    choice = chunk.choices[0]
                    if hasattr(choice, "delta"):
                        delta = choice.delta
                        if hasattr(delta, "content") and delta.content:
                            accumulated_content += delta.content

                    # Capture finish reason
                    if hasattr(choice, "finish_reason") and choice.finish_reason:
                        finish_reason = choice.finish_reason

                # Capture model information
                if hasattr(chunk, "model") and chunk.model:
                    model_used = chunk.model

            # Parse accumulated content
            if accumulated_content:
                truncated = finish_reason == "length" if finish_reason else False
                parsed = ResponseHandler.parse_json_response(
                    accumulated_content,
                    self.__class__.__name__,
                    aggressive_clean=self._needs_aggressive_cleaning(),
                    truncated=truncated,
                    max_tokens=self.max_tokens,
                )

                # Streamed chunks carry no usage block here: the call is counted,
                # its tokens are not.
                self.usage.record(response_schema_name, truncated=truncated)
                # Update diagnostics
                self.last_call_diagnostics = {
                    "finish_reason": finish_reason,
                    "model": model_used or self.model,
                    "streaming": True,
                    "raw_response": accumulated_content,
                    "parsed_json": parsed,
                    "provider": self._config.provider_id,
                }

                yield parsed
            else:
                raise ClientError(
                    "No content received from streaming response", details={"model": self.model}
                )

        except Exception as e:
            if isinstance(e, ClientError):
                raise
            if structured_output:
                raise ClientError(
                    "Streaming structured output request failed. Disable structured output for this model "
                    "or use a model/provider that supports streaming with response_format json_schema.",
                    details={
                        "model": self.model,
                        "provider": self._config.provider_id,
                        "error": str(e),
                    },
                    cause=e,
                ) from e
            raise ClientError(
                f"Streaming API call failed: {type(e).__name__}",
                details={"model": self.model, "error": str(e)},
                cause=e,
            ) from e

    def _prepare_messages(self, prompt: str | Mapping[str, str]) -> list[Dict[str, str]]:
        if isinstance(prompt, Mapping):
            prompt_mapping = dict(prompt)
            messages: list[Dict[str, str]] = []
            system_content = prompt_mapping.get("system")
            if system_content is not None:
                messages.append({"role": "system", "content": system_content})
            user_content = prompt_mapping.get("user")
            if user_content is not None:
                messages.append({"role": "user", "content": user_content})
            return messages
        return [{"role": "user", "content": prompt}]

    def _needs_aggressive_cleaning(self) -> bool:
        return self._config.provider_id == "watsonx"

    def _check_truncation(self, metadata: Dict[str, Any]) -> bool:
        finish_reason = metadata.get("finish_reason")
        if finish_reason:
            return bool(finish_reason == "length")
        return False

    def _call_api(
        self, messages: list[Dict[str, str]], **params: Any
    ) -> tuple[str, Dict[str, Any]]:
        try:
            request = self._build_request(messages, **params)
            response = litellm.completion(**request)

            choices = response.get("choices", [])
            if not choices:
                raise ClientError("LiteLLM returned no choices", details={"model": self.model})

            message = choices[0].get("message", {})
            content = message.get("content")
            if not content:
                raise ClientError("LiteLLM returned empty content", details={"model": self.model})

            metadata = {
                "finish_reason": choices[0].get("finish_reason"),
                "model": response.get("model", self.model),
                "usage": response.get("usage"),
            }
            return str(content), metadata
        except Exception as e:
            if isinstance(e, ClientError):
                raise
            error_kind = classify_provider_error(e)
            if error_kind is not None:
                # Not about the request's shape: switching to prompt-schema mode
                # and sending it again would fail the same way (and for a
                # timeout or rate limit, make things worse).
                raise ClientError(
                    f"LLM request failed ({error_kind}): {type(e).__name__}",
                    details={
                        "model": self.model,
                        "provider": self._config.provider_id,
                        "error": str(e),
                        "error_kind": error_kind,
                    },
                    cause=e,
                ) from e
            if params.get("structured_output", True):
                self.last_call_diagnostics.update(
                    {
                        "structured_failed": True,
                        "fallback_error_class": type(e).__name__,
                    }
                )
                raise ClientError(
                    "Structured output request failed. Disable structured output for this model "
                    "or use a model/provider that supports response_format json_schema.",
                    details={
                        "model": self.model,
                        "provider": self._config.provider_id,
                        "error": str(e),
                    },
                    cause=e,
                ) from e
            raise ClientError(
                f"LiteLLM API call failed: {type(e).__name__}",
                details={"model": self.model, "error": str(e)},
                cause=e,
            ) from e

    def _build_request(
        self,
        messages: list[Dict[str, str]],
        schema_json: str | None = None,
        structured_output: bool = True,
        response_top_level: Literal["object", "array"] = "object",
        response_schema_name: str = "extraction_result",
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        gen = self.generation
        max_tokens = max_tokens or gen.max_tokens or self._max_output_tokens
        model_name = self.model_config.litellm_model

        request: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": gen.temperature,
            "max_tokens": max_tokens,
            "timeout": self.timeout,
            # LiteLLM retries transient failures (rate limits, timeouts, 5xx)
            # with backoff; without this, reliability.max_retries was ignored.
            "num_retries": self._reliability.max_retries,
            "drop_params": True,
        }
        if structured_output:
            try:
                schema_dict = json.loads(schema_json or "{}")
            except json.JSONDecodeError as e:
                raise ClientError(
                    "Invalid schema_json passed for structured output.",
                    details={"error": str(e), "schema_json_preview": (schema_json or "")[:200]},
                    cause=e,
                ) from e
            normalized = normalize_schema_for_response_format(
                schema_dict,
                top_level=response_top_level,
                name=response_schema_name,
            )
            request["response_format"] = {"type": "json_schema", "json_schema": normalized}
        else:
            request["response_format"] = {"type": "json_object"}

        if gen.top_p is not None:
            request["top_p"] = gen.top_p
        if gen.top_k is not None:
            request["top_k"] = gen.top_k
        if gen.frequency_penalty is not None:
            request["frequency_penalty"] = gen.frequency_penalty
        if gen.presence_penalty is not None:
            request["presence_penalty"] = gen.presence_penalty
        if gen.seed is not None:
            request["seed"] = gen.seed
        if gen.stop is not None:
            request["stop"] = gen.stop

        connection = self.connection
        api_key = connection.api_key.get_secret_value() if connection.api_key else None
        if api_key:
            request["api_key"] = api_key
        if connection.base_url:
            request["api_base"] = connection.base_url
        if connection.organization:
            request["organization"] = connection.organization
        if connection.headers:
            request["headers"] = dict(connection.headers)

        supported_fn = getattr(litellm, "get_supported_openai_params", None)
        if callable(supported_fn):
            try:
                supported = supported_fn(model=model_name)
                if supported:
                    required = {
                        "model",
                        "messages",
                        "api_base",
                        "api_key",
                        "headers",
                        "organization",
                        "timeout",
                        "num_retries",
                        "drop_params",
                        "response_format",
                    }
                    filtered = {key: value for key, value in request.items() if key in required}
                    filtered.update(
                        {key: value for key, value in request.items() if key in supported}
                    )
                    request = filtered
            except Exception:
                logger.debug("LiteLLM supported params lookup failed for %s", model_name)

        return request

    @property
    def provider(self) -> str:
        return self._config.provider_id

    @property
    def context_limit(self) -> int:
        return self._context_limit

    @property
    def max_tokens(self) -> int:
        return self._generation.max_tokens or self._max_output_tokens

    @property
    def timeout(self) -> int:
        return self._reliability.timeout_s

    @property
    def generation(self) -> Any:
        return self._generation

    @property
    def reliability(self) -> Any:
        return self._reliability

    @property
    def connection(self) -> Any:
        return self._connection

    @property
    def model_config(self) -> EffectiveModelConfig:
        return self._config
