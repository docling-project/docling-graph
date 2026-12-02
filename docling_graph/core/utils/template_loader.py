"""Load an extraction template class from its dotted path.

Lives in ``core`` so the merger, template tooling and the pipeline share one
loader without the lower layers importing the pipeline package.
"""

from __future__ import annotations

import importlib

from pydantic import BaseModel

from ...exceptions import ConfigurationError


def load_template_class(template_str: str) -> type[BaseModel]:
    """Import ``module.Class`` and return the Pydantic template class.

    A module that is not importable as-is is retried with the current working
    directory on ``sys.path`` (templates commonly live next to where the CLI
    is run), which is removed again afterwards.

    Raises:
        ConfigurationError: The path has no dot, the module or attribute does
            not exist, or the attribute is not a ``BaseModel`` subclass.
    """
    if "." not in template_str:
        raise ConfigurationError(
            "Template path must contain at least one dot",
            details={"template": template_str, "example": "module.Class"},
        )

    try:
        module_path, class_name = template_str.rsplit(".", 1)

        # Try importing as-is first
        try:
            module = importlib.import_module(module_path)
        except ModuleNotFoundError:
            # If that fails, try adding current directory to path temporarily
            import sys
            from pathlib import Path

            cwd = str(Path.cwd())
            if cwd not in sys.path:
                sys.path.insert(0, cwd)
                try:
                    module = importlib.import_module(module_path)
                finally:
                    # Clean up: remove cwd from path
                    if cwd in sys.path:
                        sys.path.remove(cwd)
            else:
                # cwd already in path, just try import
                module = importlib.import_module(module_path)

        obj = getattr(module, class_name)

        if not isinstance(obj, type) or not issubclass(obj, BaseModel):
            raise ConfigurationError(
                "Template must be a Pydantic BaseModel subclass",
                details={"template": template_str, "type": type(obj).__name__},
            )

        return obj
    except (ModuleNotFoundError, AttributeError) as e:
        raise ConfigurationError(
            f"Failed to load template: {e}", details={"template": template_str}
        ) from e
