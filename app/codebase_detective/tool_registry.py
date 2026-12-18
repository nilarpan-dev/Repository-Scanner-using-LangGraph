
import json
import re
from typing import Any, Callable, Type

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ValidationError


class ToolRegistry:
    """
    Central registry for application tools.

    Each registered tool contains:
    - Name
    - Description
    - Pydantic input model
    - Python implementation
    """

    def __init__(self):
        self._tools: dict[str, StructuredTool] = {}

    @staticmethod
    def _encode_envelope(payload: dict) -> str:
        """Serialize a standard tool response."""

        return json.dumps(
            payload,
            ensure_ascii=False,
            default=str,
        )

    @classmethod
    def _error_envelope(
        cls,
        code: str,
        message: str,
    ) -> str:
        """Create a consistent error response."""

        return cls._encode_envelope(
            {
                "status": "error",
                "data": None,
                "error": {
                    "code": code,
                    "message": message,
                },
            }
        )

    def register_tool(
        self,
        name: str,
        description: str,
        input_model: Type[BaseModel],
        function: Callable[..., Any],
    ) -> StructuredTool:
        """
        Register a new tool.

        This is the common interface used to add any tool
        without changing the LangGraph workflow.
        """

        # Validate tool name.
        if not isinstance(name, str) or not re.fullmatch(
            r"[a-z][a-z0-9_]{0,63}",
            name,
        ):
            raise ValueError(
                "Tool name must use lowercase letters, "
                "numbers and underscores."
            )

        # Validate description.
        if (
            not isinstance(description, str)
            or not description.strip()
        ):
            raise ValueError(
                "Tool description cannot be empty."
            )

        # Validate input schema.
        if (
            not isinstance(input_model, type)
            or not issubclass(input_model, BaseModel)
        ):
            raise TypeError(
                "input_model must be a Pydantic BaseModel."
            )

        # Validate implementation.
        if not callable(function):
            raise TypeError(
                "Tool implementation must be callable."
            )

        # Avoid silently replacing existing tools.
        if name in self._tools:
            raise ValueError(
                f"Tool '{name}' is already registered."
            )

        # This wrapper ensures our function receives validated data.
        def execute(**raw_arguments):

            try:
                validated_arguments = input_model.model_validate(
                    raw_arguments
                )

            except ValidationError as error:
                return self._error_envelope(
                    "TOOL_VALIDATION_ERROR",
                    str(error),
                )

            try:
                result = function(
                    **validated_arguments.model_dump()
                )

                return self._encode_envelope(
                    {
                        "status": "success",
                        "data": result,
                        "error": None,
                    }
                )

            except Exception as error:

                return self._error_envelope(
                    "TOOL_EXECUTION_ERROR",
                    str(error),
                )

        # LangChain converts the function into a structured tool.
        # Pydantic validates arguments at the tool boundary.
        structured_tool = StructuredTool.from_function(
            func=execute,
            name=name,
            description=description.strip(),
            args_schema=input_model,
            infer_schema=False,
            handle_validation_error=lambda error: (
                self._error_envelope(
                    "TOOL_VALIDATION_ERROR",
                    str(error),
                )
            ),
        )

        # Store the tool in our registry.
        self._tools[name] = structured_tool

        return structured_tool

    def remove_tool(self, name: str) -> bool:
        """Remove a registered tool."""

        if name not in self._tools:
            return False

        del self._tools[name]
        return True

    def get_tool(self, name: str) -> StructuredTool:
        """Retrieve one registered tool."""

        if name not in self._tools:
            raise KeyError(
                f"Tool '{name}' is not registered."
            )

        return self._tools[name]

    def get_tools(self) -> list[StructuredTool]:
        """Return all registered tools."""

        return list(self._tools.values())

    def get_tool_names(self) -> list[str]:
        """Return the registered tool names."""

        return list(self._tools.keys())

    def count(self) -> int:
        """Return the number of registered tools."""

        return len(self._tools)
