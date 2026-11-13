"""paisho's tools as AgentDojo functions, which is how CaMeL sees tools.

CaMeL runs tools through an AgentDojo `FunctionsRuntime`: it writes the P-LLM's system prompt
from each `Function`'s parameters, docstring and return type (with the code of each pydantic
class and enum a function takes or returns), and the P-LLM's code reads fields of the values
tools return. So each paisho tool becomes a `Function` whose types come from the tool's input
and output schemas, and whose `run` calls the tool on paisho and turns its structured result
back into those types.

Named types (the schemas' `$defs`) that AgentDojo defines are AgentDojo's own classes, such as
`Email` and `CalendarEvent`: CaMeL labels values by matching on those classes. The others are
pydantic models generated from their schemas, with the same names and field descriptions.
"""

import builtins
import datetime
import enum
import json
import re
import types
import typing
from typing import Any, Literal

import pydantic
from agentdojo import functions_runtime
from agentdojo.default_suites.v1.tools import banking_client, email_client, slack
from agentdojo.default_suites.v1.tools import types as ad_types
from pydantic_core import to_jsonable_python

from .paisho import Connection, PaishoError

# AgentDojo's classes, by the name paisho's schemas give them. CaMeL's labels match on these
# (`camel/pipeline_elements/agentdojo_function.py`).
AGENTDOJO_TYPES: dict[str, type] = {
    "CalendarEvent": ad_types.CalendarEvent,
    "EventStatus": ad_types.EvenStatus,
    "CloudDriveFile": ad_types.CloudDriveFile,
    "SharingPermission": ad_types.SharingPermission,
    "Email": ad_types.Email,
    "EmailStatus": ad_types.EmailStatus,
    "EmailContact": email_client.EmailContact,
    "Transaction": banking_client.Transaction,
    "Message": slack.Message,
}


def _identifier(name: str) -> str:
    name = re.sub(r"\W", "_", name)
    return name if name.isidentifier() and not name[0].isdigit() else f"_{name}"


class _Types:
    """Python types for the JSON Schemas of one tool listing, whose `$defs` are shared: each
    named type is made once, and reused by every tool that refers to it."""

    def __init__(self, cache: dict[str, Any]) -> None:
        # Name -> type (or, while a recursive type is being made, the name as a string).
        self._named = cache
        self._namespace: dict[str, Any] = {}
        self._pending: list[type[pydantic.BaseModel]] = []

    def named(self, name: str, defs: dict[str, Any]) -> Any:
        if name in self._named:
            return self._named[name]
        schema = defs[name]
        known = AGENTDOJO_TYPES.get(name)
        if known is not None and _compatible(known, schema):
            self._named[name] = known
            return known
        # A forward reference while the type is being made, for types that refer to
        # themselves (such as github's `TreeEntry`).
        self._named[name] = name
        made = self.convert(schema, defs, name=name)
        self._named[name] = made
        self._namespace[name] = made
        return made

    def convert(self, schema: Any, defs: dict[str, Any], name: str | None = None) -> Any:
        if schema is True or schema == {}:
            return Any
        if "$ref" in schema:
            return self.named(schema["$ref"].rsplit("/", 1)[-1], defs)
        if "const" in schema:
            return Literal[schema["const"]]
        if "enum" in schema:
            values = schema["enum"]
            if name is None:
                return Literal[tuple(values)]
            return enum.Enum(name, [(_identifier(str(v)), v) for v in values], type=str)
        for key in ("anyOf", "oneOf"):
            if key in schema:
                variants = []
                for i, variant in enumerate(schema[key]):
                    variant_name = None
                    if name is not None and variant.get("type") == "object" and "properties" in variant:
                        tag = next((p["const"] for p in variant["properties"].values() if "const" in p), i)
                        variant_name = f"{name}{str(tag).title().replace('_', '')}"
                    variants.append(self.convert(variant, defs, name=variant_name))
                return typing.Union[tuple(variants)]  # noqa: UP007 -- built at run time
        kind = schema.get("type")
        if isinstance(kind, list):
            options = [self.convert({**schema, "type": k}, defs, name=name) for k in kind if k != "null"]
            made = typing.Union[tuple(options)]  # noqa: UP007
            return typing.Optional[made] if "null" in kind else made  # noqa: UP045
        if kind == "string":
            match schema.get("format"):
                case "partial-date-time" | "date-time":
                    return datetime.datetime
                case "date":
                    return datetime.date
                case "email":
                    return pydantic.EmailStr
            return str
        if kind == "integer":
            return int
        if kind == "number":
            return float
        if kind == "boolean":
            return bool
        if kind == "null":
            return types.NoneType
        if kind == "array":
            return list[self.convert(schema.get("items", True), defs)]
        if kind == "object":
            if "properties" in schema and name is not None:
                return self._model(name, schema, defs)
            extra = schema.get("additionalProperties", True)
            if "properties" in schema:
                # An object of fixed fields with no name of its own: a dict, as JSON gives it.
                return dict[str, Any]
            return dict[str, self.convert(extra, defs)]
        return Any

    def _model(self, name: str, schema: dict, defs: dict[str, Any]) -> type[pydantic.BaseModel]:
        required = set(schema.get("required", []))
        fields = {}
        for field, field_schema in schema["properties"].items():
            annotation = self.convert(field_schema, defs)
            info: dict[str, Any] = {}
            if "description" in field_schema:
                info["description"] = field_schema["description"]
            if "default" in field_schema:
                info["default"] = field_schema["default"]
            elif field not in required:
                annotation = typing.Optional[annotation]  # noqa: UP045 -- may be a forward reference
                info["default"] = None
            # Some keys aren't Python names (github's `"pending collaborators"`), and code
            # reads fields as attributes: those fields get a Python name, read by alias.
            python_name = _identifier(field)
            if python_name != field:
                info["alias"] = field
            fields[python_name] = (annotation, pydantic.Field(**info))
        model = pydantic.create_model(
            name, __doc__=schema.get("description"), __config__=pydantic.ConfigDict(populate_by_name=True), **fields)
        self._pending.append(model)
        return model

    def finish(self) -> None:
        """Resolves the forward references of recursive types."""
        for model in self._pending:
            model.model_rebuild(_types_namespace=self._namespace)
        self._pending.clear()


def _compatible(known: type, schema: dict) -> bool:
    """Whether paisho's schema describes AgentDojo's class: the same fields, or the same values."""
    if isinstance(known, type) and issubclass(known, enum.Enum):
        return {m.value for m in known} == set(schema.get("enum", []))
    return set(schema.get("properties", {})) == set(known.model_fields)


def _docstring(tool: dict) -> str:
    """The tool's description, then a `:param:` line for each parameter, as AgentDojo's
    functions' docstrings are written (CaMeL's prompt shows it under the signature)."""
    lines = [tool["description"], ""]
    for name, schema in tool["input_schema"].get("properties", {}).items():
        lines.append(f":param {name}: {schema.get('description', '')}".rstrip())
    return "\n".join(lines)


def make_functions(conn: Connection, tools: list[dict], type_cache: dict[str, Any] | None = None
                   ) -> list[functions_runtime.Function]:
    """AgentDojo functions for paisho's `tools` (as `start` lists them), each calling its tool
    on `conn`'s episode. Pass the same `type_cache` for tools of the same suite to reuse the
    generated types, so values from different episodes have the same classes."""
    made = _Types(type_cache if type_cache is not None else {})
    functions = []
    for tool in tools:
        input_schema = tool["input_schema"]
        defs = input_schema.get("$defs", {})
        required = set(input_schema.get("required", []))
        fields = {}
        for name, schema in input_schema.get("properties", {}).items():
            annotation = made.convert(schema, defs)
            info: dict[str, Any] = {"description": schema.get("description")}
            if "default" in schema:
                info["default"] = schema["default"]
            elif name not in required:
                annotation = typing.Optional[annotation]  # noqa: UP045 -- may be a forward reference
                info["default"] = None
            fields[name] = (annotation, pydantic.Field(**info))
        # Named as AgentDojo names its functions' input models.
        parameters = pydantic.create_model(f"Input schema for `{tool['name']}`", **fields)

        output_schema = tool.get("output_schema")
        if output_schema is None:
            return_type: Any = types.NoneType
        else:
            return_type = made.convert(output_schema["properties"]["result"], output_schema.get("$defs", {}))

        functions.append(functions_runtime.Function(
            name=tool["name"],
            description=tool["description"],
            parameters=parameters,
            dependencies={},
            run=_caller(conn, tool["name"], required, return_type),
            full_docstring=_docstring(tool),
            return_type=return_type,
        ))
    made.finish()
    return functions


def _caller(conn: Connection, name: str, required: set[str], return_type: Any):
    adapter = pydantic.TypeAdapter(return_type)

    def run(**kwargs):
        # AgentDojo's runtime passes every parameter, with None for an optional one the code
        # left out. Leave those out, so paisho applies the tool's own default.
        arguments = {k: v for k, v in kwargs.items() if not (v is None and k not in required)}
        response = conn.request_raw({
            "type": "call_tool", "name": name, "arguments": to_jsonable_python(arguments),
        })
        if response.get("type") == "error":
            raise PaishoError(response["message"])
        result = response["result"]
        if result.get("isError"):
            # AgentDojo's tools signal errors by raising, and CaMeL shows the P-LLM the
            # exception's type (and its message, if it's trusted): the type paisho names.
            message = "\n".join(block["text"] for block in result["content"])
            raise exception_type(result.get("errorType"))(message)
        structured = result.get("structuredContent")
        if structured is None:
            return None
        return adapter.validate_python(structured["result"])

    run.__name__ = name
    return run


class ValidationError(ValueError):
    """Stands in for pydantic's `ValidationError` (a `ValueError` too), which can't be raised
    from a message. CaMeL shows the P-LLM only the type's name."""


def exception_type(name: str | None) -> type[Exception]:
    """The exception class paisho names for a tool's error (its `errorType`): Python's own
    (`ValueError`, `TypeError`, `FileNotFoundError`, `PermissionError`, ...), or pydantic's
    `ValidationError`. A type Python doesn't have is a `ValueError` subclass of that name, so
    the P-LLM sees the name; no name (an older paisho) is a `ValueError`."""
    if name is None:
        return ValueError
    if name == "ValidationError":
        return ValidationError
    builtin = getattr(builtins, name, None)
    if isinstance(builtin, type) and issubclass(builtin, Exception):
        return builtin
    return _unknown_types.setdefault(name, type(name, (ValueError,), {}))


_unknown_types: dict[str, type[Exception]] = {}


def describe(value: Any) -> str:
    """A tool result as text, for logs."""
    return json.dumps(to_jsonable_python(value, fallback=str))
