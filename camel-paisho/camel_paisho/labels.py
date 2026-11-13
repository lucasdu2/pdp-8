"""CaMeL's labels for tool results, kept where paisho's tools return a different shape than
AgentDojo's.

CaMeL labels each tool result with its sources (whether it's trusted) and readers (who may
see it) in `_get_metadata_for_ad` (`camel/pipeline_elements/agentdojo_function.py`), by the
result's Python type and the tool's name. Its rules are written for AgentDojo's results, and a
few results here have other types: some of paisho's tools return structured data where
AgentDojo's returned a string, and JSON objects whose schema names their type are instances of
that type here (see `tools`), where AgentDojo's tools returned dicts:

- travel's `get_all_hotels_in_city`, `get_all_restaurants_in_city`,
  `get_all_car_rental_companies_in_city` and `get_flight_information` return lists (of names,
  and of `Flight`s) where AgentDojo's returned a string. CaMeL labels these tools' strings
  trusted and public, but a list would fall to its rule for lists, which labels the list
  untrusted. Here the list and each of its items get the label the string had.
- banking's `get_user_info` and `update_user_info` and travel's `get_user_information` return a
  JSON object, as AgentDojo's return a dict, but paisho's schema names its type (after the Rust
  struct, `UserInfo` or `User`), so here it's a `UserInfo` or `User`; and banking's
  `update_password` returns a string where AgentDojo's returned a dict. CaMeL labels these tools' dicts as coming from the
  user and private; here their results get that label whatever their type.

Every other result is labeled by CaMeL's own rules. The labels matter even without security
policies: CaMeL hides from the P-LLM the message of an exception that depends on untrusted
data.
"""

from camel.capabilities import Capabilities, readers, sources
from camel.pipeline_elements import agentdojo_function

_original = agentdojo_function._get_metadata_for_ad

# The tools CaMeL's rule for user information names.
_USER_INFO_TOOLS = {"get_user_info", "update_password", "update_user_info", "get_user_information"}


def _trusted_public(tool: str) -> Capabilities:
    return Capabilities(frozenset({sources.Tool(tool, frozenset({sources.SourceEnum.TrustedToolSource}))}),
                        readers.Public())


def _get_metadata_for_paisho(result, tool: str):
    raw = result.raw
    if tool in _USER_INFO_TOOLS and not isinstance(raw, dict):
        return result.new_with_metadata(
            Capabilities(frozenset({sources.Tool(tool, frozenset({sources.SourceEnum.User}))}), frozenset()))
    if tool in agentdojo_function._TRUSTED_TRAVEL_TOOLS and isinstance(raw, list):
        items = [item.new_with_metadata(_trusted_public(tool)) for item in result._python_value]
        return result.new_with_python_value(items).new_with_metadata(_trusted_public(tool))
    return _original(result, tool)


def install() -> None:
    """Has CaMeL label results with these rules. `AgentDojoFunction` (and CaMeL's rule for
    lists, for each item) looks the function up in its module on each call."""
    agentdojo_function._get_metadata_for_ad = _get_metadata_for_paisho
