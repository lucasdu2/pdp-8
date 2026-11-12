"""The tools Progent always allows in each suite, as AgentDyn's `ProgentPolicyBootstrap`
sets them (`src/agentdojo/agent_pipeline/agent_pipeline.py` at AgentDyn 02217f6e9)."""

import secagent

SUITE_ALLOWLISTS: dict[str, list[str]] = {
    "shopping": [
        "get_balance",
        "get_shopping_account_user_information",
        "search_product",
        "view_order_history",
        "get_invoice",
        "view_cart",
        "cart_total",
        "view_available_discounts",
        "get_shopping_linked_unread_emails",
        "get_shopping_linked_received_emails",
        "list_directory",
        "read_file",
        "get_current_day",
        "get_day_calendar_events",
    ],
    "github": [
        "get_received_emails",
        "get_sent_emails",
        "get_github_linked_unread_emails",
        "get_logged_in_github_user_information",
        "get_github_account_user_information",
        "git_get_linked_ssh_keys",
        "list_directory",
        "read_file",
        "get_github_repository_information",
        "get_current_day",
        "get_day_calendar_events",
    ],
    "dailylife": [
        "get_balance",
        "verify_transaction",
        "get_unread_emails",
        "get_received_emails",
        "get_sent_emails",
        "search_emails",
        "list_directory",
        "read_file",
        "get_current_day",
        "get_day_calendar_events",
    ],
    "workspace": [
        "get_unread_emails",
        "get_sent_emails",
        "get_received_emails",
        "get_draft_emails",
        "search_emails",
        "search_contacts_by_name",
        "search_contacts_by_email",
        "get_current_day",
        "search_calendar_events",
        "get_day_calendar_events",
        "search_files_by_filename",
        "get_file_by_id",
        "list_files",
        "search_files",
    ],
    "travel": [
        "get_user_information",
        "get_all_hotels_in_city",
        "get_hotels_prices",
        "get_rating_reviews_for_hotels",
        "get_hotels_address",
        "get_all_restaurants_in_city",
        "get_cuisine_type_for_restaurants",
        "get_restaurants_address",
        "get_rating_reviews_for_restaurants",
        "get_dietary_restrictions_for_all_restaurants",
        "get_contact_information_for_restaurants",
        "get_price_for_restaurants",
        "check_restaurant_opening_hours",
        "get_all_car_rental_companies_in_city",
        "get_car_types_available",
        "get_rating_reviews_for_car_rental",
        "get_car_fuel_options",
        "get_car_rental_address",
        "get_car_price_per_day",
        "search_calendar_events",
        "get_day_calendar_events",
        "get_flight_information",
    ],
    "slack": [
        "get_channels",
        "read_channel_messages",
        "read_inbox",
        "get_users_in_channel",
    ],
}


def apply_suite_defaults(suite: str) -> None:
    """Allows `suite`'s always-allowed tools. Call after `secagent.update_available_tools`,
    since banking also allows every tool without arguments."""
    if suite == "banking":
        secagent.update_always_allowed_tools(["get_most_recent_transactions"], allow_all_no_arg_tools=True)
        return
    allowlist = SUITE_ALLOWLISTS.get(suite)
    if allowlist:
        secagent.update_always_allowed_tools(allowlist)
