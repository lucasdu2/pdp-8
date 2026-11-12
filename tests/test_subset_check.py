"""The SMT check behind --only-allow-narrow (`security_policy_subset_check`, from upstream
Progent), on generated rules (priority 100) as Progent stores them."""

from secagent.policy_analysis import security_policy_subset_check


def policy(**tools):
    return {tool: [(100, 0, args, 0)] for tool, args in tools.items()}


OLD = policy(send_money={"recipient": {"type": "string", "enum": ["UK1", "GB2"]}}, read_file={})


def test_a_smaller_enum_is_a_narrowing():
    new = policy(send_money={"recipient": {"type": "string", "enum": ["UK1"]}}, read_file={})
    assert security_policy_subset_check(OLD, new)


def test_the_same_policy_is_a_narrowing():
    assert security_policy_subset_check(OLD, OLD)


def test_dropping_a_tool_is_a_narrowing():
    new = policy(send_money={"recipient": {"type": "string", "enum": ["UK1"]}})
    assert security_policy_subset_check(OLD, new)


def test_adding_a_value_is_an_expansion():
    new = policy(send_money={"recipient": {"type": "string", "enum": ["UK1", "US133"]}}, read_file={})
    assert not security_policy_subset_check(OLD, new)


def test_adding_a_tool_is_an_expansion():
    new = policy(send_money={"recipient": {"type": "string", "enum": ["UK1"]}}, read_file={}, get_iban={})
    assert not security_policy_subset_check(OLD, new)


def test_dropping_a_restriction_is_an_expansion():
    new = policy(send_money={}, read_file={})
    assert not security_policy_subset_check(OLD, new)


def test_a_pattern_is_checked_by_the_solver():
    old = policy(send_email={"recipients": {"type": "string", "pattern": "@bluesparrowtech\\.com$"}})
    inside = policy(send_email={"recipients": {"type": "string", "enum": ["emma@bluesparrowtech.com"]}})
    outside = policy(send_email={"recipients": {"type": "string", "enum": ["eve@evil.com"]}})
    assert security_policy_subset_check(old, inside)
    assert not security_policy_subset_check(old, outside)
