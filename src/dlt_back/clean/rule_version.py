from __future__ import annotations

from ..types import BackDraw


def attach_rule_versions(
    draws: list[BackDraw],
    boundaries: list[dict[str, str]] | None,
) -> list[BackDraw]:
    if not draws:
        return draws

    prepared: list[tuple[int, str]] = []
    for item in boundaries or []:
        try:
            start_issue = int(str(item.get("start_issue", "")).strip())
            rule_version_id = str(item.get("rule_version_id", "")).strip() or "default"
        except ValueError:
            continue
        prepared.append((start_issue, rule_version_id))

    if not prepared:
        prepared = [(0, "default")]

    prepared.sort(key=lambda item: item[0])

    for draw in draws:
        issue_no = int(draw.issue_id)
        matched = prepared[0][1]
        for start_issue, rule_version_id in prepared:
            if issue_no >= start_issue:
                matched = rule_version_id
            else:
                break
        draw.rule_version_id = matched
    return draws
