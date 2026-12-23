"""Configurable organization name aliases used for evidence-domain checks."""

import re


ORGANIZATION_ALIASES: dict[str, tuple[str, ...]] = {
    "IEA": ("International Energy Agency",),
    "BNEF": ("BloombergNEF", "Bloomberg New Energy Finance"),
    "IMF": ("International Monetary Fund",),
    "OECD": (
        "Organisation for Economic Co-operation and Development",
        "Organization for Economic Cooperation and Development",
    ),
    "RBI": ("Reserve Bank of India",),
    "MoSPI": ("Ministry of Statistics and Programme Implementation",),
    "NPCI": ("National Payments Corporation of India",),
}


def letters_only(value: str) -> str:
    """Normalize text to lowercase ASCII letters for deterministic containment checks."""
    return re.sub(r"[^a-z]", "", str(value or "").lower())


def organization_alias_groups() -> tuple[tuple[str, ...], ...]:
    """Return each configured organization and its aliases as one comparable group."""
    groups = []
    for acronym, aliases in ORGANIZATION_ALIASES.items():
        groups.append(tuple(dict.fromkeys((acronym, *aliases))))
    return tuple(groups)


def organization_name_matches_domain(name: str, domain: str) -> bool:
    """Check letters-only containment for a name and its configured aliases."""
    name_letters = letters_only(name)
    domain_letters = letters_only(domain)
    if not name_letters or not domain_letters:
        return False
    candidates = [name_letters]
    for group in organization_alias_groups():
        normalized_group = [letters_only(alias) for alias in group]
        if name_letters in normalized_group:
            candidates.extend(normalized_group)
            break
    return any(
        candidate in domain_letters or domain_letters in candidate
        for candidate in candidates
    )


def organization_mentioned_in_text_matches_domain(text: str, domain: str) -> bool:
    """Find configured aliases or capitalized organization names, then match the domain."""
    normalized_text = letters_only(text)
    if not normalized_text:
        return False

    for group in organization_alias_groups():
        if any(letters_only(alias) in normalized_text for alias in group):
            if any(organization_name_matches_domain(alias, domain) for alias in group):
                return True

    proper_name_candidates = re.findall(
        r"\b(?:[A-Z]{2,}|[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,5})\b",
        str(text or ""),
    )
    return any(organization_name_matches_domain(name, domain) for name in proper_name_candidates)
