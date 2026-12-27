"""Configurable organization aliases and explicit domains used for evidence checks and pins."""

import re
from typing import NamedTuple

from research_agent.indic_text import DEVANAGARI, fold, is_devanagari
from research_agent.source_types import host_matches_domain, normalize_host


ORGANIZATION_ALIASES: dict[str, tuple[str, ...]] = {
    "IEA": (
        "International Energy Agency",
        "अंतरराष्ट्रीय ऊर्जा एजेंसी",
        "अंतर्राष्ट्रीय ऊर्जा एजेंसी",
        "आंतरराष्ट्रीय ऊर्जा एजन्सी",
        "आंतरराष्ट्रीय ऊर्जा संस्था",
        "आईईए",
    ),
    "BNEF": ("BloombergNEF", "Bloomberg NEF", "Bloomberg New Energy Finance", "ब्लूमबर्ग एनईएफ"),
    "IMF": (
        "International Monetary Fund",
        "अंतरराष्ट्रीय मुद्रा कोष",
        "अंतर्राष्ट्रीय मुद्रा कोष",
        "आंतरराष्ट्रीय नाणेनिधी",
        "आईएमएफ",
        "आयएमएफ",
    ),
    "OECD": (
        "Organisation for Economic Co-operation and Development",
        "Organization for Economic Cooperation and Development",
    ),
    "RBI": (
        "Reserve Bank of India",
        "भारतीय रिजर्व बैंक",
        "रिजर्व बैंक ऑफ इंडिया",
        "भारतीय रिझर्व्ह बँक",
        "रिझर्व्ह बँक ऑफ इंडिया",
        "आरबीआई",
        "आरबीआय",
    ),
    "MoSPI": (
        "Ministry of Statistics and Programme Implementation",
        "सांख्यिकी और कार्यक्रम कार्यान्वयन मंत्रालय",
        "सांख्यिकी आणि कार्यक्रम अंमलबजावणी मंत्रालय",
    ),
    "NPCI": (
        "National Payments Corporation of India",
        "भारतीय राष्ट्रीय भुगतान निगम",
        "एनपीसीआई",
        "एनपीसीआय",
    ),
    "Rho Motion": (),
    "EV-Volumes": (),
    "Ember": (),
    "ICCT": ("International Council on Clean Transportation",),
    "EAFO": ("European Alternative Fuels Observatory",),
    "MarkLines": (),
    "ACEA": (
        "European Automobile Manufacturers' Association",
        "European Automobile Manufacturers Association",
    ),
    "JATO": ("JATO Dynamics",),
    # Not "EIA" alone, which also means environmental impact assessment.
    "US EIA": ("U.S. EIA", "Energy Information Administration"),
    "IRENA": ("International Renewable Energy Agency",),
    "IDC": ("International Data Corporation",),
    "Gartner": (),
    "Counterpoint Research": ("Counterpoint", "Counterpoint Technology Market Research"),
    "Cox Automotive": (),
    "World Bank": (),
}


# Each domain covers itself and its subdomains.
ORGANIZATION_DOMAINS: dict[str, tuple[str, ...]] = {
    "IEA": ("iea.org",),
    "BNEF": ("bnef.com",),
    "IMF": ("imf.org",),
    "OECD": ("oecd.org", "oecd-ilibrary.org"),
    "RBI": ("rbi.org.in",),
    "MoSPI": ("mospi.gov.in", "mospi.nic.in"),
    "NPCI": ("npci.org.in",),
    "Rho Motion": ("rhomotion.com",),
    "EV-Volumes": ("ev-volumes.com",),
    "Ember": ("ember-energy.org", "ember-climate.org"),
    "ICCT": ("theicct.org",),
    "EAFO": ("alternative-fuels-observatory.ec.europa.eu", "eafo.eu"),
    "MarkLines": ("marklines.com",),
    "ACEA": ("acea.auto", "acea.be"),
    "JATO": ("jato.com",),
    "US EIA": ("eia.gov",),
    "IRENA": ("irena.org",),
    "IDC": ("idc.com",),
    "Gartner": ("gartner.com",),
    "Counterpoint Research": ("counterpointresearch.com",),
    "Cox Automotive": ("coxautoinc.com",),
    "World Bank": ("worldbank.org",),
}

# Hosts on shared platforms: this exact host only, never a parent or subdomain.
ORGANIZATION_EXACT_HOSTS: dict[str, tuple[str, ...]] = {
    "IEA": ("iea.blob.core.windows.net",),
}


class OrganizationCategory(NamedTuple):
    """A kind of organization a user may ask about without naming one."""

    pattern: str
    members: tuple[str, ...]


# Add a category only when its members cover it well: a listed category needs one of them present.
ORGANIZATION_CATEGORIES: dict[str, OrganizationCategory] = {
    "automotive trackers": OrganizationCategory(
        r"\b(?:automotive|auto|automobile|car|vehicle|ev)[\s-]+(?:(?:market|sales|industry|data)[\s-]+){0,2}trackers?\b"
        r"|(?:ऑटोमोटिव|ऑटो|वाहन|ईवी)\s+ट्रैकर|(?:ऑटोमोटिव्ह|ऑटो|वाहन|ईव्ही)\s+ट्रॅकर",
        ("BNEF", "MarkLines", "EV-Volumes", "Rho Motion", "JATO", "ACEA", "EAFO"),
    ),
    "energy agencies": OrganizationCategory(
        r"\benergy\s+agencies\b|ऊर्जा\s+(?:एजेंसियो|एजेंसिया|एजन्सीज|एजन्स्या|संस्थां)",
        ("IEA", "US EIA", "IRENA"),
    ),
}


# Names that are also ordinary words, so their capital letter matters.
_CASE_SENSITIVE_NAMES = {"Counterpoint"}


def _name_pattern(name: str) -> re.Pattern[str]:
    """Match a name as whole words, with spaces and hyphens interchangeable or absent.

    Acronyms such as IEA are case-sensitive; other names are not. Hindi and Marathi attach
    suffixes to a name ("IEAच्या", "बँकेने"), so Devanagari letters may follow one.
    """
    words = r"[\s-]*".join(re.escape(word) for word in re.split(r"[\s-]+", fold(name)))
    end = "" if is_devanagari(name) else rf"(?![^\W{DEVANAGARI}])"
    return re.compile(rf"(?<![\w{DEVANAGARI}]){words}{end}", 0 if name.isupper() or name in _CASE_SENSITIVE_NAMES else re.IGNORECASE)


_NAME_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    organization: [_name_pattern(name) for name in (organization, *aliases)]
    for organization, aliases in ORGANIZATION_ALIASES.items()
}
_CONNECTORS = r"(?:\b(?:and|or|by|per|from|the|such as|like|according to|versus|vs\.?)\s+)*"


def organizations_named_in(text: str) -> list[str]:
    """Return configured organizations whose name or alias appears as whole words in text."""
    normalized = fold(text).replace("\u2019", "'")
    return [
        organization
        for organization, patterns in _NAME_PATTERNS.items()
        if any(pattern.search(normalized) for pattern in patterns)
    ]


_CAPITALIZED = r"[A-Z][\w&.-]*"
_PROPER_NAME = rf"({_CAPITALIZED}(?:\s+(?:(?:of|for|the|&)\s+)?{_CAPITALIZED})*)"
_ATTRIBUTIONS = (
    re.compile(
        rf"^(?:The\s+)?{_PROPER_NAME}\s+(?:has\s+)?(?:report(?:s|ed)?|sa(?:ys|id)|estimate[sd]?|forecast(?:s|ed)?"
        r"|project(?:s|ed)?|predict(?:s|ed)?|puts?|count(?:s|ed)?|indicate[sd]?|state[sd]?|note[sd]?)\b"
    ),
    re.compile(rf"\b[Aa]ccording to (?:the\s+|The\s+)?{_PROPER_NAME}"),
)
_NOT_NAMES = frozenset(
    "the this that these those it they both some most many one another all analysts experts researchers officials "
    "economists sources data reports studies surveys sales shipments estimates figures trackers agencies governments "
    "government market industry global worldwide ev evs early preliminary official recent "
    "january february march april may june july august september october november december "
    "jan feb mar apr jun jul aug sep sept oct nov dec".split()
)


def attributed_organizations(text: str) -> list[str]:
    """Return every organization a claim names, including ones that are not configured.

    An unconfigured name is found only where the claim attributes something to it:
    "Omdia reported ..." or "... according to Omdia".
    """
    names = organizations_named_in(text)
    for pattern in _ATTRIBUTIONS:
        match = pattern.search(str(text or "").strip())
        name = match.group(1).rstrip(".") if match else ""
        if name and not organizations_named_in(name) and not set(name.casefold().split()) <= _NOT_NAMES:
            names.append(name)
    return list(dict.fromkeys(names))


# TODO(hi/mr): credits in Hindi and Marathi articles are not recognized yet.
_CREDIT = re.compile(
    r"\b(?i:according to|reports? (?:by|from)|(?:published|released) by)\s+"
    r"(?:(?i:an?|the|its|new|latest|annual|recent|report|outlook|study|data|figures|analysis|by|from|published|released)\s+)*"
    + _PROPER_NAME
)
_SPEAKER = re.compile(rf"{_PROPER_NAME}\s+(?:said|says|reported|reports|estimates|estimated)\b")


def names_credited_in(text: str) -> list[str]:
    """Return every capitalized name that text credits with a report or quotes, known or not."""
    names = [match.group(1).rstrip(".") for pattern in (_CREDIT, _SPEAKER) for match in pattern.finditer(text)]
    return [name for name in names if not set(name.casefold().split()) <= _NOT_NAMES]


def text_names_organization(text: str, organization: str) -> bool:
    """Check for a configured organization by any alias, or for any other name as whole words."""
    if organization in ORGANIZATION_ALIASES:
        return organization in organizations_named_in(text)
    return _name_pattern(organization).search(fold(text)) is not None


def text_names_source(text: str, source: str) -> bool:
    """Check for a source as the answer names it: a configured organization, or a whole domain."""
    if source in ORGANIZATION_ALIASES:
        return text_names_organization(text, source)
    return re.search(rf"(?<![\w.-]){re.escape(source)}(?![\w-]|\.\w)", fold(text), re.IGNORECASE) is not None


def is_own_site(organization: str, domain: str) -> bool:
    """Check a configured domain, or for any other name a host label equal to it ("omdia.com")."""
    if organization in ORGANIZATION_DOMAINS:
        return organization_owns_domain(organization, domain)
    return re.sub(r"\W", "", organization).casefold() in normalize_host(domain).split(".")


def _compact(name: str) -> str:
    return re.sub(r"[\W_]", "", fold(name)).casefold()


_COMPACT_NAMES = {_compact(name) for organization, aliases in ORGANIZATION_ALIASES.items() for name in (organization, *aliases)}


def without_site_name(text: str, domain: str, organization: str = "") -> str:
    """Return text without a non-official site's own name, if an organization's name is part of it.

    On iea-analytics.org, "IEA-Analytics" is the site, while "the IEA" and "IEA analytics show"
    still name the organization. ``organization`` adds a name that is not configured.
    """
    if any(organization_owns_domain(owner, domain) for owner in ORGANIZATION_DOMAINS):
        return text
    names = _COMPACT_NAMES | ({_compact(organization)} if organization else set())
    for label in normalize_host(domain).split(".")[:-1]:
        site = _compact(label)
        if site not in names and any(name in site for name in names):
            pattern = re.compile(rf"(?<!\w){r'[\s-]*'.join(map(re.escape, site))}(?!\w)", re.IGNORECASE)
            # A later word in lower case is an ordinary word, not part of a name.
            text = pattern.sub(
                lambda match: match.group(0) if any(w[0].islower() for w in match.group(0).split()[1:]) else " ",
                fold(text),
            )
    return text


def categories_named_in(text: str) -> list[str]:
    """Return configured categories, such as "automotive trackers", that the text names."""
    normalized = fold(text)
    return [
        name for name, category in ORGANIZATION_CATEGORIES.items()
        if re.search(fold(category.pattern), normalized, re.IGNORECASE)
    ]


def remove_organization_names(text: str) -> str:
    """Return text without organization names and the words that only linked them."""
    result = fold(text).replace("\u2019", "'")
    for patterns in _NAME_PATTERNS.values():
        for pattern in patterns:
            result = re.sub(rf"{_CONNECTORS}{pattern.pattern}(?:'s)?", " ", result, flags=pattern.flags)
    return re.sub(r"\s*,(?:\s*,)*", ",", " ".join(result.split())).strip(" ,")


def organization_owns_domain(organization: str, domain: str) -> bool:
    """Check a host against the organization's explicit domains and exact hosts."""
    host = normalize_host(domain)
    return host in ORGANIZATION_EXACT_HOSTS.get(organization, ()) or any(
        host_matches_domain(host, owned) for owned in ORGANIZATION_DOMAINS[organization]
    )
