"""Unit tests for what a user's own query requires, in English, Hindi and Marathi."""

import pytest

from research_agent.organization_config import organization_owns_domain, organizations_named_in
from research_agent.query_requirements import query_requirements


@pytest.mark.parametrize(
    ("raw_query", "organizations", "categories"),
    [
        ("Why do the IEA and BNEF differ on 2024 EV share?", ["IEA", "BNEF"], []),
        ("Compare the IEA with automotive trackers", ["IEA"], ["automotive trackers"]),
        ("What do EV sales trackers say?", [], ["automotive trackers"]),
        ("How do energy agencies see oil demand in 2024?", [], ["energy agencies"]),
        ("What did the RBI and IMF say about India's 2024 growth?", ["IMF", "RBI"], []),
        ("RBI और IMF के अनुसार 2024 में भारत की वृद्धि दर", ["IMF", "RBI"], []),
        ("भारतीय रिज़र्व बैंक के अनुसार महंगाई", ["RBI"], []),
        ("भारतीय रिजर्व बैंक के अनुसार महंगाई", ["RBI"], []),
        ("भारतीय रिझर्व्ह बँकेने महागाईबद्दल काय म्हटले?", ["RBI"], []),
        ("आरबीआयच्या मते महागाई किती?", ["RBI"], []),
        ("IEAच्या मते तेलाची मागणी", ["IEA"], []),
        ("ऊर्जा एजेंसियों के अनुसार तेल की मांग", [], ["energy agencies"]),
        ("ऑटोमोटिव्ह ट्रॅकर्स काय सांगतात?", [], ["automotive trackers"]),
        ("Object trackers in video", [], []),
        ("Compare Germany and Norway", [], []),
    ],
)
def test_only_the_users_own_words_name_organizations_and_categories(raw_query, organizations, categories):
    needs = query_requirements(raw_query)
    assert list(needs.organizations) == organizations
    assert list(needs.categories) == categories


@pytest.mark.parametrize(
    ("raw_query", "expected"),
    [
        ("Why do EV figures differ?", True),
        ("Explain how inflation estimates differ", True),
        ("How do the IMF and RBI growth figures differ?", True),
        ("How do estimates of EV share vary between the IEA and BNEF?", True),
        ("How has the IMF's view varied from the RBI's?", True),
        ("The IEA and BNEF disagree on 2024 EV share", True),
        ("What is behind the discrepancy between the two GDP figures?", True),
        ("How do the two forecasts diverge?", True),
        ("How much did oil prices vary in 2024?", False),
        ("List various EV makers in different regions", False),
        ("What was India's 2024 GDP growth?", False),
        ("रुपया क्यों गिरा?", True),
        ("महंगाई बढ़ने का कारण क्या है?", True),
        ("बाढ़ के कारण 2024 में कितना नुकसान हुआ?", False),
        ("2024 में भारत का आहार उद्योग", False),
        ("आकडे वेगळे असण्याचे कारण काय?", True),
        ("आकडे का वेगळे आहेत?", True),
        ("2024 मध्ये विक्री किती झाली?", False),
    ],
)
def test_queries_that_need_an_explanation(raw_query, expected):
    assert query_requirements(raw_query).needs_explanation is expected


@pytest.mark.parametrize(
    ("raw_query", "expected"),
    [
        ("What did the IMF forecast for 2024 growth?", True),
        ("Projected 2024 oil demand", True),
        ("Which projects grew in 2024?", False),
        ("2024 के लिए विकास दर का पूर्वानुमान", True),
        ("2024 साठी विकास दराचा अंदाज", True),
    ],
)
def test_queries_that_ask_for_a_forecast(raw_query, expected):
    assert query_requirements(raw_query).asks_forecast is expected


@pytest.mark.parametrize(
    ("organization", "domain"),
    [
        ("Ember", "ember-climate.org"),
        ("ACEA", "acea.be"),
        ("OECD", "oecd-ilibrary.org"),
        ("MoSPI", "mospi.nic.in"),
        ("US EIA", "eia.gov"),
        ("IRENA", "irena.org"),
    ],
)
def test_domain_aliases(organization, domain):
    assert organization_owns_domain(organization, domain)


def test_eia_acronym_alone_is_not_an_organization():
    """EIA also means environmental impact assessment."""
    assert organizations_named_in("EIA rules for dams") == []
    assert organizations_named_in("US EIA data") == ["US EIA"]
