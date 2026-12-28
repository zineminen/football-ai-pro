from app.providers.sportradar import _summarize_prematch_markets


def _book(name, prices):
    return {
        "name": name,
        "outcomes": [
            {"type": outcome, "odds_decimal": price}
            for outcome, price in prices.items()
        ],
    }


def test_normalizes_multiple_market_types_without_league_filter():
    markets = [
        {
            "name": "1x2",
            "books": [
                _book("Book A", {"home": 2.0, "draw": 3.5, "away": 4.0}),
                _book("Book B", {"home": 2.1, "draw": 3.4, "away": 3.9}),
            ],
        },
        {
            "name": "asian handicap",
            "specifiers": {"hcp": "-0.5"},
            "books": [
                _book("Book A", {"home": 1.9, "away": 1.95}),
                _book("Book B", {"home": 1.91, "away": 1.94}),
            ],
        },
        {
            "name": "handicap",
            "specifiers": {"hcp": "-1"},
            "books": [
                _book("Book A", {"home": 2.2, "draw": 3.4, "away": 2.9}),
            ],
        },
    ]

    result = _summarize_prematch_markets(markets)

    assert result["status"] == "calculated"
    assert result["market_count"] == 3
    assert {item["market_name"] for item in result["markets"]} == {
        "1x2", "asian handicap", "handicap"
    }
    for item in result["markets"]:
        assert abs(sum(item["no_vig_median"].values()) - 100) < 0.01


def test_keeps_different_handicap_lines_separate():
    markets = [
        {
            "name": "asian handicap",
            "specifiers": {"hcp": "-0.5"},
            "books": [_book("Book A", {"home": 1.9, "away": 1.95})],
        },
        {
            "name": "asian handicap",
            "specifiers": {"hcp": "-1"},
            "books": [_book("Book A", {"home": 2.2, "away": 1.7})],
        },
    ]

    result = _summarize_prematch_markets(markets)

    assert result["market_count"] == 2
    assert len({item["market_specifier"] for item in result["markets"]}) == 2


def test_ignores_incomplete_or_invalid_bookmaker_quotes():
    markets = [{
        "name": "1x2",
        "books": [
            _book("Incomplete", {"home": 2.0, "draw": 3.0}),
            _book("Invalid", {"home": 1.0, "draw": 3.0, "away": 4.0}),
        ],
    }]

    result = _summarize_prematch_markets(markets)

    assert result["status"] == "unavailable"
    assert result["market_count"] == 0


def test_rejects_duplicate_outcome_labels_instead_of_overwriting_prices():
    markets = [{
        "name": "1x2",
        "books": [{
            "name": "Ambiguous Book",
            "outcomes": [
                {"type": "home", "odds_decimal": 2.0},
                {"type": "home", "odds_decimal": 2.2},
                {"type": "draw", "odds_decimal": 3.2},
                {"type": "away", "odds_decimal": 4.0},
            ],
        }],
    }]

    result = _summarize_prematch_markets(markets)

    assert result["status"] == "unavailable"
    assert result["market_count"] == 0


def test_preserves_outcome_level_handicap_lines_from_sportradar_payloads():
    markets = [{
        "name": "asian_handicap",
        "books": [
            {
                "name": "Book A",
                "outcomes": [
                    {"type": "home", "handicap": "-0.5", "odds_decimal": "1.90"},
                    {"type": "away", "handicap": "0.5", "odds_decimal": "1.95"},
                ],
            },
        ],
    }, {
        "name": "asian_handicap",
        "books": [
            {
                "name": "Book A",
                "outcomes": [
                    {"type": "home", "handicap": "-1.0", "odds_decimal": "2.20"},
                    {"type": "away", "handicap": "1.0", "odds_decimal": "1.70"},
                ],
            },
        ],
    }]

    result = _summarize_prematch_markets(markets)

    assert result["market_count"] == 2
    lines = {item["outcome_line_key"] for item in result["markets"]}
    assert lines == {
        "handicap=-0.5|handicap=0.5",
        "handicap=-1.0|handicap=1.0",
    }


def test_enforces_provider_2way_and_3way_market_cardinality():
    markets = [
        {"name": "3way", "books": [_book("Bad 3way", {"home": 2.0, "away": 2.0})]},
        {"name": "2way", "books": [_book("Bad 2way", {"home": 2.0, "draw": 3.0, "away": 4.0})]},
    ]

    result = _summarize_prematch_markets(markets)

    assert result["status"] == "unavailable"
    assert result["market_count"] == 0


def test_excludes_live_market_rows_from_prematch_consensus():
    markets = [{
        "name": "1x2",
        "is_live": True,
        "books": [_book("Live Book", {"home": 2.0, "draw": 3.0, "away": 4.0})],
    }]

    result = _summarize_prematch_markets(markets)

    assert result["status"] == "unavailable"
    assert result["market_count"] == 0


def test_keeps_distinct_market_ids_separate_even_when_name_and_line_match():
    markets = [
        {"id": "market-a", "name": "1x2", "books": [_book("Book A", {"home": 2.0, "draw": 3.0, "away": 4.0})]},
        {"id": "market-b", "name": "1x2", "books": [_book("Book A", {"home": 2.2, "draw": 3.1, "away": 3.8})]},
    ]
    result = _summarize_prematch_markets(markets)
    assert result["market_count"] == 2
    assert {item["market_id"] for item in result["markets"]} == {"market-a", "market-b"}


def test_duplicate_rows_from_same_bookmaker_count_as_one_vote():
    quote = _book("Book A", {"home": 2.0, "draw": 3.0, "away": 4.0})
    markets = [{"id": "m1", "name": "1x2", "books": [quote, quote]}]
    result = _summarize_prematch_markets(markets)
    assert result["market_count"] == 1
    assert result["markets"][0]["bookmaker_count"] == 1


def test_ignores_live_market_in_prematch_odds_summary():
    markets = [{"id": "live", "name": "1x2", "is_live": True, "books": [_book("Book A", {"home": 2.0, "draw": 3.0, "away": 4.0})]}]
    result = _summarize_prematch_markets(markets)
    assert result["status"] == "unavailable"
    assert result["market_count"] == 0