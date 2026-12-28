from app.services.strict_history_import import _eligible_seasons, resolve_target_competition


def test_resolves_only_one_adult_men_english_competition():
    catalog = [
        {"competition": {"id": "sr:competition:17", "name": "Premier League", "gender": "men"},
         "category": {"country_code": "ENG", "name": "England"}},
        {"competition": {"id": "sr:competition:999", "name": "Premier League", "gender": "women"},
         "category": {"country_code": "ENG", "name": "England"}},
    ]
    resolved = resolve_target_competition(catalog, "EPL")
    assert resolved["id"] == "sr:competition:17"


def test_rejects_ambiguous_adult_men_competition_catalog():
    catalog = [
        {"competition": {"id": "sr:competition:17", "name": "Premier League", "gender": "men"},
         "category": {"country_code": "ENG", "name": "England"}},
        {"competition": {"id": "sr:competition:18", "name": "Premier League", "gender": "men"},
         "category": {"country_code": "ENG", "name": "England"}},
    ]
    try:
        resolve_target_competition(catalog, "EPL")
    except ValueError as exc:
        assert "exactly one" in str(exc)
    else:
        raise AssertionError("Ambiguous competition IDs must fail closed")


def test_filters_youth_and_women_seasons_and_keeps_verified_season_ids():
    rows = [
        {"id": "sr:season:1", "name": "2025/2026", "start_date": "2025-08-01"},
        {"id": "sr:season:2", "name": "U19 2025/2026", "start_date": "2025-08-01"},
        {"id": "sr:season:4", "name": "U-19 2024/2025", "start_date": "2024-08-01"},
        {"id": "sr:season:5", "name": "Premier League 2 2024/2025", "start_date": "2024-08-01"},
        {"id": "sr:season:3", "name": "Women's 2025/2026", "start_date": "2025-08-01"},
        {"id": "bad-season", "name": "2024/2025"},
    ]
    result = _eligible_seasons(rows, "sr:competition:17")
    assert [item["id"] for item in result] == ["sr:season:1"]
    assert result[0]["competition_id"] == "sr:competition:17"



def test_empty_cached_season_catalog_is_not_treated_as_complete():
    # Empty provider catalogs must be refreshed by the endpoint, not interpreted
    # as proof that all historical seasons have already been processed.
    assert _eligible_seasons([], "sr:competition:17") == []


def test_cached_catalog_with_only_excluded_seasons_is_not_eligible():
    rows = [
        {"id": "sr:season:20", "name": "U19 2025/2026"},
        {"id": "sr:season:21", "name": "Women's 2025/2026"},
        {"id": "sr:season:22", "name": "Premier League 2 2025/2026"},
    ]
    assert _eligible_seasons(rows, "sr:competition:17") == []
