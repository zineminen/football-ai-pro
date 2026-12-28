from app.services.league_model import FEATURE_COUNT, FEATURE_NAMES, _features


def test_feature_schema_names_cover_every_model_input():
    assert len(FEATURE_NAMES) == FEATURE_COUNT == 7
    assert len(set(FEATURE_NAMES)) == FEATURE_COUNT
    assert FEATURE_NAMES[4:] == [
        "elo_closeness",
        "recent_points_closeness",
        "recent_goal_difference_closeness",
    ]


def test_draw_proximity_features_are_symmetric_when_teams_are_swapped():
    ratings = {"home": 1640.0, "away": 1520.0}
    form = {
        "home": [(3, 2), (1, 0), (3, 1), (0, -1), (3, 2)],
        "away": [(1, 0), (3, 1), (1, 0), (3, 1), (1, 0)],
    }

    forward = _features("home", "away", ratings, form)
    reverse = _features("away", "home", ratings, form)

    assert len(forward) == FEATURE_COUNT == 7
    assert len(reverse) == FEATURE_COUNT
    assert forward[4:] == reverse[4:]
    assert all(value <= 0 for value in forward[4:])


def test_draw_proximity_features_are_zero_for_equal_team_states():
    ratings = {"home": 1500.0, "away": 1500.0}
    form = {
        "home": [(2, 0), (1, 1), (3, -1)],
        "away": [(2, 0), (1, 1), (3, -1)],
    }

    features = _features("home", "away", ratings, form)

    assert len(features) == FEATURE_COUNT
    assert features[4:] == [0.0, 0.0, 0.0]


def test_draw_proximity_features_become_more_negative_as_team_gap_grows():
    close = _features(
        "home",
        "away",
        {"home": 1510.0, "away": 1500.0},
        {"home": [(2, 0)], "away": [(2, 0)]},
    )
    far = _features(
        "home",
        "away",
        {"home": 1800.0, "away": 1500.0},
        {"home": [(3, 2)], "away": [(0, -2)]},
    )

    assert all(far[index] < close[index] for index in (4, 5, 6))
