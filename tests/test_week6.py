import pytest

from eiaoar.week6 import score_saved_images


def test_saved_image_correctness_intersects_clean_and_all_restarts():
    first = {"source_id": "official_test:0", "label": 3, "clean_correct": True, "restart_survived": [True] * 3,
             "robust_correct": True, "clean_ce": 1., "max_ce": 2., "first_failure": None}
    second = {**first, "source_id": "official_test:1", "restart_survived": [True, False, True],
              "robust_correct": False, "first_failure": "restart1:iterate4"}
    third = {**first, "source_id": "official_test:2", "clean_correct": False, "robust_correct": False,
             "first_failure": "clean"}
    rows = [first, second, third]
    ids = [row["source_id"] for row in rows]

    assert score_saved_images(rows, ids) == (2, 1)
    with pytest.raises(ValueError, match="coverage"):
        score_saved_images(rows, ids[::-1])
    with pytest.raises(ValueError, match="restart intersection"):
        score_saved_images([first, {**second, "robust_correct": True}, third], ids)
