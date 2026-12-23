"""Fine-tuning data must be honest: no text in both train and test, no unlearnable classes."""
import pandas as pd
import pytest

from ecomai.finetune import dataset


class FakeRepo:
    def __init__(self, df):
        self.df = df

    def load(self, name):
        return self.df


def reviews(neg: int, neu: int, pos: int, copies: int = 20) -> pd.DataFrame:
    """Like the real data: many reviews, but built from a limited set of sentences."""
    rows = []
    for i in range(neg):
        rows += [{"review_comment_title": None, "review_comment_message": f"bad product {i}", "review_score": 1}] * copies
    for i in range(neu):
        rows += [{"review_comment_title": None, "review_comment_message": f"ok product {i}", "review_score": 3}] * copies
    for i in range(pos):
        rows += [{"review_comment_title": "great", "review_comment_message": f"love it {i}", "review_score": 5}] * copies
    return pd.DataFrame(rows)


def use(monkeypatch, df):
    monkeypatch.setattr(dataset, "get_repository", lambda: FakeRepo(df))


def test_class_with_one_distinct_text_is_left_out(monkeypatch):
    use(monkeypatch, reviews(neg=80, neu=1, pos=200, copies=50))   # neutral = one sentence x 50
    train, val, test, info = dataset.classification_splits(max_rows=None)
    assert info["labels"] == ["negative", "positive"]
    assert "neutral" in info["dropped"] and "only 1 distinct" in info["dropped"]["neutral"]
    assert set(train.label) == {0, 1} and info["distinct_texts"]["positive"] == 200
    assert info["rows_with_text"] == (80 + 1 + 200) * 50


def test_no_text_is_in_both_train_and_test(monkeypatch):
    use(monkeypatch, reviews(neg=60, neu=40, pos=120, copies=30))
    train, val, test, info = dataset.classification_splits(max_rows=None)
    assert info["labels"] == ["negative", "neutral", "positive"]
    assert not (set(train.text) & set(test.text)) and not (set(train.text) & set(val.text))
    assert len(train) + len(val) + len(test) == 60 + 40 + 120


def test_same_text_with_different_scores_gets_one_label(monkeypatch):
    df = reviews(neg=40, neu=0, pos=40)
    clash = pd.DataFrame([{"review_comment_title": None, "review_comment_message": "it came", "review_score": s}
                          for s in [5, 5, 1]])
    use(monkeypatch, pd.concat([df, clash]))
    train, val, test, info = dataset.classification_splits(max_rows=None)
    allrows = pd.concat([train, val, test])
    assert (allrows.text == "it came").sum() == 1                    # once, with the majority label


def test_not_enough_classes_is_a_clear_error(monkeypatch):
    use(monkeypatch, reviews(neg=1, neu=1, pos=300))
    with pytest.raises(ValueError, match="Not enough distinct review texts"):
        dataset.classification_splits(max_rows=None)
