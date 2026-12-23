import numpy as np
import pytest

from gesture.data import DATA, read_annotations
from gesture.online import decode, read_result_file, shrec_score, trigger_score

# Table 2 of the SHREC 2022 paper (arXiv 2207.06706): detection rate, false positive score, Jaccard index
PAPER = {"Stronger+EN": (.70, .35, .56), "Stronger": (.72, .34, .59), "2ST-GCN 1F": (.68, .33, .52),
         "2ST-GCN 5F": (.74, .23, .61), "Causal TCN": (.80, .29, .68), "TN-FSM": (.73, .34, .56),
         "TN-FSM+JD": (.77, .23, .63), "TN-FSM+JD+SC": (.74, .36, .56)}


@pytest.mark.parametrize("name", PAPER)
def test_score_reproduces_the_published_table(name):
    file = DATA / "participants_results" / f"{name}.txt"
    if not file.exists():
        pytest.skip("run python -m gesture.download first")
    truth = read_annotations(DATA / "test_annotations_fixed.txt")
    m = shrec_score(truth, read_result_file(file))[0]
    assert np.allclose([m["dr"], m["fp"], m["ji"]], PAPER[name], atol=0.0101)


def probs(active, cls=7):
    p = np.full((len(active), 17), 0.0)
    p[:, cls] = active
    p[:, 0] = 1 - np.array(active)
    return p


def test_decoder_opens_names_and_closes():
    assert decode(probs([0] * 5 + [.9] * 20 + [0] * 5), commit=8) == [("LEFT", 5, 24, 12)]


def test_decoder_drops_short_bursts():
    assert decode(probs([0] * 5 + [.9] * 4 + [0] * 5), commit=8) == []


def test_perfect_and_double_detections():
    truth = {1: [("LEFT", 10, 30), ("OK", 50, 80)]}
    good = {1: [("LEFT", 10, 30, 15), ("OK", 50, 80, 60)]}
    m, _ = shrec_score(truth, good, classes=["LEFT", "OK"])
    assert (m["dr"], m["fp"], m["ji"]) == (1, 0, 1)
    twice = {1: good[1] + [("LEFT", 12, 30, 20)]}
    assert shrec_score(truth, twice, classes=["LEFT", "OK"])[0]["fp"] == 0.5


def test_trigger_score_counts_false_triggers():
    s = trigger_score({1: [("LEFT", 10, 30)]}, {1: [("LEFT", 10, 30, 15), ("LEFT", 90, 99, 95)]}, 2, ("LEFT",))
    assert s["hit"] == 1 and s["false"] == 1 and s["false_per_min"] == 0.5
