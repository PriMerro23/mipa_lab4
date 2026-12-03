"""
Тести без API-ключа: замість моделі FakeLLM, яка повертає заготовлені JSON.
Перевіряють "обв'язку" навколо LLM: парсинг, безпеку коду, розклад метрики, перевірку чисел.
Запуск: python tests/test_offline.py
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.chdir(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

import ai_assistant as A
from prepare_data import load_all


class FakeLLM:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def ask_json(self, system, user, required_keys=(), retries=1):
        self.calls.append(user)
        return self.answers.pop(0)


def test_parse_json():
    assert A.parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert A.parse_json('Ось відповідь: {"a": 2} дякую') == {"a": 2}
    for bad in ["", "просто текст", "[1, 2]"]:
        try:
            A.parse_json(bad)
            raise AssertionError("мало впасти")
        except ValueError:
            pass


def test_check_code():
    assert A.check_code("result = users.groupby('country').size()") == []
    assert A.check_code("import os") != []
    assert A.check_code("users.to_csv('x.csv')") != []
    assert A.check_code("result = open('a').read()") != []
    assert A.check_code("result = users.__class__") != []


def test_ask_data(D):
    tables = {"users": D["users"], "events": D["events"]}
    ok = FakeLLM([{"can_answer": True, "code": "result = users['country'].value_counts().head(3)", "explanation": "топ країн"}])
    r = A.ask_data("топ-3 країни", tables, ok)
    assert r.error is None and len(r.result) == 3
    # код з помилкою -> модель виправляє з другої спроби
    fix = FakeLLM([{"can_answer": True, "code": "result = users['no_such_col'].sum()"},
                   {"can_answer": True, "code": "result = len(users)"}])
    r = A.ask_data("скільки користувачів", tables, fix)
    assert r.result == len(D["users"]) and r.attempts == 2
    # небезпечний код не виконується
    bad = FakeLLM([{"can_answer": True, "code": "import os\nos.remove('data/users.csv')\nresult = 1"}])
    r = A.ask_data("видали файл", tables, bad)
    assert r.result is None and "заблоковано" in r.error
    # відмова
    no = FakeLLM([{"can_answer": False, "reason": "у даних немає погоди"}])
    r = A.ask_data("яка завтра погода?", tables, no)
    assert not r.can_answer and r.result is None


def test_decompose_sums_to_total(D):
    f = D["user_features"]
    f = f[f["mature_conv"]]
    dates = pd.to_datetime(f["cohort_date"])
    a = f[A._in_period(dates, "2026-05")]
    b = f[A._in_period(dates, "2026-06")]
    total = b["purchased"].mean() - a["purchased"].mean()
    for dim in ["platform", "marketing_channel", "country"]:
        t = A.decompose(a, b, "purchased", dim)
        assert abs(t["contribution"].sum() - total) < 1e-9, dim


def test_verify_numbers():
    facts = {"value_a": 13.41, "value_b": 2.89, "n": 1153}
    answer = {"summary": "Конверсія впала з 13.4% до 2,9% (n=1153), тобто на 78%."}
    chk = A.verify_numbers(answer, facts)
    got = dict(zip(chk["number"], chk["verified"]))
    assert got["13.4"] and got["2,9"] and got["1153"] and not got["78"]


def test_edge_cases(D):
    llm = FakeLLM([])
    for call in [lambda: A.auto_eda(pd.DataFrame(), "empty", llm),
                 lambda: A.suggest_hypotheses(D["user_features"], ["no_col"], ["purchased"], llm),
                 lambda: A.explain_metric_drop(D["user_features"], "revenue", "cohort_date", "2026-05", "2026-06", ["platform"], llm),
                 lambda: A.explain_metric_drop(D["user_features"], "purchased", "cohort_date", "2025-01", "2026-06", ["platform"], llm),
                 lambda: A.ask_data("   ", {"users": D["users"]}, llm),
                 lambda: A.executive_summary({}, llm)]:
        try:
            call()
            raise AssertionError("мало бути ValueError")
        except ValueError:
            pass
    assert llm.calls == []          # на погані входи ми навіть не витрачаємо запит до API


if __name__ == "__main__":
    D = load_all("data")
    test_parse_json()
    test_check_code()
    test_ask_data(D)
    test_decompose_sums_to_total(D)
    test_verify_numbers()
    test_edge_cases(D)
    print("Усі офлайн-тести пройшли")
