"""
AI-асистент аналітика: набір функцій, які рахують усе в pandas,
а LLM використовують тільки для тексту (інтерпретації, гіпотези, код, summary).

Функції:
    auto_eda(df, name, llm)                          - автоматичний EDA зі звітом
    suggest_hypotheses(df, segment_cols, metric_cols, llm) - гіпотези з посиланням на факти
    ask_data(question, tables, llm)                  - питання природною мовою -> pandas код -> результат
    explain_metric_drop(df, metric, date_col, period_a, period_b, dims, llm) - розклад зміни метрики по сегментах
    executive_summary(metrics, llm, context)         - короткий текст для стейкхолдера
    verify_numbers(llm_output, facts)                - перевірка, чи числа з відповіді LLM є в даних
"""

import ast
import json
import os
import re
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from prompts import (
    EDA_SYSTEM, HYPOTHESES_SYSTEM, ASK_DATA_SYSTEM,
    METRIC_DROP_SYSTEM, SUMMARY_SYSTEM,
)

# ---------------------------------------------------------------------------
# 1. Клієнт LLM
# ---------------------------------------------------------------------------

# Усі три провайдери мають OpenAI-сумісний API, тому вистачає однієї бібліотеки openai
PROVIDERS = {
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "env": "GEMINI_API_KEY", "model": "gemini-3.5-flash-lite"},
    "groq": {"base_url": "https://api.groq.com/openai/v1",
             "env": "GROQ_API_KEY", "model": "llama-3.3-70b-versatile"},
    "openai": {"base_url": None, "env": "OPENAI_API_KEY", "model": "gpt-4o-mini"},
}


class LLMError(Exception):
    pass


class LLM:
    """Обгортка над chat completions, яка завжди повертає dict (JSON)."""

    def __init__(self, provider="gemini", model=None, api_key=None, temperature=0.2, dry_run=False):
        if provider not in PROVIDERS:
            raise ValueError(f"Невідомий провайдер {provider}. Є: {list(PROVIDERS)}")
        cfg = PROVIDERS[provider]
        self.provider = provider
        self.model = model or os.getenv("LLM_MODEL") or cfg["model"]
        self.temperature = temperature
        self.dry_run = dry_run
        self.json_mode = True      # якщо провайдер не підтримує response_format, вимкнеться сам
        self.log = []              # історія викликів: промпт, сира відповідь, час
        self.client = None
        self.min_interval = 12     # секунд між запитами, щоб не впиратися в безкоштовний ліміт на хвилину
        self._last_call = 0.0
        if not dry_run:
            key = api_key or os.getenv(cfg["env"])
            if not key:
                raise LLMError(f"Не знайдено ключ. Додай {cfg['env']}=... у файл .env або передай api_key")
            from openai import OpenAI
            self.client = OpenAI(api_key=key, base_url=cfg["base_url"], timeout=120, max_retries=0)

    def _chat(self, messages):
        import openai
        kwargs = dict(model=self.model, messages=messages, temperature=self.temperature)
        if self.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        for attempt in range(5):
            wait = self.min_interval - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = t0 = time.time()
            try:
                resp = self.client.chat.completions.create(**kwargs)
                text = resp.choices[0].message.content or ""
                self.log.append({"messages": messages, "response": text, "seconds": round(time.time() - t0, 1)})
                return text
            except (openai.RateLimitError, openai.InternalServerError, openai.APITimeoutError, openai.APIConnectionError):
                # безкоштовний ліміт маленький, а сервер інколи відповідає 503, тому чекаємо і пробуємо ще
                time.sleep(30 * (attempt + 1))
            except openai.NotFoundError as e:
                raise LLMError(f"Модель {self.model} не знайдена. Вкажи іншу через LLM_MODEL у .env") from e
            except openai.BadRequestError as e:
                if self.json_mode and "response_format" in kwargs:
                    self.json_mode = False
                    kwargs.pop("response_format")
                    continue
                raise LLMError(f"Помилка запиту: {e}") from e
        raise LLMError("Перевищено ліміт запитів, спробуй пізніше")

    def ask_json(self, system, user, required_keys=(), retries=1):
        """Відправляє промпт і повертає dict. Якщо JSON битий або бракує ключів, просить модель виправити."""
        if self.dry_run:
            return {"_dry_run": True, "system": system, "user": user}
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        last_error = None
        for _ in range(retries + 1):
            raw = self._chat(messages)
            try:
                data = _clean(parse_json(raw))
                missing = [k for k in required_keys if k not in data]
                if missing:
                    raise ValueError(f"бракує ключів {missing}")
                return data
            except ValueError as e:
                last_error = e
                messages = messages + [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": f"Відповідь не пройшла перевірку: {e}. Поверни тільки валідний JSON за схемою, без тексту навколо."},
                ]
        raise LLMError(f"Модель не повернула валідний JSON: {last_error}")


def parse_json(text):
    """Дістає JSON з відповіді, навіть якщо модель обгорнула його в ```json ... ```."""
    if not text or not text.strip():
        raise ValueError("порожня відповідь")
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.S)
    try:
        data = json.loads(t)
    except json.JSONDecodeError:
        start, end = t.find("{"), t.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("у відповіді немає JSON")
        try:
            data = json.loads(t[start:end + 1])
        except json.JSONDecodeError as e:
            raise ValueError(f"битий JSON: {e}")
    if not isinstance(data, dict):
        raise ValueError("очікувався JSON-об'єкт")
    return data


def _clean(obj):
    """Прибирає довгі тире і нерозривні пробіли з тексту моделі (модель інколи ігнорує правило з промпту)."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, str):
        return obj.replace("\u2014", "-").replace("\u2013", "-").replace("\u00a0", " ").replace("\u202f", " ")
    return obj


def to_json(obj):
    """json.dumps, який не падає на numpy та pandas типах."""
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else round(float(o), 4)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, (pd.Timestamp, pd.Period)):
            return str(o)
        return str(o)
    return json.dumps(obj, ensure_ascii=False, default=default)


# ---------------------------------------------------------------------------
# 2. Перевірка чисел (власна функція)
# ---------------------------------------------------------------------------

NUM_RE = re.compile(r"(?<![\w.])[-+]?\d{1,3}(?:[  ]\d{3})+(?:[.,]\d+)?|(?<![\w.])[-+]?\d+(?:[.,]\d+)?")


def _numbers_in_text(text):
    out = []
    for m in NUM_RE.finditer(text):
        raw = m.group(0)
        val = float(raw.replace(" ", "").replace(" ", "").replace(",", "."))
        ctx = text[max(0, m.start() - 35): m.end() + 25].replace("\n", " ")
        out.append((val, raw, ctx))
    return out


def _collect_numbers(obj, acc):
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_numbers(v, acc)
    elif isinstance(obj, pd.DataFrame):
        _collect_numbers(obj.select_dtypes("number").to_numpy().ravel().tolist(), acc)
    elif isinstance(obj, (int, float, np.integer, np.floating)) and not isinstance(obj, bool):
        if not (isinstance(obj, float) and np.isnan(obj)):
            acc.append(float(obj))
    elif isinstance(obj, str):
        acc.extend(v for v, _, _ in _numbers_in_text(obj))
    return acc


def _strings_in(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not str(k).startswith("_"):
                yield from _strings_in(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings_in(v)
    elif isinstance(obj, str):
        yield obj


def verify_numbers(llm_output, facts, ignore_small=10):
    """
    Шукає всі числа в текстах відповіді LLM і перевіряє, чи є таке число (з точністю до округлення)
    серед фактів, які ми передали моделі. Те, чого немає, позначається як непідтверджене.
    Дрібні цілі числа (до 10) і роки пропускаємо, бо це зазвичай "3 гіпотези", "у 2 рази", "2026".
    """
    allowed = np.array(_collect_numbers(facts, []), dtype=float)
    rows = []
    for text in _strings_in(llm_output):
        for val, raw, ctx in _numbers_in_text(text):
            if (float(val).is_integer() and abs(val) <= ignore_small) or 1990 <= val <= 2100:
                continue
            ok = False
            if allowed.size:
                tol = np.maximum(np.abs(allowed) * 0.005, 0.051)   # різниця в межах округлення
                ok = bool(np.any(np.abs(allowed - val) <= tol) or np.any(np.abs(np.abs(allowed) - abs(val)) <= tol))
            rows.append({"number": raw, "verified": ok, "context": ctx})
    res = pd.DataFrame(rows, columns=["number", "verified", "context"])
    return res


# ---------------------------------------------------------------------------
# Результати
# ---------------------------------------------------------------------------

@dataclass
class Result:
    name: str
    facts: dict                      # те, що порахували в pandas і віддали моделі
    llm: dict                        # відповідь моделі (JSON)
    tables: dict = field(default_factory=dict)
    check: pd.DataFrame = None       # перевірка чисел
    warnings: list = field(default_factory=list)

    def unverified(self):
        if self.check is None or self.check.empty:
            return self.check
        return self.check[~self.check["verified"]]


# ---------------------------------------------------------------------------
# 3. auto_eda
# ---------------------------------------------------------------------------

def _looks_like_date(s):
    sample = s.dropna().astype(str).head(300)
    if sample.empty:
        return 0.0
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    has_digits = sample.str.contains(r"\d{2,4}[-./]\d{1,2}[-./]\d{1,4}").mean()
    return float(min(parsed.notna().mean(), has_digits))


def profile_column(s, today=None):
    today = today or pd.Timestamp.today().normalize()
    n = len(s)
    info = {
        "dtype": str(s.dtype),
        "missing": int(s.isna().sum()),
        "missing_pct": round(s.isna().mean() * 100, 2) if n else 0.0,
        "unique": int(s.nunique(dropna=True)),
        "examples": [str(v) for v in s.dropna().unique()[:3]],
    }
    nonnull = s.dropna()
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        info["kind"] = "number"
        if len(nonnull):
            q1, q3 = nonnull.quantile([0.25, 0.75])
            iqr = q3 - q1
            info.update({
                "min": nonnull.min(), "max": nonnull.max(), "mean": round(nonnull.mean(), 3),
                "median": nonnull.median(), "std": round(nonnull.std(), 3),
                "negative": int((nonnull < 0).sum()), "zeros": int((nonnull == 0).sum()),
                "outliers_iqr": int(((nonnull < q1 - 1.5 * iqr) | (nonnull > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0,
            })
        return info

    txt = nonnull.astype(str)
    if _looks_like_date(s) > 0.8:
        info["kind"] = "date"
        d = pd.to_datetime(txt, errors="coerce", format="mixed")
        patterns = txt.str.replace(r"\d", "D", regex=True).value_counts()   # 2026-01-05 -> DDDD-DD-DD
        info.update({
            "min": str(d.min()), "max": str(d.max()),
            "unparsed": int(d.isna().sum()),
            "formats": patterns.head(4).to_dict(),
            "future_dates": int((d > today).sum()),
        })
        return info

    # текст: числа як текст, варіанти написання, топ значень
    as_num = pd.to_numeric(txt.str.replace(",", ".", regex=False), errors="coerce")
    if len(txt) and as_num.notna().mean() > 0.9:
        info["kind"] = "number_as_text"
        info["with_comma"] = int(txt.str.contains(",").sum())
        info["min"], info["max"] = as_num.min(), as_num.max()
        info["negative"] = int((as_num < 0).sum())
        return info
    info["kind"] = "category" if info["unique"] <= 50 else "text"
    norm = txt.str.strip().str.lower()
    if norm.nunique() < txt.nunique():
        groups = txt.groupby(norm).unique()
        groups = groups[groups.apply(len) > 1]
        info["spelling_variants"] = {k: list(v)[:5] for k, v in groups.head(6).items()}
    vc = txt.value_counts()
    if info["unique"] <= 25:
        info["all_values"] = vc.to_dict()        # щоб модель бачила "UA", "Ukraine", "Україна" поруч
    else:
        info["top"] = vc.head(6).to_dict()
    nulls_as_text = txt.str.strip().str.lower().isin(["null", "none", "nan", "n/a", ""]).sum()
    if nulls_as_text:
        info["null_as_text"] = int(nulls_as_text)
    return info


def profile_table(df, name="table"):
    cols = {c: profile_column(df[c]) for c in df.columns}
    id_cols = [c for c in df.columns if c.lower().endswith("id")]
    return {
        "table": name,
        "rows": len(df),
        "columns": len(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_ids": {c: int(df[c].dropna().duplicated().sum()) for c in id_cols},
        "columns_profile": cols,
    }


def auto_eda(df, name, llm, plot=False):
    if df is None or df.empty:
        raise ValueError("Таблиця порожня, аналізувати нічого")
    prof = profile_table(df, name)
    if plot:
        plot_distributions(df)
    answer = llm.ask_json(EDA_SYSTEM, "Профіль таблиці (JSON):\n" + to_json(prof),
                          required_keys=["overview", "issues", "next_steps"])
    warnings = []
    if not answer.get("_dry_run"):
        # колонки, яких немає в таблиці, вважаємо вигадкою моделі
        ok = []
        for issue in answer.get("issues", []):
            col = issue.get("column")
            if col in df.columns or col == "_table":
                ok.append(issue)
            else:
                warnings.append(f"Модель згадала колонку, якої немає: {col}")
        answer["issues"] = ok
    summary = pd.DataFrame([{"column": c, **{k: v for k, v in p.items() if k in ("kind", "dtype", "missing_pct", "unique")}}
                            for c, p in prof["columns_profile"].items()])
    check = None if answer.get("_dry_run") else verify_numbers(answer, prof)
    return Result("auto_eda", prof, answer, {"columns": summary}, check, warnings)


def plot_distributions(df, max_cols=6):
    import matplotlib.pyplot as plt
    num = [c for c in df.select_dtypes("number").columns if not c.lower().endswith("id")][:max_cols // 2]
    cat = [c for c in df.select_dtypes(exclude="number").columns
           if df[c].nunique() <= 30 and not c.lower().endswith("id")][:max_cols - len(num)]
    cols = num + cat
    if not cols:
        return
    fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 3))
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, cols):
        if c in num:
            df[c].dropna().plot.hist(bins=30, ax=ax)
        else:
            df[c].astype(str).value_counts().head(10).plot.barh(ax=ax)
        ax.set_title(c)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# 4. suggest_hypotheses
# ---------------------------------------------------------------------------

def build_facts(df, segment_cols, metric_cols, time_col=None, min_size=30, top=25):
    """Рахує порівняння сегментів з середнім і динаміку в часі. Кожен факт має id, щоб модель могла на нього послатися."""
    facts = []
    for m in metric_cols:
        x = df[m].astype(float)
        overall = x.mean()
        is_rate = set(x.dropna().unique()) <= {0.0, 1.0}
        scale = 100 if is_rate else 1
        unit = "%" if is_rate else ""
        facts.append({"type": "overall", "metric": m, "value": round(overall * scale, 2), "unit": unit, "n": int(x.notna().sum())})
        for seg in segment_cols:
            g = df.groupby(seg, observed=True)[m].agg(["mean", "count", "std"])
            g = g[g["count"] >= min_size]
            for val, row in g.iterrows():
                if is_rate:
                    se = np.sqrt(max(overall * (1 - overall), 1e-9) / row["count"])
                else:
                    se = (x.std() or 1e-9) / np.sqrt(row["count"])
                z = (row["mean"] - overall) / se
                facts.append({
                    "type": "segment", "metric": m, "segment_col": seg, "segment": str(val),
                    "value": round(row["mean"] * scale, 2), "overall": round(overall * scale, 2), "unit": unit,
                    "ratio_to_overall": round(row["mean"] / overall, 2) if overall else None,
                    "n": int(row["count"]), "z": round(float(z), 1),
                })
        if time_col:
            t = df.groupby(time_col, observed=True)[m].agg(["mean", "count"])
            t = t[t["count"] >= min_size]
            if len(t) >= 2:
                vals = (t["mean"] * scale).round(2)
                jumps = vals.diff().abs()
                k = jumps.idxmax()
                facts.append({
                    "type": "trend", "metric": m, "unit": unit,
                    "by_period": {str(p): v for p, v in vals.items()},
                    "biggest_change_at": str(k), "biggest_change": round(float(vals.diff()[k]), 2),
                })
        # як змінилась метрика в кожному сегменті до і після найбільшого стрибка загального тренду
        if time_col and len(t) >= 2:
            split = k
            before = df[df[time_col] < split]
            after = df[df[time_col] >= split]
            ob, oa = before[m].mean(), after[m].mean()
            for seg in segment_cols:
                gb = before.groupby(seg, observed=True)[m].agg(["mean", "count"])
                ga = after.groupby(seg, observed=True)[m].agg(["mean", "count"])
                g = gb.join(ga, lsuffix="_before", rsuffix="_after", how="inner")
                g = g[(g["count_before"] >= min_size) & (g["count_after"] >= min_size)]
                for val, row in g.iterrows():
                    rel_all = (oa / ob) if ob else np.nan
                    facts.append({
                        "type": "segment_change", "metric": m, "segment_col": seg, "segment": str(val),
                        "split_period": str(split), "unit": unit,
                        "before": round(row["mean_before"] * scale, 2), "after": round(row["mean_after"] * scale, 2),
                        "overall_before": round(ob * scale, 2), "overall_after": round(oa * scale, 2),
                        "n_before": int(row["count_before"]), "n_after": int(row["count_after"]),
                        # наскільки "після" відрізняється від очікуваного, якби сегмент змінився як усі; множимо на sqrt(n), щоб шум малих сегментів не вилазив нагору
                        "_gap": abs(row["mean_after"] - row["mean_before"] * rel_all) / (x.std() or 1) * np.sqrt(row["count_after"]) if pd.notna(rel_all) else 0,
                    })
    # частка сегментів у часі (зміна складу аудиторії)
    if time_col:
        periods = sorted(df[time_col].dropna().unique())
        if len(periods) >= 2:
            first, last = periods[0], periods[-1]
            for seg in segment_cols:
                sh = pd.crosstab(df[seg], df[time_col], normalize="columns") * 100
                if first in sh and last in sh:
                    diff = (sh[last] - sh[first]).round(1)
                    for val in diff.abs().sort_values(ascending=False).head(2).index:
                        facts.append({"type": "mix_shift", "segment_col": seg, "segment": str(val),
                                      "share_first_%": round(sh.loc[val, first], 1), "share_last_%": round(sh.loc[val, last], 1),
                                      "first_period": str(first), "last_period": str(last)})
    seg_facts = sorted([f for f in facts if f["type"] == "segment"], key=lambda f: -abs(f["z"]))[:top]
    # з segment_change беремо ті, де сегмент поводиться найбільш не так, як загальна метрика
    chg = []
    for m in metric_cols:     # по 3 найпомітніші сегменти на кожну метрику
        chg += sorted([f for f in facts if f["type"] == "segment_change" and f["metric"] == m], key=lambda f: -f["_gap"])[:3]
    for f in chg:
        f.pop("_gap")
    other = [f for f in facts if f["type"] not in ("segment", "segment_change")]
    facts = other + chg + seg_facts
    for i, f in enumerate(facts, 1):
        f["id"] = f"F{i}"
    return facts


def suggest_hypotheses(df, segment_cols, metric_cols, llm, time_col=None, n=7, context=""):
    if df is None or df.empty:
        raise ValueError("Таблиця порожня")
    missing = [c for c in list(segment_cols) + list(metric_cols) + ([time_col] if time_col else []) if c not in df.columns]
    if missing:
        raise ValueError(f"Немає колонок: {missing}")
    facts = build_facts(df, segment_cols, metric_cols, time_col)
    user = (f"Контекст продукту: {context or 'немає'}\n"
            f"Скільки гіпотез потрібно: {n}\n"
            f"Факти (JSON):\n{to_json(facts)}")
    answer = llm.ask_json(HYPOTHESES_SYSTEM, user, required_keys=["hypotheses"])
    if answer.get("_dry_run"):
        return Result("suggest_hypotheses", {"facts": facts}, answer)
    by_id = {f["id"]: f for f in facts}
    rows, warnings = [], []
    for h in answer.get("hypotheses", []):
        ids = [i for i in h.get("fact_ids", []) if i in by_id]
        bad = [i for i in h.get("fact_ids", []) if i not in by_id]
        if bad:
            warnings.append(f"Гіпотеза '{h.get('title')}' посилається на неіснуючі факти {bad}")
        if not ids:
            warnings.append(f"Гіпотезу '{h.get('title')}' відкинуто: немає підтвердження фактами")
            continue
        rows.append({
            "priority": h.get("priority"), "hypothesis": h.get("title"),
            "evidence (з pandas)": "; ".join(fact_to_text(by_id[i]) for i in ids),
            "how_to_check": h.get("how_to_check"), "fact_ids": ids,
        })
    table = pd.DataFrame(rows)
    check = verify_numbers(answer, facts)
    return Result("suggest_hypotheses", {"facts": facts}, answer, {"hypotheses": table, "facts": pd.DataFrame(facts)}, check, warnings)


def fact_to_text(f):
    if f["type"] == "segment":
        return f"{f['id']}: {f['metric']} у {f['segment_col']}={f['segment']} {f['value']}{f['unit']} проти {f['overall']}{f['unit']} загалом (n={f['n']})"
    if f["type"] == "overall":
        return f"{f['id']}: {f['metric']} загалом {f['value']}{f['unit']}"
    if f["type"] == "trend":
        return f"{f['id']}: {f['metric']} по періодах {f['by_period']}"
    if f["type"] == "segment_change":
        return (f"{f['id']}: {f['metric']} у {f['segment_col']}={f['segment']} до {f['split_period']}: {f['before']}{f['unit']}, "
                f"після: {f['after']}{f['unit']} (загалом {f['overall_before']}{f['unit']} -> {f['overall_after']}{f['unit']})")
    if f["type"] == "mix_shift":
        return f"{f['id']}: частка {f['segment_col']}={f['segment']} {f['share_first_%']}% -> {f['share_last_%']}%"
    return f["id"]


# ---------------------------------------------------------------------------
# 5. ask_data: питання природною мовою -> pandas
# ---------------------------------------------------------------------------

BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "os", "sys", "subprocess", "shutil",
                "globals", "locals", "vars", "getattr", "setattr", "delattr", "input", "breakpoint", "exit", "quit"}
BANNED_ATTRS = {"system", "remove", "unlink", "rmtree", "popen", "eval", "pipe"}
ALLOWED_TO = {"to_frame", "to_dict", "to_list", "to_numpy", "to_period", "to_datetime", "to_timestamp",
              "to_timedelta", "to_numeric", "to_string", "to_records"}
SAFE_BUILTINS = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
                 for k in ["len", "range", "min", "max", "sum", "round", "abs", "sorted", "list", "dict", "set",
                           "tuple", "str", "int", "float", "bool", "enumerate", "zip", "any", "all", "isinstance"]}


def check_code(code):
    """Проста перевірка безпеки згенерованого коду через AST. Повертає список проблем."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"синтаксична помилка: {e}"]
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            problems.append("імпорти заборонені")
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            problems.append(f"заборонене ім'я {node.id}")
        elif isinstance(node, ast.Attribute):
            at = node.attr
            if (at in BANNED_ATTRS or at.startswith("__") or at.startswith("read_")
                    or (at.startswith("to_") and at not in ALLOWED_TO)):
                problems.append(f"заборонений метод {at}")   # запис/читання файлів і службові атрибути
    return sorted(set(problems))


def schema_text(tables, n_rows=3):
    parts = []
    for name, df in tables.items():
        cols = ", ".join(f"{c} ({t})" for c, t in df.dtypes.astype(str).items())
        sample = df.head(n_rows).to_dict(orient="records")
        parts.append(f"Таблиця {name}: {len(df)} рядків\nКолонки: {cols}\nПриклад рядків: {to_json(sample)}")
    return "\n\n".join(parts)


@dataclass
class AskResult:
    question: str
    can_answer: bool
    code: str
    explanation: str
    result: object = None
    error: str = None
    attempts: int = 0


def run_code(code, tables):
    env = {"pd": pd, "np": np, **{k: v.copy() for k, v in tables.items()}}
    exec(compile(code, "<llm_code>", "exec"), {"__builtins__": SAFE_BUILTINS}, env)
    if "result" not in env:
        raise ValueError("код не створив змінну result")
    return env["result"]


def ask_data(question, tables, llm, max_fix=1):
    if not question or not question.strip():
        raise ValueError("Порожнє питання")
    user = f"{schema_text(tables)}\n\nПитання аналітика: {question}"
    answer = llm.ask_json(ASK_DATA_SYSTEM, user, required_keys=["can_answer"])
    if answer.get("_dry_run"):
        return AskResult(question, True, "", "dry run")
    res = AskResult(question, bool(answer.get("can_answer")), answer.get("code", ""), answer.get("explanation", ""))
    if not res.can_answer:
        res.error = answer.get("reason", "модель відмовилась відповідати")
        return res
    for attempt in range(max_fix + 1):
        res.attempts = attempt + 1
        problems = check_code(res.code)
        try:
            if problems:
                raise PermissionError("; ".join(problems))
            res.result = run_code(res.code, tables)
            res.error = None
            return res
        except PermissionError as e:
            res.error = f"Код заблоковано: {e}"
            return res                       # небезпечний код не виправляємо, просто не виконуємо
        except Exception as e:
            res.error = f"{type(e).__name__}: {e}"
            if attempt == max_fix:
                return res
            fix = llm.ask_json(ASK_DATA_SYSTEM,
                               f"{user}\n\nТвій попередній код:\n{res.code}\n\nВпав з помилкою: {res.error}\nВиправ код.",
                               required_keys=["can_answer"])
            res.code = fix.get("code", res.code)
            res.explanation = fix.get("explanation", res.explanation)
    return res


def show_ask(res):
    """Гарний вивід для ноутбука: питання, код, результат."""
    from IPython.display import display, Markdown
    md = f"**Питання:** {res.question}\n\n"
    if res.code:
        md += f"**Згенерований код** (спроб: {res.attempts}):\n```python\n{res.code}\n```\n"
    if res.explanation:
        md += f"**Пояснення моделі:** {res.explanation}\n\n"
    if res.error:
        md += f"**Помилка / відмова:** {res.error}\n"
    display(Markdown(md))
    if res.result is not None:
        display(res.result)


# ---------------------------------------------------------------------------
# 6. explain_metric_drop
# ---------------------------------------------------------------------------

def _in_period(dates, period):
    if isinstance(period, str):                      # '2026-06' = весь місяць
        p = pd.Period(period, "M")
        return (dates >= p.start_time) & (dates <= p.end_time)
    start, end = pd.Timestamp(period[0]), pd.Timestamp(period[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    return (dates >= start) & (dates <= end)


def decompose(a, b, metric, dim, min_size=20):
    """
    Розклад зміни середнього по сегментах:
    внесок сегмента = w_b*r_b - w_a*r_a = w_a*(r_b - r_a) [зміна самої метрики] + (w_b - w_a)*r_b [зміна частки сегмента]
    Сума внесків по всіх сегментах точно дорівнює загальній зміні.
    """
    ga = a.groupby(dim, observed=True)[metric].agg(n_a="count", r_a="mean")
    gb = b.groupby(dim, observed=True)[metric].agg(n_b="count", r_b="mean")
    t = ga.join(gb, how="outer")
    t[["n_a", "n_b"]] = t[["n_a", "n_b"]].fillna(0).astype(int)
    t["w_a"] = t["n_a"] / t["n_a"].sum()
    t["w_b"] = t["n_b"] / t["n_b"].sum()
    ra, rb = t["r_a"].fillna(0), t["r_b"].fillna(0)
    t["rate_effect"] = np.where(t["n_a"] > 0, t["w_a"] * (rb - ra), 0.0)
    t["mix_effect"] = (t["w_b"] - t["w_a"]) * rb
    t["contribution"] = t["rate_effect"] + t["mix_effect"]
    t["small_sample"] = (t["n_a"] < min_size) | (t["n_b"] < min_size)
    t = t.reset_index().rename(columns={dim: "segment"})
    t.insert(0, "dimension", dim)
    return t


def explain_metric_drop(df, metric, date_col, period_a, period_b, dims, llm, context=""):
    for c in [metric, date_col, *dims]:
        if c not in df.columns:
            raise ValueError(f"Колонки {c} немає в таблиці")
    dates = pd.to_datetime(df[date_col])
    a, b = df[_in_period(dates, period_a)], df[_in_period(dates, period_b)]
    if a.empty or b.empty:
        raise ValueError(f"В одному з періодів немає даних: A={len(a)} рядків, B={len(b)} рядків")
    is_rate = set(df[metric].dropna().unique()) <= {0, 1, True, False}
    scale = 100 if is_rate else 1
    ra, rb = a[metric].mean(), b[metric].mean()
    total = rb - ra
    tables = pd.concat([decompose(a, b, metric, d) for d in dims], ignore_index=True)
    tables["share_of_change_%"] = (tables["contribution"] / total * 100).round(1) if total else np.nan
    for c in ["r_a", "r_b", "rate_effect", "mix_effect", "contribution"]:
        tables[c] = (tables[c] * scale).round(2)
    tables[["w_a", "w_b"]] = (tables[["w_a", "w_b"]] * 100).round(1)

    # чи падіння широке (впали майже всі великі сегменти) чи точкове
    big = tables[~tables["small_sample"]]
    breadth = (big.assign(fell=big["r_b"] < big["r_a"]).groupby("dimension")["fell"].mean() * 100).round(0)

    top = tables.reindex(tables["contribution"].abs().sort_values(ascending=False).index).head(8)
    facts = {
        "metric": metric, "unit": "%" if is_rate else "",
        "period_a": str(period_a), "period_b": str(period_b),
        "value_a": round(ra * scale, 2), "value_b": round(rb * scale, 2),
        "change": round(total * scale, 2), "n_a": len(a), "n_b": len(b),
        "share_of_segments_that_fell_%": breadth.to_dict(),
        "top_segments": top[["dimension", "segment", "n_a", "n_b", "w_a", "w_b", "r_a", "r_b",
                             "rate_effect", "mix_effect", "contribution", "share_of_change_%", "small_sample"]].to_dict(orient="records"),
    }
    user = f"Контекст: {context or 'немає'}\nРозрахунки (JSON):\n{to_json(facts)}"
    answer = llm.ask_json(METRIC_DROP_SYSTEM, user, required_keys=["headline", "drivers", "hypotheses"])
    warnings = []
    if not answer.get("_dry_run"):
        known = {(r["dimension"], str(r["segment"])) for r in facts["top_segments"]}
        for d in answer.get("drivers", []):
            if (d.get("dimension"), str(d.get("segment"))) not in known:
                warnings.append(f"Драйвер {d.get('dimension')}={d.get('segment')} не входить у топ сегментів з розрахунку")
    check = None if answer.get("_dry_run") else verify_numbers(answer, facts)
    return Result("explain_metric_drop", facts, answer, {"decomposition": tables, "top": top}, check, warnings)


# ---------------------------------------------------------------------------
# 7. executive_summary
# ---------------------------------------------------------------------------

def executive_summary(metrics, llm, context=""):
    if not metrics:
        raise ValueError("Немає метрик для summary")
    user = f"Контекст: {context or 'немає'}\nМетрики (JSON):\n{to_json(metrics)}"
    answer = llm.ask_json(SUMMARY_SYSTEM, user, required_keys=["title", "what_happened", "why_it_matters", "next_steps"])
    check = None if answer.get("_dry_run") else verify_numbers(answer, metrics)
    return Result("executive_summary", metrics, answer, {}, check)


def summary_markdown(res):
    a = res.llm
    lines = [f"### {a.get('title', '')}", "", "**Що сталось**"]
    lines += [f"- {x}" for x in a.get("what_happened", [])]
    lines += ["", f"**Чому це важливо.** {a.get('why_it_matters', '')}", "", "**Що робити далі**"]
    lines += [f"{i}. {x}" for i, x in enumerate(a.get("next_steps", []), 1)]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 8. Вивід у ноутбуці
# ---------------------------------------------------------------------------

def display_result(res):
    """Показує результат будь-якої функції: текст моделі, таблиці з pandas, попередження і перевірку чисел."""
    from IPython.display import display, Markdown
    a = res.llm
    if a.get("_dry_run"):
        display(Markdown("**dry run**, запит до моделі не відправлявся. Промпт:\n```\n" + a["user"][:3000] + "\n```"))
        return
    md = []
    if res.name == "auto_eda":
        md += [f"### EDA: {res.facts['table']}", a.get("overview", ""), "", "**Проблеми з даними:**"]
        md += [f"- [{i.get('severity')}] **{i.get('column')}**: {i.get('problem')} ({i.get('evidence')}). Що робити: {i.get('fix')}"
               for i in a.get("issues", [])]
        if a.get("distribution_notes"):
            md += ["", "**Розподіли:**"] + [f"- **{d.get('column')}**: {d.get('note')}" for d in a["distribution_notes"]]
        md += ["", "**Наступні кроки:**"] + [f"- {x}" for x in a.get("next_steps", [])]
    elif res.name == "suggest_hypotheses":
        md += ["### Гіпотези"]
        for i, h in enumerate(a.get("hypotheses", []), 1):
            md += [f"{i}. **{h.get('title')}** ({h.get('priority')}, факти {', '.join(h.get('fact_ids', []))})",
                   f"   Чому: {h.get('reasoning')}", f"   Як перевірити: {h.get('how_to_check')}"]
    elif res.name == "explain_metric_drop":
        f = res.facts
        md += [f"### {a.get('headline')}",
               f"*{f['metric']}: {f['value_a']}{f['unit']} ({f['period_a']}) -> {f['value_b']}{f['unit']} ({f['period_b']}), зміна {f['change']}*",
               "", a.get("summary", ""), "", "**Головні драйвери:**"]
        md += [f"- **{d.get('dimension')} = {d.get('segment')}** ({d.get('effect')}): {d.get('comment')}" for d in a.get("drivers", [])]
        md += ["", "**Гіпотези причин:**"]
        md += [f"- {h.get('cause')}. {h.get('why')} Перевірити: {h.get('how_to_check')}" for h in a.get("hypotheses", [])]
        if a.get("caveats"):
            md += ["", "**Обережно:** " + " ".join(a["caveats"])]
    elif res.name == "executive_summary":
        md += [summary_markdown(res)]
    display(Markdown("\n".join(md)))
    if res.warnings:
        display(Markdown("**Попередження перевірки:**\n" + "\n".join(f"- {w}" for w in res.warnings)))
    if res.check is not None and not res.check.empty:
        n_bad = int((~res.check["verified"]).sum())
        display(Markdown(f"**Перевірка чисел:** {len(res.check)} чисел у відповіді, непідтверджених: {n_bad}"))
        if n_bad:
            display(res.unverified())
