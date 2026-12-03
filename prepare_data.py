"""
Підготовка даних з ЛР2 (freemium-застосунок)
Логіка та сама, що в ЛР2, тут вона просто зібрана у функції.
"""

import numpy as np
import pandas as pd

DATA_END = pd.Timestamp("2026-08-05")   # після цієї дати в логах тільки поодинокі помилкові події

COUNTRY_MAP = {"україна": "UA", "ukraine": "UA", "ua": "UA", "poland": "PL", "germany": "DE",
               "united states": "US", "usa": "US", "united kingdom": "GB", "uk": "GB"}


def load_raw(folder="data"):
    users = pd.read_csv(f"{folder}/users.csv")
    events = pd.read_csv(f"{folder}/events.csv")
    subs = pd.read_csv(f"{folder}/subscriptions.csv")
    return users, events, subs


def clean_users(users):
    u = users.drop_duplicates().copy()
    iso = u["registration_date"].str.match(r"^\d{4}-\d{2}-\d{2}$")
    u["reg_date"] = pd.to_datetime(u["registration_date"].where(iso), format="%Y-%m-%d").fillna(
        pd.to_datetime(u["registration_date"].where(~iso), format="%d.%m.%Y"))
    u.loc[u["reg_date"] > DATA_END, "reg_date"] = pd.NaT
    c = u["country"].str.strip().str.lower()
    u["country"] = c.map(COUNTRY_MAP).fillna(c.str.upper()).fillna("unknown")
    u["platform"] = u["platform"].str.strip().str.lower().map({"ios": "iOS", "android": "Android"}).fillna("unknown")
    u["marketing_channel"] = u["marketing_channel"].str.strip().fillna("unknown")
    return u.drop(columns="registration_date")


def clean_events(events, users):
    e = events.drop_duplicates().dropna(subset=["user_id"]).copy()
    e["user_id"] = e["user_id"].astype(int)
    e["event_name"] = e["event_name"].str.strip().str.lower().str.replace(" ", "_")
    e["event_time"] = pd.to_datetime(e["event_timestamp"].str.replace("/", "-"), format="mixed")
    e = e[e["user_id"].isin(users["user_id"]) & (e["event_time"] < DATA_END + pd.Timedelta(days=1))]
    p = e["event_params"].fillna("")
    e["content_type"] = p.str.extract(r"content_type=(\w+)")[0]
    e["plan"] = p.str.extract(r"plan=(\w+)")[0]
    e["amount"] = p.str.extract(r"amount=([\d.]+)")[0].astype(float)
    return e.drop(columns=["event_timestamp", "event_params"]).reset_index(drop=True)


def clean_subs(subs, users):
    s = subs.drop_duplicates().drop_duplicates(subset="subscription_id").copy()
    s["amount"] = pd.to_numeric(s["amount"].astype(str).str.replace(",", ".")).abs()
    s["currency"] = s["currency"].str.upper().replace({"$": "USD"})
    s["start_date"] = pd.to_datetime(s["start_date"])
    s["end_date"] = pd.to_datetime(s["end_date"], errors="coerce")
    s.loc[s["end_date"] < s["start_date"], "end_date"] = pd.NaT
    return s[(s["start_date"] <= DATA_END) & s["user_id"].isin(users["user_id"])].reset_index(drop=True)


def user_features(users, events):
    """Один рядок на користувача: сегменти + бінарні метрики, які потрібні для гіпотез і розкладу падіння."""
    act = events[events["event_name"].isin(["open_app", "view_content"])].copy()
    first = events.groupby("user_id")["event_time"].min().dt.normalize().rename("cohort_date")
    u = users.merge(first, on="user_id", how="left")
    u["cohort_date"] = u["cohort_date"].fillna(u["reg_date"])
    act = act.merge(u[["user_id", "cohort_date"]], on="user_id")
    act["day"] = (act["event_time"].dt.normalize() - act["cohort_date"]).dt.days

    w1 = act.loc[act["day"].between(7, 13), "user_id"].unique()
    views14 = act[(act["day"] < 14) & (act["event_name"] == "view_content")].groupby("user_id").size()
    trial = events.loc[events["event_name"] == "start_trial", "user_id"].unique()
    buy = events.loc[events["event_name"] == "purchase", "user_id"].unique()

    u["retained_w1"] = u["user_id"].isin(w1).astype(int)
    u["started_trial"] = u["user_id"].isin(trial).astype(int)
    u["purchased"] = u["user_id"].isin(buy).astype(int)
    u["views_14d"] = u["user_id"].map(views14).fillna(0).astype(int)
    u["cohort_month"] = u["cohort_date"].dt.to_period("M").astype(str)
    # зрілість: чи встиг користувач пройти шлях до кінця даних
    days_obs = (DATA_END - u["cohort_date"]).dt.days + 1
    u["mature_w1"] = days_obs >= 14            # тиждень 1 (дні 7-13) спостерігався повністю
    u["mature_conv"] = days_obs >= 25          # trial до 15 дня + покупка через 6-9 днів
    return u


def load_all(folder="data"):
    users_raw, events_raw, subs_raw = load_raw(folder)
    users = clean_users(users_raw)
    events = clean_events(events_raw, users)
    subs = clean_subs(subs_raw, users)
    feats = user_features(users, events)
    return {"users_raw": users_raw, "events_raw": events_raw, "subs_raw": subs_raw,
            "users": users, "events": events, "subscriptions": subs, "user_features": feats}
