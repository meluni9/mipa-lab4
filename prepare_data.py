"""Завантаження й очищення даних з ЛР2 (users, events, subscriptions).

Логіка очищення та сама, що в ЛР2. Окремо будується таблиця user_metrics:
один рядок на користувача з сегментами та метриками воронки й повернення.
"""
from pathlib import Path

import pandas as pd

DATA_END = pd.Timestamp("2026-08-05 23:59:59")  # після цієї дати дані неповні (див. ЛР2)

COUNTRY_MAP = {"Україна": "UA", "Ukraine": "UA", "ua": "UA", "Poland": "PL", "Germany": "DE",
               "United States": "US", "USA": "US", "United Kingdom": "GB", "UK": "GB"}

# Короткий опис таблиць для LLM (семантичний шар: що означає кожна колонка)
DATA_DESCRIPTION = {
    "users": "Користувачі застосунку. registration_date - дата реєстрації, country - код країни, "
             "platform - iOS / Android / unknown, marketing_channel - канал залучення.",
    "events": "Події в застосунку. event_name: registration, open_app, view_content, start_trial, purchase, "
              "cancel_subscription. event_time - час події, event_date - дата, event_params - параметри "
              "(content_type=... для view_content, plan=... для start_trial / purchase).",
    "subscriptions": "Платні підписки. amount - сума в USD, plan_type - monthly / annual, start_date / end_date, "
                     "is_valid_amount - False для нульових і від'ємних сум (їх не враховувати у виручці).",
    "user_metrics": "Один рядок на користувача. cohort_month - місяць реєстрації (рядок 'YYYY-MM'), "
                    "сегменти country / platform / marketing_channel; started_trial, purchased - 0/1; "
                    "trial_to_purchase - 1/0 тільки для тих, хто стартував тріал (інакше пусто); "
                    "returned_d1_7 - 1/0, чи повертався користувач у дні 1-7 після реєстрації "
                    "(пусто, якщо 7 днів ще не минуло); content_views - кількість переглядів контенту; "
                    "revenue - сума валідних підписок, USD.",
}


def load_raw(data_dir="data"):
    d = Path(data_dir)
    return {name: pd.read_csv(d / f"{name}.csv") for name in ["users", "events", "subscriptions"]}


def clean(raw):
    users = raw["users"].drop_duplicates().copy()
    reg = users["registration_date"].astype(str)
    users["registration_date"] = (pd.to_datetime(reg, format="%Y-%m-%d", errors="coerce")
                                  .fillna(pd.to_datetime(reg, format="%d.%m.%Y", errors="coerce")))
    users["country"] = users["country"].replace(COUNTRY_MAP).fillna("unknown")
    users["platform"] = (users["platform"].str.strip().str.lower()
                         .map({"ios": "iOS", "android": "Android"}).fillna("unknown"))
    users["marketing_channel"] = users["marketing_channel"].str.strip().fillna("unknown")
    users = users[users["registration_date"] <= DATA_END].reset_index(drop=True)

    events = raw["events"].dropna(subset=["user_id"]).copy()
    events["user_id"] = events["user_id"].astype(int)
    events["event_name"] = events["event_name"].str.strip().str.lower().str.replace(" ", "_")
    events["event_time"] = pd.to_datetime(events["event_timestamp"], format="mixed")
    events = (events.drop(columns="event_timestamp").drop_duplicates()
              .query("event_time <= @DATA_END"))
    events = events[events["user_id"].isin(users["user_id"])].reset_index(drop=True)
    events["event_date"] = events["event_time"].dt.normalize()

    subs = raw["subscriptions"].drop_duplicates().copy()
    subs["amount"] = subs["amount"].astype(str).str.replace(",", ".").astype(float)
    subs["currency"] = subs["currency"].replace({"usd": "USD", "$": "USD"})
    subs["start_date"] = pd.to_datetime(subs["start_date"])
    subs["end_date"] = pd.to_datetime(subs["end_date"])
    subs["is_valid_amount"] = subs["amount"] > 0
    subs["is_valid_dates"] = subs["end_date"].isna() | (subs["end_date"] >= subs["start_date"])
    subs = subs[subs["user_id"].isin(users["user_id"]) & (subs["start_date"] <= DATA_END)].reset_index(drop=True)

    return {"users": users, "events": events, "subscriptions": subs}


def build_user_metrics(t):
    users, events, subs = t["users"], t["events"], t["subscriptions"]
    um = users[["user_id", "registration_date", "country", "platform", "marketing_channel"]].copy()
    um["cohort_month"] = um["registration_date"].dt.strftime("%Y-%m")

    has = lambda name: um["user_id"].isin(events.loc[events["event_name"] == name, "user_id"]).astype(int)
    um["started_trial"] = has("start_trial")
    um["purchased"] = has("purchase")
    um["trial_to_purchase"] = um["purchased"].where(um["started_trial"] == 1)

    ev = events.merge(um[["user_id", "registration_date"]], on="user_id")
    day = (ev["event_date"] - ev["registration_date"]).dt.days
    active = ev.loc[day.between(1, 7) & ev["event_name"].isin(["open_app", "view_content"]), "user_id"]
    um["returned_d1_7"] = um["user_id"].isin(active).astype(float)
    um.loc[um["registration_date"] > DATA_END.normalize() - pd.Timedelta(days=7), "returned_d1_7"] = None

    views = events[events["event_name"] == "view_content"].groupby("user_id").size()
    um["content_views"] = um["user_id"].map(views).fillna(0).astype(int)
    rev = subs[subs["is_valid_amount"]].groupby("user_id")["amount"].sum()
    um["revenue"] = um["user_id"].map(rev).fillna(0).round(2)
    return um


def load_all(data_dir="data"):
    t = clean(load_raw(data_dir))
    t["user_metrics"] = build_user_metrics(t)
    return t


if __name__ == "__main__":
    t = load_all()
    for k, v in t.items():
        print(k, v.shape)
