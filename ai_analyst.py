"""AI-асистент продуктового аналітика.

Принцип: усі числа рахує pandas, LLM отримує вже пораховані дані у JSON
і повертає структурований JSON з інтерпретацією. Кожне число в тексті LLM
перевіряється програмно (verify_numbers).

Функції:
    auto_eda(df, name)                    - автоматичний EDA зі звітом про якість даних
    suggest_hypotheses(user_df, dims, metrics) - гіпотези, обґрунтовані фактами з даних
    ask(question, tables)                 - питання природною мовою -> pandas-код -> результат
    explain_change(user_df, metric, ...)  - пояснення зміни метрики через розклад по сегментах
    executive_summary(metrics, context)   - короткий текст для стейкхолдера
    verify_numbers(text, source)          - перевірка, що числа в тексті є у вхідних даних
"""
import ast
import builtins
import json
import os
import re
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

import prompts as P

# ---------------------------------------------------------------------------- LLM


def _load_env(path=".env"):
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class LLM:
    """Обгортка над LLM API. Бекенд: gemini (за замовчуванням), groq або ollama (локально, без ключа)."""

    def __init__(self, backend=None, model=None, temperature=0.2):
        _load_env()
        self.backend = backend or os.getenv("LLM_BACKEND", "gemini")
        self.temperature = temperature
        self.log = []  # історія викликів: промпт, відповідь, час
        if self.backend == "gemini":
            from google import genai
            key = os.getenv("GEMINI_API_KEY")
            if not key:
                raise RuntimeError("Немає GEMINI_API_KEY. Створіть файл .env за зразком .env.example")
            self.client = genai.Client(api_key=key)
            self.model = model or os.getenv("GEMINI_MODEL", "gemini-flash-latest")
            self._fallbacks = None  # запасні моделі, якщо поточна недоступна
        elif self.backend == "groq":  # OpenAI-сумісний API, безкоштовний рівень без картки
            self.key = os.getenv("GROQ_API_KEY")
            if not self.key:
                raise RuntimeError("Немає GROQ_API_KEY. Створіть файл .env за зразком .env.example")
            self.model = model or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
            self.url = "https://api.groq.com/openai/v1"
        elif self.backend == "ollama":
            self.model = model or os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
            self.url = os.getenv("OLLAMA_URL", "http://localhost:11434")
        else:
            raise ValueError(f"Невідомий бекенд: {self.backend}")

    def available_models(self):
        """Моделі Gemini, доступні для цього ключа і здатні генерувати текст."""
        return [m.name.removeprefix("models/") for m in self.client.models.list()
                if "generateContent" in (getattr(m, "supported_actions", None) or [])]

    def flash_models(self):
        """Стабільні Flash-моделі (без lite / preview / аудіо / зображень), від найновішої."""
        skip = ("lite", "preview", "exp", "live", "tts", "image", "audio", "latest", "thinking", "8b")
        cands = [n for n in self.available_models() if "flash" in n and not any(w in n for w in skip)]
        version = lambda n: [int(x) for x in re.findall(r"\d+", n)]
        lite = [n for n in self.available_models() if "flash-lite" in n and "preview" not in n]
        return sorted(cands, key=version, reverse=True) + sorted(lite, key=version, reverse=True)

    def _switch_model(self, reason):
        """Перехід на наступну Flash-модель, якщо поточна недоступна або перевантажена."""
        if self._fallbacks is None:
            self._fallbacks = [m for m in self.flash_models() if m != self.model]
        if not self._fallbacks:
            return False
        old, self.model = self.model, self._fallbacks.pop(0)
        print(f"Модель {old} {reason}, переходжу на {self.model}")
        return True

    def _call(self, system, user):
        if self.backend == "gemini":
            from google.genai import types
            cfg = types.GenerateContentConfig(system_instruction=system, temperature=self.temperature,
                                              response_mime_type="application/json")
            busy = 0
            for attempt in range(8):
                try:
                    return self.client.models.generate_content(model=self.model, contents=user, config=cfg).text
                except Exception as e:
                    code = getattr(e, "code", None)
                    if code == 404 and self._switch_model("недоступна"):
                        continue
                    if code in (500, 503):  # модель перевантажена: одна пауза, потім інша модель
                        busy += 1
                        if busy == 1:
                            time.sleep(10)
                            continue
                        if self._switch_model("перевантажена"):
                            busy = 0
                            continue
                    if code == 429 and attempt < 7:  # ліміт безкоштовного рівня на хвилину
                        time.sleep(30)
                        continue
                    raise
        if self.backend == "groq":
            return self._call_openai_compatible(system, user)
        body = json.dumps({"model": self.model, "stream": False, "format": "json",
                           "options": {"temperature": self.temperature},
                           "messages": [{"role": "system", "content": system},
                                        {"role": "user", "content": user}]}).encode()
        req = urllib.request.Request(self.url + "/api/chat", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["message"]["content"]

    def _call_openai_compatible(self, system, user):
        body = json.dumps({"model": self.model, "temperature": self.temperature,
                           "response_format": {"type": "json_object"},
                           "messages": [{"role": "system", "content": system},
                                        {"role": "user", "content": user}]}).encode()
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}",
                   "User-Agent": "ai-analyst-lab4"}
        for attempt in range(6):
            req = urllib.request.Request(self.url + "/chat/completions", body, headers)
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    return json.loads(r.read())["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as e:
                err = e.read().decode()
                if e.code in (429, 500, 503) and attempt < 5:  # ліміт токенів на хвилину або перевантаження
                    wait = float(e.headers.get("retry-after") or 20)
                    print(f"{e.code}: чекаю {wait:.0f} с")
                    time.sleep(min(wait, 60) + 1)
                    continue
                if e.code == 400 and "json_validate_failed" in err and attempt < 5:
                    # модель згенерувала невалідний JSON (Groq перевіряє його сам) - просто повторюємо
                    print("невалідний JSON від моделі, повторюю запит")
                    continue
                raise RuntimeError(f"{e.code}: {err[:500]}") from None

    def json(self, user, system=P.BASE_SYSTEM, tag=""):
        t0 = time.time()
        text = self._call(system, user)
        try:
            data = json.loads(_strip_fences(text))
        except json.JSONDecodeError:
            # одна повторна спроба: просимо повернути лише JSON
            text = self._call(system, user + "\n\nПопередня відповідь не була валідним JSON. Поверни ТІЛЬКИ JSON.")
            data = json.loads(_strip_fences(text))
        if _cyrillic_share(data) < 0.5:  # модель перейшла на англійську - одна повторна спроба
            text = self._call(system, user + "\n\nТвоя попередня відповідь була англійською. "
                                             "Усі текстові значення JSON напиши УКРАЇНСЬКОЮ.")
            data = json.loads(_strip_fences(text))
        self.log.append({"tag": tag, "prompt": user, "response": text, "seconds": round(time.time() - t0, 1)})
        return data


def _cyrillic_share(data):
    """Частка кириличних літер у текстових значеннях JSON (без назв колонок і значень з даних)."""
    texts = []

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, str) and "\n" not in o and " " in o:  # фрази, а не коди / назви
            texts.append(o)
    walk(data)
    words = re.findall(r"[A-Za-zА-Яа-яІіЇїЄєҐґ']{3,}", " ".join(texts))
    words = [w for w in words if "_" not in w]
    if len(words) < 10:
        return 1.0
    cyr = sum(bool(re.search(r"[А-Яа-яІіЇїЄєҐґ]", w)) for w in words)
    return cyr / len(words)


def _strip_fences(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(json)?", "", text).rsplit("```", 1)[0]
    return text


def _to_json(obj):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else round(float(o), 4)
        if isinstance(o, (pd.Timestamp,)):
            return str(o.date()) if o == o.normalize() else str(o)
        return str(o)
    return json.dumps(obj, ensure_ascii=False, default=conv, indent=1)


# ---------------------------------------------------------------------------- display

def _show(md):
    try:
        from IPython.display import Markdown, display
        display(Markdown(md))
    except ImportError:
        print(md)


# ---------------------------------------------------------------------------- verify_numbers

_DATE_RE = re.compile(r"\b\d{4}-\d{2}(-\d{2})?\b|\b\d{1,2}\.\d{1,2}\.\d{4}\b|\b20\d{2}\b")
_ID_RE = re.compile(r"\b[A-Za-zА-Яа-яІіЇїЄє]+\d+\b")  # F12, D7, W1
_NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?")


def _numbers_in(obj):
    """Всі числа з вхідних даних (рекурсивно), разом з варіантами у відсотках."""
    out = set()
    if isinstance(obj, dict):
        for v in obj.values():
            out |= _numbers_in(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out |= _numbers_in(v)
    elif isinstance(obj, (bool, np.bool_)):
        pass
    elif isinstance(obj, (int, float, np.integer, np.floating)) and not pd.isna(obj):
        x = float(obj)
        out |= {x, x * 100, abs(x), abs(x) * 100}
    elif isinstance(obj, str):
        out |= {float(n.replace(",", ".")) for n in _NUM_RE.findall(_DATE_RE.sub(" ", obj))}
    return out


def verify_numbers(text, source, ignore_small=10):
    """Знаходить у тексті LLM числа, яких немає у вхідних даних.

    Число вважається підтвердженим, якщо у source є значення, що при округленні до 0-2 знаків
    дає те саме (у тому числі після множення на 100 для відсотків), або відрізняється < 1%.
    Також дозволені різниці між двома числами з даних (наприклад, "впала на 52 п.п.").
    Цілі числа <= ignore_small пропускаються: це зазвичай порядкові номери, "7 днів" тощо.
    Повертає (перевірені, неперевірені).
    """
    allowed = sorted(_numbers_in(source))
    text = re.sub(r"(\d)[  ](\d{3})\b", r"\1\2", str(text))  # "3 994" -> "3994"
    text = _ID_RE.sub(" ", _DATE_RE.sub(" ", text))
    found = [float(n.replace(",", ".")) for n in _NUM_RE.findall(text)]

    diffs = [abs(a - b) for a in allowed for b in allowed if a != b] if len(allowed) < 400 else []

    def ok(n):
        for a in allowed + diffs:  # різниця двох чисел з даних теж дозволена ("-57 п.п.")
            if any(round(a, k) == abs(n) for k in (0, 1, 2) if round(n, k) == n) or \
               (a and abs(abs(n) - a) / abs(a) < 0.01):
                return True
        return False

    good, bad = [], []
    for n in found:
        if float(n).is_integer() and abs(n) <= ignore_small:
            continue
        (good if ok(n) else bad).append(n)
    return good, bad


def _verify_and_note(texts, source):
    _, bad = verify_numbers(" ".join(map(str, texts)), source)
    if bad:
        return f"⚠️ Числа, яких немає у вхідних даних (перевірте вручну): {', '.join(map(_fmt, bad))}"
    return "✅ Усі числа в тексті знайдено у вхідних даних"


def _fmt(x):
    return str(int(x)) if float(x).is_integer() else str(x)


# ---------------------------------------------------------------------------- 1. auto_eda

def profile_table(df, top=5):
    """Профіль таблиці. Тільки pandas, без LLM."""
    prof = {"n_rows": len(df), "n_cols": df.shape[1], "duplicate_rows": int(df.duplicated().sum()), "columns": {}}
    for col in df.columns:
        s = df[col]
        c = {"dtype": str(s.dtype), "missing": int(s.isna().sum()),
             "missing_pct": round(s.isna().mean() * 100, 1), "n_unique": int(s.nunique())}
        if col.lower().endswith("id"):  # ідентифікатори: статистика й викиди не мають сенсу
            c["is_identifier"] = True
            c["duplicated_values"] = int(s.duplicated().sum())
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            q1, q3 = s.quantile([.25, .75])
            iqr = q3 - q1
            c.update(min=s.min(), median=s.median(), mean=round(s.mean(), 3), max=s.max(),
                     outliers_iqr=int(((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).sum()))
        elif pd.api.types.is_datetime64_any_dtype(s):
            c.update(min=s.min(), max=s.max())
        else:
            st = s.dropna().astype(str)
            c["top_values"] = st.value_counts().head(top).to_dict()
            # одне значення в різних написаннях: " iOS", "ios", "IOS"
            norm = st.str.strip().str.lower().str.replace(r"[\s_]+", "_", regex=True)
            variants = st.groupby(norm).unique()
            variants = {k: list(v) for k, v in variants.items() if len(v) > 1}
            if variants:
                c["spelling_variants"] = dict(list(variants.items())[:8])
            # формати: цифри -> 9, щоб побачити змішані формати дат / чисел
            if st.str.contains(r"\d").mean() > 0.8:
                c["format_patterns"] = (st.str.replace(r"\d", "9", regex=True)
                                       .value_counts().head(top).to_dict())
                num = pd.to_numeric(st.str.replace(",", "."), errors="coerce")
                if num.notna().mean() > 0.95:
                    c["numeric_as_text"] = True
                    c.update(min=num.min(), max=num.max(), negative_or_zero=int((num <= 0).sum()))
        prof["columns"][col] = c
    return prof


def auto_eda(df, name="table", llm=None, show=True):
    prof = profile_table(df)
    res = llm.json(P.EDA_PROMPT.format(name=name, n_rows=len(df), profile=_to_json(prof)), tag="eda")
    res["profile"] = prof
    res["check"] = _verify_and_note([i.get("evidence", "") for i in res.get("issues", [])]
                                    + res.get("insights", []) + [res.get("summary", "")], prof)
    if show:
        overview = pd.DataFrame([{"колонка": k, "тип": v["dtype"], "пропуски": v["missing"],
                                  "пропуски, %": v["missing_pct"], "унікальних": v["n_unique"]}
                                 for k, v in prof["columns"].items()])
        _show(f"### EDA: `{name}`\n{len(df)} рядків, {df.shape[1]} колонок, "
              f"повних дублікатів: {prof['duplicate_rows']}\n\n" + overview.to_markdown(index=False))
        issues = pd.DataFrame(res.get("issues", []))
        md = f"**Висновок LLM:** {res.get('summary', '')}\n\n"
        if len(issues):
            md += issues.to_markdown(index=False) + "\n\n"
        md += "**Перші спостереження:**\n" + "\n".join(f"- {x}" for x in res.get("insights", []))
        _show(md + f"\n\n{res['check']}")
    return res


# ---------------------------------------------------------------------------- 2. suggest_hypotheses

def segment_facts(df, dims, metrics, pairs=(), min_n=30, min_rel_diff=0.2, top=25, per_group=3):
    """Факти: сегменти, де метрика відрізняється від середнього щонайменше на min_rel_diff.

    dims - колонки-розрізи, metrics - числові колонки (0/1 або суми), pairs - пари розрізів
    (наприклад ("cohort_month", "platform")) для перетинів.
    """
    overall = {m: round(df[m].mean(), 4) for m in metrics}
    rows = []
    groups = [[d] for d in dims] + [list(p) for p in pairs]
    for g in groups:
        agg = df.groupby(g).agg(n=("user_id", "size"), **{m: (m, "mean") for m in metrics},
                                **{f"{m}_n": (m, "count") for m in metrics})
        for key, r in agg.iterrows():
            key = key if isinstance(key, tuple) else (key,)
            seg = ", ".join(f"{d}={k}" for d, k in zip(g, key))
            for m in metrics:
                base, v, n = overall[m], r[m], r[f"{m}_n"]
                if n < min_n or pd.isna(v) or not base:
                    continue
                rel = (v - base) / base
                if abs(rel) >= min_rel_diff:
                    rows.append({"group": "+".join(g), "segment": seg, "metric": m, "value": round(v, 4), "overall": base,
                                 "rel_diff_pct": round(rel * 100, 1), "n": int(n)})
    facts = pd.DataFrame(rows)
    if facts.empty:
        return overall, facts
    # сила відхилення з урахуванням розміру сегмента; не більше per_group фактів на пару (розріз, метрика),
    # щоб один розріз не витіснив усі інші
    facts = (facts.assign(score=facts["rel_diff_pct"].abs() * np.sqrt(facts["n"]))
             .sort_values("score", ascending=False)
             .groupby(["group", "metric"]).head(per_group).head(top)
             .drop(columns=["score", "group"]).reset_index(drop=True))
    facts.insert(0, "id", [f"F{i + 1}" for i in range(len(facts))])
    return overall, facts


def suggest_hypotheses(df, dims, metrics, pairs=(), n=7, llm=None, show=True):
    overall, facts = segment_facts(df, dims, metrics, pairs)
    if facts.empty:
        _show("Сегментів, що суттєво відрізняються від середнього, не знайдено - гіпотез не генеруємо.")
        return {"hypotheses": [], "facts": facts}
    fact_list = facts.to_dict("records")
    res = llm.json(P.HYPOTHESES_PROMPT.format(overall=_to_json(overall), facts=_to_json(fact_list), n=n),
                   tag="hypotheses")
    ids = set(facts["id"])
    for h in res.get("hypotheses", []):
        h["evidence_ids"] = [i for i in h.get("evidence_ids", []) if i in ids]
        cited = [f for f in fact_list if f["id"] in h["evidence_ids"]]
        _, bad = verify_numbers(h.get("evidence", "") + " " + h.get("why", ""), [cited, overall])
        h["verified"] = "✅" if h["evidence_ids"] and not bad else f"⚠️ {', '.join(map(_fmt, bad)) or 'немає фактів'}"
    res["facts"] = facts
    res["overall"] = overall
    if show:
        _show(f"**Середні по всіх:** {overall}\n\n**Знайдені факти (pandas):**\n\n" + facts.to_markdown(index=False))
        md = "\n\n".join(
            f"**{i + 1}. {h.get('title')}** ({h.get('priority')}) - факти {', '.join(h['evidence_ids'])}, "
            f"перевірка чисел: {h['verified']}\n\n- Дані: {h.get('evidence')}\n- Чому: {h.get('why')}\n"
            f"- Як перевірити: {h.get('how_to_check')}"
            for i, h in enumerate(res.get("hypotheses", [])))
        _show("### Гіпотези\n\n" + md)
    return res


# ---------------------------------------------------------------------------- 3. ask (NL -> pandas)

def describe_tables(tables, descriptions=None, n_examples=6):
    out = []
    for name, df in tables.items():
        lines = [f"## {name}  ({len(df)} рядків)"]
        if descriptions and name in descriptions:
            lines.append(descriptions[name])
        for col in df.columns:
            s = df[col]
            if pd.api.types.is_datetime64_any_dtype(s):
                ex = f"від {s.min()} до {s.max()}"
            elif pd.api.types.is_numeric_dtype(s):
                ex = f"min {s.min()}, max {s.max()}"
            else:
                ex = "приклади: " + ", ".join(map(str, s.dropna().astype(str).value_counts().index[:n_examples]))
            lines.append(f"- {col} ({s.dtype}): {ex}")
        out.append("\n".join(lines))
    return "\n\n".join(out)


_FORBIDDEN = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "getattr", "setattr",
              "delattr", "input", "os", "sys", "subprocess", "shutil", "pathlib", "to_csv", "to_excel",
              "to_pickle", "to_parquet", "read_csv", "read_excel", "system"}


_SAFE_BUILTINS = {k: getattr(builtins, k) for k in
                  ["len", "range", "min", "max", "sum", "round", "abs", "sorted", "list", "dict", "set", "tuple",
                   "zip", "enumerate", "int", "float", "str", "bool", "isinstance", "any", "all", "print"]}


def check_code(code):
    """Мінімальна перевірка безпеки згенерованого коду."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("import у згенерованому коді заборонено")
        name = getattr(node, "id", None) or getattr(node, "attr", None)
        if name in _FORBIDDEN or (isinstance(name, str) and name.startswith("__")):
            raise ValueError(f"заборонена операція: {name}")
    return tree


def run_code(code, tables):
    check_code(code)
    # один словник для globals і locals: інакше lambda всередині коду не бачить pd / np
    ns = {"__builtins__": _SAFE_BUILTINS, "pd": pd, "np": np, **{k: v.copy() for k, v in tables.items()}}
    exec(compile(code, "<llm>", "exec"), ns)
    if "result" not in ns:
        raise ValueError("код не створив змінну result")
    return ns["result"]


def ask(question, tables, descriptions=None, llm=None, show=True, max_fixes=1):
    schema = describe_tables(tables, descriptions)
    res = llm.json(P.NL2PANDAS_PROMPT.format(schema=schema, question=question), tag="ask")
    attempts = []
    result, error = None, None
    for i in range(max_fixes + 1):
        code = (res.get("code") or "").strip()
        if not code:
            break
        try:
            result = run_code(code, tables)
            error = None
            break
        except Exception as e:  # помилку повертаємо LLM для самовиправлення
            error = f"{type(e).__name__}: {e}"
            attempts.append({"code": code, "error": error})
            if i < max_fixes:
                res = llm.json(P.NL2PANDAS_PROMPT.format(schema=schema, question=question) + "\n\n"
                               + P.NL2PANDAS_FIX_PROMPT.format(code=code, error=error), tag="ask_fix")
    res.update(question=question, result=result, error=error, failed_attempts=attempts)
    if show:
        md = f"**Питання:** {question}\n\n"
        for a in attempts:
            md += f"Спроба з помилкою `{a['error']}` - код відправлено LLM на виправлення.\n\n"
        if not res.get("code"):
            md += f"❌ LLM відмовилась генерувати код: {res.get('explanation')}"
            _show(md)
            return res
        md += f"**Згенерований код:**\n```python\n{res['code']}\n```\n**Пояснення:** {res.get('explanation')}"
        if res.get("assumptions"):
            md += "\n\n**Припущення:** " + "; ".join(res["assumptions"])
        _show(md)
        if error:
            _show(f"❌ Код не виконався: `{error}`")
        else:
            try:
                from IPython.display import display
                display(result)
            except ImportError:
                print(result)
    return res


# ---------------------------------------------------------------------------- 4. explain_change

def decompose_change(df, metric, period_col, period_a, period_b, dims):
    """Розклад зміни середнього значення метрики між періодами за сегментами.

    Загальна метрика = sum(share_s * value_s), тому внесок сегмента
    contribution_s = share_B * value_B - share_A * value_A, і сума внесків по розрізу = загальна зміна.
    Додатково ділимо внесок на rate-ефект (зміна value при старому share) та mix-ефект.
    """
    a = df[df[period_col] == period_a].dropna(subset=[metric])
    b = df[df[period_col] == period_b].dropna(subset=[metric])
    if a.empty or b.empty:
        raise ValueError(f"Немає даних для одного з періодів: {period_a} ({len(a)}), {period_b} ({len(b)})")
    va, vb = a[metric].mean(), b[metric].mean()
    rows = []
    for d in dims:
        sa = a.groupby(d)[metric].agg(["mean", "size"])
        sb = b.groupby(d)[metric].agg(["mean", "size"])
        t = sa.join(sb, how="outer", lsuffix="_a", rsuffix="_b").fillna({"size_a": 0, "size_b": 0})
        t["share_a"] = t["size_a"] / len(a)
        t["share_b"] = t["size_b"] / len(b)
        ma, mb = t["mean_a"].fillna(0), t["mean_b"].fillna(0)
        t["contribution"] = t["share_b"] * mb - t["share_a"] * ma
        t["rate_effect"] = t["share_a"] * (mb - ma)
        t["mix_effect"] = t["contribution"] - t["rate_effect"]
        t = t.reset_index().rename(columns={d: "segment", "mean_a": "value_a", "mean_b": "value_b",
                                            "size_a": "n_a", "size_b": "n_b"})
        t.insert(0, "dimension", d)
        rows.append(t)
    br = pd.concat(rows, ignore_index=True)
    cols = ["dimension", "segment", "n_a", "n_b", "share_a", "share_b", "value_a", "value_b",
            "contribution", "rate_effect", "mix_effect"]
    br = br[cols].round(4)
    br["n_a"] = br["n_a"].astype(int)
    br["n_b"] = br["n_b"].astype(int)
    return round(va, 4), round(vb, 4), br


def explain_change(df, metric, period_col, period_a, period_b, dims, metric_desc="", llm=None, show=True, top=4):
    va, vb, br = decompose_change(df, metric, period_col, period_a, period_b, dims)
    delta = round(vb - va, 4)
    # у LLM - тільки головні сегменти кожного розрізу (за модулем внеску)
    br["pct_of_change"] = (br["contribution"] / delta * 100).round(1) if delta else 0.0
    top_br = (br.assign(abs_c=br["contribution"].abs()).sort_values("abs_c", ascending=False)
              .groupby("dimension").head(top).drop(columns="abs_c"))
    res = llm.json(P.EXPLAIN_PROMPT.format(metric=metric, metric_desc=metric_desc, period_a=period_a,
                                           period_b=period_b, value_a=va, value_b=vb, delta=delta,
                                           breakdown=_to_json(top_br.to_dict("records"))), tag="explain")
    source = [top_br.to_dict("records"), va, vb, delta]
    res.update(value_a=va, value_b=vb, delta=delta, breakdown=br,
               check=_verify_and_note([res.get("headline", "")] + res.get("hypotheses", [])
                                      + [d.get("comment", "") for d in res.get("drivers", [])], source))
    if show:
        _show(f"### {metric}: {period_a} = {va} -> {period_b} = {vb} (зміна {delta:+})\n\n"
              "**Розклад за сегментами (pandas), топ за модулем внеску:**\n\n" + top_br.to_markdown(index=False))
        md = f"**{res.get('headline')}**\n\n**Драйвери:**\n" + "\n".join(
            f"- {d.get('dimension')} = {d.get('segment')}: внесок {d.get('contribution')} ({d.get('type')}) - "
            f"{d.get('comment')}" for d in res.get("drivers", []))
        md += "\n\n**Гіпотези:**\n" + "\n".join(f"- {h}" for h in res.get("hypotheses", []))
        md += "\n\n**Що перевірити далі:**\n" + "\n".join(f"- {h}" for h in res.get("next_checks", []))
        md += f"\n\n**Обмеження:** {res.get('limitations')}\n\n{res['check']}"
        _show(md)
    return res


# ---------------------------------------------------------------------------- 5. executive_summary

def executive_summary(metrics, context="", audience="продакт-менеджера", llm=None, show=True):
    res = llm.json(P.SUMMARY_PROMPT.format(metrics=_to_json(metrics), context=context, audience=audience),
                   tag="summary")
    res["check"] = _verify_and_note([res.get("what_happened", ""), res.get("why_it_matters", "")]
                                    + res.get("next_steps", []), metrics)
    if show:
        _show(f"### {res.get('title')}\n\n**Що сталось.** {res.get('what_happened')}\n\n"
              f"**Чому це важливо.** {res.get('why_it_matters')}\n\n**Що робити:**\n"
              + "\n".join(f"- {s}" for s in res.get("next_steps", [])) + f"\n\n{res['check']}")
    return res
