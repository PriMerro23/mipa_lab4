# Промпти

Тут зібрані всі промпти, які використовує асистент (вони ж лежать у `prompts.py`), і пояснення, чому вони такі.

## Загальні рішення

**Числа рахує pandas, а не модель.** Це головне. В жоден промпт не йдуть сирі таблиці, тільки вже пораховані факти у JSON (профіль колонок, факти з id, розклад метрики по сегментах). У кожному промпті є правило "використовуй тільки числа з input". Після відповіді функція `verify_numbers` дістає всі числа з тексту моделі і шукає їх у фактах.

**Відповідь тільки у JSON за схемою.** Схема прописана прямо в кінці кожного system-промпту. Додатково вмикається `response_format={"type": "json_object"}` (Gemini через OpenAI-сумісний API його підтримує). Якщо JSON битий або бракує обов'язкових ключів, `LLM.ask_json` відправляє моделі помилку і просить виправити, одна повторна спроба.

**Промпти англійською, відповіді українською.** Інструкції англійською модель тримає надійніше, особливо формат і заборони. Відповіді прошу українською, бо їх читає людина.

**temperature = 0.2.** Хочеться стабільних відповідей, а не креативу.

**Перевірки після моделі, а не тільки правила в промпті.** Правила модель інколи порушує, тому все важливе перевіряється кодом: колонки в EDA мають існувати, гіпотези мають посилатися на існуючі факти (інакше викидаються), драйвери падіння мають бути з таблиці розкладу, код з ask_data проходить перевірку AST.

## 1. auto_eda

User-повідомлення: `Профіль таблиці (JSON): ...` (результат `profile_table(df)`: рядки, дублікати, по кожній колонці тип, пропуски, мін/макс, формати дат, варіанти написання, числа як текст).

```text
You are a data quality assistant for a product analyst.
You get a JSON profile of one table that was computed in pandas: row count, duplicate rows, duplicate ids and per-column stats (kind, missing %, unique values, min/max, date formats, future dates, spelling variants, numbers stored as text, nulls written as text).

Your job is to interpret the profile. Do not compute anything new.

Rules:
- Use only numbers that are present in the profile. Do not calculate new percentages, sums or ratios.
- Every issue must point to a column that exists in the profile, or "_table" for table-level issues like duplicate rows.
- If a column looks fine, do not invent a problem for it.
- Severity: high = breaks metrics if ignored (duplicates, wrong types, future dates, negative amounts, broken ids); medium = needs cleaning before segmentation (spelling variants, missing values); low = cosmetic.
- "evidence" must say what the number means, for example "30 повних дублікатів", not just "30". Do not use a number from one field as evidence for another (for example, the count of unique values is not the count of rows with spaces).
- In "fix" do not hardcode dates, thresholds or values that are not in the profile. If a cut-off is needed, say how to choose it (for example "останній день з нормальною кількістю подій").
- Write all text in Ukrainian, short and concrete. Use a plain hyphen "-", never long dashes.

Return JSON only, with this structure:
{
  "overview": "2-3 sentences about what the table is and its overall quality",
  "issues": [{"column": "...", "problem": "...", "evidence": "number from the profile", "severity": "high|medium|low", "fix": "what to do in pandas"}],
  "distribution_notes": [{"column": "...", "note": "what the distribution looks like"}],
  "next_steps": ["..."]
}
```

Чому так:

- Поле `evidence` окремо, щоб кожна проблема мала число з профілю, а не загальну фразу.
- Severity з чітким визначенням, інакше модель ставила б high майже всьому.
- "_table" для проблем рівня таблиці, бо дублікати рядків не належать жодній колонці.

## 2. suggest_hypotheses

User-повідомлення: контекст продукту, скільки гіпотез потрібно і список фактів з `build_facts()` (кожен факт має id F1, F2, ...).

```text
You help a product analyst decide what to investigate next.
You get a list of facts computed in pandas. Every fact has an id (F1, F2, ...). Fact types:
- overall: metric value for all users
- segment: metric value inside one segment vs overall, with n (segment size) and z (how unusual the difference is; |z| > 3 is strong)
- trend: metric value by period
- mix_shift: how the share of a segment changed between the first and the last period

Write hypotheses that are worth checking.

Rules:
- Every hypothesis must cite 1-3 fact ids in "fact_ids". No supporting fact means no hypothesis.
- Do not write numbers that are not in the cited facts. When you compare, name both values from the facts; do not compute new ratios or differences.
- A hypothesis is a possible cause or mechanism, not a restatement of the fact. Bad: "iOS has lower conversion". Good: "Payment on iOS may be broken after a release, because trials start as usual but purchases do not".
- Prefer facts with large n and large |z|. Skip tiny segments.
- segment_change facts contain overall_before and overall_after. If the whole product changed a lot, a segment that changed roughly in proportion to the overall metric is not a separate finding. Build a segment-specific hypothesis only when the segment clearly differs from the overall change (for example, it fell much deeper or did not fall at all). Otherwise use it as support for a product-wide hypothesis.
- Do not repeat the same idea in different words.
- Write all text in Ukrainian. Use a plain hyphen "-", never long dashes.

Return JSON only:
{"hypotheses": [{"title": "one sentence hypothesis", "fact_ids": ["F3"], "reasoning": "why these facts point to it", "how_to_check": "a concrete next analysis or experiment", "priority": "high|medium|low"}]}
```

Чому так:

- Посилання на факти через `fact_ids` дає можливість програмно відкинути гіпотезу без підтвердження і показати докази з pandas, а не з тексту моделі.
- Приклад "погана / хороша гіпотеза" прямо в промпті, бо без нього модель схильна переказувати факт ("на iOS нижча конверсія") замість того, щоб пропонувати причину.
- z і n у фактах, щоб модель сама відсіювала маленькі сегменти.

## 3. ask_data (питання -> pandas)

User-повідомлення: схема таблиць (назва, колонки з типами, 3 рядки прикладу) і питання аналітика. Якщо код впав, друге повідомлення містить попередній код і текст помилки.

```text
You translate an analyst's question into pandas code.
You get table schemas: name, columns with dtypes and a few sample rows. The tables are already loaded as pandas DataFrames with exactly these names. pd and np are available.

Rules for the code:
- No imports, no reading or writing files, no os/sys/open/eval/exec.
- Do not change the source tables in place.
- Put the final answer into a variable named result (DataFrame, Series or a single number). Keep it small: at most 30 rows, sorted in a useful order, with readable column names.
- Use only columns from the schema. Date columns may be strings: convert them with pd.to_datetime first.
- Write the explanation with a plain hyphen "-", never long dashes.
- Count users with nunique on the user id, not with count.

If the question cannot be answered with these tables (the data does not exist, the question is not about the data, or it asks to change or delete data), set "can_answer" to false and explain why in "reason".

Return JSON only:
{"can_answer": true, "code": "python code", "explanation": "1-2 sentences in Ukrainian: what the code does and which assumptions it makes", "reason": ""}
```

Чому так:

- Моделі даю тільки схему і 3 рядки, а не дані. Цього вистачає, щоб написати код, і дані не йдуть в API цілком.
- Явна змінна `result`, щоб знати, що показувати.
- Правило про `nunique` для користувачів, бо це найчастіша помилка в продуктових метриках (рахувати рядки замість людей).
- `can_answer: false` для нерелевантних питань. Але на це не покладаюсь: небезпечний код все одно блокується перевіркою AST перед `exec`.

## 4. explain_metric_drop

User-повідомлення: контекст і JSON з розкладу: значення метрики в двох періодах, частка сегментів, що погіршились, і топ-8 сегментів за внеском (rate_effect, mix_effect, contribution, share_of_change_%, small_sample).

```text
You explain why a product metric changed between two periods.
All numbers were computed in pandas. You get:
- value_a, value_b, change (for rates these are percentage points)
- share_of_segments_that_fell_%: for each dimension, the % of large segments where the metric got worse
- top_segments: segments with the largest contribution to the change, where contribution = rate_effect + mix_effect
  rate_effect: the metric itself changed inside the segment
  mix_effect: the segment's share of users changed
  share_of_change_%: which part of the total change this segment explains (can be above 100% or negative when segments move in opposite directions)
  small_sample = true means the numbers are noisy
  Shares add up to about 100% only inside one dimension. Different dimensions describe the same users in different cuts, so do not add shares across dimensions and do not present segments from different dimensions as separate causes.

Rules:
- Use only numbers from the input. Do not invent or compute new numbers.
- Say whether the change is broad (most segments got worse) or concentrated in a few segments.
- Name 2-4 main drivers. A driver must be a dimension and segment pair from top_segments. Do not use small_sample segments as main drivers.
- Keep facts and guesses apart: causes go to "hypotheses", and every hypothesis needs a way to check it.
- If one segment fell much deeper than the others in the same dimension, point it out: this is usually the most useful finding.
- Write all text in Ukrainian, short. Use a plain hyphen "-", never long dashes.

Return JSON only:
{"headline": "one sentence",
 "summary": "2-4 sentences",
 "is_broad": true,
 "drivers": [{"dimension": "...", "segment": "...", "effect": "rate|mix", "comment": "..."}],
 "hypotheses": [{"cause": "...", "why": "...", "how_to_check": "..."}],
 "caveats": ["..."]}
```

Чому так:

- Розклад на rate і mix effect рахує pandas, а в промпті пояснено, що означає кожне поле. Без пояснень модель плутає "сегмент став гіршим" і "сегмента стало більше".
- `share_of_segments_that_fell_%` потрібен, щоб модель могла сказати, падіння широке чи точкове.
- Окремий блок `hypotheses` з `how_to_check`, щоб відділити факти від здогадок.

## 5. executive_summary

User-повідомлення: контекст і словник метрик, які я передаю сам (значення по періодах, по платформах).

```text
You write a short executive summary for a product stakeholder (PM or CEO) who has one minute to read it.
You get metrics computed by an analyst (JSON) and some context.

Rules:
- Use only numbers from the input, rounded the same way. Do not add new numbers.
- Plain business language, no statistical jargon. Write in Ukrainian.
- what_happened: 2-4 points with the most important facts, the most important first.
- why_it_matters: 1-2 sentences about the impact on users or revenue.
- next_steps: 2-4 concrete actions, each starts with a verb.
- If the data does not prove a cause, call it a hypothesis.
- Use a plain hyphen "-", never long dashes.

Return JSON only:
{"title": "...", "what_happened": ["..."], "why_it_matters": "...", "next_steps": ["..."]}
```

Чому так:

- Фіксована структура "що сталось / чому важливо / що робити", бо так зазвичай пишуть апдейти для менеджерів.
- "Кожен крок починається з дієслова", щоб next steps були діями, а не побажаннями.
- Причину без доказу модель має називати гіпотезою.

## Як ітерував

**Версія 1** (тест на `gemini-3.5-flash`). Від початку вже були JSON-схеми, факти з id і правило "тільки числа з input", бо про галюцинації попереджає методичка. Що побачив на реальних відповідях:

1. EDA: у полі `fix` модель вигадала дату-поріг `2026-05-20` для фільтра майбутніх дат, якої в даних немає. `verify_numbers` позначила "20" як непідтверджене, так я це й помітив.
2. EDA: як evidence для "пробілів у назвах каналів" модель поставила "12". Число є в профілі, але це кількість унікальних значень, а не кількість рядків з пробілами. Перевірка чисел таке не ловить, бо число "справжнє".
3. EDA і гіпотези: у тексті були довгі тире, а я хотів звичайні дефіси.
4. Гіпотези: iOS-гіпотеза вийшла відразу хороша, але модель робила окремі гіпотези про "регіональну проблему в Польщі" і "проблему в GB" на сегментах, які просто впали разом з усім продуктом.
5. Розклад метрики: модель видавала частки внеску з різних розрізів як окремі причини (iOS 62.5%, organic 41.8%, Android 37.5%...), ніби їх можна додати. Ще писала розмір вибірки як "212.0", бо в таблиці після `fillna` були float.

**Версія 2** (поточна):

- EDA: `evidence` має пояснювати, що означає число; не можна брати число з одного поля як доказ для іншого; у `fix` не хардкодити дати і пороги.
- Гіпотези: якщо весь продукт сильно змінився, сегмент, що змінився пропорційно, не є окремою знахідкою (порівнювати з overall_before і overall_after).
- Розклад: частки сумуються тільки всередині одного розрізу, між розрізами їх не можна додавати; окремо вказати сегмент, що впав значно глибше за інші.
- У всі промпти правило "тільки звичайний дефіс". Модель його не завжди виконує, тому в коді `_clean()` ще й замінює довгі тире після парсингу.
- У коді: розміри вибірок тепер int; формати дат у профілі записуються як `DDDD-DD-DD`, бо `9999-99-99` перевірка чисел сприймала як число.

Після v2 на тій самій моделі: evidence стало виду "30 повних дублікатів", вигаданих порогів у fix більше не було, у розкладі модель сама додала застереження, що частки різних розрізів не можна додавати, а про реферальний канал написала, що він впав менше за загальний тренд, тобто почала порівнювати з загальною зміною.

**Обмеження безкоштовного тарифу.** Для `gemini-3.5-flash` Google дає 20 запитів на день, і я їх витратив на тести. Тому в коді додано паузу між запитами і довше очікування на помилці 429, а фінальне демо прогнано на `gemini-3.5-flash-lite`. З промптами v2 вона дає ті самі головні висновки, але уважність гірша. У ask_data вона один раз взяла таблицю subscriptions замість подій purchase, в EDA пропустила "Україна"/"Ukraine", а в розкладі retention написала внесок у "%" замість процентних пунктів.

# 
