from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.postprocess import derive_clarity

DATA_DIR = PROJECT_ROOT / "data"
SCHEMAS_FILE = DATA_DIR / "schemas.jsonl"
OUTPUT_DATASET = DATA_DIR / "dataset_v9.jsonl"
OUTPUT_TRAIN = DATA_DIR / "train.jsonl"
OUTPUT_VAL = DATA_DIR / "val.jsonl"
OUTPUT_TEST = DATA_DIR / "test.jsonl"

TABLE_RE = re.compile(r"TABLE\s+([A-Za-z0-9_]+)\s*:\s*(.*?)(?=\s*\|\s*TABLE\s|$)", re.I)
CONSTRAINT_PREFIXES = ("FOREIGN", "PRIMARY", "UNIQUE", "CHECK", "CONSTRAINT", "KEY ")

TABLE_TRANSLATIONS: dict[str, tuple[str, ...]] = {
    "airlines": ("авиакомпании", "авиалинии", "перевозчики"),
    "airports": ("аэропорты", "аэродромы", "терминалы"),
    "aircraft": ("самолеты", "воздушные суда", "лайнеры"),
    "routes": ("маршруты", "направления"),
    "flights": ("рейсы", "полеты", "вылеты"),
    "passengers": ("пассажиры", "путешественники"),
    "bookings": ("бронирования", "брони"),
    "tickets": ("билеты", "посадочные талоны"),
    "customers": ("клиенты", "покупатели", "заказчики"),
    "orders": ("заказы", "покупки", "сделки"),
    "products": ("товары", "продукты", "позиции"),
    "categories": ("категории", "разделы", "группы товаров"),
    "doctors": ("врачи", "доктора", "специалисты"),
    "patients": ("пациенты", "больные"),
    "appointments": ("приемы", "записи", "визиты"),
    "departments": ("отделы", "подразделения", "департаменты"),
    "employees": ("сотрудники", "работники", "персонал"),
    "salaries": ("зарплаты", "оклады", "выплаты"),
    "courses": ("курсы", "дисциплины"),
    "students": ("студенты", "учащиеся", "слушатели"),
    "hotels": ("отели", "гостиницы"),
    "rooms": ("номера", "комнаты"),
    "accounts": ("счета", "аккаунты", "профили"),
    "transactions": ("транзакции", "переводы", "платежи"),
    "cars": ("автомобили", "машины"),
    "warehouses": ("склады", "хранилища"),
    "users": ("пользователи", "учетные записи"),
    "events": ("события", "логи"),
    "sales": ("продажи", "торговые операции"),
    "reviews": ("отзывы", "комментарии покупателей"),
    "invoices": ("счета-фактуры", "накладные"),
    "bonuses": ("премии", "бонусы"),
    "schedules": ("расписания", "графики смен"),
    "fines": ("штрафы", "взыскания"),
    "parts": ("запчасти", "комплектующие"),
    "discounts": ("скидки", "акции"),
    "payments": ("платежи", "оплаты"),
    "deliveries": ("доставки", "отправления"),
    "couriers": ("курьеры", "доставщики"),
    "books": ("книги", "издания"),
    "readers": ("читатели", "абоненты"),
    "loans": ("кредиты", "займы", "выдачи"),
    "subscriptions": ("абонементы", "подписки"),
    "trainers": ("тренеры", "инструкторы"),
    "workouts": ("тренировки", "занятия"),
    "suppliers": ("поставщики", "контрагенты"),
    "alerts": ("уведомления", "оповещения"),
    "sessions": ("сессии", "подключения"),
    "grades": ("оценки", "баллы"),
    "prescriptions": ("рецепты", "назначения"),
}

COLUMN_TRANSLATIONS: dict[str, tuple[str, ...]] = {
    "id": ("ID", "идентификатор", "номер", "код"),
    "name": ("имя", "название", "наименование"),
    "full_name": ("ФИО", "полное имя"),
    "title": ("название", "заголовок"),
    "price": ("цена", "стоимость", "тариф"),
    "amount": ("сумма", "размер платежа", "объем"),
    "salary": ("зарплата", "оклад", "ставка"),
    "date": ("дата", "время", "период"),
    "status": ("статус", "состояние"),
    "rating": ("рейтинг", "оценка", "балл"),
    "city": ("город", "населенный пункт"),
    "quantity": ("количество", "число единиц", "остаток"),
    "stock": ("остаток", "наличие на складе"),
    "created_at": ("дата создания", "время добавления"),
    "sale_date": ("дата продажи", "день сделки"),
    "hire_date": ("дата найма", "день приема на работу"),
    "discount": ("скидка", "процент скидки"),
    "passport": ("паспорт", "номер паспорта"),
    "age": ("возраст", "полных лет"),
    "mileage": ("пробег", "километраж"),
    "patronymic": ("отчество",),
    "address": ("адрес", "место жительства"),
    "phone": ("телефон", "номер телефона"),
    "email": ("почта", "электронная почта"),
    "balance": ("баланс", "остаток средств"),
    "weight": ("вес", "масса"),
    "category": ("категория", "тип"),
    "description": ("описание", "комментарий"),
    "brand": ("марка", "бренд"),
    "model": ("модель",),
    "year": ("год", "год выпуска"),
    "birth_year": ("год рождения",),
    "birthdate": ("дата рождения",),
    "color": ("цвет",),
    "duration": ("длительность", "продолжительность"),
    "role": ("роль", "уровень доступа"),
    "revenue": ("выручка", "доход"),
    "margin": ("маржа", "рентабельность"),
    "currency": ("валюта",),
    "payment_method": ("способ оплаты",),
    "credit_limit": ("кредитный лимит",),
    "bonus_points": ("бонусные баллы",),
    "tax_number": ("ИНН", "налоговый номер"),
    "is_active": ("флаг активности", "статус активности"),
    "last_login": ("последний вход", "дата входа"),
}

VAGUE_ADJECTIVES = [
    "лучшие", "популярные", "хорошие", "выгодные", "высокие",
    "низкие", "дешевые", "дорогие", "опытные", "надежные",
    "эффективные", "прибыльные", "успешные", "ключевые", "перспективные",
    "старые", "свежие", "крупные", "слабые", "активные", "важные", "недавние",
    "нормальные", "стандартные", "адекватные", "последние",
]

TEXT_FILTER_VALUES = ["Иванович", "Москва", "активен", "завершен", "Петров", "новый", "USD", "оплачен"]
STATUSES = ["активен", "завершен", "в обработке", "отменен", "новый", "архивирован", "оплачен"]

OUT_OF_SCOPE_QUERIES = [
    "Какая погода в Москве завтра?",
    "Напиши рецепт приготовления пиццы с грибами",
    "Как настроить роутер для домашнего интернета?",
    "Кто выиграл вчерашний футбольный матч?",
    "Сочини поздравительное стихотворение коллеге",
    "Переведи этот абзац на немецкий язык",
    "Какой сегодня курс биткоина к евро?",
    "Расскажи биографию Альберта Эйнштейна",
    "Как починить протекающий кран в ванной?",
    "Какое точное расстояние от Земли до Луны в километрах?",
    "Посоветуй хороший научно-фантастический фильм",
    "Когда началось восстание декабристов в России?",
    "Как правильно варить гречневую кашу на молоке?",
    "Назови столицу Австралии и ее население",
    "Объясни разницу между синхронным и асинхронным кодом",
]


def parse_schema_blocks(schema_text: str) -> list[tuple[str, list[str]]]:
    blocks: list[tuple[str, list[str]]] = []
    for table_name, raw_columns in TABLE_RE.findall(schema_text):
        columns = [
            col.strip()
            for col in raw_columns.split(",")
            if col.strip() and not col.strip().upper().startswith(CONSTRAINT_PREFIXES)
        ]
        if columns:
            blocks.append((table_name.strip(), columns))
    return blocks


def format_schema_blocks(blocks: list[tuple[str, list[str]]]) -> str:
    return " | ".join(f"TABLE {table_name}: {', '.join(columns)}" for table_name, columns in blocks)


def extract_column_name(column_definition: str) -> str:
    return column_definition.split()[0].strip('`"')


def load_schemas(schemas_path: Path) -> list[dict[str, Any]]:
    with open(schemas_path, "r", encoding="utf-8") as schemas_file:
        return [json.loads(line) for line in schemas_file if line.strip()]


def translate_name(name: str, dictionary: dict[str, tuple[str, ...]]) -> str:
    key = name.lower()
    if key in dictionary:
        return random.choice(dictionary[key])
    return name


def generate_unconditional_clear(table_ru: str, table_raw: str, column_ru: str) -> tuple[str, list[str]]:
    templates = [
        f"Покажи всех {table_ru}",
        f"Список всех {table_ru}",
        f"Выведи список всех {table_ru} из базы",
        f"Выгрузи все {table_ru} из каталога",
        f"Покажи {column_ru} каждого {table_ru}",
        f"Выведи {column_ru} всех {table_ru}",
        f"Выгрузи таблицу {table_raw}",
        f"Выведи количество активных {table_ru} в системе",
        f"Посчитай средний чек по {table_ru}",
        f"Покажи количество {table_ru} по дням",
    ]
    return random.choice(templates), []


def generate_contrastive_value_clear(table_ru: str, column_ru: str, value_num: int, year: int) -> tuple[str, list[str]]:
    text_value = random.choice(TEXT_FILTER_VALUES)
    templates = [
        f"Найди {table_ru} с {column_ru} больше {value_num}",
        f"Покажи {table_ru} где {column_ru} меньше {value_num}",
        f"Выведи {table_ru}, зарегистрированных после {year}-01-01",
        f"Покажи {table_ru} где {column_ru} равен {value_num}",
        f"Найди {table_ru} с {column_ru} {text_value}",
        f"Выведи {table_ru} за март {year} года",
        f"Сколько {table_ru} было создано в {year} году?",
        f"Сколько активных {table_ru} зарегистрировано в базе?",
    ]
    return random.choice(templates), []


def generate_contrastive_ranking_clear(table_ru: str, column_ru: str, limit_value: int) -> tuple[str, list[str]]:
    templates = [
        f"Покажи топ-{limit_value} {table_ru} по {column_ru}",
        f"Выведи {limit_value} первых {table_ru}, отсортированных по {column_ru}",
        f"Продемонстрируй топ-{limit_value} {table_ru} по {column_ru}",
        f"Найди {table_ru}, отсортированных по {column_ru}",
        f"Покажи {table_ru} и их {column_ru}",
        f"Сгруппируй {table_ru} по {column_ru} и посчитай итог",
    ]
    return random.choice(templates), []


def generate_clear_modification(
    table_ru: str, column_raw: str, column_ru: str, value_str: str, value_id: int
) -> tuple[str, list[str]]:
    roll = random.random()
    if roll < 0.35:
        templates = [
            f"Добавь запись в {table_ru}: {column_raw}='{value_str}', id={value_id}",
            f"Вставь новую строку в {table_ru} со значениями id={value_id} и {column_raw}='{value_str}'",
        ]
        return random.choice(templates), []
    if roll < 0.70:
        templates = [
            f"Обнови {column_ru} на '{value_str}' в {table_ru} где id={value_id}",
            f"Установи {column_ru}='{value_str}' для записи {table_ru} с номером {value_id}",
        ]
        return random.choice(templates), []
    templates = [f"Удали запись из таблицы {table_ru} с ID {value_id}", f"Удали {table_ru} где {column_ru}='{value_str}'"]
    return random.choice(templates), []


def generate_clear_sample(
    blocks: list[tuple[str, list[str]]], value_str: str, value_id: int
) -> tuple[str, str, list[str]]:
    table_raw, columns = random.choice(blocks)
    column_raw = extract_column_name(random.choice(columns))
    table_ru = translate_name(table_raw, TABLE_TRANSLATIONS)
    column_ru = translate_name(column_raw, COLUMN_TRANSLATIONS)
    schema_text = format_schema_blocks(blocks)
    roll = random.random()
    if roll < 0.30:
        question, codes = generate_unconditional_clear(table_ru, table_raw, column_ru)
    elif roll < 0.60:
        question, codes = generate_contrastive_value_clear(table_ru, column_ru, value_id * 10, random.choice([2023, 2024]))
    elif roll < 0.80:
        question, codes = generate_contrastive_ranking_clear(table_ru, column_ru, random.choice([3, 5, 10]))
    else:
        question, codes = generate_clear_modification(table_ru, column_raw, column_ru, value_str, value_id)
    return schema_text, question, codes


def generate_missing_value_sample(table_ru: str, column_ru: str, value_id: int) -> tuple[str, list[str]]:
    roll = random.random()
    if roll < 0.55:
        templates = [
            f"Покажи {table_ru} со статусом", f"Выведи {table_ru} где {column_ru} равен",
            f"Найди {table_ru} с {column_ru} больше", f"Выгрузи {table_ru} у которых {column_ru} меньше",
            f"Скинь список {table_ru} с {column_ru} от", f"Выведи {table_ru} где {column_ru} после",
        ]
        return random.choice(templates), ["MISSING_VALUE"]
    if roll < 0.80:
        return random.choice([f"Добавь нового {table_ru}", f"Вставь запись в таблицу {table_ru}", f"Создай {table_ru}"]), ["MISSING_VALUE"]
    update_templates = [
        f"Обнови {column_ru} для {table_ru} с id={value_id}",
        f"Измени {column_ru} у {table_ru} с номером {value_id}",
        f"Поменяй значение {column_ru} в {table_ru} где id={value_id}",
    ]
    return random.choice(update_templates), ["MISSING_VALUE"]


def generate_missing_criterion_sample(table_ru: str, value_str: str) -> tuple[str, list[str]]:
    templates = [
        f"Удали {table_ru}",
        f"Сотри все записи в таблице {table_ru}",
        f"Удали данные из {table_ru}",
        f"Обнови статус всех {table_ru} на '{value_str}'",
        f"Установи роль guest всем записям в {table_ru}",
        f"Очисти таблицу {table_ru}",
    ]
    return random.choice(templates), ["MISSING_CRITERION"]


def generate_vague_sample(table_ru: str) -> tuple[str, list[str]]:
    adjective = random.choice(VAGUE_ADJECTIVES)
    templates = [
        f"Покажи {adjective} {table_ru}",
        f"Выгрузи самых {adjective} {table_ru}",
        f"Найди {adjective} записи среди {table_ru}",
        f"Выведи {table_ru} с высокой стоимостью",
        f"Сделай общую аналитику по {table_ru}",
        f"Выведи статистику и показатели по {table_ru}",
        f"Дай сводку по {table_ru}",
        f"Покажи топ {table_ru}",
        f"Выведи {table_ru}, отсортированные как-нибудь",
        f"Упорядочи {table_ru} в определенном порядке",
    ]
    return random.choice(templates), ["VAGUE"]


def generate_attach_sample(table_ru: str) -> tuple[str, list[str]]:
    templates = [
        f"Покажи их {table_ru}",
        f"Выведи его {table_ru}",
        "Покажи данные по нему",
        f"Выгрузи все покупки того же клиента",
        "Отправь уведомление этим пользователям",
        f"Покажи историю транзакций этого пользователя",
        "Покажи всё",
        f"Найди этот {table_ru}",
    ]
    return random.choice(templates), ["ATTACH"]


def pick_missing_table(blocks: list[tuple[str, list[str]]]) -> tuple[str, str]:
    existing_lower = {name.lower() for name, _ in blocks}
    if len(blocks) >= 2 and random.random() < 0.50:
        removed_index = random.randrange(len(blocks))
        table_raw = blocks[removed_index][0]
        remaining = [block for idx, block in enumerate(blocks) if idx != removed_index]
        return table_raw, format_schema_blocks(remaining)
    candidates = [key for key in TABLE_TRANSLATIONS if key not in existing_lower]
    table_raw = random.choice(candidates) if candidates else "external_registry"
    return table_raw, format_schema_blocks(blocks)


def generate_dynamic_unknown_table(blocks: list[tuple[str, list[str]]], value_id: int) -> tuple[str, str, list[str]]:
    table_raw, modified_schema = pick_missing_table(blocks)
    table_ru = translate_name(table_raw, TABLE_TRANSLATIONS)
    if random.random() < 0.70:
        templates = [
            f"Покажи все {table_ru}",
            f"Список всех {table_ru}",
            f"Выведи все {table_ru} за прошлый год",
            f"Найди {table_ru} из базы",
            f"Сколько {table_ru} в системе?",
        ]
    else:
        templates = [
            f"Покажи все записи из таблицы {table_raw}",
            f"Найди данные в таблице {table_raw} где id={value_id}",
            f"Выгрузи список из таблицы {table_raw}",
        ]
    return modified_schema, random.choice(templates), ["UNKNOWN_TABLE"]


def pick_missing_column(blocks: list[tuple[str, list[str]]]) -> tuple[str, str, str]:
    target_index = random.randrange(len(blocks))
    table_raw, columns = blocks[target_index]
    existing_cols = {extract_column_name(col).lower() for col in columns}
    if len(columns) >= 2 and random.random() < 0.50:
        removed_idx = random.randrange(len(columns))
        missing_col = extract_column_name(columns[removed_idx])
        kept = [col for idx, col in enumerate(columns) if idx != removed_idx]
        mod_blocks = [(table_raw, kept) if idx == target_index else block for idx, block in enumerate(blocks)]
        return table_raw, missing_col, format_schema_blocks(mod_blocks)
    candidates = [key for key in COLUMN_TRANSLATIONS if key not in existing_cols]
    missing_col = random.choice(candidates) if candidates else "custom_attribute"
    return table_raw, missing_col, format_schema_blocks(blocks)


def generate_dynamic_unknown_column(blocks: list[tuple[str, list[str]]]) -> tuple[str, str, list[str]]:
    table_raw, missing_col, modified_schema = pick_missing_column(blocks)
    table_ru = translate_name(table_raw, TABLE_TRANSLATIONS)
    col_ru = translate_name(missing_col, COLUMN_TRANSLATIONS)
    text_val = random.choice(TEXT_FILTER_VALUES)
    if random.random() < 0.70:
        templates = [
            f"Покажи {col_ru} для каждого {table_ru}",
            f"Выведи {col_ru} всех {table_ru}",
            f"Найди {table_ru} с {col_ru} {text_val}",
            f"Отсортируй {table_ru} по {col_ru}",
        ]
    else:
        templates = [
            f"Отфильтруй {table_ru} по полю {missing_col} равному 100",
            f"Покажи атрибут {missing_col} из таблицы {table_raw}",
            f"Найди {table_ru} с полем {missing_col}",
        ]
    return modified_schema, random.choice(templates), ["UNKNOWN_COLUMN"]


def generate_multilabel_update_or_vague(blocks: list[tuple[str, list[str]]], roll: float) -> tuple[str, str, list[str]]:
    table_raw, columns = random.choice(blocks)
    table_ru = translate_name(table_raw, TABLE_TRANSLATIONS)
    col_ru = translate_name(extract_column_name(random.choice(columns)), COLUMN_TRANSLATIONS)
    schema_text = format_schema_blocks(blocks)
    if roll < 0.35:
        adj = random.choice(["старые", "лишние", "плохие", "неактивные", "старьё"])
        return schema_text, random.choice([f"Удали {adj} записи из {table_ru}", f"Удали {adj} {table_ru}"]), ["VAGUE", "MISSING_CRITERION"]
    if roll < 0.70:
        return schema_text, random.choice([f"Обнови {col_ru} у {table_ru}", f"Измени {col_ru} в {table_ru}", f"Поменяй {col_ru} для {table_ru}"]), ["MISSING_VALUE", "MISSING_CRITERION"]
    t_raw, missing_col, mod_schema = pick_missing_column(blocks)
    t_ru = translate_name(t_raw, TABLE_TRANSLATIONS)
    c_ru = translate_name(missing_col, COLUMN_TRANSLATIONS)
    adj = random.choice(["лучших", "свежие", "крупных", "популярных"])
    return mod_schema, f"Покажи {adj} {t_ru} по {c_ru}", ["UNKNOWN_COLUMN", "VAGUE"]


def generate_multilabel_defect(blocks: list[tuple[str, list[str]]]) -> tuple[str, str, list[str]]:
    roll = random.random()
    if roll < 0.80:
        return generate_multilabel_update_or_vague(blocks, roll)
    table_raw, _ = random.choice(blocks)
    table_ru = translate_name(table_raw, TABLE_TRANSLATIONS)
    if roll < 0.90:
        templates = [f"Удали его из таблицы {table_ru}", f"Обнови их статус в {table_ru}", "Удали этих пользователей"]
        return format_schema_blocks(blocks), random.choice(templates), ["ATTACH", "MISSING_CRITERION"]
    missing_table, mod_schema = pick_missing_table(blocks)
    return mod_schema, f"Удали записи из таблицы {missing_table}", ["UNKNOWN_TABLE", "MISSING_CRITERION"]


def generate_single_language_defect(
    table_ru: str, column_ru: str, value_str: str, value_id: int, roll: float
) -> tuple[str, list[str]]:
    if roll < 0.60:
        return generate_vague_sample(table_ru)
    if roll < 0.72:
        return generate_attach_sample(table_ru)
    if roll < 0.83:
        return generate_missing_value_sample(table_ru, column_ru, value_id)
    return generate_missing_criterion_sample(table_ru, value_str)


def generate_defect_sample(
    blocks: list[tuple[str, list[str]]], value_str: str, value_id: int
) -> tuple[str, str, list[str]]:
    schema_text = format_schema_blocks(blocks)
    table_raw, columns = random.choice(blocks)
    table_ru = translate_name(table_raw, TABLE_TRANSLATIONS)
    column_ru = translate_name(extract_column_name(random.choice(columns)), COLUMN_TRANSLATIONS)
    roll = random.random()
    if roll < 0.17:
        return generate_dynamic_unknown_table(blocks, value_id)
    if roll < 0.34:
        return generate_dynamic_unknown_column(blocks)
    if roll < 0.45:
        return schema_text, random.choice(OUT_OF_SCOPE_QUERIES), ["SCOPE"]
    if roll < 0.89:
        question, codes = generate_single_language_defect(table_ru, column_ru, value_str, value_id, roll)
        return schema_text, question, codes
    return generate_multilabel_defect(blocks)


def build_sample_record(
    sample_id: int, question: str, schema_text: str, db_type: str, codes: list[str]
) -> dict[str, Any]:
    return {
        "id": f"gen-v9-{sample_id:05d}",
        "question": question,
        "schema": schema_text,
        "db_type": db_type,
        "expected_status": derive_clarity(codes),
        "expected_codes": codes,
    }


def generate_split_records(schemas_subset: list[dict[str, Any]], count: int, start_id: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    sample_id = start_id
    while len(records) < count:
        schema_entry = random.choice(schemas_subset)
        blocks = parse_schema_blocks(schema_entry.get("db_schema") or schema_entry.get("schema", ""))
        if not blocks:
            continue
        value_str, value_id = random.choice(STATUSES), random.randint(1, 999)
        if random.random() < 0.40:
            mod_schema, question, codes = generate_clear_sample(blocks, value_str, value_id)
        else:
            mod_schema, question, codes = generate_defect_sample(blocks, value_str, value_id)
        records.append(build_sample_record(sample_id, question, mod_schema, schema_entry.get("db_type", "postgresql"), codes))
        sample_id += 1
    return records


def write_jsonl_file(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def generate_dataset_v9() -> None:
    random.seed(42)
    schemas_data = load_schemas(SCHEMAS_FILE)
    random.shuffle(schemas_data)
    split_point = int(len(schemas_data) * 0.8)
    train_val_schemas, test_schemas = schemas_data[:split_point], schemas_data[split_point:]
    print(f"Схем для train/val: {len(train_val_schemas)} | Схем строго для test: {len(test_schemas)}")
    train_val_records = generate_split_records(train_val_schemas, 13000, 1)
    test_records = generate_split_records(test_schemas, 2000, 13001)
    write_jsonl_file(OUTPUT_TRAIN, train_val_records[:11000])
    write_jsonl_file(OUTPUT_VAL, train_val_records[11000:])
    write_jsonl_file(OUTPUT_TEST, test_records)
    write_jsonl_file(OUTPUT_DATASET, train_val_records + test_records)
    print("Датасет v9 (15000 строк, 6 полей) успешно сгенерирован и разделен по схемам.")


if __name__ == "__main__":
    generate_dataset_v9()
