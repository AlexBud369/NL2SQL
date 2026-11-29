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
OUTPUT_DATASET = DATA_DIR / "dataset_v8.jsonl"
OUTPUT_TRAIN = DATA_DIR / "train.jsonl"
OUTPUT_VAL = DATA_DIR / "val.jsonl"
OUTPUT_TEST = DATA_DIR / "test.jsonl"

TABLE_RE = re.compile(r"TABLE\s+([A-Za-z0-9_]+)\s*:\s*(.*?)(?=\s*\|\s*TABLE\s|$)", re.I)
CONSTRAINT_PREFIXES = ("FOREIGN", "PRIMARY", "UNIQUE", "CHECK", "CONSTRAINT", "KEY ")

TABLE_TRANSLATIONS: dict[str, tuple[str, ...]] = {
    "airlines": ("авиакомпании", "авиалинии", "перевозчики"),
    "airports": ("аэропорты", "аэродромы", "терминалы"),
    "aircraft": ("самолеты", "воздушные суда", "лайнеры"),
    "routes": ("маршруты", "направления", "рейсовые пути"),
    "flights": ("рейсы", "полеты", "вылеты"),
    "passengers": ("пассажиры", "клиенты", "путешественники"),
    "bookings": ("бронирования", "брони", "заказы билетов"),
    "tickets": ("билеты", "посадочные талоны"),
    "customers": ("клиенты", "покупатели", "заказчики", "пользователи"),
    "orders": ("заказы", "покупки", "сделки"),
    "products": ("товары", "продукты", "позиции", "номенклатура"),
    "categories": ("категории", "разделы", "группы товаров"),
    "doctors": ("врачи", "доктора", "специалисты", "медики"),
    "patients": ("пациенты", "больные", "посетители клиники"),
    "appointments": ("приемы", "записи", "визиты к врачу"),
    "departments": ("отделы", "подразделения", "департаменты"),
    "employees": ("сотрудники", "работники", "персонал", "штат"),
    "salaries": ("зарплаты", "оклады", "выплаты сотрудникам"),
    "courses": ("курсы", "дисциплины", "учебные программы"),
    "students": ("студенты", "учащиеся", "слушатели"),
    "hotels": ("отели", "гостиницы", "хостелы"),
    "rooms": ("номера", "комнаты", "апартаменты"),
    "accounts": ("счета", "аккаунты", "профили пользователей"),
    "transactions": ("транзакции", "переводы", "платежи", "операции"),
    "cars": ("автомобили", "машины", "транспортные средства"),
    "warehouses": ("склады", "складские комплексы", "хранилища"),
    "users": ("пользователи", "клиенты", "учетные записи"),
    "events": ("события", "логи", "записи активности"),
    "sales": ("продажи", "сделки", "торговые операции"),
}

COLUMN_TRANSLATIONS: dict[str, tuple[str, ...]] = {
    "id": ("ID", "идентификатор", "номер", "код"),
    "name": ("имя", "название", "наименование", "фио"),
    "price": ("цена", "стоимость", "тариф"),
    "amount": ("сумма", "размер платежа", "объем"),
    "salary": ("зарплата", "оклад", "ставка"),
    "date": ("дата", "время", "период"),
    "status": ("статус", "состояние", "текущий статус"),
    "rating": ("рейтинг", "оценка", "балл"),
    "city": ("город", "населенный пункт"),
    "quantity": ("количество", "число единиц", "остаток"),
    "created_at": ("дата создания", "время добавления"),
    "sale_date": ("дата продажи", "день сделки"),
    "hire_date": ("дата найма", "день приема на работу"),
}

VAGUE_ADJECTIVES = [
    "лучшие", "популярные", "хорошие", "выгодные", "высокие",
    "низкие", "дешевые", "дорогие", "опытные", "надежные",
    "эффективные", "прибыльные", "успешные", "ключевые", "перспективные",
    "старые", "свежие", "крупные", "слабые", "активные", "важные", "недавние",
    "нормальные", "стандартные", "адекватные", "последние",
]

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


def generate_unconditional_clear(table_ru: str, table_raw: str) -> tuple[str, list[str]]:
    templates = [
        f"Покажи всех {table_ru}",
        f"Выведи список всех {table_ru} из базы",
        f"Выгрузи все {table_ru} из каталога",
        f"Покажи все {table_ru} из справочника",
        f"Выгрузи таблицу {table_raw}",
        f"Дай список всех записей в таблице {table_ru}",
        f"Выведи количество активных {table_ru} в системе",
        f"Посчитай средний чек по {table_ru}",
        f"Покажи количество {table_ru} по дням",
        f"Выведи {table_ru} по месяцам",
    ]
    return random.choice(templates), []


def generate_contrastive_value_clear(table_ru: str, column_ru: str, value_num: int, year: int) -> tuple[str, list[str]]:
    templates = [
        f"Найди {table_ru} с {column_ru} больше {value_num}",
        f"Покажи {table_ru} где {column_ru} меньше {value_num}",
        f"Выведи {table_ru}, зарегистрированных после {year}-01-01",
        f"Покажи {table_ru} где {column_ru} равен {value_num}",
        f"Найди {table_ru} с {column_ru} от {value_num} до {value_num + 500}",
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
    if roll < 0.28:
        question, codes = generate_unconditional_clear(table_ru, table_raw)
    elif roll < 0.58:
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


def generate_dynamic_unknown_table(blocks: list[tuple[str, list[str]]], value_id: int) -> tuple[str, str, list[str]]:
    if len(blocks) < 2:
        table_raw = "nonexistent_registry"
        modified_schema = format_schema_blocks(blocks)
    else:
        removed_index = random.randrange(len(blocks))
        table_raw = blocks[removed_index][0]
        remaining_blocks = [block for idx, block in enumerate(blocks) if idx != removed_index]
        modified_schema = format_schema_blocks(remaining_blocks)

    table_ru = translate_name(table_raw, TABLE_TRANSLATIONS)
    templates = [
        f"Покажи все записи из таблицы {table_raw}",
        f"Найди данные в таблице {table_raw} где id={value_id}",
        f"Выгрузи список {table_ru} из таблицы {table_raw}",
        f"Покажи данные из {table_raw}",
    ]
    return modified_schema, random.choice(templates), ["UNKNOWN_TABLE"]


def remove_random_column(blocks: list[tuple[str, list[str]]], target_index: int) -> tuple[str, str, list[tuple[str, list[str]]]]:
    table_raw, columns = blocks[target_index]
    if len(columns) < 2:
        return table_raw, "unknown_attribute", blocks
    removed_col_index = random.randrange(len(columns))
    missing_col = extract_column_name(columns[removed_col_index])
    kept_columns = [col for idx, col in enumerate(columns) if idx != removed_col_index]
    modified_blocks = [(table_raw, kept_columns) if idx == target_index else block for idx, block in enumerate(blocks)]
    return table_raw, missing_col, modified_blocks


def generate_dynamic_unknown_column(blocks: list[tuple[str, list[str]]]) -> tuple[str, str, list[str]]:
    table_raw, missing_col, modified_blocks = remove_random_column(blocks, random.randrange(len(blocks)))
    table_ru = translate_name(table_raw, TABLE_TRANSLATIONS)
    col_ru = translate_name(missing_col, COLUMN_TRANSLATIONS)
    templates = [
        f"Отфильтруй {table_ru} по полю {missing_col} равному 100",
        f"Покажи атрибут {missing_col} из таблицы {table_raw}",
        f"Выведи {table_ru}, отсортированных по {col_ru}",
        f"Найди {table_ru} с полем {missing_col}",
    ]
    return format_schema_blocks(modified_blocks), random.choice(templates), ["UNKNOWN_COLUMN"]


def generate_multilabel_update_or_vague(
    blocks: list[tuple[str, list[str]]], roll: float
) -> tuple[str, str, list[str]]:
    table_raw, columns = random.choice(blocks)
    table_ru = translate_name(table_raw, TABLE_TRANSLATIONS)
    col_ru = translate_name(extract_column_name(random.choice(columns)), COLUMN_TRANSLATIONS)
    schema_text = format_schema_blocks(blocks)
    if roll < 0.35:
        adjective = random.choice(["старые", "лишние", "плохие", "неактивные", "старьё"])
        templates = [f"Удали {adjective} записи из {table_ru}", f"Удали {adjective} {table_ru}", f"Удали дубликаты в {table_ru}"]
        return schema_text, random.choice(templates), ["VAGUE", "MISSING_CRITERION"]
    if roll < 0.70:
        templates = [f"Обнови {col_ru} у {table_ru}", f"Измени {col_ru} в {table_ru}", f"Поменяй {col_ru} для {table_ru}"]
        return schema_text, random.choice(templates), ["MISSING_VALUE", "MISSING_CRITERION"]
    _, missing_col, mod_blocks = remove_random_column(blocks, random.randrange(len(blocks)))
    col_name_ru = translate_name(missing_col, COLUMN_TRANSLATIONS)
    adj = random.choice(["лучших", "свежие", "крупных", "популярных"])
    return format_schema_blocks(mod_blocks), f"Покажи {adj} {table_ru} по полю {col_name_ru} {missing_col}", ["UNKNOWN_COLUMN", "VAGUE"]


def generate_multilabel_defect(blocks: list[tuple[str, list[str]]]) -> tuple[str, str, list[str]]:
    roll = random.random()
    if roll < 0.80:
        return generate_multilabel_update_or_vague(blocks, roll)
    table_raw, _ = random.choice(blocks)
    table_ru = translate_name(table_raw, TABLE_TRANSLATIONS)
    if roll < 0.90:
        templates = [f"Удали его из таблицы {table_ru}", f"Обнови их статус в {table_ru}", "Удали этих пользователей"]
        return format_schema_blocks(blocks), random.choice(templates), ["ATTACH", "MISSING_CRITERION"]
    mod_schema, _, _ = generate_dynamic_unknown_table(blocks, 1)
    missing_table = blocks[0][0] if len(blocks) > 1 else "temp_logs"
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
    if roll < 0.16:
        return generate_dynamic_unknown_table(blocks, value_id)
    if roll < 0.32:
        return generate_dynamic_unknown_column(blocks)
    if roll < 0.44:
        return schema_text, random.choice(OUT_OF_SCOPE_QUERIES), ["SCOPE"]
    if roll < 0.90:
        question, codes = generate_single_language_defect(table_ru, column_ru, value_str, value_id, roll)
        return schema_text, question, codes
    return generate_multilabel_defect(blocks)


def build_sample_record(
    sample_id: int, question: str, schema_text: str, db_type: str, codes: list[str]
) -> dict[str, Any]:
    return {
        "id": f"gen-v8-{sample_id:05d}",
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
        if random.random() < 0.38:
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


def generate_dataset_v8() -> None:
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
    print("Датасет v8 (15000 строк, 6 полей) успешно сгенерирован и разделен по схемам.")


if __name__ == "__main__":
    generate_dataset_v8()
