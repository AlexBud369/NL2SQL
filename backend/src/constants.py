from __future__ import annotations

CODES_ORDER: list[str] = [
    "UNKNOWN_TABLE",
    "UNKNOWN_COLUMN",
    "SCOPE",
    "VAGUE",
    "ATTACH",
    "MISSING_VALUE",
    "MISSING_CRITERION",
]

AMBIGUOUS_CODES: frozenset[str] = frozenset(
    {
        "UNKNOWN_TABLE",
        "UNKNOWN_COLUMN",
        "SCOPE",
        "VAGUE",
        "ATTACH",
    }
)

INCOMPLETE_CODES: frozenset[str] = frozenset(
    {
        "MISSING_VALUE",
        "MISSING_CRITERION",
    }
)

PENALTIES: dict[str, float] = {
    "UNKNOWN_TABLE": 0.50,
    "UNKNOWN_COLUMN": 0.40,
    "SCOPE": 0.35,
    "VAGUE": 0.30,
    "ATTACH": 0.30,
    "MISSING_VALUE": 0.40,
    "MISSING_CRITERION": 0.25,
    "MISSING_TIME": 0.35,
    "RANKING_SPEC": 0.25,
    "MISSING_AGG": 0.25,
    "MISSING_SORT": 0.20,
    "MISSING_LIMIT": 0.15,
}

REASON_TEMPLATES: dict[str, str] = {
    "UNKNOWN_TABLE": "Указанная таблица отсутствует в выбранной схеме базы данных.",
    "UNKNOWN_COLUMN": "Указанная колонка или атрибут отсутствует в таблице.",
    "SCOPE": "Запрос не относится к тематике базы данных либо содержит неоднозначную область выборки.",
    "VAGUE": "Использовано субъективное или размытое определение, требующее точного порога или критерия.",
    "ATTACH": "Неоднозначная привязка: запрос ссылается на объект из предыдущего контекста.",
    "MISSING_VALUE": "Отсутствуют обязательные значения для условия фильтрации, добавления или обновления строки.",
    "MISSING_CRITERION": "Отсутствует критерий или условие фильтрации (WHERE) для деструктивной операции.",
    "MISSING_TIME": "Не указан конкретный временной интервал или дата.",
    "RANKING_SPEC": "Не указаны параметры топа/ранжирования.",
    "MISSING_AGG": "Не указана функция агрегации.",
    "MISSING_SORT": "Не указано поле сортировки.",
    "MISSING_LIMIT": "Не указан лимит строк.",
}

CLARIFICATION_TEMPLATES: dict[str, str] = {
    "UNKNOWN_TABLE": "Уточните, с какой именно таблицей из схемы требуется выполнить операцию.",
    "UNKNOWN_COLUMN": "Уточните корректное имя атрибута или колонки.",
    "SCOPE": "Сформулируйте запрос в терминах доступных таблиц и полей базы данных.",
    "VAGUE": "Укажите конкретное числовое значение, дату или точный критерий отбора вместо размытой формулировки.",
    "ATTACH": "Уточните конкретный объект или запись, к которой относится запрос.",
    "MISSING_VALUE": "Укажите конкретное значение для условия сравнения или обязательных полей записи.",
    "MISSING_CRITERION": "Задайте условие фильтрации строк (например, по ID, дате или статусу).",
    "MISSING_TIME": "Укажите точные даты начала и конца периода.",
    "RANKING_SPEC": "Укажите количество записей и поле сортировки.",
    "MISSING_AGG": "Укажите функцию агрегации.",
    "MISSING_SORT": "Укажите поле сортировки.",
    "MISSING_LIMIT": "Укажите лимит строк.",
}
