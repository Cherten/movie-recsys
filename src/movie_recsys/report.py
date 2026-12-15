"""Текст отчета по валидации. Цифры приходят из прогона, здесь только формулировки."""

from __future__ import annotations

import json
from pathlib import Path


def _num(value: object, digits: int = 3) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def _pct(part: int, total: int) -> str:
    if not total:
        return "—"
    return f"{100.0 * part / total:.1f}%"


def write_report(summary: dict, path: Path) -> None:
    window = summary["window"]
    choice = summary["choice"]
    personal = window["personal"]["n"]
    total = window["n_with_positive_inside"]
    lines = [
        "# Валидация бейзлайнов и моделей",
        "",
        "Скрипт `notebooks/02_validation.py`. "
        "Тестовое окно 9–22 августа 2021 в этот прогон не входит: "
        "строки с `last_watch_dt` от 9 августа отброшены до счета. "
        "Порог досмотра не двигался: 50% и 10 минут. "
        "Итог на августовском хвосте по-прежнему предварительный, "
        "потому что это окно уже открывали в EDA, а здесь оно даже не считалось.",
        "",
        "## Окно",
        "",
        "Башни и логарифм популярности в ретривере видят позитивы до 12 июля 2021. "
        "Ранкер учится на позитивах 12–25 июля. Сравнение контуров — на 26 июля–8 августа. "
        f"В этом окне позитив есть у {total} пользователей. "
        f"В персональное среднее входят {personal} ({_pct(personal, total)}), "
        f"у кого позитив уже был до 26 июля. "
        f"`no_history` — {window['no_history']['n']} ({_pct(window['no_history']['n'], total)}), "
        f"из них демографический топ {window['no_history']['n_demographic_list']}, "
        f"общий {window['no_history']['n_global_list']}. "
        f"`below_threshold` — {window['below_threshold']['n']} "
        f"({_pct(window['below_threshold']['n'], total)}), "
        f"демографический топ {window['below_threshold']['n_demographic_list']}, "
        f"общий {window['below_threshold']['n_global_list']}.",
        "",
        "Общий топ без жанрового потолка совпал с EDA: "
        f"NDCG@10 {_num(summary['eda_check']['global_ndcg@10'], 4)} "
        f"на {summary['eda_check']['n']} пользователях, "
        f"в объединении десяток {summary['eda_check']['coverage_items']} тайтлов. "
        "Демографический топ без потолка — "
        f"{_num(summary['eda_check']['demographic_ndcg@10'], 4)}.",
        "",
        "## Бейзлайны",
        "",
        "Ниже списки уже со сборкой десятки: уже начатое снято, "
        "жанр не занимает больше пяти позиций, "
        "пока ниже есть тайтл без этого жанра, нехватка добирается из более общего топа. "
        "Плюс 10% считается от этого общего топа, не от августовской цифры EDA.",
        "",
        _table(
            [
                ("Общий топ", summary["global"]),
                ("Демографический", summary["demographic"]),
                ("Lift", summary["lift"]),
            ]
        ),
        "",
        "Сетка lift на том же окне. В тест пойдет строка с наибольшим NDCG@10. "
        "При равенстве остается более ранняя пара: сначала меньший порог совместных позитивов, "
        "внутри него меньшая квота.",
        "",
        "| Порог | Квота | NDCG@10 | Recall@10 | Тайтлов в десятках |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["lift_grid"]:
        mark = ""
        if (
            row["min_count"] == summary["lift_selected"]["min_count"]
            and row["quota"] == summary["lift_selected"]["quota"]
        ):
            mark = " ←"
        lines.append(
            f"| {row['min_count']}{mark} | {row['quota']} | {_num(row['ndcg@10'])} | "
            f"{_num(row['recall@10'])} | {row['coverage_items']} |"
        )
    lines.extend(
        [
            "",
            f"Выбрано: порог {summary['lift_selected']['min_count']}, "
            f"квота {summary['lift_selected']['quota']}.",
            "",
            "На одном прошлом позитиве:",
            "",
            _history_table(summary),
            "",
            "## Ретривер",
            "",
            summary["retriever"]["text"],
            "",
            "| Глубина | Recall | Доля пользователей с попаданием |",
            "| --- | ---: | ---: |",
        ]
    )
    recall = summary["retriever"]["recall"]
    for depth in ("100", "200", "500"):
        row = recall[depth]
        lines.append(f"| {depth} | {_num(row['recall'])} | {_num(row['hitrate'])} |")
    lines.extend(
        [
            "",
            f"Средний размер квотированного пула — {_num(recall['mean_pool'], 1)}. "
            f"Пользователей без пула — {recall['n_missing']}. "
            "Ранкер видит первые 100 позиций этого пула. "
            "Recall на глубинах 200 и 500 почти совпал: "
            "после слияния состояний пул в среднем короче 200, квота 500 не набирается. "
            "Энкодер текста не размораживали: "
            "Recall@500 на этом прогоне не сравнивался с дообученным e5, "
            "полный дообучающий прогон multilingual-e5 в лимит машины не входил.",
            "",
            "## Ранкеры",
            "",
            "Оба ранкера получают одни и те же 100 кандидатов и одни и те же поля: "
            "скор ретривера, близость к позитивам истории, пересечение жанров, совпадение типа, "
            "возраст, `kids_flg`, год выпуска. Сырого числа досмотров нет. "
            "Списочная сеть учится 4 эпохи, CatBoost — YetiRank, 120 деревьев.",
            "",
            _table(
                [
                    ("Списочная сеть", summary["network"]),
                    ("CatBoost", summary["catboost"]),
                    ("Lift", summary["lift"]),
                    ("Общий топ", summary["global"]),
                ]
            ),
            "",
            choice["reason"],
            "",
            f"Порог плюс 10% к общему топу на этом окне — {_num(choice['plus_10_ndcg@10'])}. "
            "На валидации он справочный: контур выбирается сравнением с lift, "
            "а плюс 10% проверяется на тесте, который этот скрипт не открывает.",
            "",
        ]
    )
    if summary["choice"]["contour"] == "catboost":
        lines.extend(
            ["Вклад полей YetiRank на обучающем пуле:", "", "| Поле | Важность |", "| --- | ---: |"]
        )
        for row in summary["catboost_importance"][:8]:
            lines.append(f"| `{row['feature']}` | {_num(row['importance'], 1)} |")
        lines.append("")
    rare = summary.get("rare")
    if rare is not None:
        lines.extend(
            [
                "## Редкие тайтлы",
                "",
                "Редкий позитив — позитив окна вне топ-100 по числу позитивов до отсечки. "
                "Голова — позитив окна внутри этого топ-100. "
                f"Ранкер видит первые {rare['depth']} кандидатов ретривера. "
                "Десятка — список CatBoost после сборки.",
                "",
                "| Группа | Пар | Дошли до ретривера | Дошли до ранкера | "
                "Попали в десятку | Из дошедших до ранкера |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
                _reach_row("Редкие", rare["tail"]),
                _reach_row("Голова", rare["head"]),
                "",
                _reach_prose(rare),
                "",
            ]
        )
    lines.extend(
        [
            "## Что зафиксировано до теста",
            "",
            f"В тест идет `{choice['contour']}`. "
            "Параметры выше повторно не подбираются. "
            "Пока пороги приемки не пройдены, рабочий список — общий топ. "
            "Выбранный контур идет в тест, чтобы эти пороги снять, и не заменяет топ заранее. "
            "Перед тестом его нужно обучить заново: башни до 26 июля, "
            "ранкер на 26 июля–8 августа, если в тест идет не lift. "
            "Этот пересчет скрипт не делает и августовские метрики не пишет.",
            "",
            f"Время прогона — {summary['runtime_min']} мин. Устройство ретривера — CPU, "
            "чтобы повтор на этой машине не зависел от GPU.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _table(rows: list[tuple[str, dict]]) -> str:
    header = (
        "| Контур | NDCG@10, история | Recall@10 | Тайтлов | Хвост вне топ-100 | "
        "NDCG@10, все с позитивом в окне |"
    )
    align = "| --- | ---: | ---: | ---: | ---: | ---: |"
    body = []
    for name, metrics in rows:
        personal = metrics["personal"]
        everyone = metrics["all_users"]
        body.append(
            f"| {name} | {_num(personal['ndcg@10'])} | {_num(personal['recall@10'])} | "
            f"{personal['coverage_items']} | {_num(personal['tail_ndcg@10'])} | "
            f"{_num(everyone['ndcg@10'])} |"
        )
    return "\n".join([header, align, *body])


def _history_table(summary: dict) -> str:
    lines = [
        "| Прошлых позитивов | Пользователей | Общий топ | Демографический | "
        "Lift | Сеть | CatBoost |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    order = (("1", "1"), ("2_3", "2–3"), ("4_10", "4–10"), ("gt_10", "больше 10"))
    methods = ("global", "demographic", "lift", "network", "catboost")
    for key, title in order:
        bucket = summary["global"]["personal"]["by_history"][key]
        cells = [title, str(bucket["n"])]
        for method in methods:
            cells.append(_num(summary[method]["personal"]["by_history"][key]["ndcg@10"]))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _share(part: int, total: int) -> str:
    if not total:
        return "—"
    return f"{100.0 * part / total:.1f}%"


def _reach_row(title: str, row: dict) -> str:
    return (
        f"| {title} | {row['pairs']} | {_share(row['in_retrieved'], row['pairs'])} | "
        f"{_share(row['in_ranker'], row['pairs'])} | {_share(row['in_ten'], row['pairs'])} | "
        f"{_share(row['ranker_and_ten'], row['in_ranker'])} |"
    )


def _reach_prose(rare: dict) -> str:
    tail = rare["tail"]
    head = rare["head"]
    return (
        f"Редких пар {tail['pairs']} у {tail['users']} пользователей, "
        f"головных пар {head['pairs']} у {head['users']}. "
        "Пара дошла до ретривера, если тайтл есть в слитом пуле, "
        "и до ранкера, если он среди первых 100. "
        "Десятка — уже собранный список CatBoost. "
        f"У редких до ранкера доходит {_share(tail['in_ranker'], tail['pairs'])}, "
        f"у головы {_share(head['in_ranker'], head['pairs'])}. "
        "Весь слитый пул добавляет редким мало: "
        f"{_share(tail['in_retrieved'], tail['pairs'])} против "
        f"{_share(tail['in_ranker'], tail['pairs'])} в первой сотне. "
        "Сначала менять поиск. Ранкер второй: из дошедшей головы в десятке остается "
        f"{_share(head['ranker_and_ten'], head['in_ranker'])}, из дошедшего хвоста "
        f"{_share(tail['ranker_and_ten'], tail['in_ranker'])}."
    )


def dump_json(summary: dict, path: Path) -> None:
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
