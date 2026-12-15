"""Menu, desenho do cubo, argumentos, avaliação e saída."""

import agent


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def condition_stats(records):
    """Resumo de uma condição: solução, repetição, inválidas e médias."""
    total = len(records)
    solved = [record for record in records if record["status"] == "solved"]
    repeated_games = sum(1 for record in records
                         if int(record.get("repetitions", 0)) > 0)
    invalid = sum(1 for record in records
                  if record["status"] == "invalid_response")
    return {
        "total": total,
        "solved": len(solved),
        "solved_pct": (100.0 * len(solved) / total) if total else None,
        "repeated_games": repeated_games,
        "repeated_pct": (100.0 * repeated_games / total) if total else None,
        "invalid": invalid,
        "mean_moves": mean(record["total_moves"] for record in solved),
        "mean_extra": mean(record["total_moves"] - record["difficulty"]
                           for record in solved),
    }


def summarize(records):
    """Estatísticas das seis condições pareadas, na ordem de agent.CONDITIONS."""
    groups = {}
    for record in records:
        key = (bool(record["rag"]), round(float(record["temperature"]), 6))
        groups.setdefault(key, []).append(record)
    rows = []
    for rag, temperature in agent.CONDITIONS:
        key = (rag, round(float(temperature), 6))
        stats = condition_stats(groups.get(key, []))
        rows.append({"rag": rag, "temperature": float(temperature), **stats})
    return {"total": len(records), "conditions": rows}
