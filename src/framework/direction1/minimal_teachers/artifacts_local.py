def compact(rows):
    return [{k: v for k, v in r.items() if k not in ("history", "cuts")} for r in rows]
