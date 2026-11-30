def fit_writer_input(ids):
    limit = 16384 - 1024
    if len(ids) <= limit:
        return ids
    print(f"Optimizer context shortened from {len(ids)} to {limit} tokens", flush=True)
    return ids[:limit // 2] + ids[-(limit // 2):]
