def mode(config: dict[str, str]) -> str:
    return config.get("mode", "unsafe")
