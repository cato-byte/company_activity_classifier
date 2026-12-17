# Contributing

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest
```

The tests use a small invented register, so they need neither the Internet nor much memory.

Each module has one role, listed in `src/company_activity/__init__.py`. To add a model, write a function
in `models.py` and add it to `MODELS`: the `experiment` command then compares it with the others.

Please open an issue before a large change.
