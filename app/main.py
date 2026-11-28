"""Entry point: `python -m app.main`.

Phase 0: only config, logging and DB init. Bots, scheduler and Alpaca stream come later.
"""
from __future__ import annotations

import logging

from app.config import get_settings
from app.db.models import init_db
from app.logging_config import setup_logging

log = logging.getLogger(__name__)


def main() -> None:
    settings = get_settings()
    log_file = setup_logging(settings.log_level, settings.log_dir)
    init_db(settings.db_url)
    log.info("Portfolio Desk skeleton started (parser_mode=%s, log=%s)",
             settings.parser_mode, log_file)


if __name__ == "__main__":
    main()
