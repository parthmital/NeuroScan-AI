"""The real API with a fake inference engine, for the browser tests in Frontend/e2e.

Needs no model weights. Data goes to a temporary folder that is removed on exit.
Run from Backend/: python -m tests.e2e_server --port 8010
"""

import argparse
import secrets
import tempfile
from pathlib import Path

import uvicorn
from cryptography.fernet import Fernet

from neuroscan.app import create_app
from neuroscan.config import Settings
from tests.conftest import FakeEngine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8010)
    port = parser.parse_args().port
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        settings = Settings(
            environment="development",
            jwt_secret=secrets.token_urlsafe(48),
            data_encryption_key=Fernet.generate_key().decode(),
            database_url=f"sqlite:///{Path(folder, 'e2e.db')}",
            upload_dir=Path(folder, "uploads"),
            # Every test registers its own account from one address.
            auth_rate_limit_per_minute=1000,
            log_level="WARNING",
        )
        uvicorn.run(
            create_app(settings, processor=FakeEngine()),
            host="127.0.0.1",
            port=port,
            log_config=None,
        )


if __name__ == "__main__":
    main()
