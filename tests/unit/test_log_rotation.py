"""Verify the configured application log has bounded rotation."""

import logging

import config


def test_log_rotation_keeps_only_configured_backups(tmp_path):
    assert config._file.maxBytes == 10 * 1024 * 1024
    assert config._file.backupCount == 3
    path = tmp_path / "server.log"
    handler = config._create_log_file_handler(str(path), max_bytes=80, backup_count=2)
    logger = logging.Logger("rotation-test")
    logger.addHandler(handler)
    try:
        for index in range(10):
            logger.warning("entry %s %s", index, "x" * 30)
    finally:
        handler.close()
    files = sorted(item.name for item in tmp_path.iterdir())
    assert files == ["server.log", "server.log.1", "server.log.2"]
    assert "entry 9" in path.read_text(encoding="utf-8")
