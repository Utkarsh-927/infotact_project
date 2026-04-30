"""
tests/conftest.py
──────────────────
Shared pytest fixtures and configuration.
Sets dummy environment variables so tests run without real API keys.
"""

import os
import pytest

# Inject dummy secrets before any app module is imported
os.environ.setdefault("LLM_PROVIDER", "anthropic")
os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-test-key-for-unit-tests")
os.environ.setdefault("OPENAI_API_KEY", "sk-test-key-for-unit-tests")
os.environ.setdefault("MAX_ITERATIONS", "3")
os.environ.setdefault("LOG_LEVEL", "WARNING")
