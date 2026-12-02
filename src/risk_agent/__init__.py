"""Banking Risk Agent: a coordinator that calls the portfolio's models as MCP tools."""

import logging

# Gemini's client logs every request at INFO ("HTTP Request: POST ...", "AFC is enabled ...").
for _name in ("httpx", "google_genai", "google_genai.models"):
    logging.getLogger(_name).setLevel(logging.WARNING)
