"""Bridge between the app and the browser's localStorage (see tutor/snapshot.py for what is stored and how it is packed)."""
from pathlib import Path

import streamlit.components.v1 as components

KEY = "mentora.last"
_comp = components.declare_component("mentora_local_store", path=str(Path(__file__).resolve().parent.parent / "components" / "local_store"))


def sync(write: str | None = None, write_id: str | None = None, clear_id: str | None = None, key: str = "mentora_local_store"):
    """Render the invisible frame. Returns {'blob', 'ack', 'clear_ack', 'ok'} once the browser has answered, else None."""
    return _comp(key_name=KEY, write=write, write_id=write_id, clear_id=clear_id, key=key, default=None)
