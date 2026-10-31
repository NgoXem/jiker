"""
Quản lý Ký ức Cục bộ (On-Device Memory Store) cho Jiker:
- Ký ức ngắn hạn (Short-term): Lưu trữ và format lịch sử các lượt hội thoại gần nhất.
- Ký ức dài hạn (Long-term Episodic): Lưu các sự thật quan trọng về người dùng vào SQLite (tên, thói quen, sở thích, ngày kỷ niệm).
Hoàn toàn độc lập, chạy offline 100% bằng thư viện chuẩn sqlite3 của Python, phù hợp cho thiết bị di động.
"""

import sqlite3
import os
import time
from typing import List, Dict, Optional

class JikerMemoryStore:
    def __init__(self, db_path: str = "data/jiker_memory.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)) or ".", exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            # Bảng sự thật về người dùng (Facts)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS user_facts (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
            """)
            # Bảng lịch sử các lượt trò chuyện (Dialogue turns)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chat_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_msg TEXT NOT NULL,
                    jiker_msg TEXT NOT NULL,
                    mood TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
            """)
            conn.commit()

    def remember_fact(self, key: str, value: str):
        """Lưu hoặc cập nhật một thông tin về người dùng (ví dụ: 'so_thich': 'kem bo')."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO user_facts (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
            """, (key.strip().lower(), value.strip(), time.time()))
            conn.commit()

    def get_fact(self, key: str) -> Optional[str]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT value FROM user_facts WHERE key = ?", (key.strip().lower(),))
            row = cursor.fetchone()
            return row["value"] if row else None

    def get_all_facts(self) -> Dict[str, str]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT key, value FROM user_facts ORDER BY updated_at DESC LIMIT 10")
            return {row["key"]: row["value"] for row in cursor.fetchall()}

    def record_turn(self, user_msg: str, jiker_msg: str, mood: str = "caring"):
        """Ghi nhận một lượt trò chuyện vào lịch sử."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO chat_history (user_msg, jiker_msg, mood, created_at)
                VALUES (?, ?, ?, ?)
            """, (user_msg.strip(), jiker_msg.strip(), mood, time.time()))
            conn.commit()

    def get_recent_history(self, limit: int = 3) -> List[Dict[str, str]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT user_msg, jiker_msg, mood FROM chat_history
                ORDER BY id DESC LIMIT ?
            """, (limit,))
            rows = cursor.fetchall()
            # Đảo lại theo thứ tự thời gian cũ -> mới
            return [dict(r) for r in reversed(rows)]

    def build_context_prefix(self, current_user_msg: str, current_mood: str = "caring", max_history_turns: int = 0) -> str:
        """
        Ghép prompt Prefix chuẩn theo định dạng huấn luyện của Jiker SFT.
        """
        if max_history_turns == 0:
            return f"[{current_mood}] <user> {current_user_msg} <jiker>"

        context_parts = []

        # Ghép các sự thật nổi bật nếu có
        facts = self.get_all_facts()
        if facts:
            fact_str = ", ".join([f"{k}: {v}" for k, v in list(facts.items())[:3]])
            context_parts.append(f"[Ký ức: {fact_str}]")

        # Ghép lịch sử hội thoại gần nhất
        history = self.get_recent_history(limit=max_history_turns)
        for h in history:
            context_parts.append(f"<user> {h['user_msg']} <jiker> {h['jiker_msg']}")

        # Tin nhắn hiện tại
        context_parts.append(f"[{current_mood}] <user> {current_user_msg} <jiker>")
        return " ".join(context_parts)
