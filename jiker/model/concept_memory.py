"""
Hệ thống Ký ức Ngữ nghĩa & Hồ sơ Tâm lý Người dùng (Semantic Concept Memory Store) cho Jiker.

Các khả năng cốt lõi:
1. Trích xuất Thực thể & Sở thích đa diện (User Profile: Tên, Nghề nghiệp, Ẩm thực, Thói quen).
2. Theo dõi Trạng thái Cảm xúc Động (Emotional State Tracker: stress, ốm sốt, hân hoan, cô đơn).
3. Truy hồi Tương đồng Ngữ nghĩa (Cosine Similarity Retrieval) hoàn toàn offline trên SQLite.
4. Định hình Ngữ cảnh Tương thích SFT không làm loãng cấu trúc prefix.
"""

import sqlite3
import os
import time
import math
import re
from typing import List, Dict, Optional, Tuple, Any


class SemanticConceptMemory:
    """Bộ nhớ Ngữ nghĩa và Trí tuệ Cảm xúc lưu trữ cục bộ."""

    # Từ khóa nhận diện thực thể
    ENTITY_PATTERNS = [
        ("ten", r"(?:anh tên là|tên anh là|cứ gọi anh là)\s+([A-ZÀ-Ỹa-zà-ỹ\s]+?)(?:[\.,!\?]|\s+nha|\s+nhé|$)"),
        ("nghe_nghiep", r"(?:anh làm|anh là)\s+(?:kỹ sư|lập trình viên|bác sĩ|giáo viên|sinh viên|coder|dev|designer|nhân viên)\s*([A-Za-z\s]*)"),
        ("mon_an_thich", r"(?:anh thích ăn|anh mê món|món tủ của anh là)\s+([A-ZÀ-Ỹa-zà-ỹ\s]+?)(?:[\.,!\?]|\s+nè|\s+lắm|$)"),
        ("do_uong_thich", r"(?:anh thích uống|anh hay uống)\s+([A-ZÀ-Ỹa-zà-ỹ\s]+?)(?:[\.,!\?]|\s+nè|\s+lắm|$)"),
        ("so_thich", r"(?:sở thích của anh là|anh thích|anh hay)\s+(?:đi\s+)?([A-ZÀ-Ỹa-zà-ỹ\s]+?)(?:[\.,!\?]|\s+vào cuối tuần|\s+lắm|$)"),
    ]

    # Từ khóa nhận diện trạng thái cảm xúc
    EMOTION_PATTERNS = [
        ("om_benh", r"(?:anh bị sốt|sốt \d+ độ|bị ốm|đau đầu|đau họng|cảm cúm|đang sốt)"),
        ("kiet_suc", r"(?:mệt đứt cả hơi|đuối sức|kiệt sức|mệt quá rồi|mệt mỏi quá|làm việc cả ngày)"),
        ("ap_luc_cong_viec", r"(?:sếp mắng|áp lực quá|bị deadline|stress quá|bực mình quá)"),
        ("vui_mung", r"(?:được thăng chức|tăng lương|đạt giải|vui quá em ơi|thành công rồi)"),
        ("co_don", r"(?:cô đơn quá|buồn quá|không ai hiểu|tâm trạng không tốt)"),
    ]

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
            # Bảng hồ sơ người dùng (User Profile)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS user_profile (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    category TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
            """)
            # Bảng trạng thái cảm xúc theo thời gian
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS user_emotions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    emotion_type TEXT NOT NULL,
                    trigger_text TEXT NOT NULL,
                    timestamp REAL NOT NULL
                )
            """)
            # Bảng nhật ký hội thoại & vector biểu diễn từ vựng
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS conversation_vectors (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_msg TEXT NOT NULL,
                    jiker_msg TEXT NOT NULL,
                    bow_tokens TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
            """)
            conn.commit()

    @staticmethod
    def _tokenize_bow(text: str) -> List[str]:
        """Tách từ đơn giản cho Bag-of-Words similarity."""
        return [w for w in re.findall(r"\w+", text.lower()) if len(w) > 1]

    def learn_from_message(self, user_text: str):
        """Phân tích và tự động học thông tin mới từ tin nhắn của người dùng."""
        now = time.time()
        lower = user_text.lower()

        # 1. Trích xuất thực thể hồ sơ
        with self._get_connection() as conn:
            cursor = conn.cursor()
            for key, pattern in self.ENTITY_PATTERNS:
                m = re.search(pattern, user_text, re.IGNORECASE)
                if m:
                    val = m.group(1).strip()
                    val = re.sub(r"(\s+(?:nè|nhé|nha|em|ạ|ơi|á|đó|lắm))+$", "", val, flags=re.IGNORECASE).strip()
                    if 2 <= len(val) <= 50:
                        cursor.execute("""
                            INSERT INTO user_profile (key, value, category, updated_at)
                            VALUES (?, ?, ?, ?)
                            ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                        """, (key, val, "profile", now))

            # 2. Nhận diện trạng thái cảm xúc
            for emotion_type, pattern in self.EMOTION_PATTERNS:
                if re.search(pattern, lower):
                    cursor.execute("""
                        INSERT INTO user_emotions (emotion_type, trigger_text, timestamp)
                        VALUES (?, ?, ?)
                    """, (emotion_type, user_text.strip(), now))
                    break
            conn.commit()

    def record_turn_with_vector(self, user_msg: str, jiker_msg: str):
        """Lưu lại lượt trò chuyện kèm biểu diễn Bag-of-Words phục vụ tìm kiếm tương đồng."""
        tokens = " ".join(self._tokenize_bow(user_msg))
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO conversation_vectors (user_msg, jiker_msg, bow_tokens, created_at)
                VALUES (?, ?, ?, ?)
            """, (user_msg.strip(), jiker_msg.strip(), tokens, time.time()))
            conn.commit()

    def get_recent_active_emotion(self, max_age_seconds: float = 3600.0) -> Optional[Dict[str, Any]]:
        """Lấy trạng thái cảm xúc gần nhất nếu còn trong thời gian hiệu lực (mặc định 1 giờ)."""
        cutoff = time.time() - max_age_seconds
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT emotion_type, trigger_text, timestamp
                FROM user_emotions
                WHERE timestamp >= ?
                ORDER BY id DESC LIMIT 1
            """, (cutoff,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_profile_summary(self) -> Dict[str, str]:
        """Lấy toàn bộ hồ sơ đã biết về người dùng."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT key, value FROM user_profile ORDER BY updated_at DESC")
            return {row["key"]: row["value"] for row in cursor.fetchall()}

    def find_relevant_turn(self, query: str, threshold: float = 0.25) -> Optional[Dict[str, str]]:
        """Tìm lượt trò chuyện tương đồng ngữ nghĩa nhất (Cosine Similarity trên Bag-of-Words)."""
        q_tokens = set(self._tokenize_bow(query))
        if not q_tokens:
            return None

        best_score = 0.0
        best_row = None

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT user_msg, jiker_msg, bow_tokens FROM conversation_vectors ORDER BY id DESC LIMIT 50")
            for row in cursor.fetchall():
                doc_tokens = set(row["bow_tokens"].split())
                if not doc_tokens:
                    continue
                intersection = len(q_tokens & doc_tokens)
                denom = math.sqrt(len(q_tokens)) * math.sqrt(len(doc_tokens))
                score = intersection / denom if denom > 0 else 0.0
                if score > best_score:
                    best_score = score
                    best_row = row

        if best_row and best_score >= threshold:
            return {"user_msg": best_row["user_msg"], "jiker_msg": best_row["jiker_msg"], "score": best_score}
        return None

    def build_smart_prompt(self, current_user_msg: str, current_mood: str = "caring") -> str:
        """
        Tạo prefix hội thoại tối ưu:
        Duy trì đúng cấu trúc [{mood}] <user> {message} <jiker> mà vẫn tận dụng được cảm xúc nền.
        """
        # Nếu có trạng thái ốm sốt gần đây và người dùng hỏi ngắn/thăm hỏi
        active_emo = self.get_recent_active_emotion(max_age_seconds=1800.0) # 30 phút
        if active_emo and active_emo["emotion_type"] == "om_benh" and current_mood != "playful":
            current_mood = "caring"

        return f"[{current_mood}] <user> {current_user_msg} <jiker>"
