"""
Kiểm thử Unit Test cho hệ thống Ký ức Cục bộ (On-Device Memory Store).
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from jiker.model.memory import JikerMemoryStore

def test_memory_store():
    test_db = "data/test_memory.db"
    if os.path.exists(test_db):
        os.remove(test_db)

    mem = JikerMemoryStore(db_path=test_db)

    # Kiểm tra lưu và đọc sự thật về người dùng
    mem.remember_fact("ten", "Minh")
    mem.remember_fact("so_thich", "Kem bơ")
    assert mem.get_fact("ten") == "Minh"
    assert mem.get_fact("so_thich") == "Kem bơ"
    print("[Memory Test] Lưu và đọc Facts thành công!")

    # Kiểm tra ghi nhận lịch sử hội thoại
    mem.record_turn("Anh mệt quá em ơi...", "Thương anh quá à, mau tắm rồi nghỉ ngơi nha!", mood="caring")
    history = mem.get_recent_history(limit=1)
    assert len(history) == 1
    assert history[0]["mood"] == "caring"
    print("[Memory Test] Ghi nhận lịch sử hội thoại thành công!")

    # Kiểm tra ghép chuỗi Context Prefix
    prefix = mem.build_context_prefix("Hôm nay ăn gì em?", current_mood="playful", max_history_turns=1)
    assert "Minh" in prefix or "Kem bơ" in prefix
    assert "Hôm nay ăn gì em?" in prefix
    print(f"[Memory Test] Chuỗi Prefix được format: {prefix[:80]}...")

    if os.path.exists(test_db):
        os.remove(test_db)

if __name__ == "__main__":
    test_memory_store()
    print("Test memory hoàn tất thành công.")
