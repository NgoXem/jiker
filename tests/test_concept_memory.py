"""
Unit test kiểm thử Bộ nhớ Ngữ nghĩa & Hồ sơ Cảm xúc (jiker/model/concept_memory.py).
"""

import os
import unittest
from jiker.model.concept_memory import SemanticConceptMemory


class TestSemanticConceptMemory(unittest.TestCase):
    def setUp(self):
        self.test_db = "test_memory.db"
        if os.path.exists(self.test_db):
            os.remove(self.test_db)
        self.memory = SemanticConceptMemory(db_path=self.test_db)

    def tearDown(self):
        if os.path.exists(self.test_db):
            os.remove(self.test_db)

    def test_entity_extraction(self):
        # Trích xuất tên
        self.memory.learn_from_message("Anh tên là Minh nè em!")
        profile = self.memory.get_profile_summary()
        self.assertEqual(profile.get("ten"), "Minh")

        # Trích xuất sở thích món ăn
        self.memory.learn_from_message("Anh thích ăn lẩu bò cay lắm đó nha.")
        profile = self.memory.get_profile_summary()
        self.assertEqual(profile.get("mon_an_thich"), "lẩu bò cay")

    def test_emotional_state_tracking(self):
        # Trạng thái ốm sốt
        self.memory.learn_from_message("Hôm nay anh bị sốt 39 độ mệt quá em ơi...")
        active_emo = self.memory.get_recent_active_emotion()
        self.assertIsNotNone(active_emo)
        self.assertEqual(active_emo["emotion_type"], "om_benh")

        # Kiểm tra điều chỉnh prompt phù hợp
        prompt = self.memory.build_smart_prompt("Anh đỡ hơn rồi nè")
        self.assertIn("[caring]", prompt)

    def test_semantic_search(self):
        self.memory.record_turn_with_vector(
            user_msg="Cuối tuần anh thích đi ăn kem bơ Đà Lạt",
            jiker_msg="Dạ em mê kem bơ lắm luôn á anh iu!"
        )
        self.memory.record_turn_with_vector(
            user_msg="Dự án Python của anh vừa gặp lỗi IndexError",
            jiker_msg="Để em xem code giúp anh nha!"
        )

        # Tìm kiếm liên quan đến kem bơ
        res = self.memory.find_relevant_turn("Anh thích ăn kem bơ")
        self.assertIsNotNone(res)
        self.assertIn("kem bơ Đà Lạt", res["user_msg"])


if __name__ == "__main__":
    unittest.main()
