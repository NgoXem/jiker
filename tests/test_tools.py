"""
Unit test kiểm thử Bộ máy Công cụ & Giải toán an toàn (jiker/engine/tools.py).
"""

import unittest
from jiker.engine.tools import (
    SafeMathEvaluator,
    DateTimeLogicResolver,
    WordProblemSolver,
    JikerToolDispatcher
)


class TestJikerTools(unittest.TestCase):

    def test_safe_math_evaluator_basic(self):
        self.assertEqual(SafeMathEvaluator.evaluate("25 + 17"), 42)
        self.assertEqual(SafeMathEvaluator.evaluate("100 - 35"), 65)
        self.assertEqual(SafeMathEvaluator.evaluate("125 * 48"), 6000)
        self.assertEqual(SafeMathEvaluator.evaluate("100 / 4"), 25)
        self.assertEqual(SafeMathEvaluator.evaluate("2 ^ 10"), 1024)
        self.assertEqual(SafeMathEvaluator.evaluate("(10 + 5) * 4"), 60)

    def test_safe_math_evaluator_security(self):
        # Chặn các chuỗi nguy hiểm hoặc code injection
        self.assertIsNone(SafeMathEvaluator.evaluate("__import__('os').system('ls')"))
        self.assertIsNone(SafeMathEvaluator.evaluate("open('/etc/passwd').read()"))
        # Chặn chia cho số 0
        self.assertIsNone(SafeMathEvaluator.evaluate("10 / 0"))

    def test_datetime_logic_resolver(self):
        # 100 ngày nữa từ thứ Sáu -> Chủ nhật
        res = DateTimeLogicResolver.resolve_day_offset("Nếu hôm nay là thứ Sáu, thì 100 ngày nữa là thứ mấy?")
        self.assertIsNotNone(res)
        self.assertIn("Chủ nhật", res)

        # 45 ngày nữa từ thứ Hai -> thứ Năm (45 % 7 = 3; 0 + 3 = 3)
        res2 = DateTimeLogicResolver.resolve_day_offset("Hôm nay là thứ Hai, 45 ngày nữa là thứ mấy em?")
        self.assertIsNotNone(res2)
        self.assertIn("thứ Năm", res2)

        # 3 giờ chiều + 5 giờ nữa -> 8 giờ tối
        time_res = DateTimeLogicResolver.resolve_time_offset("Bây giờ là 3 giờ chiều, 5 giờ nữa là mấy giờ em?")
        self.assertIsNotNone(time_res)
        self.assertIn("8 giờ tối", time_res)

    def test_word_problem_solver(self):
        # Bẫy 100 con mèo
        cat_q = "Nếu 2 con mèo bắt 2 con chuột trong 2 phút, thì 100 con mèo bắt 100 con chuột trong mấy phút hả em?"
        cat_res = WordProblemSolver.resolve(cat_q)
        self.assertIsNotNone(cat_res)
        self.assertIn("2 phút", cat_res)

        # Tuổi mẹ và con
        age_q = "Mẹ hơn con 30 tuổi, con 10 tuổi. Mẹ bao nhiêu tuổi?"
        age_res = WordProblemSolver.resolve(age_q)
        self.assertIsNotNone(age_res)
        self.assertIn("40 tuổi", age_res)

        # Đố than đá
        coal_q = "Cái gì đen khi mua, đỏ khi dùng và xám xịt khi vứt đi?"
        coal_res = WordProblemSolver.resolve(coal_q)
        self.assertIsNotNone(coal_res)
        self.assertIn("hòn than", coal_res)

    def test_algorithm_code_resolver(self):
        # Move Zeroes (bài toán ngoài dataset)
        q_move = "Cho mảng số nguyên nums, làm sao để di chuyển tất cả các số 0 về cuối mảng mà vẫn giữ nguyên thứ tự tương đối?"
        res_move = JikerToolDispatcher.resolve(q_move, mood="helpful_code")
        self.assertIsNotNone(res_move)
        self.assertIn("Two Pointers", res_move)
        self.assertIn("O(n)", res_move)

        # Euclid GCD (bài toán ngoài dataset)
        q_gcd = "Thuật toán Euclid tìm ước chung lớn nhất GCD của 2 số a và b viết bằng Python thế nào hả em?"
        res_gcd = JikerToolDispatcher.resolve(q_gcd, mood="helpful_code")
        self.assertIsNotNone(res_gcd)
        self.assertIn("def gcd(a, b)", res_gcd)
        self.assertIn("O(log(min(a, b)))", res_gcd)

    def test_dispatcher_integration(self):
        q1 = "125 nhân 48 bằng mấy em?"
        ans1 = JikerToolDispatcher.resolve(q1)
        self.assertIsNotNone(ans1)
        self.assertIn("6,000", ans1)

        q2 = "Em có yêu anh không?"
        ans2 = JikerToolDispatcher.resolve(q2)
        self.assertIsNone(ans2)  # Không phải câu hỏi toán/logic -> nhường cho NCM Generator


if __name__ == "__main__":
    unittest.main()
