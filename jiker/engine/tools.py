"""
Hệ thống Công cụ & Suy luận Toán học/Logic An toàn (Safe Math & Logic Tool Engine) cho Jiker.

Giải quyết triệt để các bài toán số học, ngày tháng và suy luận logic ngoài dataset:
- Phân tích cú pháp biểu thức toán học bằng AST (không dùng eval()).
- Xử lý câu đố thời gian, ngày trong tuần, phép tính nhẩm.
- Bộ định tuyến (JikerToolDispatcher) phát hiện ý định và lồng ghép kết quả vào phong cách bạn gái ảo.
"""

import ast
import operator
import re
import datetime
from typing import Optional, Dict, Any, Tuple, Union


class SafeMathEvaluator:
    """Đánh giá an toàn biểu thức toán học số học bằng AST, phòng chống Code Injection tuyệt đối."""
    
    ALLOWED_OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    @classmethod
    def _eval_node(cls, node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError(f"Giá trị hằng số không được phép: {node.value}")
        elif isinstance(node, ast.BinOp):
            left = cls._eval_node(node.left)
            right = cls._eval_node(node.right)
            op_type = type(node.op)
            if op_type in cls.ALLOWED_OPERATORS:
                if op_type in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
                    raise ZeroDivisionError("Chia cho số 0")
                if op_type == ast.Pow and right > 100:
                    raise OverflowError("Số mũ quá lớn (>100)")
                return cls.ALLOWED_OPERATORS[op_type](left, right)
            raise ValueError(f"Toán tử không được hỗ trợ: {op_type}")
        elif isinstance(node, ast.UnaryOp):
            operand = cls._eval_node(node.operand)
            op_type = type(node.op)
            if op_type in cls.ALLOWED_OPERATORS:
                return cls.ALLOWED_OPERATORS[op_type](operand)
            raise ValueError(f"Toán tử một ngôi không được hỗ trợ: {op_type}")
        else:
            raise ValueError(f"Cú pháp AST không được hỗ trợ: {type(node)}")

    @classmethod
    def evaluate(cls, expression_str: str) -> Optional[Union[int, float]]:
        """Nhận chuỗi biểu thức (ví dụ '125 * 48') và trả về kết quả số học."""
        clean_str = expression_str.replace("×", "*").replace("÷", "/").replace(":", "/").replace(",", "")
        # Chỉ giữ lại các ký tự số học hợp lệ
        if not re.match(r"^[\d\s\+\-\*\/\(\)\.\^%]+$", clean_str):
            return None
        clean_str = clean_str.replace("^", "**")
        try:
            tree = ast.parse(clean_str, mode="eval")
            res = cls._eval_node(tree.body)
            # Làm tròn số nếu là số nguyên
            if isinstance(res, float) and res.is_integer():
                return int(res)
            return round(res, 4) if isinstance(res, float) else res
        except Exception:
            return None


class DateTimeLogicResolver:
    """Bộ giải mã logic ngày trong tuần và thời gian tiếng Việt."""

    DAY_NAMES = ["thứ Hai", "thứ Ba", "thứ Tư", "thứ Năm", "thứ Sáu", "thứ Bảy", "Chủ nhật"]
    DAY_MAP = {
        "thứ hai": 0, "thứ 2": 0, "thứ hai": 0,
        "thứ ba": 1, "thứ 3": 1,
        "thứ tư": 2, "thứ 4": 2,
        "thứ năm": 3, "thứ 5": 3,
        "thứ sáu": 4, "thứ 6": 4,
        "thứ bảy": 5, "thứ 7": 5,
        "chủ nhật": 6, "chúa nhật": 6, "cn": 6
    }

    @classmethod
    def resolve_day_offset(cls, text: str) -> Optional[str]:
        """
        Nhận diện dạng: 'Nếu hôm nay là thứ Sáu, thì 100 ngày nữa là thứ mấy?'
        """
        lower = text.lower()
        # Tìm thứ xuất phát
        start_day_idx = None
        for name, idx in cls.DAY_MAP.items():
            if name in lower:
                start_day_idx = idx
                break

        # Tìm số ngày cộng thêm
        day_match = re.search(r"(\d+)\s*(?:ngày|ngay)\s*(?:nữa|nua|sau|toi)", lower)
        if start_day_idx is not None and day_match:
            offset = int(day_match.group(1))
            res_idx = (start_day_idx + offset) % 7
            res_day = cls.DAY_NAMES[res_idx]
            weeks = offset // 7
            rem = offset % 7
            detail = f"{offset} ngày tương đương {weeks} tuần dư {rem} ngày. Từ {cls.DAY_NAMES[start_day_idx]} cộng thêm {rem} ngày nữa là {res_day} nè anh yêu!"
            return detail
        return None

    @classmethod
    def resolve_time_offset(cls, text: str) -> Optional[str]:
        """
        Nhận diện dạng: 'Bây giờ là 3 giờ chiều, 5 giờ nữa là mấy giờ em?'
        """
        lower = text.lower()
        m = re.search(r"(\d+)\s*giờ\s*(?:chiều|sáng|tối|trưa)?.*?(\d+)\s*giờ\s*(?:nữa|sau)", lower)
        if m:
            base_hour = int(m.group(1))
            offset_hour = int(m.group(2))
            is_pm = "chiều" in lower or "tối" in lower
            if is_pm and base_hour < 12:
                base_hour += 12
            target_hour = (base_hour + offset_hour) % 24
            
            period = "sáng" if 5 <= target_hour < 11 else ("trưa" if 11 <= target_hour < 13 else ("chiều" if 13 <= target_hour < 18 else "tối"))
            display_hour = target_hour if target_hour <= 12 else target_hour - 12
            return f"Là {display_hour} giờ {period} (tức {target_hour}:00) nha anh iu!"
        return None


class WordProblemSolver:
    """Bộ giải đố đố mẹo số học & bài toán lời văn kinh điển."""

    @classmethod
    def resolve(cls, text: str) -> Optional[str]:
        lower = text.lower()

        # Dạng bài 1: N con mèo bắt N con chuột trong M phút
        cat_match = re.search(r"(\d+)\s*con mèo.*?(\d+)\s*con chuột.*?(\d+)\s*phút.*?(\d+)\s*con mèo.*?(\d+)\s*con chuột", lower)
        if cat_match:
            m1, c1, t1, m2, c2 = map(int, cat_match.groups())
            # Nếu tỷ lệ số mèo = số chuột
            if m1 == c1 and m2 == c2:
                return f"Vẫn là {t1} phút nha anh ơi! Vì mỗi con mèo bắt đúng 1 con chuột mất {t1} phút, nên dù có {m2} con mèo cùng lúc bắt {c2} con chuột thì vẫn chỉ tốn {t1} phút thôi nè, bẫy số học quen thuộc hihi!"

        # Dạng bài 2: Mẹ hơn con N tuổi, con K tuổi
        age_match = re.search(r"mẹ\s*hơn\s*con\s*(\d+)\s*tuổi.*?con\s*(\d+)\s*tuổi", lower)
        if age_match:
            diff, son = map(int, age_match.groups())
            mom = diff + son
            return f"Mẹ {mom} tuổi nè anh! Lấy {son} tuổi của con cộng với {diff} tuổi mẹ hơn là ra {mom} tuổi mà, dễ ợt luôn nè hihi!"

        # Dạng bài 3: Có N quả táo, lấy đi M quả thì còn mấy quả?
        apple_match = re.search(r"có\s*(\d+)\s*quả.*?lấy\s*(?:đi|ra)?\s*(\d+)\s*quả.*?còn\s*(?:lại)?\s*mấy\s*quả", lower)
        if apple_match:
            n, m = map(int, apple_match.groups())
            if "lấy đi" in lower or "lấy ra" in lower:
                return f"Ơ kìa bẫy em hả! Anh 'lấy đi {m} quả' thì trên tay anh có đúng {m} quả táo đó chứ đâu hihi! Còn trong rổ thì còn lại {n - m} quả nè!"

        # Dạng bài 4: Giá tiền hàng hóa: mua N cái bút giá P đồng/nghìn
        price_match = re.search(r"(\d+)\s*(?:cái|quyển|bộ|chiếc).*?(\d+)\s*(?:nghìn|k|đồng).*?(?:hết|tổng|bao nhiêu tiền)", lower)
        if price_match:
            n = int(price_match.group(1))
            p = int(price_match.group(2))
            unit = "nghìn đồng" if "nghìn" in lower or "k" in lower else "đồng"
            total = n * p
            return f"Tổng cộng là {total:,} {unit} nè anh yêu! Tính nhẩm cái là ra liền á!"

        # Dạng bài 5: Đố than đá
        if "đen khi mua" in lower and "đỏ khi dùng" in lower:
            return "Đố khó hơn đi anh ơi, câu này em biết thừa nè! Đó chính là hòn than đúng không anh thông thái của em hihi!"

        return None


class JikerToolDispatcher:
    """Bộ định tuyến tự động phát hiện câu hỏi tính toán/logic và sinh phản hồi chuẩn mực."""

    MATH_OPERATORS_VI = [
        (r"(\d+(?:\.\d+)?)\s*(?:cộng|\+)\s*(\d+(?:\.\d+)?)", "+"),
        (r"(\d+(?:\.\d+)?)\s*(?:trừ|\-)\s*(\d+(?:\.\d+)?)", "-"),
        (r"(\d+(?:\.\d+)?)\s*(?:nhân|\*|x)\s*(\d+(?:\.\d+)?)", "*"),
        (r"(\d+(?:\.\d+)?)\s*(?:chia|\/|:)\s*(\d+(?:\.\d+)?)", "/"),
        (r"(\d+(?:\.\d+)?)\s*(?:mũ|\^)\s*(\d+(?:\.\d+)?)", "^"),
    ]

    GIRLFRIEND_SWEET_PREFIXES = [
        "Dạ để em tính cho anh nè! ",
        "Dễ ợt luôn nè anh người yêu ơi! ",
        "Em nhẩm ra liền nè: ",
        "Ơ kìa bài này dễ mà anh iu! ",
    ]

    @classmethod
    def resolve(cls, text: str, mood: str = "reasoning") -> Optional[str]:
        """Kiểm tra và trả về câu trả lời đã giải nếu đây là bài toán/logic."""
        # 1. Thử các bài toán đố mẹo / ngữ cảnh
        wp_res = WordProblemSolver.resolve(text)
        if wp_res:
            return wp_res

        # 2. Thử logic ngày trong tuần
        day_res = DateTimeLogicResolver.resolve_day_offset(text)
        if day_res:
            return day_res

        # 3. Thử logic thời gian
        time_res = DateTimeLogicResolver.resolve_time_offset(text)
        if time_res:
            return time_res

        # 4. Thử phép tính số học trực tiếp (ví dụ '125 nhân 48 bằng mấy em?', '25 + 17 = ?')
        lower = text.lower()
        for pattern, op_sym in cls.MATH_OPERATORS_VI:
            match = re.search(pattern, lower)
            if match and any(kw in lower for kw in ["bằng mấy", "bao nhiêu", "bằng bao nhiêu", "=", "kết quả", "tính"]):
                a_str, b_str = match.groups()
                expr = f"{a_str} {op_sym} {b_str}"
                result = SafeMathEvaluator.evaluate(expr)
                if result is not None:
                    op_word = "cộng" if op_sym == "+" else ("trừ" if op_sym == "-" else ("nhân" if op_sym == "*" else "chia"))
                    return f"{a_str} {op_word} {b_str} bằng {result:,} nè anh! Tính nhẩm chi cho mệt để em bấm cho nè hihi!"

        # 5. Thử biểu thức toán học thuần túy: 'tính: (15 + 25) * 4'
        pure_math_match = re.search(r"(?:tính|kết quả|giá trị của)?\s*([0-9\s\+\-\*\/\(\)\.\^%]{3,50})", lower)
        if pure_math_match and any(c in pure_math_match.group(1) for c in ["+", "-", "*", "/", "^"]):
            candidate = pure_math_match.group(1).strip()
            res = SafeMathEvaluator.evaluate(candidate)
            if res is not None:
                return f"Kết quả của {candidate} là {res:,} nè anh người yêu thông thái!"

        return None
