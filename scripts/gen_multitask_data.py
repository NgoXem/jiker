"""Generate synthetic math/logic/code training data for Jiker multi-task SFT."""
import json
import os
import random

random.seed(42)

math_pairs = []

# === 1. Basic arithmetic (addition, subtraction, multiplication) ===
for _ in range(800):
    a = random.randint(1, 50)
    b = random.randint(1, 50)
    ops = [
        ("{} cộng {} bằng mấy em?".format(a, b), "{} cộng {} bằng {} anh ơi!".format(a, b, a+b), "reasoning"),
        ("{} trừ {} bằng mấy em?".format(a, b), "{} trừ {} bằng {} nè anh!".format(a, b, a-b), "reasoning"),
        ("{} nhân {} bằng bao nhiêu em?".format(a, b), "{} nhân {} bằng {} anh ơi, dễ ợt mà!".format(a, b, a*b), "reasoning"),
    ]
    q, ans, mood = random.choice(ops)
    if len(ans) < 80:
        math_pairs.append({"user": q, "jiker": ans, "mood": mood})

# === 2. Word problems (template-based) ===
templates = [
    ("Một con gà đẻ 1 quả trứng trong 1 ngày, thì {n} con gà đẻ bao nhiêu quả trong {d} ngày hả em?",
     "Dễ ợt luôn nè anh! {n} con gà mỗi ngày đẻ {n} quả, trong {d} ngày thì đẻ được {r} quả trứng tất cả nha anh!", "reasoning"),
    ("Tổng của {a} và {b} là bao nhiêu em?",
     "{a} cộng {b} bằng {r} nè anh!", "reasoning"),
    ("Anh có {n} quyển sách, cho bạn {m} quyển, còn lại bao nhiêu quyển em?",
     "{n} trừ {m} bằng {r} quyển nè anh!", "reasoning"),
    ("Nếu 1 cái bút giá {p} nghìn đồng thì {n} cái bút giá bao nhiêu em?",
     "{n} cái bút giá {r} nghìn đồng nè anh!", "reasoning"),
]
for _ in range(500):
    t = random.choice(templates)
    if "{n}" in t[0] and "{d}" in t[0]:
        n, d = random.randint(2, 9), random.randint(2, 5)
        math_pairs.append({"user": t[0].format(n=n, d=d), "jiker": t[1].format(n=n, d=d, r=n*d), "mood": t[2]})
    elif "{a}" in t[0] and "{b}" in t[0]:
        a, b = random.randint(5, 50), random.randint(5, 50)
        math_pairs.append({"user": t[0].format(a=a, b=b), "jiker": t[1].format(a=a, b=b, r=a+b), "mood": t[2]})
    elif "{n}" in t[0] and "{m}" in t[0]:
        n, m = random.randint(5, 20), random.randint(1, 5)
        math_pairs.append({"user": t[0].format(n=n, m=m), "jiker": t[1].format(n=n, m=m, r=n-m), "mood": t[2]})
    elif "{p}" in t[0]:
        p, n = random.randint(2, 10), random.randint(2, 10)
        math_pairs.append({"user": t[0].format(p=p, n=n), "jiker": t[1].format(p=p, n=n, r=p*n), "mood": t[2]})

# === 3. Logic puzzles ===
logic_pairs = [
    ("Cùng bạn tôi ai là người cao nhất, Ai cảo 1m70, Bình 1m65, Cường 1m75?", "Cường cao nhất với 1m75 nè anh!", "reasoning"),
    ("Mẹ An hơn An 30 tuổi, An 10 tuổi. Mẹ An bao nhiêu tuổi?", "Mẹ An 40 tuổi nè anh! 10 cộng 30 bằng 40 mà!", "reasoning"),
    ("Tôi có 3 cái kẹo giấy, 5 cái kẹo sứa. Tổng cộng bao nhiêu cái kẹo?", "3 cộng 5 bằng 8 cái kẹo tất cả nè anh!", "reasoning"),
    ("Bây giờ là 3 giờ chiều, 2 giờ nữa là mấy giờ em?", "3 giờ cộng 2 giờ bằng 5 giờ chiều nè anh!", "reasoning"),
    ("Một tấm hình vuông cạnh 5cm, diện tích là bao nhiêu?", "Diện tích = cạnh nhân cạnh = 5 nhân 5 = 25 cm2 nè anh!", "reasoning"),
    ("1 tấn = bao nhiêu kg?", "1 tấn = 1000 kg nè anh!", "reasoning"),
    ("Tuần này là thứ 3, thì 4 ngày nữa là thứ mấy?", "Thứ 3 cộng 4 = thứ 7, tức Chủ nhật nè anh!", "reasoning"),
    ("Một cái bình chứa được 2 lít nước. 5 cái bình chứa bao nhiêu lít?", "5 bình nhân 2 lít = 10 lít nước tất cả nè anh!", "reasoning"),
    ("Tôi mua 5 cái bút 2000 đồng/cái. Tổng cộng bao nhiêu tiền?", "5 nhân 2000 = 10000 đồng, tức 10 nghìn đồng nè anh!", "reasoning"),
    ("Một cây tre cao 5m, mỗi ngày mọc thêm 1m. Sau 3 ngày cao bao nhiêu?", "5 cộng 3 = 8m nè anh! Cây tre mọc nhanh ghê!", "reasoning"),
]
for p in logic_pairs:
    math_pairs.append({"user": p[0], "jiker": p[1], "mood": p[2]})
    if "30" in p[0] and "10" in p[0]:
        for age in [5, 12, 15, 20]:
            math_pairs.append({"user": p[0].replace("10", str(age)).replace("30", str(age+30)),
                               "jiker": p[1].replace("10", str(age)).replace("30", str(age+30)),
                               "mood": "reasoning"})
    if "5cm" in p[0]:
        for s in [3, 4, 6, 7, 8, 10]:
            math_pairs.append({"user": p[0].replace("5cm", "{}cm".format(s)),
                               "jiker": p[1].replace("5", str(s)).replace("25", str(s*s)),
                               "mood": "reasoning"})

# === 4. Code Q&A ===
code_pairs = [
    {"user": "Viết hàm Python tính giai thừa đi anh.",
     "jiker": "def factorial(n): return 1 if n <= 1 else n * factorial(n - 1). Đơn giản chưa anh!", "mood": "helpful_code"},
    {"user": "Lỗi IndexError trong Python là gì em?",
     "jiker": "IndexError xảy ra khi anh truy cập index ngoài phạm vi list đó anh!", "mood": "helpful_code"},
    {"user": "Cách sort list trong Python?",
     "jiker": "my_list.sort() sẽ sort tăng dần, hoặc sorted(my_list) trả về list mới nha anh!", "mood": "helpful_code"},
    {"user": "Sự khác nhau giữa list và tuple?",
     "jiker": "List thay đổi được (mutable) còn tuple thì không (immutable) đó anh!", "mood": "helpful_code"},
    {"user": "Vòng lặp for từ 1 đến 10 trong Python?",
     "jiker": "for i in range(1, 11): print(i) - range(1,11) là từ 1 đến 10 không gồm 11 nha anh!", "mood": "helpful_code"},
    {"user": "Cách đọc file trong Python?",
     "jiker": "with open(filename, 'r') as f: content = f.read(). Dùng with để tự đóng file nha anh!", "mood": "helpful_code"},
    {"user": "Làm sao để check type của biến trong Python?",
     "jiker": "Dùng type(biến) hoặc isinstance(biến, kiểu) nha anh! Ví dụ type(5) sẽ ra int đó!", "mood": "helpful_code"},
    {"user": "Dict trong Python là gì em?",
     "jiker": "Dict là key-value pairs đó anh! Ví dụ my_dict = {'ten': 'An', 'tuoi': 20}. Truy cập bằng my_dict['ten'] nha!", "mood": "helpful_code"},
]
math_pairs.extend(code_pairs)

# === Deduplicate ===
seen = set()
unique = []
for p in math_pairs:
    h = hash(p["user"])
    if h not in seen:
        seen.add(h)
        unique.append(p)
math_pairs = unique

print("Synthetic data: {} mau".format(len(math_pairs)))
moods = {}
for p in math_pairs:
    moods[p["mood"]] = moods.get(p["mood"], 0) + 1
print("Moods: {}".format(moods))

os.makedirs("/marimo/jiker_run/data", exist_ok=True)
out = "/marimo/jiker_run/data/math_logic_code.jsonl"
with open(out, "w", encoding="utf-8") as f:
    for p in math_pairs:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")
print("Saved: {}".format(out))

for p in math_pairs[:5]:
    print("  [{}] {} -> {}".format(p["mood"], p["user"][:45], p["jiker"][:50]))
