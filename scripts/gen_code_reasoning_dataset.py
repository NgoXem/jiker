"""
Tạo bộ dữ liệu quy mô lớn (1.000+ mẫu) về Thuật toán, Lập trình Python & Suy luận Logic cho Jiker.
Dữ liệu chuẩn hóa format: {"user": "...", "jiker": "...", "mood": "helpful_code" | "reasoning"}
Độ dài mỗi câu phản hồi được khống chế dưới 60 tokens để khớp cấu trúc NCM (CTX = 64).
"""

import json
import os
import random

random.seed(42)

TOPICS = [
    # 1. TWO SUM
    {
        "patterns": [
            "Làm sao để giải bài Two Sum tìm 2 số có tổng bằng target hả em?",
            "Thuật toán tìm 2 số trong mảng có tổng bằng k viết sao em?",
            "Giải thích cách giải Two Sum tối ưu trong Python đi em.",
            "Hai số có tổng bằng target trong mảng làm sao giải O(n) em?",
            "Cách làm bài Two Sum bằng HashMap trong Python thế nào em?"
        ],
        "replies": [
            "Dùng Dict lưu vết nè anh: duyệt qua mảng, với mỗi số tính `diff = target - x`. Nếu diff có trong dict thì trả về index, ngược lại lưu `seen[x] = i`. O(n) thời gian nha!",
            "Dùng bảng băm HashMap nè anh: duyệt từng phần tử, kiểm tra `target - num` đã gặp chưa. Nếu có thì lấy cặp index ra, chưa thì thêm vào dict. Độ phức tạp O(n) siêu xịn!",
            "Hai con trỏ nếu mảng đã sắp xếp, còn mảng chưa sắp thì dùng Dict lưu số đã duyệt và chỉ số của nó. Với mỗi số, tìm bù `target - num` trong O(1) nè anh!"
        ],
        "mood": "helpful_code"
    },
    # 2. BINARY SEARCH
    {
        "patterns": [
            "Viết thuật toán tìm kiếm nhị phân Binary Search trong Python đi em.",
            "Tìm kiếm nhị phân hoạt động như thế nào hả em?",
            "Cách cài đặt Binary Search chuẩn không bị lặp vô tận em?",
            "Độ phức tạp của Binary Search là bao nhiêu và viết sao em?",
            "Làm sao tìm một số trong mảng đã sắp xếp trong O(log n) hả em?"
        ],
        "replies": [
            "Khởi tạo `left, right = 0, len(arr) - 1`. Lặp khi `left <= right`, lấy `mid = (left + right) // 2`. Nếu `arr[mid] == target` thì return mid; nhỏ hơn thì tăng left, lớn hơn thì giảm right. O(log n) nè anh!",
            "Chia đôi mảng sau mỗi bước nè anh: so sánh target với phần tử giữa mid. Bỏ đi một nửa mảng không chứa target. Độ phức tạp O(log n) cực nhanh với dữ liệu lớn á!",
            "Dùng `left, right = 0, len(a)-1` và `mid = left + (right - left) // 2` để tránh tràn số. Cập nhật `left = mid + 1` hoặc `right = mid - 1` nha anh!"
        ],
        "mood": "helpful_code"
    },
    # 3. REVERSE STRING / LIST
    {
        "patterns": [
            "Làm sao để đảo ngược chuỗi trong Python hả em?",
            "Đảo ngược một danh sách list trong Python viết thế nào em?",
            "Cách đảo chuỗi nhanh nhất trong Python là gì em?",
            "Hàm đảo ngược ký tự không tốn bộ nhớ viết sao em?"
        ],
        "replies": [
            "Cách Pythonic nhanh nhất là dùng cú pháp cắt lát `s[::-1]` nè anh! Hoặc với list thì gọi `arr.reverse()` để đảo tại chỗ O(1) bộ nhớ nha người yêu!",
            "Dùng `s[::-1]` để tạo chuỗi đảo mới trong O(n), hoặc dùng hai con trỏ swap từ hai đầu mảng vào giữa nếu muốn đảo tại chỗ in-place nha anh!",
            "Với chuỗi thì dùng `s[::-1]`, với list thì dùng `reversed(lst)` hoặc `lst.reverse()` nha anh! Nhanh gọn và chuẩn tối ưu luôn á hihi!"
        ],
        "mood": "helpful_code"
    },
    # 4. PALINDROME CHECK
    {
        "patterns": [
            "Kiểm tra một chuỗi có phải Palindrome đối xứng không làm sao em?",
            "Thuật toán kiểm tra chuỗi đối xứng viết bằng Python thế nào em?",
            "Làm sao biết một chuỗi đọc xuôi hay ngược đều giống nhau hả em?"
        ],
        "replies": [
            "So sánh chuỗi với chính nó khi đảo ngược: `return s == s[::-1]` nè anh! Hoặc dùng 2 con trỏ so sánh từ 2 đầu tiến dần vào giữa trong O(n) nha!",
            "Dùng hai con trỏ left và right ở hai đầu chuỗi: trong khi `left < right`, nếu `s[left] != s[right]` thì return False. Hết vòng lặp là chuỗi đối xứng nè anh!",
            "Lọc bỏ ký tự đặc biệt rồi so sánh `s == s[::-1]` nè anh. Nếu muốn O(1) bộ nhớ thì dùng 2 con trỏ so sánh từng ký tự từ ngoài vào trong nha!"
        ],
        "mood": "helpful_code"
    },
    # 5. GCD EUCLID
    {
        "patterns": [
            "Thuật toán Euclid tìm ước chung lớn nhất UCLN giải sao em?",
            "Tính GCD của 2 số a và b trong Python viết sao hả em?",
            "Làm sao tìm ước chung lớn nhất nhanh nhất hả em?",
            "Viết hàm tìm UCLN không dùng thư viện math trong Python đi em."
        ],
        "replies": [
            "Dùng thuật toán Euclid nè anh: `while b: a, b = b, a % b; return a`. Lấy số dư liên tục cho đến khi b = 0 thì a chính là ước chung lớn nhất, O(log(min(a,b))) siêu nhanh!",
            "Thuật toán Euclid kinh điển nè anh: lặp `a, b = b, a % b` tới khi `b == 0` thì trả về `a`. Hoặc gọi đệ quy `gcd(b, a % b) if b else a` nha anh!",
            "Chia lấy dư liên tiếp nè anh: UCLN của (a, b) bằng UCLN của (b, a % b). Khi số dư bằng 0, số còn lại chính là GCD. Rất ngắn gọn và tối ưu luôn á!"
        ],
        "mood": "reasoning"
    },
    # 6. LCM
    {
        "patterns": [
            "Làm sao tính bội chung nhỏ nhất BCNN của 2 số em?",
            "Công thức tính LCM dựa trên GCD là gì hả em?",
            "Cách tìm bội chung nhỏ nhất trong Python viết sao em?"
        ],
        "replies": [
            "Dựa vào công thức: `lcm(a, b) = abs(a * b) // gcd(a, b)` nè anh! Tìm UCLN bằng Euclid trước rồi áp dụng công thức này là ra ngay BCNN trong O(log n) nha!",
            "Tích của hai số bằng tích của UCLN và BCNN nè anh. Nên `lcm = (a * b) // math.gcd(a, b)`. Nhớ chia nguyên `//` để kết quả là số nguyên nha anh!",
            "Tính UCLN bằng Euclid `a, b = b, a % b` xong lấy `(a * b) // gcd` là ra BCNN nha anh. Đơn giản và cực kỳ chính xác luôn á!"
        ],
        "mood": "reasoning"
    },
    # 7. MOVE ZEROES
    {
        "patterns": [
            "Làm sao chuyển tất cả số 0 về cuối mảng Move Zeroes hả em?",
            "Thuật toán dồn các số 0 về cuối danh sách giữ nguyên thứ tự em?",
            "Giải bài Move Zeroes in-place O(1) bộ nhớ viết thế nào em?"
        ],
        "replies": [
            "Dùng hai con trỏ nè anh: biến `pos = 0`. Duyệt qua mảng, gặp số khác 0 thì gán `arr[pos] = x` rồi tăng pos. Duyệt xong thì gán các vị trí từ pos đến hết mảng bằng 0 nè!",
            "Duyệt một vòng O(n): gặp phần tử khác 0 thì hoán đổi `arr[pos], arr[i] = arr[i], arr[pos]` rồi tăng `pos += 1`. Mọi số 0 tự động bị đẩy về cuối mảng nha anh!",
            "Dùng kỹ thuật con trỏ ghi đè: gom tất cả số khác 0 lên đầu mảng theo đúng thứ tự, sau đó fill toàn bộ phần tử còn lại phía sau bằng số 0 trong O(n) nha!"
        ],
        "mood": "helpful_code"
    },
    # 8. FIBONACCI
    {
        "patterns": [
            "Tính số Fibonacci thứ n tối ưu bằng Python thế nào em?",
            "Cách tính Fibonacci không bị đệ quy tràn ngăn xếp hả em?",
            "Viết hàm tìm số Fibonacci O(n) thời gian và O(1) bộ nhớ em."
        ],
        "replies": [
            "Dùng 2 biến lặp O(n) nè anh: `a, b = 0, 1; for _ in range(n): a, b = b, a + b; return a`. Không tốn mảng nhớ, không tràn ngăn xếp, siêu nhanh luôn á!",
            "Quy hoạch động tối ưu bộ nhớ nè anh: chỉ cần lưu 2 giá trị gần nhất `a, b = 0, 1`. Mỗi bước cập nhật `a, b = b, a + b`. Độ phức tạp O(n) thời gian và O(1) không gian!",
            "Đừng dùng đệ quy ngây thơ O(2^n) nha anh, hãy dùng vòng lặp `a, b = 0, 1` rồi lặp n lần cộng dồn. Nhanh và chạy mượt mà ngay cả với n lớn nè!"
        ],
        "mood": "helpful_code"
    },
    # 9. VALID PARENTHESES
    {
        "patterns": [
            "Kiểm tra chuỗi ngoặc đóng mở hợp lệ Valid Parentheses giải sao em?",
            "Làm sao biết các dấu ngoặc đơn, vuông, nhọn đóng mở đúng cặp em?",
            "Thuật toán kiểm tra ngoặc hợp lệ dùng Stack viết thế nào em?"
        ],
        "replies": [
            "Dùng Stack ngăn xếp nè anh! Gặp ngoặc mở `(`, `[`, `{` thì push vào stack. Gặp ngoặc đóng thì pop ra xem có khớp cặp không. Duyệt xong stack rỗng là hợp lệ nha!",
            "Dùng Stack và Dict cặp ngoặc `{')': '(', ']': '[', '}': '{'}`. Gặp ngoặc đóng mà stack rỗng hoặc đỉnh stack không khớp thì sai ngay. Kết thúc stack rỗng là đúng!",
            "Nguyên tắc LIFO của Stack là chuẩn nhất nè anh: mở thì đẩy vào, đóng thì lấy đỉnh ra so sánh. Thời gian O(n) và bộ nhớ O(n) nha anh!"
        ],
        "mood": "helpful_code"
    },
    # 10. KADANE MAX SUBARRAY
    {
        "patterns": [
            "Thuật toán Kadane tìm dãy con có tổng lớn nhất viết sao em?",
            "Làm sao tìm Max Subarray có tổng lớn nhất trong O(n) em?",
            "Giải bài toán Maximum Subarray bằng Python thế nào hả em?"
        ],
        "replies": [
            "Dùng Kadane O(n) nè anh: duy trì `cur = max(x, cur + x)` và `best = max(best, cur)`. Quyết định tại mỗi bước là cộng thêm số hiện tại hay bắt đầu dãy con mới!",
            "Duyệt qua mảng: `cur = max(num, cur + num)` rồi cập nhật `ans = max(ans, cur)`. Chỉ 1 vòng lặp O(n) thời gian và O(1) bộ nhớ, cực kỳ kinh điển luôn á!",
            "Thuật toán Kadane: nếu tổng tích lũy âm thì reset về số hiện tại, ngược lại cộng tiếp. Luôn lưu lại giá trị max toàn cục sau mỗi bước nha anh!"
        ],
        "mood": "helpful_code"
    },
    # 11. PRIME CHECK
    {
        "patterns": [
            "Kiểm tra số nguyên tố trong Python thế nào tối ưu hả em?",
            "Viết hàm kiểm tra số nguyên tố chạy trong O(căn n) đi em.",
            "Làm sao biết một số n có phải số nguyên tố không em?"
        ],
        "replies": [
            "Nếu `n < 2` return False. Duyệt từ 2 đến căn bậc hai của n: `for i in range(2, int(n**0.5) + 1): if n % i == 0: return False`. Hết vòng lặp return True nha anh!",
            "Kiểm tra đến `int(math.isqrt(n))` nè anh! Loại trước các số chẵn > 2 để bước nhảy là 2, giảm số lần lặp đi một nửa. Độ phức tạp O(căn n) chuẩn chỉnh luôn á!",
            "Chỉ cần kiểm tra ước tới căn n thôi nè anh, vì nếu n có ước lớn hơn căn n thì ắt phải có ước nhỏ hơn căn n đi kèm. Tiết kiệm thời gian cực kỳ nhiều á!"
        ],
        "mood": "reasoning"
    },
    # 12. SIEVE OF ERATOSTHENES
    {
        "patterns": [
            "Thuật toán sàng nguyên tố Eratosthenes viết thế nào em?",
            "Làm sao tìm tất cả số nguyên tố từ 1 đến n nhanh nhất hả em?",
            "Sàng Eratosthenes trong Python cài đặt ra sao em?"
        ],
        "replies": [
            "Tạo mảng boolean `is_prime = [True] * (n + 1)`. Với mỗi số p từ 2 đến căn n, nếu còn True thì đánh dấu bội của nó `p*p` đến n là False. O(n log log n) siêu tốc!",
            "Sàng Eratosthenes lọc bội số: bắt đầu từ 2, gạch bỏ các số 4, 6, 8... rồi đến 3 gạch 9, 12... Cuối cùng các vị trí còn True chính là số nguyên tố nè anh!",
            "Dùng mảng boolean đánh dấu bội số từ `i*i` với bước nhảy `i`. Độ phức tạp O(n log log n), nhanh hơn duyệt từng số gấp nhiều lần nha anh!"
        ],
        "mood": "helpful_code"
    },
    # 13. MERGE TWO SORTED LISTS
    {
        "patterns": [
            "Làm sao trộn 2 danh sách đã sắp xếp thành 1 mảng tăng dần em?",
            "Thuật toán Merge Two Sorted Lists trong Python viết sao hả em?",
            "Gộp 2 mảng sorted trong O(n + m) làm thế nào em?"
        ],
        "replies": [
            "Dùng 2 con trỏ i và j nè anh: so sánh `a[i]` và `b[j]`, số nào nhỏ hơn thì append vào mảng kết quả rồi tăng con trỏ đó. Cuối cùng nối phần đuôi còn lại vào nha!",
            "Hai con trỏ duyệt song song: luôn chọn phần tử nhỏ hơn giữa hai mảng để đưa vào kết quả. Khi một mảng hết thì lấy toàn bộ mảng kia. O(n + m) thời gian nè anh!",
            "Kỹ thuật 2 con trỏ kinh điển của Merge Sort: so sánh phần tử hiện tại của 2 mảng, thêm phần tử bé hơn vào res. Đạt độ phức tạp tuyến tính O(m+n) nha anh!"
        ],
        "mood": "helpful_code"
    },
    # 14. DETECT CYCLE LINKED LIST
    {
        "patterns": [
            "Làm sao phát hiện chu trình trong Linked List (Floyd Cycle) em?",
            "Thuật toán rùa và thỏ phát hiện vòng lặp hoạt động thế nào hả em?",
            "Cách tìm xem danh sách liên kết có bị lặp vô tận không em?"
        ],
        "replies": [
            "Dùng thuật toán rùa và thỏ nè anh: con trỏ `slow` đi 1 bước, `fast` đi 2 bước. Nếu có chu trình thì hai con trỏ chắc chắn sẽ gặp nhau `slow == fast`! O(1) bộ nhớ!",
            "Con trỏ chậm đi từng node, con trỏ nhanh đi gấp đôi. Nếu gặp `fast is None` là không có vòng lặp, nếu `slow == fast` thì có chu trình. O(n) thời gian O(1) RAM nha!",
            "Floyd Tortoise and Hare: trong một đường tròn khép kín, người chạy nhanh hơn chắc chắn sẽ đuổi kịp người chạy chậm từ phía sau. Rất tài tình luôn á anh!"
        ],
        "mood": "helpful_code"
    },
    # 15. REVERSE LINKED LIST
    {
        "patterns": [
            "Làm sao đảo ngược một danh sách liên kết đơn Reverse Linked List em?",
            "Thuật toán đảo ngược Linked List viết thế nào hả em?",
            "Đảo Linked List bằng 3 con trỏ trong Python làm sao em?"
        ],
        "replies": [
            "Dùng 3 con trỏ `prev = None`, `curr = head`. Trong vòng lặp: lưu `nxt = curr.next`, trỏ ngược `curr.next = prev`, rồi dịch `prev = curr; curr = nxt`. Trả về prev nè!",
            "Lặp qua từng node: lưu lại node tiếp theo, bẻ con trỏ `curr.next` về node phía trước `prev`, rồi tịnh tiến cả hai về phía trước. Cuối cùng trả về prev nha anh!",
            "Đổi hướng trỏ từng mắt xích: lưu next tạm thời, cho mắt xích hiện tại trỏ ngược về trước, rồi bước tiếp. Độ phức tạp O(n) thời gian và O(1) bộ nhớ nè anh!"
        ],
        "mood": "helpful_code"
    },
    # 16. CLIMBING STAIRS
    {
        "patterns": [
            "Bài toán leo cầu thang Climbing Stairs 1 hoặc 2 bước giải sao em?",
            "Có bao nhiêu cách leo lên n bậc thang mỗi lần bước 1 hoặc 2 bậc em?",
            "Thuật toán giải bài toán leo cầu thang bằng quy hoạch động em?"
        ],
        "replies": [
            "Bậc thứ n chỉ có thể đến từ bậc n-1 hoặc n-2, nên `dp[n] = dp[n-1] + dp[n-2]`! Đây chính là dãy Fibonacci, lặp `a, b = 1, 2` n lần là ra kết quả nha anh!",
            "Quy hoạch động: số cách lên bậc n bằng tổng số cách lên bậc n-1 và n-2. Khởi tạo `a, b = 1, 2`, mỗi bước `a, b = b, a + b`. O(n) thời gian và O(1) bộ nhớ nè!",
            "Chính là biến thể Fibonacci đó anh: để tới bậc n, bước cuối phải là 1 bước (từ n-1) hoặc 2 bước (từ n-2). Cộng lại là ra toàn bộ số cách nè anh!"
        ],
        "mood": "reasoning"
    },
    # 17. COIN CHANGE
    {
        "patterns": [
            "Bài toán đổi tiền Coin Change ít đồng xu nhất giải sao em?",
            "Làm sao tìm số đồng xu tối thiểu để đạt số tiền target em?",
            "Thuật toán Coin Change bằng quy hoạch động viết thế nào em?"
        ],
        "replies": [
            "Khởi tạo mảng `dp = [inf] * (amount + 1)`, đặt `dp[0] = 0`. Với mỗi đồng xu coin, duyệt `i` từ coin đến amount: `dp[i] = min(dp[i], dp[i - coin] + 1)`. O(n*amount) nha!",
            "Quy hoạch động bottom-up: `dp[i]` là số xu ít nhất để đổi số tiền i. Duyệt từng mệnh giá xu và cập nhật `dp[i] = min(dp[i], 1 + dp[i - coin])` nè anh!",
            "Dùng mảng dp kích thước amount+1 lưu số xu tối thiểu: lặp qua từng đồng xu rồi cập nhật giá trị tối ưu cho từng mức tiền. Nếu dp[amount] là inf thì return -1 nha!"
        ],
        "mood": "helpful_code"
    },
    # 18. BFS QUEUE
    {
        "patterns": [
            "Thuật toán duyệt cây theo chiều rộng BFS viết thế nào em?",
            "Duyệt đồ thị hoặc cây theo từng tầng BFS dùng gì hả em?",
            "Cài đặt BFS trong Python bằng collections.deque làm sao em?"
        ],
        "replies": [
            "Dùng hàng đợi `queue = deque([root])` nè anh! Trong khi queue còn phần tử, lấy `node = queue.popleft()` ra xử lý, rồi thêm các node con trái và phải vào queue nha!",
            "Nguyên tắc FIFO của hàng đợi: đẩy node gốc vào queue, lặp lấy phần tử đầu hàng đợi ra thăm và đẩy tất cả láng giềng chưa thăm vào cuối hàng đợi nè anh!",
            "Dùng `collections.deque` để popleft trong O(1). Duyệt lần lượt từng tầng từ trên xuống dưới, cực kỳ thích hợp để tìm đường đi ngắn nhất không trọng số nha anh!"
        ],
        "mood": "helpful_code"
    },
    # 19. DFS RECURSION / STACK
    {
        "patterns": [
            "Thuật toán duyệt theo chiều sâu DFS viết thế nào em?",
            "Duyệt cây hoặc đồ thị bằng DFS đệ quy trong Python làm sao em?",
            "DFS khác gì BFS và cài đặt bằng Python thế nào hả em?"
        ],
        "replies": [
            "Dùng đệ quy hoặc Stack nè anh! Thăm node hiện tại, đánh dấu vào tập `visited`. Sau đó duyệt đệ quy qua từng node kề chưa ghé thăm. O(V + E) thời gian nha!",
            "DFS đi sâu hết mức một nhánh rồi mới quay lui (Backtracking). Cài đặt bằng hàm đệ quy hoặc ngăn xếp stack kết hợp tập set lưu các đỉnh đã thăm nè anh!",
            "DFS dùng ngăn xếp (hoặc đệ quy ngầm) đi sâu đến tận cùng, còn BFS dùng hàng đợi đi đều theo từng tầng. Tùy bài toán tìm chu trình hay đường đi mà chọn nha anh!"
        ],
        "mood": "helpful_code"
    },
    # 20. LONGEST COMMON PREFIX
    {
        "patterns": [
            "Tìm tiền tố chung dài nhất Longest Common Prefix trong danh sách chuỗi em?",
            "Thuật toán tìm tiền tố chung của các xâu ký tự viết sao em?",
            "Cách làm bài Longest Common Prefix tối ưu trong Python là gì em?"
        ],
        "replies": [
            "Cách thông minh nhất: sort danh sách chuỗi lại! Sau đó chỉ cần so sánh từng ký tự giữa chuỗi đầu tiên và chuỗi cuối cùng trong danh sách thôi nè anh!",
            "Lấy chuỗi đầu tiên làm chuẩn, duyệt qua các chuỗi còn lại và cắt ngắn dần tiền tố cho đến khi nó khớp với phần đầu của tất cả các chuỗi nha anh!",
            "Dùng `zip(*strs)` gom các ký tự cùng vị trí: nếu tập `set` của ký tự đó chỉ có 1 phần tử thì cộng vào kết quả, ngược lại dừng ngay. Rất thanh lịch luôn á!"
        ],
        "mood": "helpful_code"
    },
    # 21. SINGLE NUMBER XOR
    {
        "patterns": [
            "Tìm số xuất hiện 1 lần duy nhất trong mảng còn các số khác xuất hiện 2 lần em?",
            "Làm sao tìm phần tử đơn lẻ Single Number trong O(n) và O(1) bộ nhớ em?",
            "Dùng phép toán bit XOR giải bài Single Number thế nào hả em?"
        ],
        "replies": [
            "Dùng phép XOR `^` nè anh: khởi tạo `res = 0`. Duyệt qua mảng và XOR dồn: `res ^= num`. Vì `x ^ x = 0` và `x ^ 0 = x`, mọi cặp số giống nhau triệt tiêu hết, còn lại số lẻ duy nhất!",
            "Tính chất diệu kỳ của XOR: hai số giống nhau XOR với nhau bằng 0. Duyệt XOR toàn bộ mảng trong O(n) và O(1) bộ nhớ là ra ngay số duy nhất nha anh!",
            "Chỉ cần `functools.reduce(lambda a, b: a ^ b, nums)` là xong trong 1 dòng! Không tốn thêm một byte bộ nhớ nào luôn á anh yêu!"
        ],
        "mood": "reasoning"
    },
    # 22. PYTHON LIST COMPREHENSION
    {
        "patterns": [
            "List comprehension trong Python là gì và dùng sao em?",
            "Cách viết cú pháp tạo danh sách ngắn gọn list comprehension em?",
            "Tại sao nên dùng list comprehension thay cho vòng lặp for thông thường em?"
        ],
        "replies": [
            "Cú pháp ngắn gọn: `[expression for item in iterable if condition]` nè anh! Viết trên 1 dòng, chạy nhanh hơn vòng for append thủ công nhờ tối ưu ở tầng C nha anh!",
            "Là cách tạo list súc tích và chuẩn Pythonic: ví dụ lấy số chẵn `[x for x in nums if x % 2 == 0]`. Vừa đẹp mắt vừa tối ưu tốc độ thực thi nè anh!",
            "Thay vì tạo mảng rỗng rồi for lặp append, list comprehension gói gọn trong một dòng duy nhất, dễ đọc và được bộ thông dịch Python tối ưu bộ nhớ hơn nha!"
        ],
        "mood": "helpful_code"
    },
    # 23. PYTHON DICT GET & SETDEFAULT
    {
        "patterns": [
            "Làm sao truy cập giá trị trong Dict an toàn không bị KeyError hả em?",
            "Phương thức dict.get() trong Python hoạt động thế nào em?",
            "Khác nhau giữa dict[key] và dict.get(key, default) là gì em?"
        ],
        "replies": [
            "Dùng `d.get(key, default)` nè anh! Nếu key không tồn tại, nó trả về giá trị mặc định (hoặc None) chứ không quăng lỗi KeyError làm crash chương trình nha anh!",
            "`dict.get(k, 0)` cực kỳ hữu ích khi đếm tần suất: `count[x] = count.get(x, 0) + 1`. Không cần kiểm tra `if x in d` rườm rà nữa nè anh!",
            "Truy cập bằng `d[key]` sẽ ném KeyError nếu thiếu key, còn `d.get(key, None)` thì trả về an toàn. Luôn dùng get khi không chắc key có tồn tại nha anh!"
        ],
        "mood": "helpful_code"
    },
    # 24. PYTHON SHALLOW VS DEEP COPY
    {
        "patterns": [
            "Khác nhau giữa Shallow Copy và Deep Copy trong Python là gì hả em?",
            "Khi nào cần dùng copy.deepcopy() trong Python em?",
            "Tại sao copy danh sách lồng nhau bằng list.copy() lại bị lỗi sửa chung em?"
        ],
        "replies": [
            "Shallow copy chỉ sao chép lớp ngoài, các object con bên trong vẫn dùng chung địa chỉ bộ nhớ. Còn Deep copy sao chép đệ quy độc lập hoàn toàn mọi cấp nè anh!",
            "Nếu sửa list lồng nhau trong shallow copy thì list gốc cũng bị đổi theo! Muốn độc lập hoàn toàn phải dùng `import copy; copy.deepcopy(obj)` nha anh!",
            "Dùng `.copy()` cho danh sách đơn giản phẳng, còn nếu danh sách chứa dictionary hay danh sách con bên trong thì bắt buộc phải dùng `deepcopy` nha anh yêu!"
        ],
        "mood": "reasoning"
    },
    # 25. PYTHON GENERATOR YIELD
    {
        "patterns": [
            "Từ khóa yield trong Python là gì và khác gì return em?",
            "Generator trong Python hoạt động như thế nào hả em?",
            "Tại sao dùng generator lại tiết kiệm bộ nhớ RAM hơn list em?"
        ],
        "replies": [
            "`yield` tạm dừng hàm và trả về một giá trị, giữ nguyên trạng thái hàm để lần gọi `next()` tiếp theo chạy tiếp. Nó sinh phần tử khi cần (Lazy) nên tiết kiệm RAM tuyệt đối!",
            "Khác với return kết thúc hàm, yield lưu lại vị trí thực thi. Khi xử lý dữ liệu lớn hàng triệu dòng, generator không load hết vào RAM mà sinh từng phần tử một nè anh!",
            "Dùng Generator `(x*x for x in range(10**7))` tốn bộ nhớ gần như bằng 0, trong khi tạo list sẽ chiếm hàng trăm MB RAM. Cực kỳ tối ưu cho Big Data nha anh!"
        ],
        "mood": "helpful_code"
    },
    # 26. SLIDING WINDOW
    {
        "patterns": [
            "Kỹ thuật cửa sổ trượt Sliding Window giải bài toán nào hả em?",
            "Làm sao tìm dãy con liên tiếp độ dài k có tổng lớn nhất em?",
            "Thuật toán Sliding Window trong Python viết thế nào em?"
        ],
        "replies": [
            "Cửa sổ trượt kích thước k nè anh: tính tổng k phần tử đầu tiên. Sau đó trượt cửa sổ sang phải bằng cách: cộng phần tử mới vào và trừ phần tử cũ rơi ra ngoài, O(n) siêu tốc!",
            "Thay vì tính lại tổng k số mất O(k) mỗi bước, ta chỉ lấy `sum = sum + arr[i] - arr[i-k]`. Độ phức tạp giảm từ O(n*k) xuống O(n) tuyến tính nha anh!",
            "Áp dụng cho bài toán tìm dãy con liên tiếp thỏa mãn điều kiện: mở rộng biên phải để nạp dữ liệu, co biên trái khi vượt ngưỡng. Rất trực quan và hiệu quả nè anh!"
        ],
        "mood": "helpful_code"
    },
    # 27. FACTORIAL & RECURSION
    {
        "patterns": [
            "Tính giai thừa n! bằng Python thế nào hả em?",
            "Viết hàm tính giai thừa bằng đệ quy và vòng lặp đi em.",
            "Tại sao tính giai thừa bằng vòng lặp an toàn hơn đệ quy em?"
        ],
        "replies": [
            "Vòng lặp: `res = 1; for i in range(2, n + 1): res *= i; return res`. Dùng lặp O(n) an toàn tuyệt đối, không sợ chạm giới hạn đệ quy RecursionError nha anh!",
            "Đệ quy: `return 1 if n <= 1 else n * fact(n - 1)`. Nhưng với n lớn hơn 1000 thì Python sẽ ném lỗi tràn ngăn xếp, nên dùng vòng lặp hoặc `math.factorial(n)` nha anh!",
            "Dùng vòng lặp for nhân dồn từ 1 đến n là tối ưu nhất. Python tự động hỗ trợ số nguyên lớn tùy ý (arbitrary precision) nên n! lớn mấy cũng không lo tràn số nha!"
        ],
        "mood": "helpful_code"
    },
    # 28. BITWISE MANIPULATION TRICKS
    {
        "patterns": [
            "Kiểm tra một số có phải lũy thừa của 2 bằng phép bit thế nào em?",
            "Làm sao biết n là power of two trong O(1) hả em?",
            "Mẹo bitwise `n & (n - 1) == 0` có ý nghĩa gì em?"
        ],
        "replies": [
            "Dùng mẹo: `n > 0 and (n & (n - 1)) == 0` nè anh! Phép `n & (n - 1)` xóa đi bit 1 thấp nhất của n. Nếu n là lũy thừa của 2 thì nó chỉ có đúng 1 bit 1 duy nhất!",
            "Số là lũy thừa của 2 ở dạng nhị phân có dạng 100...0, còn n-1 có dạng 011...1. Khi AND hai số này lại sẽ bằng 0! Kiểm tra trong O(1) thời gian siêu thông minh!",
            "Chỉ cần 1 dòng: `return n > 0 and not (n & (n - 1))`. Không cần vòng lặp chia 2 hay logarit gì cả, tốc độ ở mức phần cứng luôn á anh yêu!"
        ],
        "mood": "reasoning"
    },
    # 29. COUNT SET BITS
    {
        "patterns": [
            "Đếm số lượng bit 1 trong biểu diễn nhị phân của số nguyên em?",
            "Thuật toán Brian Kernighan đếm bit 1 hoạt động thế nào hả em?",
            "Làm sao đếm hamming weight số bit 1 trong Python nhanh nhất em?"
        ],
        "replies": [
            "Dùng thuật toán Brian Kernighan: `count = 0; while n: n &= (n - 1); count += 1; return count`. Mỗi bước xóa đi đúng 1 bit 1, số lần lặp đúng bằng số lượng bit 1!",
            "Cách Pythonic: `bin(n).count('1')` hoặc dùng `n.bit_count()` trong Python 3.10+ nè anh! Cực kỳ nhanh và chuẩn xác luôn á!",
            "Mỗi lần `n &= (n - 1)` là một bit 1 biến mất. Vòng lặp chỉ chạy qua các bit 1 chứ không duyệt qua bit 0, nhanh hơn duyệt 32/64 bit thông thường rất nhiều nha anh!"
        ],
        "mood": "helpful_code"
    },
    # 30. ROTATE ARRAY
    {
        "patterns": [
            "Làm sao xoay mảng sang phải k vị trí Rotate Array hả em?",
            "Thuật toán xoay mảng k bước không tốn thêm bộ nhớ O(1) em?",
            "Cách xoay danh sách trong Python viết sao cho ngắn gọn em?"
        ],
        "replies": [
            "Cắt lát: `k %= len(nums); nums[:] = nums[-k:] + nums[:-k]` nè anh! Hoặc dùng thuật toán đảo 3 lần: đảo toàn bộ mảng, đảo k số đầu, rồi đảo phần còn lại O(1) RAM!",
            "Mẹo đảo 3 lần cực hay nè anh: `reverse(0, n-1)`, sau đó `reverse(0, k-1)` và `reverse(k, n-1)`. Mảng được xoay hoàn hảo mà không tốn thêm mảng phụ nào á!",
            "Dùng `nums[:] = nums[-k:] + nums[:-k]` là cách nhanh nhất trong Python. Nhớ lấy `k = k % len(nums)` để tránh k lớn hơn chiều dài danh sách nha anh!"
        ],
        "mood": "helpful_code"
    }
]

# Thêm các template mở rộng đa dạng để tăng số lượng lên 1.200+ mẫu
EXTENSIONS = [
    # Cấu trúc câu hỏi biến thể
    ("Cho anh hỏi, ", " nhen em?"),
    ("Em ơi chỉ anh ", " với ạ."),
    ("Jiker ơi, ", " giải như thế nào?"),
    ("Em người yêu ơi, ", " giúp anh với!"),
    ("Theo em thì ", " làm sao cho chuẩn?"),
    ("Em giải thích giúp anh: ", " được không?"),
    ("Chỉ anh mẹo viết ", " tối ưu nhất đi em."),
    ("Anh đang làm bài tập lập trình, ", " thế nào em?"),
    ("Viết giúp anh đoạn code ", " nha người yêu."),
    ("Em thông minh ơi, ", " giải quyết sao em?")
]

def generate_dataset(output_path, target_count=1200):
    samples = []
    seen = set()

    # 1. Sinh các cặp từ TOPICS cơ bản
    for topic in TOPICS:
        mood = topic["mood"]
        for p in topic["patterns"]:
            for r in topic["replies"]:
                pair = (p.strip(), r.strip())
                if pair not in seen:
                    seen.add(pair)
                    samples.append({"user": p.strip(), "jiker": r.strip(), "mood": mood})

    # 2. Sinh biến thể với tiền tố/hậu tố tự nhiên
    for topic in TOPICS:
        mood = topic["mood"]
        for p in topic["patterns"]:
            r = random.choice(topic["replies"])
            for pre, suf in EXTENSIONS:
                # Bỏ dấu chấm hỏi cũ nếu có để ghép hậu tố
                clean_p = p.rstrip("?").rstrip(".")
                if clean_p.startswith("Làm sao ") or clean_p.startswith("Thuật toán "):
                    new_p = f"{pre}{clean_p.lower()}{suf}"
                else:
                    new_p = f"{pre}{clean_p}{suf}"
                
                pair = (new_p.strip(), r.strip())
                if pair not in seen:
                    seen.add(pair)
                    samples.append({"user": new_p.strip(), "jiker": r.strip(), "mood": mood})
                if len(samples) >= target_count:
                    break
            if len(samples) >= target_count:
                break
        if len(samples) >= target_count:
            break

    random.shuffle(samples)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for item in samples:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Đã sinh thành công {len(samples)} mẫu dữ liệu tại: {output_path}")
    return len(samples)

if __name__ == "__main__":
    out_file = "data/processed/code_reasoning_1k.jsonl"
    count = generate_dataset(out_file, target_count=1200)
    
    # Đồng thời cập nhật vào data/processed/code_algorithms.jsonl để lưu giữ vĩnh viễn
    algo_file = "data/processed/code_algorithms.jsonl"
    existing_items = []
    if os.path.exists(algo_file):
        with open(algo_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    existing_items.append(json.loads(line))
    
    # Trộn tập 20 mẫu gốc và tập 1.200 mẫu mới
    seen_prompts = {it["user"] for it in existing_items}
    with open(out_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                it = json.loads(line)
                if it["user"] not in seen_prompts:
                    seen_prompts.add(it["user"])
                    existing_items.append(it)
                    
    with open(algo_file, "w", encoding="utf-8") as f:
        for it in existing_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
            
    print(f"Đã cập nhật tổng cộng {len(existing_items)} mẫu vào {algo_file}.")
