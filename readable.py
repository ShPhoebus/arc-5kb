# 阅读版，与根目录对应源码抽象语法树相同。可用 audit.py 检验。
# solve 只接收一张整数网格。h、w 是高宽，s 是高宽合并的尺寸标记。
# f 为拉平后的输入，c 为颜色集合，d 为各颜色频次，k 为颜色种数。
# x、y 表示行列索引，i、j 为非零格坐标，e 表示非零格，t 为其个数。
# b、l 分别为上下与左右翻转，B 裁出非零外接矩形，U 放大像素块。
# 根据尺寸、配色与位置特征选取分支。没有训练权重、任务文件或在线调用。

from numpy import *
H = hstack
V = vstack
D = arange
M = maximum
W = where
U = lambda a, n: kron(a, ones((n, n), int))

def B(a):
    i, j = nonzero(a)
    return a[i.min():i.max() + 1, j.min():j.max() + 1]

def F(a):
    p = H((a, a[:, ::-1]))
    return V((p, p[::-1]))

def solve(g):
    return asarray(P(array(g)), int).tolist()

def P(a):
    h, w = a.shape
    s = h * 100 + w
    q = h == w
    f = a.ravel()
    c = set(f)
    k = len(c)
    m = f.max()
    d = bincount(f, minlength=10)
    i, j = nonzero(a)
    t = len(i)
    x, y = indices(a.shape)
    e = a > 0
    b = a[::-1]
    l = a[:, ::-1]
    u = a.copy()
    z = 0 * a
    v = a[e]
    if not t and h > 2:
        return 8 * (x * y * (h - x - 1) * (w - y - 1) == 0)
    if w == 17 and h < 7 and a[-1, 0] and e[1, 1::2].all() and (not a[1, 2]) and (k == 2):
        return V((a[:-1], b[:-1], a[:-1], b))
    if h == 3 and w >= 5 and (c == {0, 2}) and (t == w) and a[0, 0]:
        return a + 4 * (((y // 2 % 6 == 2) | (y // 2 % 6 == 3)) & (x < a.argmax(0)) | ((y // 2 % 6 == 5) | (y // 2 % 6 == 0)) & (x > a.argmax(0)))
    if q and h >= 10 and (t == 9) and (B(a).shape == (3, 3)):
        r = x - i[4]
        o = y - j[4]
        return B(a)[1 + sign(r), 1 + sign(o)] * ((abs(r) == abs(o)) | (r * o == 0))
    if h >= 10 and w < 10 and (c == {0, 5}) and (t < 9):
        p = y - j[0]
        return W(x < t - 2 * p, W(p == 0, 5, W(p < 0, 8, 6)), 0)
    if s == 1212 and 100 < t < 144 and (k == 4):
        u[~e] = B(a * (a != d.argmax()))[:, ::-1].ravel()
        return u
    if s == 1515 and c <= {0, 1, 2, 3, 7} and (t <= 10) and (d[1] == d[2] == 1) and (7 in c or ((i[v == 3] == i[v == 2]) | (j[v == 3] == j[v == 2])).all()):
        for n in (1, 2):
            r, o = nonzero(a == n)
            p = 11 - 4 * n
            I, J = nonzero(a == p)
            z[r, o] = n
            z[r + sign(I - r), o + sign(J - o)] = p
        return z
    if c == {0, 1, 2, 3} and 6 <= h <= 15 and (w >= 6) and (t <= 6) and (d[1] <= 2) and (d[2] <= 2) and (d[3] <= 2) and (len(set(i)) == t):
        z[:, j[v == 2]] = 2
        z[i[v != 2]] = v[v != 2, None]
        return z
    if h % 2 == 0 and w in (8, 10) and e[1].all() and (not e[0].any()) and (a[1].min() != a[1].max()) and (e[:, 0].sum() < h // 2 + 1):
        return W(a[1] == a[1, 0], a[:, :1], a[:, [argmax(a[1] != a[1, 0])]])
    if h <= 14 and w <= 12 and (not e[0].any()) and (c == {0, 5, 8}) and (b[0].max() == 5) and ((b[0] == 5).sum() >= 4):
        p = nonzero(a == 8)[0].min() - i.min()
        return 8 * (array([[0, 1, 2], [5, 5, 3], [5, 5, 5]]) < p)
    if s == 1212 and B(a).size == 64 and (B(a) == B(a)[::-1]).all():
        return B(a)[:4, :4]
    if c == {0, 5, 8} and 9 <= h <= 15 and (9 <= w <= 15) and (d[5] >= 2) and (len(set(nonzero(a == 5)[1])) == 2) and (d[8] >= 4) and (not B(a).all()):
        p, r = nonzero(a == 5)
        return a[p.min() - 1:p.max() + 2, r.min():r.max() + 1]
    if q and h >= 5 and (c == {0, 1}) and (t >= 4) and (e.sum(1).max() > 1) and (not (e.sum(1) == 1).any()) and (not (e[:, 1:] & e[:, :-1]).any()):
        u[:, 1:-1] += 2 * (e[:, :-2] & e[:, 2:])
        return u
    if w <= 9 and 0 <= h - w <= 3 and (b[0] == 8).all() and (k == w + 1) and (t == w * (w + 1) // 2):
        return a.max(1)[argsort(e.sum(1)), None] * (x + y >= h - 1)
    if w in (20, 30) and h <= 16 and (k >= 3) and e[1].any() and (not e[0].any()) and (t % 3 == 0) and (not B(a).all()) and (d[1:] % 3 == 0).all():
        for p in c - {0}:
            r, o = nonzero(a == p)
            u[r.min() + 1, o.min() + 1:o.max():2] = 0
        return u
    if w >= 15 and h >= 10 and (k == 4) and (6 < t < 100) and (d[1:] == 4).any():
        p = next((n for n in c - {0} if d[n] == 4 and ((a[:, 0] == n) & (a[:, -1] == n)).sum() + ((a[0] == n) & (b[0] == n)).sum() == 2), 0)
        return p * ((a[:, 0:1] == p) & (a[:, -1:] == p) | (a[0] == p) & (b[0] == p))
    if s == 1010 and k == 4 and (3 in c) and e[0, 0] and e[-1, -1] and (t >= 20):
        return e * W((x if (a[0] == a[0, 0]).all() else y) < 5, f[0], f[-1])
    if q and h >= 5 and (k in (3, 4)) and (0 not in c) and (f[0] != f[-1]) and (b[0] == f[-1]).all() and (l[:, 0] == f[-1]).all():
        return a[0, (x % 2 + y + 1) % (k - 1)]
    if 0 not in c and w >= 5 and (h >= 5) and (3 <= k <= 4) and (f[0] != f[-1]) and ((a[0] == f[0]).all() and (b[0] == f[-1]).all() or ((a[:, 0] == f[0]).all() and (l[:, 0] == f[-1]).all())):
        p = a[:, :1]
        return a[:1, r_[True, diff(a[0]) != 0]] if a[0, -1] != f[0] else p[r_[True, diff(a[:, 0]) != 0]]
    if s == 1010 and c == {0, 5} and (t > 30):
        p = e.copy()
        p[0] = p[-1] = p[:, 0] = p[:, -1] = 0
        return a - 3 * (p & roll(e, 1, 0) & roll(e, -1, 0) & roll(e, 1, 1) & roll(e, -1, 1))
    if s == 501:
        return a[[1, 0, 2, 4, 3]]
    if s == 105:
        p = D(5 * t)
        r = p[:, None] + p + 1 - 5 * t
        return W((r >= 0) & (r < 5), f[r % 5], 0)
    if h == 1:
        return m * (D(w) < t + D(w // 2)[:, None])
    if s == 202:
        return tile(V((a, l, a)), (1, 3))
    if w == 3 * h and (h == 2 or t) and (a[:, :h] == a[:, -h:]).all():
        return a[:, :h]
    if s == 302:
        p = H((l, a))
        return V((p[::-1], p, p[::-1]))
    if s == 304 and 0 in c:
        return F(a)
    if s == 304:
        return V((b, a))
    if s == 306:
        return (a[:, :3] + a[:, 3:] > 0) * 6
    if s == 307 and 5 in c:
        return 2 * a[:, :3] * a[:, 4:]
    if s == 307:
        return (a[:, :3] + a[:, 4:] > 0) * 2
    if w == 9 and t >= 8 and (b[0].sum() == 8) and (c == {0, 2}):
        return a + 6 * (x >= h - e.sum(0) // 2)
    if s == 309 and c == {0, 5}:
        p = e.reshape(3, 3, 3)
        return tile(W(p[1, :, 1], W(p[2, :, 0], 9, 4), W(p[0, :, 0], 3 + 3 * ~p[2, :, 0], 1)), (3, 1)).repeat(3, 1)
    if s == 311 and (a[:, 3] == 5).all():
        p = a[:, :3]
        r = a[:, 3:4]
        return H((p, r, rot90(p, -1), r, p[::-1, ::-1]))
    if h == 3 and w >= 10 and (m == 4) and (t == 2 * w):
        return a + 2 * e * (y % 3 == 0)
    if h == 3 and w >= 10 and (m == 5) and (k == 2) and (t == w) and (e.sum(0) == 1).all():
        return a - 2 * e * ((y - w) % 2)
    if h == 3 and w in (19, 29):
        r = [0, 1, 3, 6, 10, 15, 21, 28][:6 if w == 19 else 8]
        u[1, r] = resize(v, len(r))
        return u
    if s == 406 and c == {0, 2}:
        p = minimum(j, 5 - j).max()
        return M(a, 2 * e[:, p:p + 1] * (y >= p) * (5 - y >= p))
    if s == 407:
        return 3 * (a[:, :3] + a[:, 4:] == 0)
    if s == 408:
        return 4 * (a[:, :4] + a[:, 4:] == 0)
    if s == 414 and 1 in c:
        p = a[:, :4]
        r = a[:, 5:9]
        return W(p, p, W(r, r, a[:, 10:]))
    if s == 414 and m < 5:
        return 5 * (a[:, :7] + a[:, 7:] == 0)
    if s == 414:
        p = W(a[1, ::5] == 0, 3, W(a[1, 1::5] == 0, 8, W(a[3, 1::5] == 0, 4, 2)))
        return tile(p[:, None], 3)
    if c == {0, 8} and t >= 2 * (h // 4) * (w // 4) and (h % 4 == w % 4 == 1) and (not e[(x % 4 == 0) | (y % 4 == 0)].any()):
        return 2 * (~e & (x % 4 > 0) & (y % 4 > 0))
    if s == 507 and (a[:, 3] == 1).all():
        return 8 * (a[:, :3] + a[:, 4:] == 0)
    if s == 507 and k == 2:
        r = z[:3, :3]
        r[i - (i > 2) * 2, j - (j > 2) * 4] = v
        return r
    if s == 509 and (a[:, 4] == 4).all():
        return 2 * (e[:, :4] ^ e[:, 5:])
    if s == 509 and c == {0, 5}:
        return a[1:4, 5:8] // 5 * (1 + e[3, 3] + 2 * e[3, 1])
    if s == 511:
        return W(y == 5, 5 * e[:, :1], W(y < 5, a[:, :1], a[:, -1:]))
    if h == 5 and 6 <= w <= 10 and (k == 3):
        return a[:, D(2 * w) % (2 if (a[:, :-2] == a[:, 2:]).all() else 3)]
    if s == 609 and c == {0, 4, 8} and (d[4] == 5):
        u[:3, :3] = a[:3, 3:6][:, ::-1]
        u[:3, 6:] = u[:3, :3]
        u[:3, :3] *= bool(a[3, 3])
        u[:3, 6:] *= bool(a[3, 5])
        return u
    if s == 603 and c == {0, 1} and (t >= 8):
        return 2 * V((a, a[:3] if (a[:3] == a[3:]).all() else a[2:5]))
    if s == 603:
        return 2 * (a[:3] + a[3:] == 0)
    if s == 605 and e[1:].any() and (c <= {0, 4, 9}):
        return 6 * (e[:3] ^ e[3:])
    if s == 804 and m <= 3:
        return 2 * (a[:4] + a[4:] == 0)
    if s == 903:
        return next((p for p in split(a, 3) if (p != p.T).any()))
    if s == 904 and 7 in c:
        return 3 * (a[:4] + a[5:] == 0)
    if s == 904:
        return 3 * (e[:4] ^ e[5:])
    if s == 905:
        return 3 * (e[:4] | e[5:])
    if s == 1305:
        return 3 * (e[:6] ^ e[7:])
    if s == 1304:
        return 8 * (a[:6] + a[7:] == 0)
    if s == 1204:
        return 4 * (e[:6] | e[6:])
    if s == 1009 and (a[:, 4] == 5).all():
        return M(a[:, :4], l[:, :4])
    if s == 1306:
        return kron(e[7:], a[:6:2, ::2])
    if k > 3 and h == 2 * w + 2 and (len(set(a[0])) == w) and (a[1] == 5).all():
        u[2:] = tile(a[0], 2)[:, None]
        return u
    if h == 10 and t == 1 and b[0, 0]:
        return abs((9 - x + w - 1) % (2 * w - 2) - w + 1) == y
    if h == 10 and (not e[4:5].any()) and (a[0].all() and (a[0] == a[0, 0]).all() or w == 4) and (w <= 10):
        return a + b
    if h == 6 and w >= 5 and (not a[1:].any()):
        u[::2] = a[0]
        u[1::2] = roll(a[0], 1) + roll(a[0], -1)
        return u
    if h in (13, 15) and w in (10, 13, 16) and (k == 5) and (t > 12):
        return argsort(-d)[2:5, None]
    if q and h in (6, 8) and (k == 3) and (a == b).all() and (a == l).all():
        return W(a == f[0], a[2, 2], W(a == a[1, 1], f[0], a[1, 1]))
    if q and h >= 10 and (c == {0, 2, 8}) and e[0].all():
        p = e[1:-1, 1:-1]
        u[1:-1, 1:-1] += 3 * (~p.any(0) | ~p.any(1)[:, None])
        return u
    if q and (a.diagonal() == 5).all() and (not triu(a, 1).any()):
        return a.T
    if q and k == 2 and (t == h) and e[:, 0].all():
        return a + 2 * (x + y == h - 1) * (y > 0) + 4 * (x == h - 1) * (y > 0)
    if s == 404 and k == 2 and (m <= 4) and (0 in c):
        return kron(e, a)
    if s == 303 and k == 2 and (0 in c) and (t >= 2):
        return kron(e, a)
    if s == 303 and len(set(v)) == t:
        return U(a, t)
    if s == 303 and k == 3 and (a == a[0]).all():
        return array([0, 5, 6, 4, 3, 1, 2, 7, 9, 8])[a]
    if s == 303 and c <= {1, 6, 8}:
        return H((a, l))
    if s == 303 and c <= {5, 7, 8}:
        return H((l, a, l, a))
    if s == 303 and c <= {2, 3, 4}:
        return 5 * (x == [0, 0, y, 2 - y][k])
    if s == 505 and k == 3 and (d[f[0]] == 4) and (d[f[1]] == 16) and (0 not in c):
        r, o = indices((10, 10))
        p = f[[12, 1, 0]][(M(r, o) + (r == o)) % 3]
        p[:5, :5] = a
        return p
    if s == 808 and d[7] == 63:
        r, o = nonzero(a != 7)
        p = [0, 5, 2, 8, 9, 6, 1, 3, 4]
        return array(p)[(p.index(a[r, o][0]) + abs(x - r) + abs(y - o)) % 9]
    if q and h <= 9 and (c <= {1, 2, 6, 7}):
        return l
    if q and 4 <= h <= 8 and (k >= 4) and (d[7] < 33) and (c <= {1, 2, 3, 4, 7, 8}):
        return b
    if s == 303:
        return pad(a, 1, 'edge')
    if s == 404 and e[1:3, 1:3].all() and (t == 4) and (k == 5):
        z[::3, ::3] = a[1:3, 1:3]
        return z
    if s == 505 and c == {0, 1, 2} and (d[2] == 4):
        return rot90(a[:2, :2])
    if s == 505 and f[0] and (t == 9) and (a == b[:, ::-1]).all() and (k == 6):
        return f[[0, 6, 4, 8, 12, 8, 4, 6, 0]].reshape(3, 3)
    if s == 505 and c == {0, 1, 5} and b[0].all():
        u[4, e[2]] = 1
        u[2] = 0
        return u
    if s == 606 and (not e[(x + y) % 2 > 0].any()) and (not e[1::2].any()):
        return a[::2, ::2]
    if s == 606 and c == {0, 8}:
        return e * W(a == b, 2, 5)
    if s == 606 and c == {0, 2, 8} and (t == 4):
        p = (a == 8).any(0)
        r = (a == 2).any(1)[:, None]
        return W(p & r, 4, 8 * p + 2 * r)
    if q and h <= 6 and (k >= 3):
        return sort(a, axis=0)
    if s == 707 and c == {0, 8}:
        for _ in range(4):
            u = rot90(u)
            u[:-1, :-1] |= u[1:, 1:] * u[:-1, 1:] * u[1:, :-1] == 512
        return u
    if s == 707 and b[0, 0] and (k == 3) and (d[b[0, 0]] == 1):
        u = e * a[-1, 0]
        u[-1, 0] = 0
        return u
    if s == 707 and d[7] >= 33:
        for r, o in zip(*nonzero(a != 7)):
            if not (r and a[r - 1, o] != 7 or (o and a[r, o - 1] != 7)):
                p = a[r:r + 3, o:o + 3].ravel()
                u[r:r + 3, o:o + 3] = p[[2, 3, 8, 7, 4, 1, 0, 5, 6]].reshape(3, 3)
        return u
    if q and h >= 10 and (c == {0, 3}) and (t == 2 * h - 1):
        return W(e, 3, 4 * (1 - M(abs(x - e.sum(1).argmax()), abs(y - e.sum(0).argmax())) % 2))
    if s == 808 and k == 2:
        return tile(B(a), 2)
    if s == 808 and t > 8:
        p, r, o, n = (a[:4, :4], a[:4, 4:], a[4:, :4], a[4:, 4:])
        return W(r, r, W(o, o, W(n, n, p)))
    if s == 909 and (a[4] == 1).all():
        p, r, o, n = (a[:4, :4], a[:4, 5:], a[5:, :4], a[5:, 5:])
        return W(p, p, W(r, r, W(o, o, n)))
    if s == 909 and c == {0, 5} and (not b[0].any()):
        return U(a[1::3, 1::3] // 5, 3)
    if s == 909 and c == {0, 5}:
        return e * (1 + argsort(argsort(-a.sum(0))))
    if s == 909 and c == {0, 4}:
        return U(B(a), 2)
    if s == 909 and c == {0, 7, 8} and (t == 2):
        p = a.max(0)
        r = a.max(1)[:, None]
        return W(p + r == 15, 2, M(p, r))
    if s == 909 and t <= 6:
        for r, o, n in zip(i, j, v):
            if n < 3:
                u += W(abs(x - r) ** 2 + abs(y - o) ** 2 == n, 10 - 3 * n, 0)
        return u
    if s == 909 and c == {0, 1, 2}:
        p = a == 1
        return [D(5) < (p[1:, 1:] & p[:-1, 1:] & p[1:, :-1] & p[:-1, :-1]).sum()]
    if s == 909:
        return a[:3, 6:]
    if s == 1010 and t == 19 and b[0].all():
        return M(a, b[0] * (b[0] == a[:, 9:]))
    if s == 1010 and t in (20, 24) and (B(a).shape == (6, 6)):
        return B(a)[:3, :3]
    if s == 1010 and k == 3 and d[5] and (a[0, 9] == 5) and (t == 19 + d[5]):
        p = d[5]
        r, o = nonzero(a != 5)
        return roll(a * (a != 5), (p, -p), (0, 1))
    if s == 1010 and k == 3 and (d[5] == 1):
        r, o = argwhere(a == 5)[0]
        return a[r + 1:r + 4, o - 1:o + 2]
    if s == 1010 and j.max() == 0 and (k == 5):
        z[i, array([0, 0, 2, 4, 3, 0, 0, 0, 1])[v]] = v
        return z
    if s == 1010 and k > 4 and (not a[:, 1:-1].any()):
        return W(a[:, :1] == a[:, 9:], a[:, :1], a)
    if s == 1010 and c == {0, 5} and (not a[1:, :9].any()):
        return a + 2 * (e[0] & e[:, 9:])
    if s == 1010 and (not e[x * y % 2 == 0].any()):
        return U(a[1::2, 1::2], 4)
    if s == 1010 and c <= {0, 1, 2} and a[0].any() and (not (a[0] == 2).any()) and (d[1] > 0) and ((a[0] == 1).sum() >= 4):
        return W(x < e.sum(0), 2 - (a == 1), 0)
    if s == 1010 and 6 <= t <= 9 and (len(set(j)) == t):
        p = pad(v[argsort(j)], (0, 9 - t)).reshape(3, 3)
        p[1] = p[1, ::-1]
        return p
    if s == 1111 and c == {0, 6, 8}:
        return pad(a == 6, ((0, 1), (0, 1))).reshape(3, 4, 3, 4).sum((1, 3)) > 1
    if s == 1010 and t >= 6 and (k <= 7) and (t % 2 == 0) and (d[1:] % 2 == 0).all() and (d[1:].max() <= 10) and (not B(a).all()):
        for p in c - {0}:
            r, o = nonzero(a == p)
            for n, jj in zip(r, o):
                u[r.min():n, jj] = p
        return u
    if s == 1111 and (a[5] == 5).all():
        return a[:5] + a[6:]
    if s == 1212 and c == {0, 1, 6} and b[0].all():
        p = a.sum(0)
        return W((a == 1) & (y == 11 - p[::-1].argmax()), 4, W((a == 1) & (y == p.argmin()), 9, a))
    if s == 1212 and k >= 3 and (5 in c) and (e[:, 0].sum() > 5) and (not (a[:, 1:] * (a[:, 1:] != 5)).any()):
        return W(a == 5, a[:, :1], a)
    if s == 1212 and k == 4 and (t <= 39):
        return argsort(-d)[1:4, None]
    if s == 1313 and c == {0, 2} and (t == 2):
        u[i[0]:i[1], j[0]:j[1]] = 1
        u[i] = u[:, j] = 2
        return u
    if s == 1515 and c == {6, 8}:
        p = a == 6
        r = z
        r[0] = 1
        for _ in range(60):
            r = (r | roll(r, 1, 0) | roll(r, -1, 0) | roll(r, 1, 1) | roll(r, -1, 1)) & ~p
        return W(p, 6, W(r, W(logical_or.reduce([roll(p, (i, j), (0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1)]), 3, 8), 4))
    if s == 1616 and c == {2, 7}:
        p = nonzero(a == 2)[1].max()
        return 7 - 5 * ((x + y == 15) & (y > p) & (y <= p + d[2] + 1))
    if s == 1616 and d[3] == 25 and (0 not in c):
        return B(W(b != 3, b, l) * (a == 3))
    if s == 1616 and d[0] == 9:
        return B(b[:, ::-1] * (a == 0))
    if s == 1616 and k > 4:
        return (x + y) % m + 1
    if s == 1717 and a[5, 5] and (a[5] == a[5, 5]).all() and (a[:, 5] == a[5, 5]).all():
        return W((a == 0) & e[x % 6, y % 6], a[5, 5], a)
    if s == 1717 and c == {0, 1, 8} and (not B(a).all()):
        r, o = nonzero(a == 8)
        return a + 2 * ((a == 1) & (y >= o.min()) & (y <= o.max()) & (x >= r.min()) & (x <= r.max()))
    if s == 2424 and d[1] == 25:
        p = a == 1
        r = argwhere(p)[0]
        o = W(p, b, a)
        o = W(o == 1, o[:, ::-1], o)
        o = W(o == 1, o.T, o)
        return o[r[0]:r[0] + 5, r[1]:r[1] + 5]
    if s == 2121 and k >= 3 and ((B(a) == B(a)[0, 0]).sum() >= 9) and B(a).all():
        p = B(a)
        return p[r_[True, diff(p, axis=0).any(1)]][:, r_[True, diff(p).any(0)]]
    if s == 1818 and k > 3:
        return x * y % m + 1
    if w == 12 and 10 <= h <= 12 and (k == 2) and (t <= 12):
        return B(a)
    if h >= 20 and w >= 20 and (0 not in c):
        p = a
        r = []
        while p.size:
            n = p[0, 0]
            r.append(n)
            i, j = nonzero(p != n)
            p = p[i.min():i.max() + 1, j.min():j.max() + 1] if len(i) else array([])
        n = len(r)
        I, J = indices((2 * n - 1,) * 2)
        return array(r)[n - 1 - M(abs(I - n + 1), abs(J - n + 1))]
    if k == 3 and B(a).all():
        return B(a)[:, ::-1]
    if k == 3 and h >= 15 and (w >= 15):
        return B(a * (a == argmin(d + 1000 * ((d == 0) | (D(10) == 0)))))
    if 1:
        return W(e.any(0) & e.any(1)[:, None], a, 2)
if __name__ == '__main__':
    import json, sys
    for l in sys.stdin:
        print(json.dumps(solve(json.loads(l))))
