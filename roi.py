# roi.py
# 功能：掩模净化、填孔、最大连通域、边缘收紧+小羽化、金字塔融合、人脸检测、证件照裁剪
# 说明：GrabCut 掩模取值：
# 0=GC_BGD 确定背景, 1=GC_FGD 确定前景, 2=GC_PR_BGD 可能背景, 3=GC_PR_FGD 可能前景

import cv2
import numpy as np


def largest_component(mask):
    """只保留最大连通域，去掉孤立噪点。"""
    # 确保掩模是 uint8 类型
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)

    # 计算连通域
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if num <= 1:
        return mask

    # 跳过 0 号背景，找面积最大的前景
    idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    out = np.zeros_like(mask)
    out[labels == idx] = 255
    return out


def fill_holes(mask):
    """填充前景内部的小孔洞。"""
    # 取反：背景变 255，前景变 0
    inv = cv2.bitwise_not(mask)
    h, w = inv.shape[:2]

    ff = inv.copy()
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)

    # 从四个角泛洪，把外部背景标成 128
    cv2.floodFill(ff, ff_mask, (0, 0), 128)
    cv2.floodFill(ff, ff_mask, (w - 1, 0), 128)
    cv2.floodFill(ff, ff_mask, (0, h - 1), 128)
    cv2.floodFill(ff, ff_mask, (w - 1, h - 1), 128)

    # ff 中还是 255 的就是被前景包住的内部孔洞
    holes = cv2.inRange(ff, 129, 255)
    return cv2.bitwise_or(mask, holes)


def make_alpha(mask, kernel_size=5, erode_px=1, feather=1.2, keep_largest=True):
    """
    把 GrabCut 掩模变成 0~255 alpha：
    形态学开闭 -> 填孔 -> 最大连通域 -> 轻微腐蚀去白边 -> 小半径高斯羽化
    """
    # 确定前景 + 可能前景 -> 255，其余 -> 0
    alpha = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)

    # 椭圆结构元素
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    # 开运算去小噪点，闭运算填小孔
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, k, iterations=1)
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, k, iterations=2)

    # 填充内部孔洞
    alpha = fill_holes(alpha)

    # 只保留最大连通域
    if keep_largest:
        alpha = largest_component(alpha)

    # 轻微腐蚀 1 像素，去掉背景残留白边
    if erode_px > 0:
        ek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        alpha = cv2.erode(alpha, ek, iterations=erode_px)

    # 小半径羽化，边缘自然但不发虚
    if feather > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), feather)

    return np.clip(alpha, 0, 255).astype(np.uint8)


def pyramid_blend(fg, bg, alpha, levels=4):
    """
    高斯/拉普拉斯金字塔多尺度融合。
    修复广播错误：alpha 保持二维，相乘时用 [..., None] 扩为 (H,W,1)。
    """
    # 转 float32 防止溢出
    fg_f = fg.astype(np.float32)
    bg_f = bg.astype(np.float32)
    a = alpha.astype(np.float32) / 255.0

    # 构建高斯金字塔
    gp_fg, gp_bg, gp_a = [fg_f], [bg_f], [a]
    for _ in range(levels - 1):
        if min(gp_fg[-1].shape[:2]) < 32:
            break
        gp_fg.append(cv2.pyrDown(gp_fg[-1]))
        gp_bg.append(cv2.pyrDown(gp_bg[-1]))
        gp_a.append(cv2.pyrDown(gp_a[-1]))

    # 由高斯金字塔计算拉普拉斯金字塔
    lap_fg, lap_bg = [], []
    for i in range(len(gp_fg) - 1):
        h, w = gp_fg[i].shape[:2]
        lap_fg.append(gp_fg[i] - cv2.pyrUp(gp_fg[i + 1], dstsize=(w, h)))
        lap_bg.append(gp_bg[i] - cv2.pyrUp(gp_bg[i + 1], dstsize=(w, h)))

    # 最粗层融合：alpha 用 [..., None] 扩展通道
    m = gp_a[-1][..., None]
    out = gp_fg[-1] * m + gp_bg[-1] * (1.0 - m)

    # 从粗到细逐层重建
    for i in range(len(lap_fg) - 1, -1, -1):
        h, w = lap_fg[i].shape[:2]
        out = cv2.pyrUp(out, dstsize=(w, h))
        m = gp_a[i][..., None]
        out = out + lap_fg[i] * m + lap_bg[i] * (1.0 - m)

    return np.clip(out, 0, 255).astype(np.uint8)


_face_cascade = None


def detect_face_box(img):
    """用 Haar 级联检测最大人脸框 (x, y, w, h)，找不到返回 None。"""
    global _face_cascade
    if _face_cascade is None:
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _face_cascade = cv2.CascadeClassifier(path)

    if _face_cascade is None or _face_cascade.empty():
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = _face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
    )
    if len(faces) == 0:
        return None

    return max(faces, key=lambda r: r[2] * r[3])


def crop_id_photo(comp, alpha, target_w, target_h, bg_color, face_box=None):
    """
    按 1寸/2寸 规格紧凑裁剪：
    - 顶部留足空间，避免长发/高发髻被截断
    - 底部优先贴住原图底部，避免白边
    - 水平居中于人脸
    """
    h, w = comp.shape[:2]
    ys, xs = np.where(alpha > 128)

    if face_box is not None:
        fx, fy, fw, fh = face_box
        cx = fx + fw // 2

        # 顶部基于人脸框给足 margin（0.45 倍脸高），防止头发被切
        top_margin = int(fh * 0.45)
        y0_face = max(0, fy - top_margin)

        # 如果前景 alpha 实际比 fy 还高，就用 alpha 的顶部
        if len(ys) > 0:
            y0_alpha = max(0, ys.min() - int(fh * 0.10))
            y0 = min(y0_face, y0_alpha)
        else:
            y0 = y0_face

        # 目标裁剪高度：头 + 头发 + 一点肩
        desired_h = int(fh * 2.25)

        avail_h = h - y0
        crop_h = min(desired_h, avail_h)
        crop_h = max(crop_h, int(fh * 1.25))

        # 按目标宽高比算宽度
        crop_w = int(crop_h * target_w / target_h)
        if crop_w > w:
            crop_w = w
            crop_h = int(crop_w * target_h / target_w)

        x0 = int(np.clip(cx - crop_w // 2, 0, max(0, w - crop_w)))
        x1 = x0 + crop_w

        y1 = min(h, y0 + crop_h)
        y0 = max(0, y1 - crop_h)
        y1 = y0 + crop_h
    else:
        if len(xs) == 0:
            cx, cy = w // 2, h // 2
            crop_h = int(h * 0.8)
            y0 = max(0, cy - crop_h // 2)
        else:
            x0f, x1f = xs.min(), xs.max()
            y0f, y1f = ys.min(), ys.max()
            cx = (x0f + x1f) // 2

            # 没人脸时，直接用前景外接框加一点边距
            fg_h = y1f - y0f
            crop_h = int(max(fg_h * 1.20,
                             (x1f - x0f) * target_h / target_w,
                             190))
            y0 = max(0, y0f - int(crop_h * 0.08))

        crop_w = int(crop_h * target_w / target_h)
        if crop_w > w:
            crop_w = w
            crop_h = int(crop_w * target_h / target_w)

        x0 = int(np.clip(cx - crop_w // 2, 0, max(0, w - crop_w)))
        x1 = x0 + crop_w
        y1 = min(h, y0 + crop_h)
        y0 = max(0, y1 - crop_h)
        y1 = y0 + crop_h

    # 越界补边
    pad_l, pad_t = max(0, -x0), max(0, -y0)
    pad_r, pad_b = max(0, x1 - w), max(0, y1 - h)

    xa, ya = max(0, x0), max(0, y0)
    xb, yb = min(w, x1), min(h, y1)
    crop = comp[ya:yb, xa:xb]

    if crop.size == 0:
        crop = comp

    if pad_l or pad_r or pad_t or pad_b:
        crop = cv2.copyMakeBorder(
            crop, pad_t, pad_b, pad_l, pad_r,
            cv2.BORDER_CONSTANT, value=bg_color
        )

    return cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA)

def enhance_histogram(img_bgr):
    """使用 CLAHE 在 LAB 的 L 通道做直方图均衡化，改善光照不均（直方图知识点）"""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    merged = cv2.merge((l_eq, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def gray_histogram(img_bgr):
    """返回灰度图与 256 bin 直方图，用于分析背景/前景分布"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    return gray, hist