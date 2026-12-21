# web_app.py
# 选题三 Web 版：不依赖 streamlit-drawable-canvas，Streamlit 1.41.1 可用
# 运行：streamlit run web_app.py

import os
import cv2
import numpy as np
import streamlit as st
from PIL import Image

import roi

st.set_page_config(page_title="人像抠图与证件照制作", layout="wide")
st.title("人像抠图与证件照制作")
st.caption("机器视觉应用技术课程设计 · 选题三 · GrabCut + 形态学 + 金字塔融合 + Streamlit")

DB_DIR = "./tes_photo_fei_face_database"
if not os.path.isdir(DB_DIR):
    DB_DIR = "."

img_files = sorted([
    f for f in os.listdir(DB_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
]) if os.path.isdir(DB_DIR) else []

# ---------- 1. 图片选择 ----------
c1, c2 = st.columns([2, 1])
with c1:
    uploaded = st.file_uploader("上传照片（JPG / PNG）", type=["jpg", "jpeg", "png", "bmp"])
with c2:
    sample = st.selectbox("或选择示例图片", ["不使用示例"] + img_files)

img_bgr = None
img_name = None
if uploaded is not None:
    img_bgr = cv2.imdecode(np.frombuffer(uploaded.read(), np.uint8), cv2.IMREAD_COLOR)
    img_name = uploaded.name
elif sample != "不使用示例":
    img_bgr = cv2.imread(os.path.join(DB_DIR, sample))
    img_name = sample
elif len(img_files) > 0:
    img_name = img_files[0]
    img_bgr = cv2.imread(os.path.join(DB_DIR, img_name))

if img_bgr is None:
    st.info("请先上传照片或选择示例图片。")
    st.stop()

h, w = img_bgr.shape[:2]

# ---------- 2. 自动 GrabCut 初始化 ----------
if "last_img" not in st.session_state or st.session_state.last_img != img_name:
    st.session_state.last_img = img_name
    raw = np.zeros((h, w), np.uint8)
    rect = (int(w * 0.05), int(h * 0.03), int(w * 0.90), int(h * 0.95))
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(img_bgr, raw, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
    st.session_state.raw = raw
    st.session_state.alpha = roi.make_alpha(raw, keep_largest=True)

if st.button("重新自动抠图"):
    raw = np.zeros((h, w), np.uint8)
    rect = (int(w * 0.05), int(h * 0.03), int(w * 0.90), int(h * 0.95))
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(img_bgr, raw, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
    st.session_state.raw = raw
    st.session_state.alpha = roi.make_alpha(raw, keep_largest=True)

# ---------- 3. 画笔修正（点击/坐标） ----------
st.markdown("### 1. 画笔修正（FG 补前景 / BG 擦背景）")
st.caption("调整坐标与半径后，点击“落笔”多次，再点“按画笔重新迭代 GrabCut”。")

mode = st.radio("画笔模式", ["FG 补前景", "BG 擦背景"], horizontal=True)
radius = st.slider("笔刷半径（原图像素）", 4, 80, 20)
cx = st.slider("画笔 X", 0, w - 1, w // 2)
cy = st.slider("画笔 Y", 0, h - 1, h // 2)

b1, b2 = st.columns(2)
with b1:
    if st.button("落笔", use_container_width=True):
        val = cv2.GC_FGD if mode.startswith("FG") else cv2.GC_BGD
        cv2.circle(st.session_state.raw, (cx, cy), radius, val, -1)
        st.session_state.alpha = roi.make_alpha(st.session_state.raw, keep_largest=True)
with b2:
    if st.button("按画笔重新迭代 GrabCut", use_container_width=True):
        m = st.session_state.raw
        has_fg = np.any((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD))
        has_bg = np.any((m == cv2.GC_BGD) | (m == cv2.GC_PR_BGD))
        if has_fg and has_bg:
            bgd = np.zeros((1, 65), np.float64)
            fgd = np.zeros((1, 65), np.float64)
            cv2.grabCut(img_bgr, m, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
            st.session_state.raw = m
            st.session_state.alpha = roi.make_alpha(m, keep_largest=True)
            st.success("已重新迭代。")
        else:
            st.warning("需要同时存在前景和背景样本。")

# ---------- 4. 参数 ----------
st.markdown("### 2. 底色、规格与融合")
s1, s2, s3 = st.columns(3)
with s1:
    bg_choice = st.radio("背景颜色", ["红底", "蓝底", "白底"], horizontal=True)
with s2:
    size_choice = st.radio("照片规格", ["1寸 (295×413)", "2寸 (413×579)"], horizontal=True)
with s3:
    use_pyramid = st.checkbox("金字塔融合", value=True)

bg_color = {"红底": (0, 0, 255), "蓝底": (255, 0, 0), "白底": (255, 255, 255)}[bg_choice]
bg_name_en = {"红底": "red", "蓝底": "blue", "白底": "white"}[bg_choice]
target = (295, 413) if size_choice.startswith("1") else (413, 579)
size_name_en = "1inch" if size_choice.startswith("1") else "2inch"

# ---------- 5. 合成 ----------
alpha = st.session_state.alpha
bg = np.full_like(img_bgr, bg_color)
if use_pyramid:
    comp = roi.pyramid_blend(img_bgr, bg, alpha)
else:
    a = alpha.astype(np.float32) / 255.0
    comp = (
        img_bgr.astype(np.float32) * a[..., None]
        + bg.astype(np.float32) * (1.0 - a[..., None])
    )
    comp = np.clip(comp, 0, 255).astype(np.uint8)

face_box = roi.detect_face_box(img_bgr)
id_photo = roi.crop_id_photo(comp, alpha, target[0], target[1], bg_color, face_box=face_box)

# ---------- 6. 显示 ----------
st.markdown("### 3. 三视图")
v1, v2, v3 = st.columns(3)
with v1:
    st.markdown("**原图 Original**")
    st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), width=280)
with v2:
    st.markdown("**掩模 Mask/Alpha**")
    st.image(alpha, channels="GRAY", width=280)
with v3:
    st.markdown("**合成 Composite**")
    st.image(cv2.cvtColor(comp, cv2.COLOR_BGR2RGB), width=280)

st.markdown("### 4. 证件照结果")
r1, r2 = st.columns([1, 2])
with r1:
    st.image(cv2.cvtColor(id_photo, cv2.COLOR_BGR2RGB), width=220)
with r2:
    st.write(f"背景：**{bg_choice}**　规格：**{size_choice}**　融合：**{'金字塔' if use_pyramid else 'Alpha'}**")

    rgba = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = alpha
    _, png1 = cv2.imencode(".png", rgba)
    st.download_button(
        "下载透明前景 PNG（含 alpha）",
        data=png1.tobytes(),
        file_name=f"{os.path.splitext(img_name)[0]}_rgba.png",
        mime="image/png",
        use_container_width=True,
    )

    _, png2 = cv2.imencode(".png", id_photo)
    st.download_button(
        "下载证件照 PNG",
        data=png2.tobytes(),
        file_name=f"{os.path.splitext(img_name)[0]}_{size_name_en}_{bg_name_en}.png",
        mime="image/png",
        type="primary",
        use_container_width=True,
    )
# 直方图知识点（可选）：使用 matplotlib，避免 Altair 与 Python 3.14 兼容问题
with st.expander("灰度直方图（直方图知识点）"):
    import matplotlib.pyplot as plt
    gray, hist = roi.gray_histogram(img_bgr)
    fig, ax = plt.subplots(figsize=(6, 2.5))
    ax.plot(hist.ravel())
    ax.set_title("Grayscale Histogram")
    ax.set_xlabel("Pixel Value")
    ax.set_ylabel("Count")
    st.pyplot(fig)
    plt.close(fig)
