"""从原始羽毛照片生成 twinkle-web 首页头图：水平镜像 + 亮/暗两套底色。

手动执行：python3 scripts/utils/draw_hero_feather.py
输入：asset/hero-feather.png（原始照片）
输出：asset/hero-feather.light.webp / asset/hero-feather.dark.webp，
      由 twinkle-web/scripts/prepare-content.py 的 copy_assets 拷到站点 public/images/。
"""
import numpy as np
from pathlib import Path
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'asset' / 'hero-feather.png'
OUT = ROOT / 'asset'

LIGHT_BG = (0xef, 0xe9, 0xe4)  # 首页 hero 亮色底（= 原图纸面的淡黄）
DARK_BG = (0x0b, 0x11, 0x17)  # 首页 hero 暗色底
WIDTH = 2400


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def main():
    im = Image.open(SRC).convert('RGB').transpose(Image.FLIP_LEFT_RIGHT)
    h = round(WIDTH * im.height / im.width)
    im = im.resize((WIDTH, h), Image.LANCZOS)
    img = np.asarray(im).astype(np.float32)

    # 纸面底色：取两个上角小方块的中位数（羽毛只从底边出画，角上是干净纸面）。
    corners = np.concatenate([img[:60, :60].reshape(-1, 3), img[:60, -60:].reshape(-1, 3)])
    bg = np.median(corners, 0)

    # 纸面偏暖 (B-R≈-11)、投影更暖 (B-R≈-13~-30)，羽毛是紫/蓝 (B-R>+35)：
    # 用 B-R 做软遮罩能把投影干净地归到纸面一侧，而色度阈值会把暖色投影误判成羽毛。
    blueness = img[..., 2] - img[..., 0]
    alpha = smoothstep((blueness + 2) / 18)
    a_img = Image.fromarray((alpha * 255).astype(np.uint8))
    alpha = np.asarray(a_img.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(1.2))).astype(
        np.float32) / 255
    a = alpha[..., None]

    # 亮色版：纸面换成站点浅底，保留投影（按亮度比例缩放底色）。
    shade = np.clip(img.mean(2, keepdims=True) / bg.mean(), 0, 1.3)
    light_bg = np.asarray(LIGHT_BG, np.float32) * shade
    light = img * a + light_bg * (1 - a)

    # 暗色版：去掉投影，羽毛按原色反解后提亮再压到深底上。
    fg = np.clip((img - bg * (1 - a)) / np.maximum(a, 1e-3), 0, 255)
    # 反解在半透明边缘不稳定，对低 alpha 区域直接用观测色。
    edge = smoothstep((alpha - 0.15) / 0.5)[..., None]
    fg = fg * edge + img * (1 - edge)
    fg_dark = np.clip(fg * 1.35 + 14, 0, 255)
    dark = fg_dark * a + np.asarray(DARK_BG, np.float32) * (1 - a)

    for name, arr in (('hero-feather.light', light), ('hero-feather.dark', dark)):
        out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        out.save(OUT / f'{name}.webp', quality=88, method=6)
        print(f'ASSET_READY {OUT / f"{name}.webp"} {out.size} {(OUT / f"{name}.webp").stat().st_size // 1024} KB')


if __name__ == '__main__':
    main()
