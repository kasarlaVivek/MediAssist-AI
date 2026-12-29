"""Aligned Grad-CAM exports. Outside the model crop stays unmodified."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image


def blend(rgb, heat, alpha):
    colored = cv2.cvtColor(cv2.applyColorMap(np.uint8(np.clip(heat, 0, 1)*255), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    opacity = np.clip(heat, 0, 1)[..., None] * alpha
    return np.rint(rgb*(1-opacity) + colored*opacity).clip(0, 255).astype(np.uint8)


def project_heatmap(heat, geometry):
    if heat.shape != (geometry.height, geometry.width):
        raise ValueError("Heatmap dimensions do not match the crop.")
    canvas = np.zeros((geometry.resized_height, geometry.resized_width), np.float32)
    mask = np.zeros_like(canvas)
    y, x, h, w = geometry.top, geometry.left, geometry.height, geometry.width
    canvas[y:y+h, x:x+w] = heat
    mask[y:y+h, x:x+w] = 1
    shape = (geometry.original_width, geometry.original_height)
    mapped = cv2.resize(canvas, shape, interpolation=cv2.INTER_LINEAR)
    valid = cv2.resize(mask, shape, interpolation=cv2.INTER_NEAREST)
    return np.clip(mapped, 0, 1)*valid, valid


def save_visualizations(original, crop, geometry, cam, output, metadata, alpha):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize, ListedColormap

    output = Path(output)
    rgb, cropped = np.asarray(original), np.asarray(crop)
    mapped, observed = project_heatmap(cam.heatmap, geometry)
    crop_overlay = blend(cropped, cam.heatmap, alpha)
    full_overlay = blend(rgb, mapped, alpha)
    color_lut = cv2.cvtColor(cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1,1),
                                               cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB).reshape(-1,3)/255.0
    colors = ListedColormap(color_lut)
    original.save(output/"original.png")
    crop.save(output/"model_input.png")
    Image.fromarray(np.uint8(cam.heatmap*255)).save(output/"heatmap.png")
    Image.fromarray(crop_overlay).save(output/"crop_overlay.png")
    Image.fromarray(full_overlay).save(output/"overlay.png")
    Image.fromarray(np.uint8(observed*255)).save(output/"observed_mask.png")
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.7), layout="constrained")
    axes[0].imshow(rgb)
    l,t,r,b = geometry.original_crop()
    axes[0].add_patch(Rectangle((l,t),r-l,b-t,fill=False,edgecolor="white",linestyle="--",linewidth=2))
    axes[0].set_title("Original | model crop outlined")
    axes[1].imshow(cropped)
    axes[1].set_title("Actual model input")
    axes[2].imshow(cam.heatmap, cmap=colors, vmin=0, vmax=1)
    axes[2].set_title("Class-specific Grad-CAM")
    axes[3].imshow(full_overlay)
    axes[3].add_patch(Rectangle((l,t),r-l,b-t,fill=False,edgecolor="white",linestyle="--",linewidth=2))
    axes[3].set_title("Aligned original overlay")
    for ax in axes:
        ax.axis("off")
    fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap=colors),ax=axes[2],fraction=0.05,label="Relative positive evidence")
    title = (f"Target: {metadata['target_class']} | Model class: {metadata['experimental_prediction']}"
             f" | {metadata['uncertainty']['status']}")
    if "ground_truth" in metadata:
        title += f" | Source label: {metadata['ground_truth']}"
    if cam.status != "available":
        title += " | No spatial CAM signal"
    fig.suptitle(title, fontsize=11)
    fig.supxlabel("Research only | Coarse relative activation, not tumor boundaries | Outside crop not analyzed.", fontsize=10)
    fig.savefig(output/"comparison.png",dpi=140)
    plt.close(fig)
