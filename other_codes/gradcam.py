# gradcam.py
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import cv2
from torchvision import transforms

# ---------- Utility transforms ----------
def preprocess_pil_for_gradcam(pil_img, target_size=(224,224)):
    """Return tensor (1,C,H,W) normalized same as DenseNet preprocess"""
    transform = transforms.Compose([
        transforms.Resize(target_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    return transform(pil_img).unsqueeze(0)  # 1,C,H,W

def normalize_cam(cam):
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam

def overlay_cam_on_image(pil_img, cam, alpha=0.4, colormap=cv2.COLORMAP_JET):
    """cam: numpy 2D normalized [0..1], pil_img: PIL RGB"""
    img = np.array(pil_img.convert("RGB"))
    h, w = cam.shape
    # resize cam to image
    cam_resized = cv2.resize((cam*255).astype(np.uint8), (img.shape[1], img.shape[0]))
    heatmap = cv2.applyColorMap(cam_resized, colormap)  # BGR
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(img*(1-alpha) + heatmap*alpha)
    return Image.fromarray(overlay)

# ---------- Grad-CAM main class ----------
class GradCAM:
    """
    Simple Grad-CAM implementation for DenseNet-like models using model.features as conv backbone.
    Usage:
      gradcam = GradCAM(model, target_layer=model.features)  # target_layer is module
      cam_img = gradcam.generate_cam(pil_img, target_class=None)  # returns PIL overlay
    """
    def __init__(self, model, target_layer=None, device=None):
        self.model = model
        self.model.eval()
        self.device = device if device is not None else next(model.parameters()).device
        self.model.to(self.device)
        
        # Default target layer: last module of model.features if available
        if target_layer is None:
            # fallback: use model.features (common for densenet)
            target_layer = getattr(self.model, 'features', None)
            if target_layer is None:
                raise ValueError("Please provide target_layer when model has no .features attribute.")
        self.target_layer = target_layer

        # placeholders for hooks
        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _register_hooks(self):
        # We register forward hook to capture activations and backward hook to capture gradients
        def forward_hook(module, input, output):
            # output is feature map: (B, C, H, W)
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            # grad_out is a tuple; gradient w.r.t. output
            self.gradients = grad_out[0].detach()

        # For many torchvision DenseNet, model.features is a nn.Sequential; register on last child
        # If target_layer is a Sequential, register on its last element for better resolution
        tl = self.target_layer
        if isinstance(tl, torch.nn.Sequential):
            register_module = tl[-1]
        else:
            register_module = tl

        # remove previous hooks if any (defensive)
        try:
            if hasattr(self, '_fwd_hook') and self._fwd_hook is not None:
                self._fwd_hook.remove()
            if hasattr(self, '_bwd_hook') and self._bwd_hook is not None:
                self._bwd_hook.remove()
        except Exception:
            pass

        self._fwd_hook = register_module.register_forward_hook(forward_hook)
        self._bwd_hook = register_module.register_full_backward_hook(backward_hook)

    def generate_cam(self, pil_img, target_class=None, preprocess_size=(224,224), upsample=True):
        """
        pil_img: PIL.Image RGB
        target_class: int or None. If None, uses predicted class for the fracture head.
        returns: overlay PIL image, raw cam numpy (H,W)
        """
        # preprocess
        input_tensor = preprocess_pil_for_gradcam(pil_img, target_size=preprocess_size).to(self.device)
        # forward pass
        self.model.zero_grad()
        # We assume model.forward returns (fracture_output, region_output) as in DenseNetMURA
        out = self.model(input_tensor)
        # Determine target scalar: fracture_output (binary logit)
        if isinstance(out, (tuple, list)) and len(out) >= 1:
            fracture_logit = out[0]  # shape (1,1)
        else:
            fracture_logit = out

        # If target_class is None, use fracture logit (we want positive class)
        if target_class is None:
            # we target the positive neuron (index 0) if single output
            # If fracture_logit shape is (1,1) -> take scalar
            score = fracture_logit.squeeze()
        else:
            # If explicit class is provided, extract appropriate logit
            score = fracture_logit[:, target_class].squeeze()

        # backward to get gradients w.r.t. target
        score_val = score if score.requires_grad else score.clone().requires_grad_(True)
        # Backprop
        self.model.zero_grad()
        score_val.backward(retain_graph=True)

        # get activations and gradients
        activations = self.activations   # B x C x h x w
        gradients = self.gradients       # B x C x h x w
        if activations is None or gradients is None:
            raise RuntimeError("Grad-CAM hooks failed to collect activations/gradients. Check target_layer.")

        # global average pool gradients over spatial dims -> weights
        # shape: (C,)
        weights = torch.mean(gradients, dim=(2,3), keepdim=True)  # 1 x C x 1 x1
        # weighted sum of activations
        weighted = (weights * activations).sum(dim=1, keepdim=False)  # B x H x W
        cam = weighted.squeeze().cpu().numpy()
        cam = np.maximum(cam, 0)  # relu
        cam = normalize_cam(cam)

        # optionally upsample to image size
        if upsample:
            cam_img = cam  # will be resized in overlay function
        else:
            cam_img = cam

        # overlay on original image
        overlay_pil = overlay_cam_on_image(pil_img, cam_img)
        return overlay_pil, cam_img

    def close(self):
        try:
            self._fwd_hook.remove()
            self._bwd_hook.remove()
        except Exception:
            pass
