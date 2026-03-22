"""
API-based text encoding that returns CONDITIONING for LTX-2.
Replaces the CLIP encoding step entirely using an external API.
Patched for Apple Silicon (M2 Max) - Direct Pickle Implementation.
"""
import torch
import io
import logging
import pickle

import folder_paths
import requests
from safetensors import safe_open

from .nodes_registry import comfy_node

logger = logging.getLogger(__name__)

LTXV_API_BASE_URL = "https://api.ltx.video"
UPDATE_MESSAGE = (
    "Note: If this error persists, the node might be outdated. "
    "Please update ComfyUI-LTXVideo to the latest version."
)
INVALID_API_KEY_MESSAGE = (
    "Invalid API key. Please generate a new API key at: https://console.ltx.video/"
)
MISSING_MODEL_ID_MESSAGE = "Model ID cannot be identified from the provided model file"

def extract_model_id(ckpt_name: str) -> str:
    model_id_key = "encrypted_wandb_properties"
    full_path = folder_paths.get_full_path_or_raise("checkpoints", ckpt_name)
    with safe_open(full_path, framework="pt", device="cpu") as f:
        metadata = f.metadata()
        if not metadata or model_id_key not in metadata:
            raise ValueError(MISSING_MODEL_ID_MESSAGE)
        return metadata[model_id_key]

@comfy_node(name="GemmaAPITextEncode")
class GemmaAPITextEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {"default": "", "placeholder": "API_KEY"}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "enhance_prompt": ("BOOLEAN", {"default": True}),
                "ckpt_name": (folder_paths.get_filename_list("checkpoints"),),
            },
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "encode"
    CATEGORY = "api node/text/Lightricks"
    def encode(self, api_key: str, prompt: str, ckpt_name: str, enhance_prompt: bool = False):
        if not api_key: raise ValueError("API key is required")
        model_id = extract_model_id(ckpt_name)
        payload = {"prompt": prompt, "model_id": model_id, "enhance_prompt": enhance_prompt}
        
        logger.info(f"Calling LTX API for prompt: {prompt[:50]}...")
        
        try:
            response = requests.post(
                f"{LTXV_API_BASE_URL}/v1/prompt-embedding",
                json=payload,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                timeout=60,
            )

            if response.status_code != 200:
                raise RuntimeError(f"API Error {response.status_code}: {response.text}")

            # --- APPLE SILICON DIRECT PICKLE PATCH ---
            # This bypasses the 'Magic Number' check and forces CUDA -> CPU mapping
            import torch.serialization

            class M2_Unpickler(pickle.Unpickler):
                def find_class(self, module, name):
                    # Intercept attempts to find CUDA storage and redirect to CPU
                    if module == 'torch.storage' and 'CUDA' in name:
                        return getattr(torch, 'FloatStorage')
                    return super().find_class(module, name)

            try:
                # 1. Temporarily mock the internal device validator 
                # (Used if the pickle contains nested torch.load calls)
                orig_validate = torch.serialization._validate_device
                torch.serialization._validate_device = lambda loc, back: torch.device('cpu')
                
                with io.BytesIO(response.content) as data_stream:
                    # 2. Direct pickle load bypasses "Invalid magic number"
                    data = M2_Unpickler(data_stream).load()
                
                # 3. Recursive cleanup to ensure everything is in Unified Memory (CPU)
                def to_cpu(obj):
                    if isinstance(obj, torch.Tensor): return obj.detach().to('cpu')
                    if isinstance(obj, dict): return {k: to_cpu(v) for k, v in obj.items()}
                    if isinstance(obj, list): return [to_cpu(x) for x in obj]
                    return obj

                conditioning = to_cpu(data)
                
            finally:
                # Restore original validator
                torch.serialization._validate_device = orig_validate
            # --- END PATCH ---

            logger.info("Successfully received conditioning from API")
            return (conditioning,)

        except Exception as e:
            raise RuntimeError(f"API request failed: {str(e)}\n {UPDATE_MESSAGE}")