import os
import json
import numpy as np
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from .utils import DATA_DIR, cosine_similarity, preprocess_bgr_to_rgb

LOCAL_WEIGHTS_PATH = os.path.join(
    DATA_DIR, "models", "inception_resnet_v1_vggface2.pth")
os.makedirs(os.path.dirname(LOCAL_WEIGHTS_PATH), exist_ok=True)

PROFILE_EMB_PATH = os.path.join(DATA_DIR, "face_embedding.npy")
PROFILE_META_PATH = os.path.join(DATA_DIR, "profile.json")


class FaceAuthenticator:
    """Handles face enrollment and verification using FaceNet embeddings."""

    def __init__(self, device: str | None = None):
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu")
        self.mtcnn = MTCNN(image_size=160, margin=20,
                           keep_all=True, device=self.device)
        # Robust embedder init: try pretrained download; fall back to local/no-pretrain
        try:
            self.embedder = InceptionResnetV1(
                pretrained='vggface2').eval().to(self.device)
        except Exception as e:
            print(
                f"[FaceAuth] Failed to download pretrained weights ({e}). Falling back.")
            self.embedder = InceptionResnetV1(pretrained=None)
            if os.path.exists(LOCAL_WEIGHTS_PATH):
                try:
                    import torch
                    state = torch.load(LOCAL_WEIGHTS_PATH,
                                       map_location=self.device)
                    self.embedder.load_state_dict(state)
                    print("[FaceAuth] Loaded local weights from",
                          LOCAL_WEIGHTS_PATH)
                except Exception as le:
                    print(f"[FaceAuth] Failed to load local weights: {le}")
            self.embedder = self.embedder.eval().to(self.device)
        self.profile = self._load_profile()

    def _load_profile(self):
        if os.path.exists(PROFILE_EMB_PATH) and os.path.exists(PROFILE_META_PATH):
            emb = np.load(PROFILE_EMB_PATH)
            with open(PROFILE_META_PATH, "r") as f:
                meta = json.load(f)
            return {"name": meta.get("name", "user"), "embedding": emb, "threshold": meta.get("threshold", 0.8)}
        return None

    def has_profile(self) -> bool:
        return self.profile is not None

    def enroll_from_frames(self, frames_bgr: list[np.ndarray], user_name: str, min_samples: int = 8) -> dict:
        """Create an embedding from multiple frames and store profile."""
        embs = []
        for f in frames_bgr:
            rgb = preprocess_bgr_to_rgb(f)
            with torch.inference_mode():
                faces, probs = self.mtcnn(rgb, return_prob=True)
            if faces is None or len(faces) == 0:
                continue
            # pick the largest face
            sizes = [face.shape[-1] * face.shape[-2] for face in faces]
            idx = int(np.argmax(sizes))
            face_aligned = faces[idx].unsqueeze(
                0).to(self.device)  # [1,3,160,160]
            with torch.inference_mode():
                emb = self.embedder(face_aligned).cpu().numpy()[0]
            embs.append(emb)
        if len(embs) < min_samples:
            raise RuntimeError(
                f"Collected {len(embs)} valid face samples, need at least {min_samples}.")
        mean_emb = np.mean(np.stack(embs, axis=0), axis=0)

        # Prevent same face being enrolled under a different name by comparing to existing profile.
        if self.profile is not None:
            sim_existing = cosine_similarity(
                mean_emb, self.profile["embedding"])
            if user_name.strip().lower() != self.profile["name"].strip().lower() and sim_existing >= self.profile["threshold"]:
                raise RuntimeError(
                    "Enrollment blocked: same face cannot be enrolled under a different name. Use the current name or clear the profile first.")

        np.save(PROFILE_EMB_PATH, mean_emb)
        with open(PROFILE_META_PATH, "w") as f:
            json.dump({"name": user_name, "threshold": 0.8}, f)
        self.profile = {"name": user_name,
                        "embedding": mean_emb, "threshold": 0.8}
        return {"samples_used": len(embs)}

    def verify_frame(self, frame_bgr: np.ndarray) -> tuple[bool, float]:
        """Return (is_verified, similarity) for the largest detected face in the frame."""
        if not self.profile:
            return (False, 0.0)
        rgb = preprocess_bgr_to_rgb(frame_bgr)
        with torch.inference_mode():
            faces, probs = self.mtcnn(rgb, return_prob=True)
        if faces is None or len(faces) == 0:
            return (False, 0.0)
        # largest face
        sizes = [face.shape[-1] * face.shape[-2] for face in faces]
        idx = int(np.argmax(sizes))
        face_aligned = faces[idx].unsqueeze(0).to(self.device)
        with torch.inference_mode():
            emb = self.embedder(face_aligned).cpu().numpy()[0]
        sim = cosine_similarity(emb, self.profile["embedding"])
        return (sim >= self.profile["threshold"], sim)
