import ssl
import certifi

# Use certifi-provided CA bundle for all default HTTPS requests (e.g., urllib in facenet-pytorch)
ssl._create_default_https_context = lambda: ssl.create_default_context(
    cafile=certifi.where())
