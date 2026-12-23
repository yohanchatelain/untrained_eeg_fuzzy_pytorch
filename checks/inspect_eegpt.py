import inspect
import os
import re
import warnings

warnings.filterwarnings("ignore")
os.environ["HF_HUB_OFFLINE"] = "1"
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

s = load_file(hf_hub_download("braindecode/eegpt-pretrained", "model.safetensors"))
print({k: tuple(v.shape) for k, v in s.items() if "chan" in k})
import braindecode.models.eegpt as e

src = inspect.getsource(e)
for m in re.finditer(r"chan_embed\s*=", src):
    print(src[m.start() - 300 : m.start() + 300])
    print("-----")
m = re.search(r"\n([A-Z_]+CHANNEL[A-Z_]*)\s*=", src)
print(m and m.group(1))
