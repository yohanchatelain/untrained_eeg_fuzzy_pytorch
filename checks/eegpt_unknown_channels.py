"""Channels of each dataset that EEGPT's channel table does not know (they get a wrong embedding)."""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from braindecode.models.eegpt import CHANNEL_DICT

from untrained_eeg.data import load_config
from untrained_eeg.foundation import standard_names

for ds in ["ds003478", "ds004504", "ds002778", "lemon", "bnci2014_001", "ds003490"]:
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / f"{ds}.yaml")
    names = standard_names(cfg["channels"])
    unknown = [c for c in names if c.upper().strip(".") not in CHANNEL_DICT]
    print(f"{ds:13s} {len(names):3d} channels, {len(unknown)} unknown to EEGPT: {unknown}")
