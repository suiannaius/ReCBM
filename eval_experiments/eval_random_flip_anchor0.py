import os
import sys

import torch


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def _force_anchor_gate_zero():
    from models.crf import ConceptRelationNet

    def anchor_gate_zero(self, initial_neighbor_support, final_receiver_gate):
        low_support = torch.relu(
            self.anchor_low_support_threshold - initial_neighbor_support
        )
        anchor_gate = torch.zeros_like(initial_neighbor_support)
        return anchor_gate, low_support

    ConceptRelationNet._get_anchor_gate = anchor_gate_zero


def main():
    _force_anchor_gate_zero()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)

    import eval_random_flip

    # eval_random_flip.run_ratio_sweep() launches child processes via the
    # module-level __file__. Point it back to this wrapper so every ratio keeps
    # the anchor=0 monkeypatch active.
    eval_random_flip.__file__ = os.path.abspath(__file__)

    eval_random_flip.main()


if __name__ == "__main__":
    main()
