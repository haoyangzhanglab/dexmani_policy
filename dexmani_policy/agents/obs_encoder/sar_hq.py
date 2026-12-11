import torch

from .hand_query import GeometryAwareHandQueryObservationEncoder


class SARHQObservationEncoder(GeometryAwareHandQueryObservationEncoder):
    """Pack hand and final-layer scene features with their base-frame XYZ per frame."""

    def __init__(self, **encoder) -> None:
        super().__init__(**encoder)
        self.out_dim += 3

    def encode_frame_tokens(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        hand_tokens, hand_xyz, scene_tokens, scene_xyz = self.encode_hand_and_scene(obs)
        hand = torch.cat((hand_tokens, hand_xyz), dim=-1)
        scene = torch.cat((scene_tokens, scene_xyz), dim=-1)
        return torch.cat((hand, scene), dim=1)
