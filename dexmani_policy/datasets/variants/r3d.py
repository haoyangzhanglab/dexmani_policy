import numpy as np

from dexmani_policy.datasets.demonstration import DemonstrationDataset

AUX_EE_DIM = 9


class R3DDataset(DemonstrationDataset):
    def __init__(self, zarr_path, *, use_aux_ee=False, **kwargs):
        self.use_aux_ee = use_aux_ee
        if use_aux_ee and kwargs.get("action_key", "action") != "action":
            raise ValueError("R3D auxiliary targets require joint action")
        super().__init__(zarr_path, **kwargs)
        if use_aux_ee:
            shape = self.episode_store["action_ee"].shape
            if len(shape) != 2 or shape[-1] < AUX_EE_DIM:
                raise ValueError("R3D auxiliary action_ee requires at least 9 columns")

    def _build_fields(self) -> dict[str, slice | None]:
        fields = super()._build_fields()
        if self.use_aux_ee:
            fields["action_ee"] = slice(0, AUX_EE_DIM)
        return fields

    @property
    def action_dim(self):
        return super().action_dim + (AUX_EE_DIM if self.use_aux_ee else 0)

    def sample_to_data(self, sample):
        data = super().sample_to_data(sample)
        if self.use_aux_ee:
            data["action"] = np.concatenate((data["action"], sample["action_ee"]), axis=-1)
        return data

    def iter_normalization_data(self, key):
        if key != "action" or not self.use_aux_ee:
            yield from super().iter_normalization_data(key)
            return
        # The two physical fields may have different time chunk lengths.
        aux_chunks = self.episode_store.iter_validated_chunks(
            "action_ee", episode_mask=self.train_mask, columns=self.consumed_fields["action_ee"],
        )
        aux = next(aux_chunks)
        for primary in super().iter_normalization_data("action"):
            while len(primary):
                if not len(aux):
                    aux = next(aux_chunks)
                count = min(len(primary), len(aux))
                yield np.concatenate((primary[:count], aux[:count]), axis=-1)
                primary, aux = primary[count:], aux[count:]
