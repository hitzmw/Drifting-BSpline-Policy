"""Read a demonstration replay into a compressed Zarr memory store."""

import zarr


class ReplayBuffer:
    def __init__(self, root):
        self.data = root["data"]
        self.episode_ends = root["meta"]["episode_ends"]
        self.n_episodes = len(self.episode_ends)
        for key, array in self.data.items():
            if len(array) != self.episode_ends[-1]:
                raise ValueError(f"Unexpected number of timesteps for {key}")

    @classmethod
    def copy_from_path(cls, zarr_path, store, keys):
        source = zarr.open_group(zarr_path, mode="r")
        root = zarr.group(store=store)
        root.create_group("data")
        for path in ["/meta", *(f"/data/{key}" for key in keys)]:
            zarr.copy_store(
                source.store, store, source_path=path, dest_path=path
            )
        return cls(root)

    def keys(self):
        return self.data.keys()

    def __getitem__(self, key):
        return self.data[key]
