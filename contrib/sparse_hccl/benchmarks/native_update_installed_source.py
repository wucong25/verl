"""Actual saved update replay using installed verl snapshot/diff support."""
from native_update_source import NativeCheckpointSource

class NativeInstalledCheckpointSource(NativeCheckpointSource):
    def prime_delta_snapshots(self):
        from verl.workers.engine.utils import prime_delta_snapshots
        records=(entry for entry in self.raw() if entry[1].is_floating_point())
        prime_delta_snapshots(records,self.snapshots,pin=False,
                              snapshot_device=self.delta_snapshot_device)
