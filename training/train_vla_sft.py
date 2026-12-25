# Modified for the single-node SimpleTouch 5.1 training launch.
# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import logging
import os
import sys

import hydra
import torch.multiprocessing as mp
from omegaconf.omegaconf import OmegaConf

from rlinf.config import validate_cfg
from rlinf.runners.sft_runner import SFTRunner
from rlinf.scheduler import Cluster
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.utils.tactile_cache_policy import validate_training_future_cache_config
from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker

mp.set_start_method("spawn", force=True)


@hydra.main(version_base="1.1", config_path="config", config_name="simpletac_univtac")
def main(cfg) -> None:
    cfg = validate_cfg(cfg)
    validate_training_future_cache_config(cfg)
    worker_type = FSDPVlaSftWorker
    if cfg.actor.model.get("tacittouch") is not None:
        from scripts.tacittouch.settings import validate_training_config
        from scripts.tacittouch.training import TacitTouchSftWorker

        validate_training_config(cfg)
        worker_type = TacitTouchSftWorker
    logging.info(json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))

    cluster = Cluster(cluster_cfg=cfg.cluster)
    component_placement = HybridComponentPlacement(cfg, cluster)

    # Create actor worker group
    actor_placement = component_placement.get_strategy("actor")

    if cfg.actor.training_backend == "fsdp" or cfg.actor.training_backend == "fsdp2":
        # Single node only. The Ray workers inherit the local environment.
        # RLinf still injects per-rank, CUDA and collective settings in allocate().
        probe = os.environ.get("S0_LOCAL_PROBE") == "zero-step"
        node = cluster.get_node_info(0)
        if len(cluster.get_alive_nodes()) != 1 or node.python_interpreter_path != sys.executable:
            raise RuntimeError("Unexpected cluster or worker interpreter")
        if node.num_cpus != 12 or (not probe and cluster.num_accelerators != 4):
            raise RuntimeError("Unexpected Ray resources")
        if cfg.actor.micro_batch_size != 8 or cfg.actor.global_batch_size != 64:
            raise RuntimeError("Unexpected S0 batch configuration")
        old_env = node.env_vars
        print("S0_LOCAL_LAUNCH", node.num_cpus, cluster.num_accelerators, flush=True)
        try:
            node.env_vars = {}
            actor_group = worker_type.create_group(cfg).launch(
                cluster, name=cfg.actor.group_name, placement_strategy=actor_placement
            )
        finally:
            node.env_vars = old_env
        if probe:
            import ray

            try:
                lengths = actor_group.get_max_steps_per_epoch().wait()
                if len(lengths) != cluster.num_accelerators or not all(i > 0 for i in lengths):
                    raise RuntimeError("Missing worker results")
                print("S0_LOCAL_PROBE_PASS", lengths, "updates=0", flush=True)
            finally:
                ray.shutdown()
            return

    else:
        raise ValueError(f"{cfg.actor.training_backend} backend is not supported yet")

    runner = SFTRunner(
        cfg=cfg,
        actor=actor_group,
    )

    print("S0_LOCAL_ACTORS_READY", runner.num_steps_per_epoch, runner.max_steps, flush=True)
    runner.init_workers()
    runner.run()


if __name__ == "__main__":
    main()
