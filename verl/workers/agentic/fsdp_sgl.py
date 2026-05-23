import logging
import os
import time
from typing import List, Any, Optional
import torch
from tqdm import tqdm
from sglang.srt.entrypoints.engine import Engine
from sglang.srt.utils import init_custom_process_group
from tensordict import TensorDict
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp.api import ShardedStateDictConfig, StateDictType, FullStateDictConfig
from torch.distributed.fsdp.fully_sharded_data_parallel import FullyShardedDataParallel as FSDP
from torch.distributed.tensor import DTensor
from torch.distributed import ProcessGroup

from verl import DataProto
from verl.utils.debug import log_gpu_memory_usage
from verl.utils.resource_trace import (
    dataproto_summary,
    emit as trace_emit,
    module_parameter_summary,
    tensor_collection_summary,
    trace_phase,
)
from verl.utils.torch_functional import (broadcast_dict_tensor, allgather_dict_tensors, all_gather_dict_non_tensors,
                                         broadcast_dict_non_tensor)
from ..sharding_manager.base import BaseShardingManager

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv('VERL_PPO_LOGGING_LEVEL', 'INFO'))


class FSDPSGLShardingManager(BaseShardingManager):

    def __init__(
        self,
        module: FSDP,
        inference_engine: Engine,
        model_config,
        full_params: bool = False,
        device_mesh: DeviceMesh = None,
        role: str = "actor_rollout",
        rollout_count: int = 0,
        exchange_size: int | float | None = None,
    ):
        self.module = module
        self.inference_engine = inference_engine
        self.model_config = model_config
        self.device_mesh = device_mesh
        self.exchange_size = exchange_size
        # If negative, then set to None
        if self.exchange_size is not None and self.exchange_size <= 0:
            self.exchange_size = None

        # Full params
        self.full_params = full_params
        self.role = role

        if "actor" in role:
            if full_params:
                FSDP.set_state_dict_type(self.module,
                                         state_dict_type=StateDictType.FULL_STATE_DICT,
                                         state_dict_config=FullStateDictConfig())
            else:
                FSDP.set_state_dict_type(self.module,
                                         state_dict_type=StateDictType.SHARDED_STATE_DICT,
                                         state_dict_config=ShardedStateDictConfig())

        dp_rank = device_mesh.get_local_rank(0)
        addr = os.environ["MASTER_ADDR"]
        port = 40000
        print(f"in sharding manager {role=} {device_mesh=} {dp_rank=}")
        if role == "actor":
            print(f"nodedup sharding manager starting weight pg {dp_rank=} {addr=} {port=} {role=} {rollout_count=}")
            if dp_rank == 0:
                self.update_weight_pg: ProcessGroup = init_custom_process_group(
                    backend="nccl",
                    init_method=f"tcp://{addr}:{port}",
                    world_size=rollout_count + 1,
                    rank=0,
                    group_name="update_weight_group",
                )
        if role == "rollout":
            tp_rank = device_mesh.get_local_rank(1)
            assert rollout_count == device_mesh.size(0), f"{rollout_count=}, {device_mesh.size(0)=}"
            if tp_rank == 0:
                print(
                    f"nodedup sharding manager starting weight pg {dp_rank=} {addr=} {port=} {role=} {rollout_count=}")
                # self.inference_engine.init_weights_update_group(
                #     master_address=addr,
                #     master_port=port,
                #     rank_offset=dp_rank * device_mesh.size(1) + 1,
                #     world_size=device_mesh.size(0) + 1,
                #     group_name=f"weight_update_group_{dp_rank}",
                #     backend="nccl",
                # )
                self.update_weight_pg = init_custom_process_group(
                    backend="nccl",
                    init_method=f"tcp://{addr}:{port}",
                    world_size=rollout_count + 1,
                    rank=1 + device_mesh.get_local_rank(0),
                    group_name="update_weight_group",
                )
                print(f"nodedup sharding manager started weight pg dp_rank: {dp_rank}, addr: {addr}, port: {port}")

        # Note that torch_random_states may be different on each dp rank
        self.torch_random_states = torch.cuda.get_rng_state()
        # get a random rng states
        if self.device_mesh is not None and "rollout" in role:
            gen_dp_rank = self.device_mesh['dp'].get_local_rank()
            torch.cuda.manual_seed(gen_dp_rank + 1000)  # make sure all tp ranks have the same random states
            self.gen_random_states = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(self.torch_random_states)
        else:
            self.gen_random_states = None

    def __enter__(self):
        local_rank = self.device_mesh.get_local_rank(1)
        if "actor" in self.role:
            start = time.time()
            log_gpu_memory_usage('Before state_dict() in sharding manager memory', logger=logger)
            with trace_phase(
                "sgl_sharding_actor_state_dict",
                role=self.role,
                extra_start=lambda: module_parameter_summary("actor_module", self.module),
                sync_cuda=True,
                reset_peak=True,
            ):
                st = self.module.state_dict()
            trace_emit(
                "point",
                "sgl_sharding_actor_state_dict_materialized",
                role=self.role,
                extra=tensor_collection_summary("state_dict", st),
            )
            k, v = next(iter(st.items()))
            device = v.device
            print(f"state_dict dtype, device of {k}: {v.dtype=} {device=}")
            log_gpu_memory_usage('After state_dict() in sharding manager memory', logger=logger)
            # print(f'Weight keys: {st.keys()}')
            target_device = torch.device("cpu") if self.exchange_size else device
            tensor_list = []
            with trace_phase(
                "sgl_sharding_prepare_weight_tensors",
                role=self.role,
                extra_start={"target_device": str(target_device), "exchange_size": self.exchange_size},
                sync_cuda=True,
                reset_peak=True,
            ):
                for k, v in tqdm(st.items()):
                    if isinstance(v, DTensor):
                        v = v.full_tensor()
                    if local_rank == 0:
                        v_bf16 = v.to(dtype=torch.bfloat16)
                        v_target = v_bf16.to(device=target_device)
                        tensor_list.append((k, v_target))
                        del v_bf16
                    else:
                        del v
            del st
            torch.cuda.empty_cache()
            log_gpu_memory_usage('After del state_dict and empty_cache in sharding manager', logger=logger)
            param_count = sum([v.numel() for k, v in tensor_list])
            trace_emit(
                "point",
                "sgl_sharding_weight_tensor_list_ready",
                role=self.role,
                extra={"param_count": param_count, **tensor_collection_summary("weight_tensor_list", [v for _, v in tensor_list])},
            )
            print(f"param count: {param_count}; used {time.time() - start} seconds to prepare tensor list")
        if "rollout" in self.role and self.device_mesh.get_local_rank(1) == 0:
            with trace_phase("sglang_resume_memory_occupation", role=self.role, sync_cuda=True, reset_peak=True):
                print("resuming memory occupation")
                self.inference_engine.resume_memory_occupation()
                print("resumed memory occupation")
        torch.cuda.synchronize()

        def tensor_loader():
            for k, v in tensor_list:
                yield (k, v.to(device)), v.numel() * v.element_size()

        loader = tensor_loader()
        done = False
        loop_count = 0

        log_gpu_memory_usage('Before sync model weights in sharding manager', logger=logger)

        while not done:
            if "actor" in self.role and local_rank != 0:
                del tensor_list
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                break
            each_loop_start_time = time.time()
            if "actor" in self.role and local_rank == 0:
                count = 0
                if self.exchange_size is None:
                    gpu_tensor_list = tensor_list
                    done = True
                else:
                    gpu_tensor_list = []
                    chunk_exhausted = True
                    with trace_phase(
                        "sgl_sharding_stage_weight_chunk_to_gpu",
                        role=self.role,
                        extra_start={"exchange_size": self.exchange_size},
                        sync_cuda=True,
                        reset_peak=True,
                    ):
                        for item, size in loader:
                            gpu_tensor_list.append(item)
                            count += size
                            if count > self.exchange_size:
                                chunk_exhausted = False
                                break
                    if chunk_exhausted:
                        done = True
                print(f"got gpu_tensor_list {self.exchange_size=} {count=} {done=}")
                trace_emit(
                    "point",
                    "sgl_sharding_weight_chunk_ready",
                    role=self.role,
                    extra={
                        "loop_count": loop_count,
                        "chunk_bytes": count,
                        "done": done,
                        **tensor_collection_summary("gpu_weight_chunk", [v for _, v in gpu_tensor_list]),
                    },
                )

            if self.role == "actor_rollout":
                if local_rank == 0:
                    print("Using `update_weights_from_tensor`")
                    with trace_phase(
                        "sglang_update_weights_from_tensor",
                        role=self.role,
                        extra_start=lambda: {
                            "loop_count": loop_count,
                            "done": done,
                            **tensor_collection_summary("gpu_weight_chunk", [v for _, v in gpu_tensor_list]),
                        },
                        sync_cuda=True,
                        reset_peak=True,
                    ):
                        self.inference_engine.update_weights_from_tensor(gpu_tensor_list)
                    del gpu_tensor_list
            else:
                if self.role == "actor":
                    if self.device_mesh.get_rank() == 0:
                        assert local_rank == 0
                        descriptions = {k: (v.shape, v.dtype) for k, v in gpu_tensor_list}
                        lst = [descriptions]
                        torch.distributed.barrier(group=self.update_weight_pg)
                        print(f"sending descriptions: {torch.distributed.get_rank()=} {self.update_weight_pg.rank()=}")
                        torch.distributed.broadcast_object_list(lst, group_src=0, group=self.update_weight_pg)
                        print(f"sent descriptions completed {len(lst[0])=}")
                        for _, v in gpu_tensor_list:
                            torch.distributed.broadcast(v, group_src=0, group=self.update_weight_pg)
                        lst = [done]
                        torch.distributed.broadcast_object_list(lst, group_src=0, group=self.update_weight_pg)
                    if local_rank == 0:
                        del gpu_tensor_list
                else:
                    if self.device_mesh.get_local_rank(1) == 0:
                        lst = [None]
                        tensor_list = []
                        torch.distributed.barrier(group=self.update_weight_pg)
                        print(
                            f"receiving descriptions: {torch.distributed.get_rank()=} {self.update_weight_pg.rank()=}")
                        torch.distributed.broadcast_object_list(lst, group_src=0, group=self.update_weight_pg)
                        print(f"receiving descriptions completed {lst=}")
                        for k, (shape, dtype) in lst[0].items():
                            v = torch.empty(shape, dtype=dtype, device='cuda')
                            torch.distributed.broadcast(v, group_src=0, group=self.update_weight_pg)
                            tensor_list.append((k, v))
                        with trace_phase(
                            "sglang_update_weights_from_tensor",
                            role=self.role,
                            extra_start=lambda: {
                                "loop_count": loop_count,
                                **tensor_collection_summary("received_weight_chunk", [v for _, v in tensor_list]),
                            },
                            sync_cuda=True,
                            reset_peak=True,
                        ):
                            self.inference_engine.update_weights_from_tensor(tensor_list)
                        lst = [None]
                        torch.distributed.object_list(lst, group_src=0, group=self.update_weight_pg)
                        assert lst[0] is not None
                        done = lst[0]
                        del tensor_list, v
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            loop_consumed_time = time.time() - each_loop_start_time
            log_gpu_memory_usage(f'After loop {loop_count} {done=} {loop_consumed_time=} in sharding manager',
                                 logger=logger)
            loop_count += 1

        log_gpu_memory_usage('After sync model weights in sharding manager', logger=logger)

        torch.distributed.barrier()

        # important: need to manually set the random states of each tp to be identical.
        if self.device_mesh is not None and "rollout" in self.role:
            self.torch_random_states = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(self.gen_random_states)

    def __exit__(self, exc_type, exc_value, traceback):
        log_gpu_memory_usage('Before sglang offload in sharding manager', logger=logger)
        if self.device_mesh.get_local_rank(1) == 0 and "rollout" in self.role:
            with trace_phase("sglang_release_memory_occupation", role=self.role, sync_cuda=True, reset_peak=True):
                self.inference_engine.release_memory_occupation()
        log_gpu_memory_usage('After sglang offload in sharding manager', logger=logger)

        # self.module.to('cuda')
        # if torch.distributed.get_rank() == 0:
        #     print(f'after actor module to cuda in sharding manager memory allocated: {torch.cuda.memory_allocated() / 1e9}GB, reserved: {torch.cuda.memory_reserved() / 1e9}GB')

        if "actor" in self.role:
            self.module.train()

        # add empty cache after each compute
        torch.cuda.empty_cache()

        # restore random states
        if self.device_mesh is not None and "rollout" in self.role:
            self.gen_random_states = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(self.torch_random_states)

    def preprocess_data(self, data: DataProto) -> DataProto:
        with trace_phase(
            "sgl_sharding_preprocess_data",
            role=self.role,
            extra_start=lambda: dataproto_summary("input", data),
            sync_cuda=True,
            reset_peak=True,
        ):
            data.batch = allgather_dict_tensors(
                data.batch.contiguous(),
                size=self.device_mesh.size(1),
                group=self.device_mesh.get_group(1),
                dim=0,
            )
            data.non_tensor_batch = all_gather_dict_non_tensors(
                data.non_tensor_batch,
                size=self.device_mesh.size(1),
                group=self.device_mesh.get_group(1),
            )
        trace_emit("point", "sgl_sharding_preprocess_data_done", role=self.role, extra=dataproto_summary("output", data))

        return data

    def postprocess_data(self, data: DataProto) -> DataProto:
        trace_emit("point", "sgl_sharding_postprocess_data_begin", role=self.role, extra=dataproto_summary("input", data))
        # prevent nccl timeout
        torch.distributed.barrier()
        tp_size = self.device_mesh.size(1)
        tp_rank = self.device_mesh.get_local_rank(1)
        src_rank = self.device_mesh.get_local_rank(0) * tp_size
        
        # First, broadcast information about the batch and whether non_tensor_batch exists
        if tp_rank == 0:
            description: dict = {k: (v.shape, v.dtype) for k, v in data.batch.items()}
            description['batch_size'] = data.batch.batch_size
            # Add information about whether non_tensor_batch exists and its keys
            has_non_tensor = hasattr(data, 'non_tensor_batch') and data.non_tensor_batch is not None
            description['has_non_tensor'] = has_non_tensor
            if has_non_tensor:
                description['non_tensor_keys'] = list(data.non_tensor_batch.keys())
            lst = [description]
        else:
            lst = [None]
        
        torch.distributed.broadcast_object_list(lst, src=src_rank, group=self.device_mesh.get_group(1))
        description = lst[0]
        print(f"{self.device_mesh.get_rank()=} {tp_size=} {src_rank=} {tp_rank=}, description: {description=}")
        
        # Create or reconstruct data on non-source ranks
        if tp_rank != 0:
            batch_size = description.pop('batch_size')
            has_non_tensor = description.pop('has_non_tensor')
            non_tensor_keys = description.pop('non_tensor_keys', [])
            
            batch = TensorDict(
                {
                    k: torch.empty(shape, dtype=dtype, device='cuda') for k, (shape, dtype) in description.items()
                },
                batch_size=batch_size)
            
            data = DataProto(batch=batch)
            
            # Initialize non_tensor_batch if it should exist
            if has_non_tensor:
                data.non_tensor_batch = {key: [] for key in non_tensor_keys}
        
        # Broadcast tensor batch
        broadcast_dict_tensor(
            data.batch,
            src=src_rank,
            group=self.device_mesh.get_group(1),
        )
        
        # Only broadcast non_tensor_batch if it exists
        if hasattr(data, 'non_tensor_batch') and data.non_tensor_batch is not None:
            broadcast_dict_non_tensor(
                data.non_tensor_batch,
                src=src_rank,
                group=self.device_mesh.get_group(1),
            )
        
        if tp_size > 1:
            # TODO: shall we build a micro_dp group for vllm when integrating with vLLM?
            local_prompts = data.chunk(chunks=tp_size)
            data = local_prompts[tp_rank]
        
        return data
