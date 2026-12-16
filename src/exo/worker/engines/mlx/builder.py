import contextlib
import json
import os
from collections.abc import Generator
from dataclasses import dataclass, field
from typing import cast

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.tokenizer_utils import TokenizerWrapper

from exo.download.download_utils import build_model_path
from exo.shared.constants import EXO_MAX_CONCURRENT_REQUESTS
from exo.shared.types.common import ModelId
from exo.shared.types.events import RunnerEvent
from exo.shared.types.tasks import TaskId
from exo.shared.types.worker.instances import BoundInstance, MlxJacclInstance
from exo.shared.types.worker.runner_response import ModelLoadingResponse
from exo.shared.types.worker.shards import TensorShardMetadata
from exo.utils.channels import MpReceiver, MpSender
from exo.worker.engines.base import Builder, Engine
from exo.worker.engines.mlx.models.deepseek_v41.native_engine import (
    DSV41_SYNC_OVERLAP_DUAL_SLICE,
    DSV41NativeBatchEngine,
    NativeDistributedGroup,
    build_native_v41_model_stub,
    is_deepseek_v41_checkpoint,
    is_native_megakernel_available,
)
from exo.worker.engines.mlx.models.registry import architecture_for_model
from exo.worker.runner.bootstrap import logger
from exo.worker.runner.context_length import read_model_context_length
from exo.worker.runner.llm_inference.batch_generator import (
    BatchGenerator,
    SequentialGenerator,
)
from exo.worker.runner.llm_inference.tool_parsers import make_mlx_parser

from .cache import KVPrefixCache
from .types import Model
from .utils_mlx import (
    get_tokenizer,
    get_weights_size,
    initialize_mlx,
    load_mlx_items,
    set_wired_limit_for_model,
    use_generation_stream_by_default,
)
from .vision import VisionProcessor


def _should_use_native_v41(bound_instance: BoundInstance) -> bool:
    """True unless EXO_NATIVE_MEGAKERNEL=0 and this DeepSeek-V4.1 instance can run natively."""
    if os.environ.get("EXO_NATIVE_MEGAKERNEL", "1") == "0":
        return False
    if not is_native_megakernel_available():
        return False
    shard = bound_instance.bound_shard
    world_size = len(bound_instance.instance.shard_assignments.node_to_runner)
    if world_size > 1:
        if not isinstance(shard, TensorShardMetadata):
            return False
        if not isinstance(bound_instance.instance, MlxJacclInstance):
            return False
    model_path = build_model_path(shard.model_card.model_id)
    return is_deepseek_v41_checkpoint(model_path)


def generates_in_batches(model: nn.Module) -> bool:
    """Whether requests share batched decode steps (BatchGenerator) or run one at a time
    (SequentialGenerator): batching is off with EXO_NO_BATCH, or for a model family whose
    cache can't be batched."""
    if os.environ.get("EXO_NO_BATCH"):
        return False
    if getattr(model, "_native_v41_engine", None) is not None:
        return True
    architecture = architecture_for_model(model)
    return architecture is None or architecture.batched_generation


@dataclass
class MlxBuilder(Builder):
    model_id: ModelId
    event_sender: MpSender[RunnerEvent]
    cancel_receiver: MpReceiver[TaskId]
    inference_model: Model | None = None
    tokenizer: TokenizerWrapper | None = None
    group: mx.distributed.Group | None = None
    vision_processor: VisionProcessor | None = None
    # The longest context the loaded model takes; 0 if unknown
    context_length: int = 0
    _native_jaccl_coordinator: str = field(default="", init=False)
    _native_jaccl_devices_json: str = field(default="", init=False)
    _native_rank: int = field(default=0, init=False)
    _native_world_size: int = field(default=1, init=False)
    _using_native_v41: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        use_generation_stream_by_default()

    def connect(self, bound_instance: BoundInstance) -> None:
        if _should_use_native_v41(bound_instance):
            self._using_native_v41 = True
            self._native_rank = bound_instance.bound_shard.device_rank
            self._native_world_size = len(
                bound_instance.instance.shard_assignments.node_to_runner
            )
            if isinstance(bound_instance.instance, MlxJacclInstance):
                self._native_jaccl_devices_json = json.dumps(
                    bound_instance.instance.jaccl_devices
                )
                self._native_jaccl_coordinator = (
                    bound_instance.instance.jaccl_coordinators[
                        bound_instance.bound_node_id
                    ]
                )
            logger.info(
                f"Native DeepSeek-V4.1 megakernel deferred single-group TB5 RDMA connect "
                f"(rank={self._native_rank}/{self._native_world_size}, "
                f"coord={self._native_jaccl_coordinator})"
            )
            return
        self.group = initialize_mlx(bound_instance)

    def load(self, bound_instance: BoundInstance) -> Generator[ModelLoadingResponse]:
        if self._using_native_v41 or _should_use_native_v41(bound_instance):
            self._using_native_v41 = True
            shard = bound_instance.bound_shard
            model_path = build_model_path(shard.model_card.model_id)
            set_wired_limit_for_model(get_weights_size(shard))
            world_size = (
                self._native_world_size
                if self._native_world_size > 1
                else len(bound_instance.instance.shard_assignments.node_to_runner)
            )
            rank = shard.device_rank
            total_layers = max(1, shard.end_layer - shard.start_layer)
            yield ModelLoadingResponse(layers_loaded=0, total=total_layers)

            default_slots = min(8, max(4, EXO_MAX_CONCURRENT_REQUESTS))
            native_engine = DSV41NativeBatchEngine(
                model_dir=str(model_path),
                rank=rank,
                world_size=world_size,
                max_batch_slots=int(
                    os.environ.get("EXO_MAX_BATCH_SLOTS", str(default_slots))
                ),
                sync_mode=int(
                    os.environ.get(
                        "EXO_NATIVE_SYNC_MODE", str(DSV41_SYNC_OVERLAP_DUAL_SLICE)
                    )
                ),
                enable_dspark=os.environ.get("EXO_DISABLE_DSPARK", "0") != "1",
                enable_pld=os.environ.get("EXO_DISABLE_PLD", "0") != "1",
                enable_adaptive_dspark=os.environ.get("EXO_DISABLE_ADAPTIVE_DSPARK", "0") != "1",
                coordinator_addr=self._native_jaccl_coordinator,
                ibv_devices_json=self._native_jaccl_devices_json,
                lockstep_all_ranks=(world_size > 1),
            )
            native_engine.barrier()
            yield ModelLoadingResponse(layers_loaded=total_layers, total=total_layers)

            self.inference_model = cast(Model, build_native_v41_model_stub(native_engine))
            self.tokenizer = get_tokenizer(model_path, shard)
            self.vision_processor = None
            if world_size > 1:
                self.group = cast(
                    mx.distributed.Group, NativeDistributedGroup(native_engine)
                )
            card = shard.model_card
            self.context_length = read_model_context_length(
                model_path, card.context_length
            )
            logger.info(
                f"Loaded native DeepSeek-V4.1 Metal megakernel ({native_engine.backend_name}, "
                f"rank={rank}/{world_size}, context={self.context_length}, zero MLX weight duplication)"
            )
            return

        (
            self.inference_model,
            self.tokenizer,
            self.vision_processor,
        ) = yield from load_mlx_items(bound_instance, self.group)
        card = bound_instance.bound_shard.model_card
        self.context_length = read_model_context_length(
            build_model_path(card.model_id), card.context_length
        )
        logger.info(f"model takes up to {self.context_length} tokens of context")

    def close(self) -> None:
        with contextlib.suppress(NameError, AttributeError):
            del self.inference_model
        with contextlib.suppress(NameError, AttributeError):
            del self.tokenizer
        with contextlib.suppress(NameError, AttributeError):
            del self.group

    def build(
        self,
    ) -> Engine:
        assert self.inference_model is not None
        assert self.tokenizer is not None

        vision_processor = self.vision_processor

        tool_parser = None
        logger.info(
            f"model has_tool_calling={self.tokenizer.has_tool_calling} using tokens {self.tokenizer.tool_call_start}, {self.tokenizer.tool_call_end}"
        )
        if (
            self.tokenizer.tool_call_start
            and self.tokenizer.tool_call_end
            and self.tokenizer.tool_parser  # type: ignore
        ):
            tool_parser = make_mlx_parser(
                self.tokenizer.tool_call_start,
                self.tokenizer.tool_call_end,
                self.tokenizer.tool_parser,  # type: ignore
            )

        kv_prefix_cache = None if self._using_native_v41 else KVPrefixCache(self.group)

        device_rank = 0 if self.group is None else self.group.rank()
        if not generates_in_batches(self.inference_model):
            logger.info("using SequentialGenerator (batching disabled)")
            return SequentialGenerator(
                model=self.inference_model,
                tokenizer=self.tokenizer,
                group=self.group,
                tool_parser=tool_parser,
                kv_prefix_cache=kv_prefix_cache,
                model_id=self.model_id,
                device_rank=device_rank,
                cancel_receiver=self.cancel_receiver,
                event_sender=self.event_sender,
                vision_processor=vision_processor,
                context_length=self.context_length,
            )
        else:
            logger.info("using BatchGenerator")
            return BatchGenerator(
                model=self.inference_model,
                tokenizer=self.tokenizer,
                group=self.group,
                tool_parser=tool_parser,
                kv_prefix_cache=kv_prefix_cache,
                model_id=self.model_id,
                device_rank=device_rank,
                cancel_receiver=self.cancel_receiver,
                event_sender=self.event_sender,
                vision_processor=vision_processor,
                context_length=self.context_length,
            )
