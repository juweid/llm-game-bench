"""Multi-seed, multi-agent, multi-mode headless benchmark runner with resume & parallelism."""

from __future__ import annotations

import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable

from llm_game_bench.agents.llm.config import parse_agent_spec
from llm_game_bench.agents.llm.context import IMAGE_OBSERVATION_MODES
from llm_game_bench.agents.llm.retry import is_unsupported_image_error
from llm_game_bench.benchmark.logger import JSONLRunLogger
from llm_game_bench.benchmark.metrics import (
    AgentBenchmarkAggregate,
    aggregate_summaries,
    load_run_summaries,
    run_identity_key,
)
from llm_game_bench.bootstrap import build_default_registry
from llm_game_bench.core.registry import AgentSpec, Registry
from llm_game_bench.core.runner import MatchRunner, make_run_id
from llm_game_bench.core.types import MetricValue, RunStatus, RunSummary, utc_now_iso


@dataclass(frozen=True)
class _BenchJob:
    raw_spec: str
    agent_name: str
    agent_kind: str
    observation_mode: str | None
    seed: int
    kwargs: dict[str, Any]
    expected_model: str | None
    expected_prompt_variant: str | None
    expected_reasoning_effort: str | None


def _extract_factory_kwarg(spec: AgentSpec, key: str) -> Any:
    factory = spec.factory
    if isinstance(factory, partial) and factory.keywords:
        return factory.keywords.get(key)
    return None


def _build_synthetic_summary(
    *,
    game_name: str,
    agent_name: str,
    model: str | None,
    seed: int | None,
    status: RunStatus,
    error: str,
    observation_mode: str | None,
    prompt_variant: str | None,
    reasoning_effort: str | None,
    provider_name: str | None = None,
) -> RunSummary:
    cfg: dict[str, MetricValue] = {}
    if provider_name:
        cfg["provider"] = provider_name
    if prompt_variant:
        cfg["prompt_variant"] = prompt_variant
    if observation_mode:
        cfg["observation_mode"] = observation_mode
    if reasoning_effort:
        cfg["reasoning_effort"] = reasoning_effort

    now = utc_now_iso()
    tag_parts: list[str] = []
    if observation_mode:
        tag_parts.append(observation_mode)
    if reasoning_effort and reasoning_effort != "default":
        tag_parts.append(reasoning_effort)
    run_id = make_run_id(
        game_name,
        agent_name,
        seed,
        model_name=model,
        tag="_".join(tag_parts) if tag_parts else None,
    )
    return RunSummary(
        run_id=run_id,
        game=game_name,
        agent=agent_name,
        model=model,
        seed=seed,
        started_at=now,
        finished_at=now,
        status=status,
        error=error[:500],
        agent_config=cfg,
    )


def _save_synthetic_summary(output_dir: str | Path, summary: RunSummary) -> None:
    logger = JSONLRunLogger(output_dir)
    logger.start_run(summary.run_id, summary.game, summary.agent, summary.seed)
    logger.finish_run(summary)


_WORKER_REGISTRY: Registry | None = None


def _get_worker_registry() -> Registry:
    global _WORKER_REGISTRY
    if _WORKER_REGISTRY is None:
        _WORKER_REGISTRY = build_default_registry()
    return _WORKER_REGISTRY


def _execute_classical_job_in_process(
    game_name: str,
    agent_name: str,
    seed: int,
    kwargs: dict[str, Any],
    output_dir: str,
    save_logs: bool,
    max_turns: int | None,
    continue_on_error: bool,
) -> RunSummary:
    """Run one classical CPU-bound match in an isolated worker process (no GIL sharing)."""
    reg = _get_worker_registry()
    logger = JSONLRunLogger(output_dir) if save_logs else None
    try:
        game = reg.create_game(game_name)
        agent = reg.create_agent(agent_name, **kwargs)
        runner = MatchRunner(logger=logger, max_turns=max_turns)
        return runner.run(game, agent, seed=seed)
    except Exception as exc:
        if logger is not None:
            logger.close()
        if not continue_on_error:
            raise
        summary = _build_synthetic_summary(
            game_name=game_name,
            agent_name=agent_name,
            model=None,
            seed=seed,
            status="error",
            error=str(exc),
            observation_mode=None,
            prompt_variant=None,
            reasoning_effort=None,
        )
        if save_logs:
            if logger is not None and logger.run_dir is not None:
                summary = summary.model_copy(update={"run_id": logger.run_dir.name})
                logger.finish_run(summary)
            else:
                _save_synthetic_summary(output_dir, summary)
        return summary


def run_benchmark_suite(
    *,
    game_name: str,
    agent_names: list[str],
    seeds: list[int],
    output_dir: str | Path = "runs",
    save_logs: bool = True,
    max_turns: int | None = None,
    agent_kwargs: dict[str, dict[str, Any]] | None = None,
    observation_modes: list[str] | None = None,
    reasoning_efforts: list[str] | None = None,
    workers: int = 1,
    resume: bool = False,
    continue_on_error: bool = True,
    use_process_pool_for_classical: bool | None = None,
    on_run_complete: Callable[[RunSummary], None] | None = None,
    on_run_skipped: Callable[[RunSummary], None] | None = None,
    registry: Registry | None = None,
) -> tuple[list[RunSummary], list[AgentBenchmarkAggregate]]:
    """Run all `(agent, observation_mode, seed)` combinations and return summaries + aggregates.

    Features:
    - `observation_modes`: sweeps multiple modalities (e.g. `['text', 'json', 'image']`) for
      Decision/LLM agents while running classical agents once per seed.
    - `workers`: runs independent jobs concurrently via `ThreadPoolExecutor`.
    - `resume`: loads existing completed (`ok` / `unsupported`) summaries from `output_dir` and
      skips already-finished jobs while retrying prior transient `error` runs.
    - `continue_on_error`: catches unsupported-image and provider runtime failures per run so
      the rest of the suite completes cleanly.
    """
    reg = registry or build_default_registry()
    kwargs_map = agent_kwargs or {}

    existing_by_key: dict[
        tuple[str, str, str | None, str | None, str | None, str | None, int | None],
        RunSummary,
    ] = {}
    existing_unsupported_groups: set[tuple[str, str | None, str | None, str | None]] = set()
    if resume and Path(output_dir).is_dir():
        for prev in load_run_summaries(output_dir, game=game_name, deduplicate=True):
            if prev.status == "ok":
                existing_by_key[run_identity_key(prev)] = prev
            elif prev.status == "unsupported":
                cfg = prev.agent_config or {}
                obs = cfg.get("observation_mode")
                pv = cfg.get("prompt_variant")
                existing_unsupported_groups.add(
                    (
                        prev.agent,
                        prev.model,
                        str(obs) if isinstance(obs, str) else None,
                        str(pv) if isinstance(pv, str) else None,
                    )
                )
                existing_by_key[run_identity_key(prev)] = prev

    summaries: list[RunSummary] = []
    jobs: list[_BenchJob] = []

    # Validate agents upfront and build the job list
    for raw_spec in agent_names:
        agent_name, parsed_kwargs = parse_agent_spec(raw_spec)
        spec = reg.get_agent_spec(agent_name)
        if spec.is_human:
            raise ValueError(
                f"Agent '{raw_spec}' is human-only and cannot run in batch bench mode."
            )

        base_kwargs: dict[str, Any] = {}
        if agent_name in kwargs_map:
            base_kwargs.update(kwargs_map[agent_name])
        if raw_spec != agent_name and raw_spec in kwargs_map:
            base_kwargs.update(kwargs_map[raw_spec])
        base_kwargs.update(parsed_kwargs)

        is_model_agent = spec.kind in ("decision", "llm")
        if is_model_agent:
            if observation_modes:
                modes_for_agent: list[str | None] = list(dict.fromkeys(observation_modes))
            else:
                modes_for_agent = [str(base_kwargs.get("observation_mode", "text"))]
        else:
            modes_for_agent = [None]

        expected_model = base_kwargs.get("model") or _extract_factory_kwarg(spec, "model")
        expected_provider = base_kwargs.get("provider_name") or _extract_factory_kwarg(
            spec, "provider_name"
        )
        configured_supports_images = base_kwargs.get("supports_images")
        if configured_supports_images is None:
            configured_supports_images = _extract_factory_kwarg(spec, "supports_images")

        if spec.kind == "llm" and reasoning_efforts:
            efforts_for_agent: list[str | None] = list(dict.fromkeys(reasoning_efforts))
        elif spec.kind == "llm":
            raw_eff = base_kwargs.get("reasoning_effort")
            efforts_for_agent = [str(raw_eff) if raw_eff else None]
        else:
            efforts_for_agent = [None]

        for effort in efforts_for_agent:
            for mode in modes_for_agent:
                job_kwargs = dict(base_kwargs)
                if mode is not None:
                    job_kwargs["observation_mode"] = mode
                if spec.kind == "llm":
                    if effort is not None and effort != "default":
                        job_kwargs["reasoning_effort"] = effort
                    else:
                        job_kwargs.pop("reasoning_effort", None)

                expected_pv = (
                    str(job_kwargs.get("prompt_variant", "default")) if is_model_agent else None
                )
                expected_effort: str | None = None
                if spec.kind == "llm":
                    raw_eff = job_kwargs.get("reasoning_effort")
                    expected_effort = str(raw_eff) if raw_eff else "default"

                # Upfront skip for models explicitly marked `supports_images = false`
                if (
                    continue_on_error
                    and mode in IMAGE_OBSERVATION_MODES
                    and configured_supports_images is False
                ):
                    group_key = (agent_name, expected_model, mode, expected_pv)
                    if group_key in existing_unsupported_groups:
                        # Reuse prior unsupported summary
                        for prev in existing_by_key.values():
                            cfg = prev.agent_config or {}
                            if (
                                prev.status == "unsupported"
                                and prev.agent == agent_name
                                and prev.model == expected_model
                                and cfg.get("observation_mode") == mode
                            ):
                                summaries.append(prev)
                                if on_run_skipped is not None:
                                    on_run_skipped(prev)
                                break
                        continue

                    unsupported_summary = _build_synthetic_summary(
                        game_name=game_name,
                        agent_name=agent_name,
                        model=expected_model,
                        seed=None,
                        status="unsupported",
                        error=(
                            f"Model '{expected_model or agent_name}' has supports_images = false "
                            f"and cannot run in observation_mode='{mode}'."
                        ),
                        observation_mode=mode,
                        prompt_variant=expected_pv,
                        reasoning_effort=expected_effort,
                        provider_name=expected_provider,
                    )
                    if save_logs:
                        _save_synthetic_summary(output_dir, unsupported_summary)
                    summaries.append(unsupported_summary)
                    if on_run_complete is not None:
                        on_run_complete(unsupported_summary)
                    continue

                # If resumed and this (agent, model, mode, prompt) was already proven unsupported at runtime
                group_key = (agent_name, expected_model, mode, expected_pv)
                if group_key in existing_unsupported_groups:
                    for prev in existing_by_key.values():
                        cfg = prev.agent_config or {}
                        if (
                            prev.status == "unsupported"
                            and prev.agent == agent_name
                            and prev.model == expected_model
                            and cfg.get("observation_mode") == mode
                        ):
                            summaries.append(prev)
                            if on_run_skipped is not None:
                                on_run_skipped(prev)
                            break
                    continue

                for seed in seeds:
                    lookup_key = (
                        game_name,
                        agent_name,
                        expected_model,
                        mode,
                        expected_pv,
                        expected_effort,
                        seed,
                    )
                    if lookup_key in existing_by_key:
                        prev = existing_by_key[lookup_key]
                        summaries.append(prev)
                        if on_run_skipped is not None:
                            on_run_skipped(prev)
                        continue

                    jobs.append(
                        _BenchJob(
                            raw_spec=raw_spec,
                            agent_name=agent_name,
                            agent_kind=spec.kind,
                            observation_mode=mode,
                            seed=seed,
                            kwargs=job_kwargs,
                            expected_model=expected_model,
                            expected_prompt_variant=expected_pv,
                            expected_reasoning_effort=expected_effort,
                        )
                    )

    lock = threading.Lock()
    runtime_unsupported: set[tuple[str, str | None, str | None]] = set()

    def _execute_job(job: _BenchJob) -> RunSummary | None:
        group_sig = (job.raw_spec, job.expected_model, job.observation_mode)
        with lock:
            if group_sig in runtime_unsupported:
                return None

        logger = JSONLRunLogger(output_dir) if save_logs else None
        try:
            game = reg.create_game(game_name)
            agent = reg.create_agent(job.agent_name, **job.kwargs)
            runner = MatchRunner(logger=logger, max_turns=max_turns)
            return runner.run(game, agent, seed=job.seed)
        except Exception as exc:
            if logger is not None:
                logger.close()
            if not continue_on_error:
                raise
            is_unsup = (
                job.observation_mode in IMAGE_OBSERVATION_MODES
                and is_unsupported_image_error(exc)
            )
            status: RunStatus = "unsupported" if is_unsup else "error"
            if is_unsup:
                with lock:
                    already_recorded = group_sig in runtime_unsupported
                    runtime_unsupported.add(group_sig)
                if already_recorded:
                    return None
            summary = _build_synthetic_summary(
                game_name=game_name,
                agent_name=job.agent_name,
                model=job.expected_model,
                seed=None if is_unsup else job.seed,
                status=status,
                error=str(exc),
                observation_mode=job.observation_mode,
                prompt_variant=job.expected_prompt_variant,
                reasoning_effort=job.expected_reasoning_effort,
                provider_name=job.kwargs.get("provider_name"),
            )
            if save_logs:
                if logger is not None and logger.run_dir is not None:
                    summary = summary.model_copy(update={"run_id": logger.run_dir.name})
                    logger.finish_run(summary)
                else:
                    _save_synthetic_summary(output_dir, summary)
            return summary

    max_workers = max(1, int(workers))
    allow_processes = (
        use_process_pool_for_classical
        if use_process_pool_for_classical is not None
        else (registry is None)
    )
    classical_jobs = [j for j in jobs if j.agent_kind == "classical"]
    io_jobs = [j for j in jobs if j.agent_kind != "classical"]

    if max_workers == 1 or len(jobs) <= 1:
        for job in jobs:
            summary = _execute_job(job)
            if summary is not None:
                summaries.append(summary)
                if on_run_complete is not None:
                    on_run_complete(summary)
    else:
        # Run CPU-bound classical jobs in isolated OS processes so seeds do not share the GIL
        # or inflate each other's per-turn latency measurements.
        if classical_jobs:
            if allow_processes and len(classical_jobs) > 1:
                proc_workers = min(max_workers, len(classical_jobs))
                with ProcessPoolExecutor(max_workers=proc_workers) as pool:
                    futures = [
                        pool.submit(
                            _execute_classical_job_in_process,
                            game_name,
                            job.agent_name,
                            job.seed,
                            job.kwargs,
                            str(output_dir),
                            save_logs,
                            max_turns,
                            continue_on_error,
                        )
                        for job in classical_jobs
                    ]
                    for fut in as_completed(futures):
                        summary = fut.result()
                        summaries.append(summary)
                        if on_run_complete is not None:
                            on_run_complete(summary)
            else:
                for job in classical_jobs:
                    summary = _execute_job(job)
                    if summary is not None:
                        summaries.append(summary)
                        if on_run_complete is not None:
                            on_run_complete(summary)

        # Run I/O-bound Decision / LLM jobs in threads (network calls release the GIL).
        if io_jobs:
            thread_workers = min(max_workers, len(io_jobs))
            if thread_workers == 1:
                for job in io_jobs:
                    summary = _execute_job(job)
                    if summary is not None:
                        summaries.append(summary)
                        if on_run_complete is not None:
                            on_run_complete(summary)
            else:
                with ThreadPoolExecutor(max_workers=thread_workers) as pool:
                    futures = [pool.submit(_execute_job, job) for job in io_jobs]
                    for fut in as_completed(futures):
                        summary = fut.result()
                        if summary is not None:
                            summaries.append(summary)
                            if on_run_complete is not None:
                                on_run_complete(summary)

    return summaries, aggregate_summaries(summaries)
