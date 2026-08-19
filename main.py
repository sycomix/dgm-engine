"""
Darwin Gödel Machine - Main Entry Point

Runs the full self-improvement evolution loop:
1. Initialize Tensor-Engine backend
2. Create agent with self-referential capabilities
3. Run evolution loop for specified generations
4. Log results and archive state
"""

import json
import os
import time
import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add src to path
import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))

from tensor_backend import TensorBackend
from agent import SelfReferentialAgent
from archive import ArchiveManager
from evaluator import Evaluator, DockerEvaluator
from neurotransmitters import AutonomousBehavioralLoop
from wavefunction import WavefunctionEngine
from llm_client import ExternalLLMClient


def run_evolution_loop(
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Run the full Darwin Gödel Machine evolution loop.
    
    Implements the core self-improvement cycle:
    1. Select parents from archive using open-ended selection
    2. Generate self-modifications via Tensor-Engine LLM
    3. Evaluate modifications on benchmark tasks
    4. Add successful agents to archive with fitness + novelty scores
    
    Args:
        config: Configuration dict with evolution parameters
        
    Returns:
        Dict with evolution results and statistics
    """
    print("=" * 60)
    print("DARWIN GÖDEL MACHINE - Self-Improving Agent Evolution")
    print("=" * 60)
    
    # Initialize components
    print("\n[1/5] Initializing Tensor-Engine backend...")
    tensor_backend = TensorBackend(config.get("backend", {}))
    
    print("[2/5] Initializing archive manager...")
    archive_dir = config.get("archive_dir", "data/archive")
    archive_manager = ArchiveManager(archive_dir)
    
    print("[3/5] Initializing evaluator...")
    evaluator = Evaluator(tensor_backend, config.get("evaluator", {}))
    
    # Docker evaluator for real isolation (optional)
    docker_evaluator = None
    if config.get("use_docker"):
        print("  Docker evaluation: ENABLED")
        docker_evaluator = DockerEvaluator()
    else:
        print("  Docker evaluation: DISABLED (use --use-docker to enable)")
    
    # External LLM for hybrid self-modification (optional)
    external_llm = None
    if config.get("external_llm"):
        api_key = config.get("api_key") or os.environ.get("EXTERNAL_LLM_API_KEY", "")
        if api_key:
            external_llm = ExternalLLMClient(
                api_url=config["external_llm"],
                api_key=api_key,
                model=config.get("llm_model", "cryptonaut/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive:IQ3_M"),
                max_tokens=2048,
                temperature=0.7,
            )
            external_llm.deprecation.external_budget = config.get("external_budget", 100)
            print(f"  External LLM: ENABLED ({config['external_llm']})")
            print(f"  Model: {config.get('llm_model', 'default')}")
            print(f"  Budget: {external_llm.deprecation.external_budget} calls")
        else:
            print("  External LLM: FAILED (no API key provided)")
    else:
        print("  External LLM: DISABLED (use --external-llm to enable)")
    
    # Initialize the wavefunction engine for UFIE evolution on T⁹
    wf_engine = WavefunctionEngine(dimension=9, dt=0.01)
    
    print("[4/5] Initializing self-referential agent...")
    abl_config = config.get("abl")
    abl = AutonomousBehavioralLoop(abl_config) if abl_config else None
    agent = SelfReferentialAgent(
        tensor_backend=tensor_backend,
        archive_manager=archive_manager,
        evaluator=evaluator,
        config=config.get("agent", {}),
    )
    if abl is not None:
        agent._abl = abl  # attach behavioral loop for dynamic temperature control
        print("  Autonomous Behavioral Loop: ENABLED (dopamine/serotonin/ATP/boredom)")
    else:
        print("  Autonomous Behavioral Loop: DISABLED (--no-abl)")
    
    if external_llm is not None:
        agent._external_llm = external_llm
        print("  External LLM: ATTACHED (hybrid self-modification enabled)")
    
    print("[5/5] Setting up evolution parameters...")
    max_generations = config.get("max_generations", 10)
    parents_per_generation = config.get("parents_per_generation", 2)
    benchmark_tasks_per_eval = config.get("benchmark_tasks", 5)
    selection_method = config.get("selection_method", "open-ended")
    
    print(f"\nEvolution parameters:")
    print(f"  Max generations: {max_generations}")
    print(f"  Parents per generation: {parents_per_generation}")
    print(f"  Benchmark tasks per eval: {benchmark_tasks_per_eval}")
    print(f"  Selection method: {selection_method}")
    print(f"  Behavioral loop: {'ON' if abl is not None else 'OFF'}")
    
    # Evolution loop
    print("\n" + "=" * 60)
    print("STARTING EVOLUTION LOOP")
    print("=" * 60)
    
    evolution_log = []
    last_failed = []
    
    for generation in range(1, max_generations + 1):
        print(f"\n{'='*20} GENERATION {generation}/{max_generations} {'='*20}")
        
        generation_start = time.time()
        
        # Select parents from archive
        parents = archive_manager.select_parents(
            n=parents_per_generation,
            method=selection_method,
        )
        
        if not parents and generation == 1:
            print("Starting with initial agent (no parents in archive)")
            parents = [None]
        
        # Generate self-modifications
        for i, parent in enumerate(parents):
            print(f"\n--- Parent {i+1}/{parents_per_generation} ---")
            
            if parent:
                print(f"  ID: {parent.id}")
                print(f"  Score: {parent.benchmark_score:.4f}")
                print(f"  Novelty: {parent.novelty_metric:.4f}")
                
                # Use parent's code as starting point
                agent._source_code = parent.source_code
                agent._current_version = parent.version + 1
            
            # Feed current wavefunction state to the agent so it can modulate
            # its self-modification exploration strategy based on WF stability.
            agent._psi_state = tensor_backend.get_wavefunction_state()
            
            # Load benchmark tasks early so self_modify can use task IDs
            dataset = evaluator.get_dataset("swe_bench")
            tasks = dataset.get_tasks(n=benchmark_tasks_per_eval)
            task_ids = [t.get("id", t.get("task_id", str(i))) for i, t in enumerate(tasks)]

            # Self-modify (hybrid: external LLM generates, internal scores)
            if external_llm is not None:
                new_code = agent.self_modify_hybrid(
                    prompt_template=config.get("prompt_template", "evolution_prompt_v1"),
                    task_ids=task_ids,
                    failed_tasks=last_failed if generation > 1 else [],
                )
            else:
                new_code = agent.self_modify(
                    prompt_template=config.get("prompt_template", "evolution_prompt_v1"),
                    task_ids=task_ids,
                    failed_tasks=last_failed if generation > 1 else [],
                )
            
            if not new_code:
                print("  No modification generated, skipping evaluation")
                continue
            
            # Evaluate on benchmark tasks
            print("\n  Evaluating on benchmark...")
            
            # Run evaluation (Docker or subprocess)
            if docker_evaluator is not None:
                docker_result = docker_evaluator.evaluate(agent.source_code)
                fitness = docker_result.get("pass_rate", 0.0)
                print(f"  Docker eval: {docker_result.get('passed', 0)}/{docker_result.get('total', 0)} "
                      f"({fitness:.1%}) in {docker_result.get('latency_ms', 0):.0f}ms")
                
                # Also run capability tasks for mutation selection
                summary = evaluator.run_batch(
                    agent_code=agent.source_code,
                    tasks=tasks,
                    dataset_name="swe_bench",
                )
            else:
                summary = evaluator.run_batch(
                    agent_code=agent.source_code,
                    tasks=tasks,
                    dataset_name="swe_bench",
                )
                fitness = summary.pass_rate
            novelty = archive_manager.compute_novelty(agent.source_code)
            
            # Track failed tasks for next generation's mutation selection
            last_failed = [r.task_id for r in summary.per_task_results if not r.passed]
            
            # ── Wavefunction evolution on T9 ────────────────────────────
            # Evolve the wavefunction via Stormer-Verlet integration.
            # Energy conservation drift is tracked as a secondary validation
            # metric per the task spec (Hamiltonian energy conservation).
            wf_result = tensor_backend.evolve_wavefunction(steps=50)
            energy_info = {}
            if wf_result and "error" not in wf_result:
                ec = wf_result.get("energy_conservation", {})
                energy_info = {
                    "norm": wf_result.get("norm", 0.0),
                    "phase": wf_result.get("phase", 0.0),
                    "coherence": wf_result.get("coherence", 0.0),
                    "energy_drift": ec.get("relative_drift", 0.0),
                    "within_tolerance": ec.get("within_tolerance", True),
                }
                print(f"  [WF] norm={wf_result.get('norm', 0):.4f} "
                      f"coherence={wf_result.get('coherence', 0):.4f} "
                      f"drift={ec.get('relative_drift', 0):.6f}")
            
            # ── Autonomous Behavioral Loop feedback ───────────────────────
            # Feed the evaluation result into the neurochemical modulators
            # so dopamine, serotonin, ATP, and boredom dynamically shape the
            # next generation's temperature and learning rate.
            neuro_state = {}
            if abl is not None:
                neuro_state = abl.on_reward(fitness, expected=0.0)
                # Feed wavefunction coherence as a novelty signal into the
                # boredom module.  High coherence = system is focused, low
                # novelty, boredom rises, more exploration.  Low coherence
                # = system is already exploring, novelty is high, boredom
                # falls, more exploitation.
                wf_novelty = 1.0 - energy_info.get("coherence", 0.0) if energy_info else novelty
                abl.on_novelty(wf_novelty)
                # Estimate token cost from code length (rough proxy)
                # ~4 chars per token for code
                estimated_tokens = len(agent.source_code) // 4
                abl.on_inference(estimated_tokens)
            
            print(f"  Pass rate: {summary.pass_rate:.4f}")
            print(f"  Novelty: {novelty:.4f}")
            print(f"  Avg latency: {summary.avg_latency_ms:.2f}ms")
            if neuro_state:
                print(f"  [ABL] dopamine={neuro_state['dopamine']:.3f} "
                      f"serotonin={neuro_state['stability']:.3f} "
                      f"atp={neuro_state['atp_fraction']:.3f} "
                      f"temp_mult={neuro_state['temperature_mult']:.3f} "
                      f"lr_mult={neuro_state['lr_multiplier']:.3f}")
            
            # Get wavefunction amplitudes for the archive record
            psi_state = tensor_backend.get_wavefunction_state()
            psi_amplitudes = psi_state.get("amplitudes", []) if psi_state else []
            
            # Add to archive
            import uuid
            agent_id = str(uuid.uuid4())[:8]

            record = archive_manager.add_agent(
                id=agent_id,
                code=agent.source_code,
                score=fitness,
                novelty=novelty,
                parent_ids=[p.id for p in parents if p],
                metadata={"psi_amplitudes": psi_amplitudes, "energy": energy_info} if psi_amplitudes else None,
            )

            # Persist the agent's model state to SafeTensors (task.txt directive:
            # save intermediate agents as agent_v{N}.safetensors).
            checkpoint_path = None
            try:
                checkpoint_path = f"data/agent_checkpoints/agent_v{record.version}.safetensors"
                tensor_backend.save_checkpoint(checkpoint_path)
                print(f"  Agent checkpoint saved: {checkpoint_path}")
            except Exception as ckpt_e:
                print(f"  Warning: failed to save agent checkpoint: {ckpt_e}")

            # Log generation results
            gen_result = {
                "generation": generation,
                "parent_ids": [p.id for p in parents if p] if parents else ["initial"],
                "agent_id": agent_id,
                "fitness": fitness,
                "novelty": novelty,
                "pass_rate": summary.pass_rate,
                "avg_latency_ms": summary.avg_latency_ms,
                "checkpoint_path": checkpoint_path,
            }
            # Attach Autonomous Behavioral Loop state when active
            if neuro_state:
                gen_result["abl"] = {
                    "dopamine": neuro_state["dopamine"],
                    "serotonin": neuro_state["stability"],
                    "atp_fraction": neuro_state["atp_fraction"],
                    "boredom": neuro_state.get("boredom", 0.0),
                    "temperature_mult": neuro_state["temperature_mult"],
                    "lr_multiplier": neuro_state["lr_multiplier"],
                }
            # Attach wavefunction energy conservation when available
            if energy_info:
                gen_result["wavefunction"] = energy_info
            evolution_log.append(gen_result)
        
        generation_elapsed = time.time() - generation_start
        print(f"\nGeneration {generation} completed in {generation_elapsed:.2f}s")
    
    # Print final archive stats
    print("\n" + "=" * 60)
    print("EVOLUTION COMPLETE")
    print("=" * 60)
    
    stats = archive_manager.get_archive_stats()
    print(f"\nArchive statistics:")
    print(f"  Total agents: {stats['total_agents']}")
    print(f"  Average fitness: {stats['avg_fitness']:.4f}")
    print(f"  Maximum fitness: {stats['max_fitness']:.4f}")
    print(f"  Average novelty: {stats['avg_novelty']:.4f}")
    
    # Save evolution log
    log_path = Path("data/evolution_log.json")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_data = {
        "config": config,
        "results": evolution_log,
        "archive_stats": stats,
    }
    if external_llm is not None:
        log_data["external_llm_stats"] = external_llm.get_stats()
        log_data["deprecation_log"] = agent._deprecation_log
    with open(log_path, 'w') as f:
        json.dump(log_data, f, indent=2)
    
    print(f"\nEvolution log saved to {log_path}")
    
    return {
        "evolution_log": evolution_log,
        "archive_stats": stats,
        "agent_history": agent.get_history(),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Darwin Gödel Machine - Self-Improving Agent Evolution"
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=10,
        help="Maximum number of evolution generations (default: 10)",
    )
    parser.add_argument(
        "--parents",
        type=int,
        default=2,
        help="Number of parents per generation (default: 2)",
    )
    parser.add_argument(
        "--benchmark-tasks",
        type=int,
        default=5,
        help="Number of benchmark tasks per evaluation (default: 5)",
    )
    parser.add_argument(
        "--selection-method",
        choices=["open-ended", "fitness", "novelty"],
        default="open-ended",
        help="Selection method for parents (default: open-ended)",
    )
    parser.add_argument(
        "--backend",
        choices=["rust", "python"],
        default="rust",
        help="Backend to use (default: rust)",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="data/checkpoints/checkpoint_step_1000.safetensors",
        help="SafeTensors checkpoint for the agent LLM backbone (default: trained real-data checkpoint)",
    )
    parser.add_argument(
        "--server-url",
        type=str,
        default=None,
        help="Tensor-Engine HTTP server URL for parallel inference",
    )
    parser.add_argument(
        "--no-abl",
        action="store_true",
        default=False,
        help="Disable Autonomous Behavioral Loop (dopamine/serotonin/ATP/boredom)",
    )
    parser.add_argument(
        "--use-docker",
        action="store_true",
        default=False,
        help="Use Docker for evaluation (real isolation, more realistic tests)",
    )
    parser.add_argument(
        "--external-llm",
        type=str,
        default=None,
        help="External LLM API URL for hybrid self-modification (OpenAI-compatible)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key for external LLM (or set EXTERNAL_LLM_API_KEY env var)",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default="cryptonaut/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive:IQ3_M",
        help="Model name for external LLM",
    )
    parser.add_argument(
        "--external-budget",
        type=int,
        default=100,
        help="Max external LLM calls before self-deprecation (default: 100)",
    )
    
    args = parser.parse_args()
    
    config = {
        "max_generations": args.generations,
        "parents_per_generation": args.parents,
        "benchmark_tasks": args.benchmark_tasks,
        "selection_method": args.selection_method,
        "use_docker": args.use_docker,
        "external_llm": args.external_llm,
        "api_key": args.api_key,
        "llm_model": args.llm_model,
        "external_budget": args.external_budget,
        "backend": {
            "backend": args.backend,
            "model_path": args.model_path,
            # Matches the trained checkpoint arch (checkpoint_step_1000).
            "d_model": 64,
            "d_ff": 256,
            "num_layers": 2,
            "num_heads": 4,
            "max_seq_len": 128,
            "vocab_size": 257,
            "max_tokens": 512,
            "temperature": 0.7,
        },
        "evaluator": {
            "max_workers": 4,
            "timeout_seconds": 30,
            "parallel": True,
        },
        "agent": {
            "max_versions": 100,
            "safety_check": True,
        },
        "abl": {
            "baseline_window": 20,
            "serotonin_window": 30,
            "initial_atp": 1000.0,
            "max_atp": 1000.0,
            "regen_rate": 1.0,
            "cost_per_token": 0.1,
            "boredom_window": 15,
        },
    }
    
    if args.no_abl:
        config.pop("abl", None)
    
    if args.server_url:
        config["backend"]["server_url"] = args.server_url
    
    results = run_evolution_loop(config)
    
    print("\n" + "=" * 60)
    print("DARWIN GÖDEL MACHINE evolution complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
