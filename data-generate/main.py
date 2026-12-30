import os
import sys
import glob
import json
import logging
import argparse
import traceback
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import load_config
from src.model_manager import ModelManager
from src.state_manager import StateManager
from src.dag_generator import DAGGenerator
from src.neg_generator import NegGenerator
from src.sft_builder import SFTBuilder
from src.dpo_builder import DPOBuilder
from src.utils import save_json


STAGES = ['pos_generate', 'sft_build', 'neg_generate', 'dpo_build']

STAGE_DEPENDENCIES = {
    'pos_generate': None,
    'sft_build': 'pos_generate',
    'neg_generate': 'pos_generate',
    'dpo_build': 'neg_generate',
}

STAGE_PREFERRED_OUTPUT = {
    'sft_build': 'sft_combined.json',
}


def get_stage_output_file(stage: str, dataset_output: str) -> str | None:
    """
    获取阶段的输出文件路径
    """
    if stage == 'pos_generate':
        return os.path.join(dataset_output, 'pos_generate', 'final_dataset.json')
    elif stage == 'sft_build':
        return os.path.join(dataset_output, 'sft_build', 'sft_combined.json')
    elif stage == 'neg_generate':
        return os.path.join(dataset_output, 'neg_generate', 'negative_samples.json')
    elif stage == 'dpo_build':
        return os.path.join(dataset_output, 'dpo_build', 'dpo_final.json')
    return None


def is_stage_completed(stage: str, dataset_output: str, state_mgr: StateManager) -> bool:
    """
    检查阶段是否已完成
    如果没有状态文件，但输出文件存在且非空，则认为已完成
    """
    if state_mgr.has_state(stage):
        return False
    
    output_file = get_stage_output_file(stage, dataset_output)
    if output_file and os.path.exists(output_file):
        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, list) and len(data) > 0:
                    return True
                if isinstance(data, dict) and len(data) > 0:
                    return True
        except Exception:
            pass
    return False


def get_previous_stage_output(stage: str, dataset_output: str, input_file: str) -> str:
    """
    获取依赖阶段的输出文件路径
    """
    dependency = STAGE_DEPENDENCIES.get(stage)
    
    if dependency is None:
        return input_file
    
    prev_output = get_stage_output_file(dependency, dataset_output)
    
    if prev_output and os.path.exists(prev_output):
        logger = logging.getLogger(__name__)
        logger.info(f"Using previous stage output: {prev_output}")
        return prev_output
    
    return input_file


def setup_logging(logs_dir: str, level=logging.INFO):
    os.makedirs(logs_dir, exist_ok=True)
    logger = logging.getLogger()
    logger.setLevel(level)

    if not logger.handlers:
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

        ch = logging.StreamHandler()
        ch.setLevel(level)
        ch.setFormatter(formatter)
        logger.addHandler(ch)

        log_file = os.path.join(logs_dir, f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
        fh = logging.FileHandler(log_file, encoding='utf-8')
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger


def get_input_files(input_dir: str) -> list:
    return sorted(glob.glob(os.path.join(input_dir, "*.json")))


def run_stage(stage: str, config, model_mgr: ModelManager, state_mgr: StateManager,
              input_file: str, output_dir: str, resume: bool):
    logger = logging.getLogger(__name__)

    if stage == 'pos_generate':
        gen = DAGGenerator(config, model_mgr, state_mgr)
        return gen.run(input_file, output_dir, resume=resume)

    elif stage == 'sft_build':
        builder = SFTBuilder(config)
        return builder.run(input_file, output_dir, resume=resume)

    elif stage == 'neg_generate':
        gen = NegGenerator(config, model_mgr, state_mgr)
        return gen.run(input_file, output_dir, resume=resume)

    elif stage == 'dpo_build':
        builder = DPOBuilder(config)
        pos_file = os.path.join(output_dir, "pos_generate", "final_dataset.json")
        if not os.path.exists(pos_file):
            pos_file = input_file
        neg_file = os.path.join(output_dir, "neg_generate", "negative_samples.json")
        return builder.run(pos_file, neg_file, output_dir, resume=resume)

    else:
        raise ValueError(f"Unknown stage: {stage}")


def select_stage_output(stage: str, result):
    """Select the canonical file to pass to the next pipeline stage."""
    if not isinstance(result, list):
        return result
    if not result:
        return None

    preferred_name = STAGE_PREFERRED_OUTPUT.get(stage)
    if preferred_name:
        for path in result:
            if os.path.basename(path) == preferred_name:
                return path

    return result[-1]


def run_full_pipeline(config, model_mgr: ModelManager, state_mgr: StateManager,
                      input_dir: str, output_dir: str, resume: bool, stages: list):
    logger = logging.getLogger(__name__)

    input_files = get_input_files(input_dir)
    if not input_files:
        logger.error(f"No JSON files found in {input_dir}")
        return

    for input_file in input_files:
        dataset_name = os.path.splitext(os.path.basename(input_file))[0]
        dataset_output = os.path.join(output_dir, dataset_name)
        os.makedirs(dataset_output, exist_ok=True)

        completed_stages = []
        if resume:
            for stage in stages:
                if is_stage_completed(stage, dataset_output, state_mgr):
                    completed_stages.append(stage)
        
        state_mgr.save_pipeline_state(stages, dataset_name, completed_stages)

        logger.info(f"\n{'='*60}")
        logger.info(f"Processing dataset: {dataset_name}")
        logger.info(f"All stages: {stages}")
        logger.info(f"Completed: {completed_stages}")
        logger.info(f"Pending: {[s for s in stages if s not in completed_stages]}")
        logger.info(f"{'='*60}")

        current_input = input_file

        for stage in stages:
            if stage in completed_stages:
                logger.info(f"\n--- Stage: {stage} (already completed, skipping) ---")
                output_file = get_stage_output_file(stage, dataset_output)
                if output_file:
                    current_input = output_file
                continue
            
            logger.info(f"\n--- Stage: {stage} ---")
            
            if stage not in completed_stages and stage != STAGES[0]:
                prev_output = get_previous_stage_output(stage, dataset_output, input_file)
                if prev_output != input_file:
                    logger.info(f"Using previous stage output as input: {prev_output}")
                    current_input = prev_output

            try:
                result = run_stage(stage, config, model_mgr, state_mgr,
                                   current_input, dataset_output, resume)

                if result is None:
                    logger.warning(f"Stage {stage} returned None, skipping subsequent stages")
                    break

                current_input = select_stage_output(stage, result)

                if current_input is None:
                    break

                completed_stages.append(stage)
                state_mgr.update_completed_stages(completed_stages)
                logger.info(f"Stage {stage} completed. Total completed: {len(completed_stages)}/{len(stages)}")

            except Exception as e:
                logger.error(f"Stage {stage} failed: {e}\n{traceback.format_exc()}")
                logger.error("State saved. Use --mode resume to continue.")
                return

        logger.info(f"Dataset {dataset_name} processing complete")


def main():
    parser = argparse.ArgumentParser(
        description='Causal Reasoning Data Generation Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Stages:
  pos_generate   - Generate positive DAGs (generator + validator iteration)
  sft_build      - Build SFT training data (alpaca format)
  neg_generate   - Generate negative samples (LoRA + NetworkX isomorphism)
  dpo_build      - Build DPO training data (chosen/rejected pairs)

Examples:
  python main.py                                    # Run all stages
  python main.py --stage pos_generate neg_generate  # Run specific stages
  python main.py --mode resume                      # Resume from interruption
  python main.py --status                           # View state summary
        """
    )

    parser.add_argument('--config', '-c', type=str, default='config.yaml',
                        help='Config file path (default: config.yaml)')
    parser.add_argument('--mode', choices=['restart', 'resume'], default='resume',
                        help='Run mode: restart (fresh) or resume (continue), default: resume')
    parser.add_argument('--stage', nargs='+', choices=STAGES,
                        help='Run specific stages (default: all)')
    parser.add_argument('--status', action='store_true',
                        help='View current state summary')
    parser.add_argument('--input', type=str, default=None,
                        help='Input file or directory (overrides config)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output directory (overrides config)')

    args = parser.parse_args()

    config = load_config(args.config)
    logger = setup_logging(config.paths.logs_dir)
    state_mgr = StateManager(config.paths.state_dir)
    model_mgr = ModelManager(config)

    if args.status:
        print("\n" + "=" * 60)
        print("Pipeline State Summary")
        print("=" * 60)
        
        history = state_mgr.get_history()
        if history:
            print(f"\nRecent {len(history)} run(s):")
            for i, entry in enumerate(history, 1):
                print(f"\n  [{i}] Timestamp: {entry.get('timestamp', 'N/A')}")
                all_stages = entry.get('all_stages', entry.get('stages', []))
                completed = entry.get('completed_stages', [])
                pending = [s for s in all_stages if s not in completed]
                print(f"      All stages: {', '.join(all_stages)}")
                print(f"      Completed: {', '.join(completed) if completed else 'None'}")
                print(f"      Pending: {', '.join(pending) if pending else 'None'}")
                print(f"      Dataset: {entry.get('dataset_name', 'N/A')}")
        else:
            print("\nNo pipeline history found")
        
        print("\n" + "-" * 60)
        print("Stage States:")
        print("-" * 60)
        has_any = False
        for stage in STAGES:
            state = state_mgr.load_state(stage)
            if state:
                has_any = True
                print(f"\n[{stage}]")
                print(f"  Saved: {state.get('timestamp', 'N/A')}")
                for k, v in state.items():
                    if k == 'timestamp':
                        continue
                    if isinstance(v, (str, int, float, bool)):
                        print(f"  {k}: {v}")
                    elif isinstance(v, list):
                        print(f"  {k}: {len(v)} items")
        if not has_any:
            print("\nNo stage states found")
        return

    input_dir = args.input or config.paths.input_dir
    output_dir = args.output or config.paths.output_dir
    resume = (args.mode == 'resume')

    if resume and state_mgr.has_pipeline_state():
        pending_stages = state_mgr.get_pending_stages()
        pipeline_state = state_mgr.load_pipeline_state()
        
        if pending_stages and not args.stage:
            all_stages = pipeline_state.get('all_stages', STAGES) if pipeline_state else STAGES
            completed = pipeline_state.get('completed_stages', []) if pipeline_state else []
            logger.info(f"Resuming from saved state")
            logger.info(f"  All stages: {all_stages}")
            logger.info(f"  Completed: {completed}")
            logger.info(f"  Pending: {pending_stages}")
            stages = all_stages
        elif args.stage:
            stages = args.stage
            state_mgr.save_pipeline_state(stages)
        else:
            stages = args.stage or STAGES
    else:
        stages = args.stage or STAGES

    if args.mode == 'restart':
        state_mgr.clear_state()
        state_mgr.clear_pipeline_state()
        logger.info("Cleared all saved states")

    print(f"\n{'='*60}")
    print(f"Causal Reasoning Data Generation Pipeline")
    print(f"Mode: {args.mode}")
    print(f"Stages: {', '.join(stages)}")
    print(f"Generator Models: {', '.join(config.model.generator_model_names)}")
    print(f"Input: {input_dir}")
    print(f"Output: {output_dir}")
    print(f"{'='*60}\n")

    if not state_mgr.has_pipeline_state():
        state_mgr.save_pipeline_state(stages)

    try:
        run_full_pipeline(config, model_mgr, state_mgr, input_dir, output_dir, resume, stages)
        print("\nPipeline complete!")
    except KeyboardInterrupt:
        print("\n\nInterrupted. State saved. Use --mode resume to continue.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nError: {e}")
        print("State saved. Use --mode resume to continue.")
        sys.exit(1)


if __name__ == '__main__':
    main()
