"""
融合模块入口脚本：使用大模型将同一个问题的多个回答和因果图融合起来
"""

import os
import sys
import argparse
import logging
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fusion.src.config import load_fusion_config
from fusion.src.fusion_engine import FusionEngine


def setup_logging(logs_dir: str, level=logging.INFO):
    """
    设置日志配置
    
    Args:
        logs_dir: 日志目录
        level: 日志级别
    """
    os.makedirs(logs_dir, exist_ok=True)
    logger = logging.getLogger()
    logger.setLevel(level)
    
    if not logger.handlers:
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        
        ch = logging.StreamHandler()
        ch.setLevel(level)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
        
        log_file = os.path.join(logs_dir, f"fusion_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
        fh = logging.FileHandler(log_file, encoding='utf-8')
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    
    return logger


def main():
    parser = argparse.ArgumentParser(
        description='Fusion Module: Combine multiple reasoning and DAGs into unified output',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                                    # Run with default config
  python main.py --config config/fusion_config.yaml # Use specific config
  python main.py --input data/input/ANLI.json       # Specify input file
  python main.py --output data/output               # Specify output directory
  python main.py --mode resume                      # Resume from interruption
        """
    )
    
    parser.add_argument('--config', '-c', type=str, default='config/fusion_config.yaml',
                        help='Config file path (default: config/fusion_config.yaml)')
    parser.add_argument('--mode', choices=['restart', 'resume'], default='restart',
                        help='Run mode: restart (fresh) or resume (continue), default: restart')
    parser.add_argument('--input', type=str, default=None,
                        help='Input file path (overrides config)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output directory (overrides config)')
    
    args = parser.parse_args()
    
    fusion_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(fusion_dir, args.config) if not os.path.isabs(args.config) else args.config
    
    config = load_fusion_config(config_path)
    
    logs_dir = os.path.join(fusion_dir, config.paths.logs_dir) if not os.path.isabs(config.paths.logs_dir) else config.paths.logs_dir
    logger = setup_logging(logs_dir)
    
    input_file = args.input
    if input_file and not os.path.isabs(input_file):
        input_file = os.path.join(fusion_dir, input_file)
    
    if input_file:
        input_files = [input_file]
    else:
        input_dir = os.path.join(fusion_dir, config.paths.input_dir) if not os.path.isabs(config.paths.input_dir) else config.paths.input_dir
        import glob
        input_files = sorted(glob.glob(os.path.join(input_dir, "*.json")))
        if not input_files:
            logger.error(f"No JSON files found in {input_dir}")
            sys.exit(1)
        logger.info(f"Found {len(input_files)} JSON files in {input_dir}")
    
    output_dir = args.output
    if output_dir and not os.path.isabs(output_dir):
        output_dir = os.path.join(fusion_dir, output_dir)
    if not output_dir:
        output_dir = os.path.join(fusion_dir, config.paths.output_dir) if not os.path.isabs(config.paths.output_dir) else config.paths.output_dir
    
    resume = (args.mode == 'resume')
    
    print(f"\n{'='*60}")
    print(f"Fusion Module")
    print(f"Mode: {args.mode}")
    print(f"Model: {config.model.fusion_model_name}")
    print(f"Input files: {len(input_files)}")
    for f in input_files:
        print(f"  - {f}")
    print(f"Output: {output_dir}")
    print(f"{'='*60}\n")
    
    try:
        engine = FusionEngine(config)
        for idx, input_file in enumerate(input_files, 1):
            print(f"\n[{idx}/{len(input_files)}] Processing: {input_file}")
            output_file = engine.run(input_file, output_dir, resume=resume)
            print(f"  Output: {output_file}")
        print(f"\nAll fusion complete! Total files processed: {len(input_files)}")
    except KeyboardInterrupt:
        print("\n\nInterrupted. State saved. Use --mode resume to continue.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nError: {e}")
        print("State saved. Use --mode resume to continue.")
        sys.exit(1)


if __name__ == '__main__':
    main()